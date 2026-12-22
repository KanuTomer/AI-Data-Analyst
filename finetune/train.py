"""Fine-tune Granite 4.2 3B on the training data with QLoRA.

    .venv-train/Scripts/python.exe finetune/train.py --test     # a few steps: memory and speed
    .venv-train/Scripts/python.exe finetune/train.py            # the full run; repeat to resume

The base model is loaded in 4 bits and frozen. Small LoRA matrices are added to its layers and
only those are trained. The loss counts only the words the model should write itself: the SQL and
the final answer, not the prompt, the question or the query results.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import time
from pathlib import Path

# Everything needed is already on disk. By default transformers also fetches and runs extra GPU
# code from the Hugging Face Hub while loading a model; both settings must come before the import.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import bitsandbytes as bnb  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.disable_progress_bar()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "finetune" / "data"
SEED = 20261222


def load_examples(name: str, tokenizer, prompt: dict) -> list[dict[str, list[int]]]:
    """Token ids and labels. Each piece is tokenized on its own, as it is when the model runs."""
    def render(messages: list[dict], generate: bool) -> str:
        return tokenizer.apply_chat_template(messages, tools=prompt["tools"], tokenize=False,
                                             add_generation_prompt=generate, enable_thinking=False)

    examples = []
    for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        messages = [{"role": "system", "content": prompt["system"]}, *json.loads(line)["messages"]]
        ids: list[int] = []
        labels: list[int] = []
        done = ""
        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            before, after = render(messages[:i], True), render(messages[:i + 1], False)
            if not (before.startswith(done) and after.startswith(before)):
                raise ValueError("The chat template changed earlier text; training would not match real use.")
            context = tokenizer.encode(before[len(done):], add_special_tokens=False)
            reply = tokenizer.encode(after[len(before):].rstrip("\n"), add_special_tokens=False)
            ids += context + reply
            labels += [-100] * len(context) + (reply if message["learn"] else [-100] * len(reply))
            done = after.rstrip("\n")
        examples.append({"ids": ids, "labels": labels})
    return examples


def load_model(path: Path, adapter: Path | None, rank: int):
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.config.use_cache = False
    model.requires_grad_(False)
    # Recompute activations in the backward pass instead of storing them: slower, far less memory.
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    if adapter:
        return PeftModel.from_pretrained(model, adapter, is_trainable=True)
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, bias="none",
                                            target_modules="all-linear", task_type="CAUSAL_LM"))


def loss_sum(model, example: dict[str, list[int]]) -> tuple[torch.Tensor, int]:
    """Summed loss over the words to learn. Only their logits are computed, which saves about 1 GB."""
    ids = torch.tensor([example["ids"]], device="cuda")
    labels = torch.tensor(example["labels"], device="cuda")
    predicts = torch.nonzero(labels[1:] != -100).squeeze(1)  # position i predicts word i + 1
    logits = model(input_ids=ids, logits_to_keep=predicts).logits[0]
    return F.cross_entropy(logits.float(), labels[predicts + 1], reduction="sum"), len(predicts)


@torch.no_grad()
def evaluate(model, examples: list[dict]) -> float:
    model.eval()
    pairs = [loss_sum(model, e) for e in examples]
    model.train()
    return sum(loss.item() for loss, _ in pairs) / sum(n for _, n in pairs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=ROOT / "models" / "granite-4.2-3b")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "adapter")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accumulate", type=int, default=8, help="Examples per weight update.")
    p.add_argument("--save-every", type=int, default=20, help="Weight updates between checkpoints.")
    p.add_argument("--limit", type=int, help="Use only this many examples, to try the script out.")
    p.add_argument("--test", action="store_true", help="Measure memory and speed on a few steps, save nothing.")
    args = p.parse_args()

    torch.manual_seed(SEED)
    if os.name == "nt":  # keep Windows from going to sleep until this process ends
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = json.loads((DATA / "prompt.json").read_text(encoding="utf-8"))
    train = load_examples("train", tokenizer, prompt)[:args.limit]
    lengths = sorted(len(e["ids"]) for e in train)
    total_tokens = sum(lengths)
    print(f"{len(train)} examples, {total_tokens:,} tokens per epoch, median {lengths[len(lengths) // 2]:,}, "
          f"longest {lengths[-1]:,}; {sum(x != -100 for e in train for x in e['labels']):,} tokens to learn", flush=True)

    state_file = args.out / "state.pt"
    resume = state_file.exists() and not args.test
    started = time.perf_counter()
    model = load_model(args.model, args.out if resume else None, args.rank)
    trainable = [q for q in model.parameters() if q.requires_grad]
    print(f"Model loaded in {time.perf_counter() - started:.0f} s using {torch.cuda.memory_allocated() / 2**30:.2f} GB; "
          f"training {sum(q.numel() for q in trainable):,} numbers", flush=True)
    optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
    model.train()

    order = [i for epoch in range(args.epochs) for i in random.Random(SEED + epoch).sample(range(len(train)), len(train))]
    updates = math.ceil(len(order) / args.accumulate)
    if args.test:
        by_length = sorted(range(len(train)), key=lambda i: -len(train[i]["ids"]))
        order, updates = by_length[:args.accumulate] + order[:3 * args.accumulate], 4
    warmup = max(1, updates // 20)
    check_every = max(1, updates // (2 * args.epochs))  # twice per epoch

    def rate(step: int) -> float:  # rise briefly, then fall smoothly to a tenth
        if step < warmup:
            return (step + 1) / warmup
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warmup) / max(1, updates - warmup)))

    first = 0
    if resume:
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        first = state["step"]
        print(f"Resuming after update {first} of {updates}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    checks = {} if args.test else {n: load_examples(n, tokenizer, prompt)[:args.limit] for n in ("valid", "valid_seen")}

    def record(entry: dict) -> None:
        print(json.dumps(entry), flush=True)
        if not args.test:
            with (args.out / "log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    if not args.test and first == 0:
        record({"update": 0, **{f"{n}_loss": round(evaluate(model, e), 4) for n, e in checks.items()}})

    busy, seen, peak = 0.0, 0, 0.0
    for step in range(first, updates):
        batch = [train[i] for i in order[step * args.accumulate:(step + 1) * args.accumulate]]
        begun = time.perf_counter()
        words = sum(x != -100 for e in batch for x in e["labels"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr * rate(step)
        total = 0.0
        for e in batch:
            loss, _ = loss_sum(model, e)
            (loss / words).backward()
            total += loss.item()
            seen += len(e["ids"])
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        peak = max(peak, torch.cuda.max_memory_reserved() / 2**30)
        torch.cuda.empty_cache()  # examples differ in length, and leftover gaps would add up to 0.5 GB
        torch.cuda.reset_peak_memory_stats()
        if not math.isfinite(total):
            raise RuntimeError("The loss is not a number; stopping before a bad checkpoint is saved.")

        n = step + 1
        busy += time.perf_counter() - begun  # training only, without validation and saving
        speed = seen / busy
        if args.test or n % 5 == 0 or n == updates:
            left = (args.epochs * total_tokens * (1 - n / updates)) / speed
            record({"update": n, "of": updates, "loss": round(total / words, 4), "tokens_per_s": round(speed),
                    "peak_gb": round(peak, 2), "hours_left": round(left / 3600, 2)})
        if args.test:
            continue
        if n == updates or (n % check_every == 0 and updates - n > check_every // 2):
            record({"update": n, **{f"{k}_loss": round(evaluate(model, e), 4) for k, e in checks.items()}})
            model.save_pretrained(args.out / f"update-{n}")
        if n % args.save_every == 0 or n == updates:
            model.save_pretrained(args.out)
            torch.save({"optimizer": optimizer.state_dict(), "step": n}, state_file.with_suffix(".tmp"))
            state_file.with_suffix(".tmp").replace(state_file)
    if args.test:
        print(f"Full run at this speed: about {args.epochs * total_tokens / speed / 3600:.1f} hours")


if __name__ == "__main__":
    main()
