# Fine-tuning a small model for LogiQuery

Can an open 3-billion-parameter model, fine-tuned on a laptop, write SQL for this database as well as
the paid model the app uses? Not quite: on held-out questions it went from 48% to 85% on the first
benchmark (paid model: 100%) and from 1% to 26% on the harder one (74%). The
[main README](../README.md#a-small-model-fine-tuned-on-a-laptop) has the full comparison. This folder
holds the training data, the script that makes it and the training script.

**The live demo does not use this model.** It runs only on a computer with a suitable GPU.

## The idea, from the start

- A language model is a very large set of numbers (*weights*) that predicts the next *token*, a word
  or part of a word. [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b) (Apache 2.0)
  has 3.66 billion weights.
- *Fine-tuning* shows it a question with the right answer, measures how surprised it was by each
  token of that answer (the *loss*), and nudges the weights to be less surprised next time.
- *LoRA* leaves the original weights frozen and trains a small add-on for each layer instead: here
  31,129,600 numbers, 0.85% of the model.
- *QLoRA* also stores the frozen weights in 4 bits each rather than 16. The loaded model then takes
  2.6 GB instead of 7.3 GB, so training fits on a 6 GB laptop GPU.
- An *epoch* is one pass over all the examples. *Overfitting* is memorising them instead of learning
  the skill, which shows as a loss that keeps falling in training but not on questions held back.

## The training data

`python -m finetune.build` writes 1,187 training examples and 123 validation examples in about half a
minute. No model writes them. Each one comes from a template that builds an English question and its
SQL together, runs the SQL, and words the answer from the rows that come back.

| File | Contents |
|---|---|
| `parts.py` | Dates, names, groupings and 23 measures, each pairing English with SQL |
| `templates.py` | 58 question patterns, from single totals to streaks and rolling windows |
| `leakcheck.py` | Rejects anything too close to a benchmark question |
| `build.py` | Runs every check and writes `data/` |
| `train.py` | QLoRA training, with checkpoints |

An example is dropped if its SQL fails the app's own safety validator, errors, returns nothing or
returns something implausible, or if the answer has a figure the query did not return. Some examples
teach other habits: refusing to change data, saying when the data cannot answer, correcting a false
claim in the question, and fixing a query after an error (the mistake is shown but not learned).

### Keeping the benchmarks out

Every candidate is compared with all 110 benchmark questions, the development questions and the
examples in the prompt, and rejected if any of these is too close:

1. **Wording**, after merging synonyms and masking dates, numbers and names.
2. **Meaning**: the SQL measures the same thing with the same grouping and filters. The same question
   about another year or another haulier counts as a copy.
3. **Result**: the SQL returns the same table.

`backend/tests/test_finetune_data.py` proves the check on reworded benchmark questions, then runs it
over every saved example. A match with a held-out question is reported only as "a held-out
question", so the templates cannot be tuned against it.

One limit no check removes: the same author wrote the benchmarks and the templates, and chose the
templates knowing which kinds of tune-half question the paid model gets wrong. The model is learning
this database's vocabulary and conventions, so a good score here says nothing about other databases.

## Training

Measured on an RTX 4050 Laptop GPU (6 GB): about 466 tokens a second and **4 h 12 min** for two epochs.
Memory peaked at 6.06 GB, the card's limit, so close other programs that use the GPU. It uses its own environment, so the app's dependencies stay small:

```powershell
py -3.11 -m venv .venv-train
.venv-train\Scripts\python.exe -m pip install torch==2.16.0+cu134 --index-url https://download.pytorch.org/whl/cu134
.venv-train\Scripts\python.exe -m pip install transformers==5.27.1 peft==0.22.0 bitsandbytes==0.51.0 accelerate==1.16.0
```

Put the model's files in `models/granite-4.2-3b` (git ignores `models/`), then:

```powershell
.venv-train\Scripts\python.exe finetune\train.py --test   # two minutes: does it fit, and how fast is it?
.venv-train\Scripts\python.exe finetune\train.py          # the full run; the same command resumes it
```

The loss counts only what the model must write itself, not the prompt, the question or the query
results. The script works offline: by default the transformers library downloads and runs extra GPU
code while it loads a model, and that is switched off.

### What happened

| Update (of 297) | Loss, question types never trained on | Loss, familiar types | Tune score, first / v2 (of 30) |
|---|---|---|---|
| 0 | 0.646 | 0.622 | 13 / 0 |
| 74 | **0.200** | 0.043 | 23 / 9 |
| 148 | 0.206 | 0.012 | **24** / 9 |
| 222 | 0.233 | 0.010 | 23 / 9 |
| 297 | 0.250 | 0.008 | 23 / 8 |

The gap between the two loss columns is overfitting: after the first quarter the model got better only
at patterns it had already seen. A second epoch was not worth the time. The scores differ by too little
to rank the checkpoints, so update 148 was picked simply for the highest tune total.

When a query failed, the model tended to send the same broken query again, because always taking the
likeliest word gives the same answer to nearly the same input. A little randomness (temperature 0.3)
helped slightly: 25 / 9 and 25 / 12 in two runs, against 25 / 9 and 25 / 10 at 0.7.

## Running the model

[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` serves the model on this computer
with the same kind of API as OpenAI's, so the app needs only a different address. The agent loop, the
SQL validator and the read-only database role are the same as for any other model.

```powershell
python convert_lora_to_gguf.py --base models\granite-4.2-3b --outtype f16 --outfile models\gguf\logiquery-lora.gguf models\adapter\update-148
llama-server -m models\gguf\granite-4.2-3b-Q4_K_M.gguf --lora models\gguf\logiquery-lora.gguf --top-p 0.95 --top-k 0 --min-p 0 -c 12288 -np 1 -ngl 99
$env:LOCAL_TEMPERATURE = "0.3"
logiquery --provider local --model granite-4.2-3b-tuned --config self_repair ask "Which hub ships the most tractor tyres?"
```

Leave out `--lora` to run the original model, and set the temperature to 1, which is what IBM recommends
and what the "before" scores use. The 4-bit file and the prompt are the same for both. The trained
adapter is not in the repository; the commands above rebuild it.
