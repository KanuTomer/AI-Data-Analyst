# Fine-tuning a small model for LogiQuery

Can an open 3-billion-parameter model, fine-tuned on a laptop, write SQL for this database as well as
the paid model the app uses? This folder holds the training data, the script that makes it and the
training script. Results go in the main README once the comparison has been run.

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

Measured on an RTX 4050 Laptop GPU (6 GB): 5.3 GB at peak, about 460 tokens a second, **about 4 hours**
for two epochs. It uses its own environment, so the app's dependencies stay small:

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

## Running the model

[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` serves the model on this computer
with the same kind of API as OpenAI's, so the app needs only a different address. The agent loop, the
SQL validator and the read-only database role are the same as for any other model.

```powershell
python convert_lora_to_gguf.py --base models\granite-4.2-3b --outtype f16 --outfile models\gguf\logiquery-lora.gguf models\adapter
llama-server -m models\gguf\granite-4.2-3b-Q4_K_M.gguf --lora models\gguf\logiquery-lora.gguf -c 12288 -np 1 -ngl 99
logiquery --provider local --model granite-4.2-3b-tuned --config self_repair ask "Which hub ships the most tractor tyres?"
```

Leave out `--lora` to run the original model. Both use the same 4-bit file, prompt and settings, so the
adapter is the only difference between "before" and "after".
