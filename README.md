# RemoteSensingVQA

[![CI](https://github.com/BenBotsch/RemoteSensingVQA/actions/workflows/ci.yml/badge.svg)](https://github.com/BenBotsch/RemoteSensingVQA/actions/workflows/ci.yml)

How much does LoRA fine-tuning of a small vision-language model help with questions about satellite
images, and does it beat a guess that never looks at the image?

Qwen2-VL with 2 billion parameters, loaded in 4 bit, is trained on 1 % and on 10 % of the questions
of [RSVQA Low Resolution](https://zenodo.org/records/6344334). Everything runs on one graphics card
with 8 GB.

**Without fine-tuning the model does worse than the guess.** It answers 49.4 % of the 10,004 test
questions correctly, always giving the most frequent answer reaches 57.5 %. Training on 1 % of the
questions brings 70.9 %, training on 10 % brings 82.2 %.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-dark.svg">
  <img src="docs/figures/accuracy.svg" alt="Accuracy on the test split for all questions and per question type. The 10 % adapter leads in every type, the base model is behind the most frequent answer on all questions.">
</picture>

## Results

| Run | Accuracy (95 %) | presence | comp | count | rural_urban | Median seconds per question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| most frequent answer, no image | 57.5 % (56.4 to 58.5) | 75.0 % | 66.7 % | 27.4 % | 56.0 % | n/a |
| base model | 49.4 % (48.1 to 50.7) | 48.5 % | 64.4 % | 29.5 % | 61.0 % | 0.365 (NVIDIA GeForce RTX 3050 and Quadro RTX 4000) |
| LoRA, 1 % of train | 70.9 % (70.0 to 71.8) | 82.5 % | 85.4 % | 40.1 % | 56.0 % | 0.348 (Quadro RTX 4000) |
| LoRA, 10 % of train | 82.2 % (81.2 to 83.2) | 89.0 % | 89.1 % | 65.6 % | 89.0 % | 0.458 (Quadro RTX 4000) |

Differences on the same questions, in percentage points:

| Run | Compared with | Difference (95 %) |
| --- | --- | --- |
| base model | most frequent answer, no image | -8.1 (-10.0 to -6.1) |
| LoRA, 1 % of train | base model | +21.5 (+19.8 to +23.1) |
| LoRA, 10 % of train | LoRA, 1 % of train | +11.3 (+10.4 to +12.2) |

An interval without 0 means that the gain is larger than the choice of images explains.

The full tables, with the answers of the 10 % run per question type, are in
[results/test.md](results/test.md). Settings were chosen on the validation split, see
[results/val.md](results/val.md). The test split was measured once per run. The base model
ran on two cards, because it was moved to the faster one on the way. Other jobs were using the
machine, so the seconds per question are a rough guide and do not rank the runs.

## Where it still fails

The numbers are for the adapter trained on 10 %.

- **Large counts come out too low.** Of the questions with a true number above 1000, 29 % get the right
  class and 69 % the class below. Over all counts, 65.6 % are in the right class.
- **It says "yes" too often.** If something is not in the image, the answer is still "yes" in 38 % of the
  cases. If it is there, the answer is right in 98 %. The accuracy of 89.0 % for presence hides this,
  because three out of four answers are "yes".
- **Rural or urban needs the larger share.** The 1 % adapter always answers "rural". The 10 % adapter
  tells them apart, but the test split has only 100 such questions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/count-dark.svg">
  <img src="docs/figures/count.svg" alt="Share of answers in each count class for each true class, in percent. Errors are mostly one class too low.">
</picture>

The first wrong answer of each question type, not a selection:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/errors-dark.webp">
  <img src="docs/figures/errors.webp" alt="Four satellite images with question, true answer and wrong answer of the model, for example 10 instead of 403 roads.">
</picture>

<sub>Images: RSVQA LR, Sentinel-2, CC BY 4.0.</sub>

## How it works

- **Data.** Sentinel-2 images of the Netherlands, 256 x 256 pixels, with generated questions: is
  something there, is there more of one thing than of another, how many are there, is the area rural
  or urban. No image is in more than one split. The files are pinned by SHA-256.
- **Model.** `Qwen2-VL-2B-Instruct` at a pinned revision, language part in 4 bit (nf4), image part in
  half precision. LoRA with rank 16 on the attention layers of the language part.
- **Training.** One epoch, one question per step, learning rate 1e-4. The 1 % run took 572 steps and
  10 minutes, the 10 % run 5722 steps and 167 minutes on a Quadro RTX 4000. The peak was 6.4 GiB.
- **Scoring.** Counts are compared in the five classes of the
  [RSVQA paper](https://doi.org/10.1109/TGRS.2020.2988782), all other answers as words. The
  intervals resample whole images, because questions about the same image are not independent.
- **Baseline.** The most frequent training answer to each question type, without the image.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA card with 8 GB.

```text
uv sync --frozen
uv run python -m rsvqa.download                                    # data to data/rsvqa-lr
uv run python -m rsvqa.train lora-10pct --share 0.1                # adapter to runs/lora-10pct
uv run python -m rsvqa.baseline --split test
uv run python -m rsvqa.evaluate zero-shot --split test
uv run python -m rsvqa.evaluate lora-10pct --adapter runs/lora-10pct --split test
uv run python -m rsvqa.analyze --split test                        # results/test.md and .json
uv run python -m rsvqa.figures                                     # docs/figures
uv run pytest
```

The analysis and the figures also need the 1 % run, trained and evaluated the same way with
`lora-1pct --share 0.01`. Training and evaluation continue where they stopped after an interruption.

## What these numbers do and do not say

- Each adapter was trained once, with one seed. The intervals cover the choice of images, not the
  luck of a training run.
- The questions are generated from OpenStreetMap by templates. A question from a person, another
  region or another resolution is not tested.
- The training uses the templates of the test questions. Part of the gain is learning the form and
  the frequency of the answers. The baseline shows how far that alone gets.
- The numbers are for the 4-bit model with a short answer. They are no statement about the original
  model with a better prompt.

## Licence

The code is under the [MIT licence](LICENSE). The data set is under CC BY 4.0 and comes from Lobry,
Marcos, Murray and Tuia, the model is under Apache 2.0. The repository contains neither. The figure
of the errors shows images of the data set.
