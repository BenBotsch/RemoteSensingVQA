<div align="center">

# RemoteSensingVQA

**Does LoRA fine-tuning of a small vision-language model beat a guess without the image?**

[![CI](https://github.com/BenBotsch/RemoteSensingVQA/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/BenBotsch/RemoteSensingVQA/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![PyTorch 2](https://img.shields.io/badge/PyTorch-2-ee4c2c?logo=pytorch&logoColor=white)
![Transformers 4](https://img.shields.io/badge/Transformers-4-ffb000?logo=huggingface&logoColor=white)
![PEFT LoRA, 4 bit](https://img.shields.io/badge/PEFT-LoRA,%204%20bit-6f42c1)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Results](results/test.md) · [Model card](MODEL_CARD.md) · [Portfolio](https://portfolio.bennybotsch.workers.dev/en/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.svg">
  <img src="docs/readme/banner.svg" alt="Five steps: pin the images and questions, guess without the image as a baseline, fine-tune a 4-bit model with LoRA, evaluate on 10,004 test questions, explain the result with intervals and error types.">
</picture>

</div>

How much does LoRA fine-tuning of a small vision-language model help with questions about satellite
images, and does it beat a guess that never looks at the image? Qwen2-VL with 2 billion parameters,
loaded in 4 bit, is trained on 1 % and on 10 % of the questions of
[RSVQA Low Resolution](https://zenodo.org/records/6344334). Everything runs on one graphics card
with 8 GB.

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
  - [Where it still fails](#where-it-still-fails)
- [Limits](#limits)
- [Project layout](#project-layout)
- [Development](#development)
- [License](#license)

## Overview

**Without fine-tuning the model does worse than the guess.** It answers 49.4 % of the 10,004 test
questions correctly, always giving the most frequent answer reaches 57.5 %. Training on 1 % of the
questions brings 70.9 %, training on 10 % brings 82.2 %.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-dark.svg">
  <img src="docs/figures/accuracy.svg" alt="Accuracy on the test split for all questions and per question type. The 10 % adapter leads in every type, the base model is behind the most frequent answer on all questions.">
</picture>

The questions are of four types:

| Type | Question about the image |
| --- | --- |
| `presence` | Is something there? |
| `comp` | Is there more of one thing than of another? |
| `count` | How many are there? |
| `rural_urban` | Is the area rural or urban? |

## How it works

```mermaid
flowchart LR
    data[("RSVQA LR<br/>SHA-256 checked")] --> train["Training questions<br/>1 % or 10 %"]
    data --> test["Test questions<br/>10,004"]
    data -- all training questions --> guess["Most frequent answer<br/>no image"]
    train --> lora["LoRA adapter<br/>rank 16"]
    base["Qwen2-VL-2B<br/>4 bit"] --> lora
    guess --> evaluate["Evaluate"]
    base --> evaluate
    lora --> evaluate
    test --> evaluate
    evaluate --> results["Accuracy, intervals<br/>and error types"]
```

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

## Installation

You need Git, [uv](https://docs.astral.sh/uv/) and an NVIDIA card with 8 GB. uv installs the Python
version and all locked packages.

```sh
git clone https://github.com/BenBotsch/RemoteSensingVQA.git
cd RemoteSensingVQA
uv sync --frozen
uv run python -m rsvqa.download          # data to data/rsvqa-lr
```

The download checks every file against its SHA-256. The model is loaded from Hugging Face at the
first training or evaluation.

## Usage

**1. Train** an adapter on a share of the training questions:

```sh
uv run python -m rsvqa.train lora-10pct --share 0.1        # adapter to runs/lora-10pct
uv run python -m rsvqa.train lora-1pct --share 0.01        # adapter to runs/lora-1pct
```

**2. Evaluate** the guess, the base model and both adapters on the same questions:

```sh
uv run python -m rsvqa.baseline --split test
uv run python -m rsvqa.evaluate zero-shot --split test
uv run python -m rsvqa.evaluate lora-1pct --adapter runs/lora-1pct --split test
uv run python -m rsvqa.evaluate lora-10pct --adapter runs/lora-10pct --split test
```

**3. Compare** the runs and draw the figures:

```sh
uv run python -m rsvqa.analyze --split test                # results/test.md and .json
uv run python -m rsvqa.figures                             # docs/figures
```

Training and evaluation continue where they stopped after an interruption. Without `--split`, the
baseline, the evaluation and the analysis use the validation split, on which settings are chosen.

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

### Where it still fails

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

## Limits

- Each adapter was trained once, with one seed. The intervals cover the choice of images, not the
  luck of a training run.
- The questions are generated from OpenStreetMap by templates. A question from a person, another
  region or another resolution is not tested.
- The training uses the templates of the test questions. Part of the gain is learning the form and
  the frequency of the answers. The baseline shows how far that alone gets.
- The numbers are for the 4-bit model with a short answer. They are no statement about the original
  model with a better prompt.

## Project layout

```text
src/rsvqa/       download, data set, model, training, baseline, evaluation, analysis, figures
tests/           tests that need neither the data nor a graphics card
results/         tables and raw numbers of the validation and the test split
docs/figures/    figures of this README, light and dark
MODEL_CARD.md    intended use, data, training and limits of the adapter
```

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run figkit check docs/figures
```

The rules for contributors and coding agents are in [AGENTS.md](AGENTS.md).

## License

The code is under the [MIT License](LICENSE). The data set is under CC BY 4.0 and comes from Lobry,
Marcos, Murray and Tuia, the model is under Apache 2.0. The repository contains neither. The figure
of the errors shows images of the data set.
