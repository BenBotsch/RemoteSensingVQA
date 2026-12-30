# Model card: LoRA adapters for RSVQA Low Resolution

## Model

Two LoRA adapters for `Qwen/Qwen2-VL-2B-Instruct`, trained on 1 % and on 10 % of the training
questions of RSVQA Low Resolution. Rank 16, alpha 32, on the attention projections of the language
part. The base model is loaded in 4 bit (nf4). The adapters are not part of the repository,
`rsvqa.train` produces them.

## Intended use

Research and teaching on fine-tuning a small vision-language model on one graphics card. The
adapters are not meant for decisions about land use, planning or disasters. They answer with one
word or number and give neither a reason nor a confidence.

## Data

[RSVQA Low Resolution](https://zenodo.org/records/6344334) by Lobry et al., CC BY 4.0. Sentinel-2
images of 256 x 256 pixels, with questions generated from OpenStreetMap. An error in the map
is an error in the answer.

## Training

| Adapter | Steps | Minutes | Peak GPU memory |
| --- | ---: | ---: | ---: |
| 1 % of train | 572 | 10.4 | 6.0 GiB |
| 10 % of train | 5722 | 166.6 | 6.4 GiB |

One epoch, batch size 1, AdamW with learning rate 1e-4, seed 0, Quadro RTX 4000.

## Evaluation

10,004 questions about the 100 images of the test split.

| Run | Accuracy (95 %) | presence | comp | count | rural_urban | Median seconds per question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| most frequent answer, no image | 57.5 % (56.4 to 58.5) | 75.0 % | 66.7 % | 27.4 % | 56.0 % | n/a |
| base model | 49.4 % (48.1 to 50.7) | 48.5 % | 64.4 % | 29.5 % | 61.0 % | 0.365 (NVIDIA GeForce RTX 3050 and Quadro RTX 4000) |
| LoRA, 1 % of train | 70.9 % (70.0 to 71.8) | 82.5 % | 85.4 % | 40.1 % | 56.0 % | 0.348 (Quadro RTX 4000) |
| LoRA, 10 % of train | 82.2 % (81.2 to 83.2) | 89.0 % | 89.1 % | 65.6 % | 89.0 % | 0.458 (Quadro RTX 4000) |

## Limits

- The 10 % adapter finds 62 % of the cases in which something is absent and says "yes" otherwise.
- Numbers above 1000 are put in the right class in 29 % of the cases, mostly they come out too low.
- The 1 % adapter always answers "rural" when asked for rural or urban.
- One seed per adapter.
- Only the templates, the region and the resolution of the data set were tested.
