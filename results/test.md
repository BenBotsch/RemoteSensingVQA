# Results on the test split

10004 questions about 100 images. The 95 % intervals resample whole images.

| Run | Accuracy (95 %) | presence | comp | count | rural_urban | Median seconds per question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| most frequent answer, no image | 57.5 % (56.4 to 58.5) | 75.0 % | 66.7 % | 27.4 % | 56.0 % | n/a |
| base model | 49.4 % (48.1 to 50.7) | 48.5 % | 64.4 % | 29.5 % | 61.0 % | 0.365 (NVIDIA GeForce RTX 3050 and Quadro RTX 4000) |
| LoRA, 1 % of train | 70.9 % (70.0 to 71.8) | 82.5 % | 85.4 % | 40.1 % | 56.0 % | 0.348 (Quadro RTX 4000) |
| LoRA, 10 % of train | 82.2 % (81.2 to 83.2) | 89.0 % | 89.1 % | 65.6 % | 89.0 % | 0.458 (Quadro RTX 4000) |

## Gains

Difference on the same questions, in percentage points. An interval without 0 means that the gain is larger than the choice of images explains. It does not cover other training seeds.

| Run | Compared with | Difference (95 %) |
| --- | --- | --- |
| base model | most frequent answer, no image | -8.1 (-10.0 to -6.1) |
| LoRA, 1 % of train | base model | +21.5 (+19.8 to +23.1) |
| LoRA, 10 % of train | LoRA, 1 % of train | +11.3 (+10.4 to +12.2) |

## Answers of the run “LoRA, 10 % of train”

### presence

| true \ predicted | no | yes | correct |
| --- | ---: | ---: | ---: |
| no | 459 | 279 | 62.2 % |
| yes | 45 | 2172 | 98.0 % |

### comp

| true \ predicted | no | yes | correct |
| --- | ---: | ---: | ---: |
| no | 2512 | 159 | 94.0 % |
| yes | 276 | 1055 | 79.3 % |

### count

| true \ predicted | 0 | 1-10 | 10-100 | 100-1000 | >1000 | correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 633 | 113 | 7 | 0 | 0 | 84.1 % |
| 1-10 | 170 | 557 | 80 | 0 | 0 | 69.0 % |
| 10-100 | 9 | 292 | 512 | 31 | 0 | 60.7 % |
| 100-1000 | 5 | 43 | 184 | 200 | 0 | 46.3 % |
| >1000 | 0 | 0 | 2 | 77 | 32 | 28.8 % |

### rural_urban

| true \ predicted | rural | urban | correct |
| --- | ---: | ---: | ---: |
| rural | 51 | 5 | 91.1 % |
| urban | 6 | 38 | 86.4 % |
