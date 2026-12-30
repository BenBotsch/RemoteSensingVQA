# Results on the val split

2000 questions about 100 images. The 95 % intervals resample whole images.

| Run | Accuracy (95 %) | presence | comp | count | rural_urban | Median seconds per question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| most frequent answer, no image | 55.9 % (53.8 to 58.1) | 76.0 % | 67.4 % | 21.8 % | 54.5 % | n/a |
| base model | 46.4 % (44.3 to 48.5) | 45.2 % | 65.9 % | 22.0 % | 59.1 % | n/a |
| LoRA, 1 % of train | 70.3 % (68.5 to 72.1) | 84.9 % | 89.0 % | 32.7 % | 54.5 % | n/a |
| LoRA, 10 % of train | 84.6 % (82.8 to 86.2) | 91.8 % | 92.4 % | 67.8 % | 81.8 % | 0.404 (Quadro RTX 4000) |

## Gains

Difference on the same questions, in percentage points. An interval without 0 means that the gain is larger than the choice of images explains. It does not cover other training seeds.

| Run | Compared with | Difference (95 %) |
| --- | --- | --- |
| base model | most frequent answer, no image | -9.5 (-12.3 to -6.8) |
| LoRA, 1 % of train | base model | +23.9 (+21.3 to +26.5) |
| LoRA, 10 % of train | LoRA, 1 % of train | +14.3 (+12.4 to +16.4) |

## Answers of the run “LoRA, 10 % of train”

### presence

| true \ predicted | no | yes | correct |
| --- | ---: | ---: | ---: |
| no | 98 | 42 | 70.0 % |
| yes | 6 | 438 | 98.6 % |

### comp

| true \ predicted | no | yes | correct |
| --- | ---: | ---: | ---: |
| no | 501 | 28 | 94.7 % |
| yes | 32 | 224 | 87.5 % |

### count

| true \ predicted | 0 | 1-10 | 10-100 | 100-1000 | >1000 | correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 125 | 28 | 0 | 0 | 0 | 81.7 % |
| 1-10 | 19 | 103 | 11 | 0 | 0 | 77.4 % |
| 10-100 | 3 | 61 | 113 | 5 | 0 | 62.1 % |
| 100-1000 | 1 | 6 | 46 | 65 | 0 | 55.1 % |
| >1000 | 0 | 0 | 0 | 16 | 7 | 30.4 % |

### rural_urban

| true \ predicted | rural | urban | correct |
| --- | ---: | ---: | ---: |
| rural | 12 | 0 | 100.0 % |
| urban | 4 | 6 | 60.0 % |
