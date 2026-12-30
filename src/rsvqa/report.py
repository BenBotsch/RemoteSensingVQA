"""The questions of a measurement and the result file of one run."""

import json
import random
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rsvqa.dataset import Example
from rsvqa.metrics import bootstrap_interval, is_correct

RESULTS = Path("results")
SPLITS = ("val", "test")
SAMPLE_SIZE = 2000
SAMPLE_SEED = 0


def select(examples: Sequence[Example], split: str) -> list[Example]:
    """A fixed sample of the validation split, or the whole test split."""
    if split == "test":
        return list(examples)
    size = min(SAMPLE_SIZE, len(examples))
    return random.Random(SAMPLE_SEED).sample(list(examples), size)


def answered(path: Path, examples: Sequence[Example]) -> list[dict[str, Any]]:
    """The answers an interrupted run left in ``path``, one JSON line per question.

    A line that was cut off by the interruption is removed from the file.

    Raises:
        ValueError: The answers belong to other questions.
    """
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    rows: list[dict[str, Any]] = [json.loads(line) for line in lines]
    if [r["question"] for r in rows] != [e.question for e in examples[: len(rows)]]:
        raise ValueError(f"{path} belongs to other questions, remove it to start again")
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")
    return rows


def write(
    name: str,
    split: str,
    examples: Sequence[Example],
    predictions: Sequence[str],
    timing: tuple[Sequence[float], str] | None = None,
) -> None:
    """Score ``predictions`` and store them in ``results/<split>/<name>.json``.

    ``timing`` holds the seconds of every question and the name of the GPU.
    """
    correct = [
        is_correct(e.question_type, p, e.answer) for e, p in zip(examples, predictions, strict=True)
    ]
    hits: dict[str, list[bool]] = {}
    for hit, example in zip(correct, examples, strict=True):
        hits.setdefault(example.question_type, []).append(hit)
    low, high = bootstrap_interval(correct, [e.image_id for e in examples])
    result: dict[str, object] = {
        "name": name,
        "split": split,
        "questions": len(examples),
        "accuracy": round(sum(correct) / len(correct), 4),
        "interval_95": [round(low, 4), round(high, 4)],
        "accuracy_by_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(hits.items())},
    }
    if timing:
        result["median_seconds_per_question"] = round(statistics.median(timing[0]), 3)
        result["gpu"] = timing[1]
    print(json.dumps(result))
    path = RESULTS / split / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result | {"predictions": list(predictions)}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
