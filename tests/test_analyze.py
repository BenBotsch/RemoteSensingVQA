import json
from pathlib import Path

import pytest

from rsvqa.analyze import analyze, to_markdown
from rsvqa.dataset import Example

EXAMPLES = [
    Example(1, "presence", "?", "yes"),
    Example(1, "count", "?", "5"),
    Example(2, "presence", "?", "no"),
    Example(2, "count", "?", "50"),
]


def run(predictions: list[str]) -> dict[str, object]:
    return {
        "accuracy": 0.5,
        "interval_95": [0.4, 0.6],
        "accuracy_by_type": {"presence": 0.5, "count": 0.5},
        "predictions": predictions,
    }


def test_gain_is_paired_and_confusions_use_the_count_classes() -> None:
    runs = {
        "lora-1pct": run(["Yes", "7", "no", "3"]),
        "zero-shot": run(["no", "7", "yes", "3"]),
    }

    analysis = analyze(EXAMPLES, runs, "lora-1pct")

    assert analysis["gains"] == [
        {"run": "lora-1pct", "over": "zero-shot", "difference": 0.5, "interval_95": [0.5, 0.5]}
    ]
    assert {"true": "10-100", "predicted": "1-10", "questions": 1} in analysis["answers"]["count"]


def test_unreadable_answer_is_shown_as_none() -> None:
    analysis = analyze(EXAMPLES, {"zero-shot": run(["yes", "many", "no", "50"])}, "zero-shot")

    assert "| 1-10 | 0 | 0 | 1 | 0.0 % |" in to_markdown("val", analysis)


@pytest.mark.parametrize("split", ["val", "test"])
def test_committed_tables_match_their_json(split: str) -> None:
    source = Path("results", f"{split}.json")
    if not source.exists():
        pytest.skip(f"no {split} results yet")
    analysis = json.loads(source.read_text(encoding="utf-8"))

    assert source.with_suffix(".md").read_text(encoding="utf-8") == to_markdown(split, analysis)
