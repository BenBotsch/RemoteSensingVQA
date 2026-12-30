"""Compare the runs of a split and describe the errors of one of them."""

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

from rsvqa.dataset import DATA, Example, load_split, verify
from rsvqa.metrics import is_correct, normalize, paired_difference
from rsvqa.report import RESULTS, SPLITS, select

# From the weakest to the strongest; other runs follow in alphabetical order.
ORDER = ("most-frequent", "zero-shot", "lora-1pct", "lora-10pct")
NAMES = {
    "most-frequent": "most frequent answer, no image",
    "zero-shot": "base model",
    "lora-1pct": "LoRA, 1 % of train",
    "lora-10pct": "LoRA, 10 % of train",
}
COUNT_CLASSES = ("0", "1-10", "10-100", "100-1000", ">1000")
TYPES = ("presence", "comp", "count", "rural_urban")


def analyze(
    examples: Sequence[Example], runs: Mapping[str, Mapping[str, Any]], focus: str
) -> dict[str, Any]:
    """Paired gain of each run over the previous one and the answers of ``focus``."""
    order = sorted(runs, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))
    images = [e.image_id for e in examples]
    correct = {
        name: [
            is_correct(e.question_type, p, e.answer)
            for e, p in zip(examples, runs[name]["predictions"], strict=True)
        ]
        for name in order
    }
    gains = []
    for before, after in pairwise(order):
        mean, (low, high) = paired_difference(correct[after], correct[before], images)
        gains.append(
            {
                "run": after,
                "over": before,
                "difference": round(mean, 4),
                "interval_95": [round(low, 4), round(high, 4)],
            }
        )
    answers: dict[str, Counter[tuple[str, str]]] = {}
    for example, prediction in zip(examples, runs[focus]["predictions"], strict=True):
        kind = example.question_type
        pair = (normalize(kind, example.answer), normalize(kind, prediction))
        answers.setdefault(kind, Counter())[pair] += 1
    kept = ("accuracy", "interval_95", "accuracy_by_type", "median_seconds_per_question", "gpu")
    return {
        "questions": len(examples),
        "images": len(set(images)),
        "runs": [
            {"name": name} | {k: runs[name][k] for k in kept if k in runs[name]} for name in order
        ],
        "gains": gains,
        "focus": focus,
        "answers": {
            kind: [
                {"true": true, "predicted": predicted, "questions": number}
                for (true, predicted), number in sorted(counts.items())
            ]
            for kind, counts in sorted(answers.items())
        },
    }


def _percent(value: float) -> str:
    return f"{100 * value:.1f} %"


def _confusion(rows: Sequence[Mapping[str, Any]], known: Sequence[str]) -> list[str]:
    """One row per true answer, one column per predicted one, in numbers of questions."""
    number = {(r["true"], r["predicted"]): r["questions"] for r in rows}
    found = {label for pair in number for label in pair}
    labels = [k for k in known if k in found] + sorted(found - set(known))
    lines = [
        "| true \\ predicted | " + " | ".join(label or "none" for label in labels) + " | correct |",
        "| --- |" + " ---: |" * (len(labels) + 1),
    ]
    for true in labels:
        row = [number.get((true, predicted), 0) for predicted in labels]
        if sum(row):
            share = _percent(number.get((true, true), 0) / sum(row))
            lines.append(f"| {true} | " + " | ".join(map(str, row)) + f" | {share} |")
    return lines


def to_markdown(split: str, analysis: Mapping[str, Any]) -> str:
    """The tables of ``results/<split>.md``."""
    kinds = [k for k in TYPES if k in analysis["answers"]]
    lines = [
        f"# Results on the {split} split",
        "",
        f"{analysis['questions']} questions about {analysis['images']} images. The 95 % intervals "
        "resample whole images.",
        "",
        "| Run | Accuracy (95 %) | " + " | ".join(kinds) + " | Median seconds per question |",
        "| --- | --- |" + " ---: |" * (len(kinds) + 1),
    ]
    for run in analysis["runs"]:
        low, high = run["interval_95"]
        types = " | ".join(_percent(run["accuracy_by_type"][k]) for k in kinds)
        seconds = run.get("median_seconds_per_question")
        lines.append(
            f"| {NAMES.get(run['name'], run['name'])} | {_percent(run['accuracy'])} "
            f"({100 * low:.1f} to {100 * high:.1f}) | {types} | "
            f"{'n/a' if seconds is None else f'{seconds} ({run["gpu"]})'} |"
        )
    lines += [
        "",
        "## Gains",
        "",
        "Difference on the same questions, in percentage points. An interval without 0 means that "
        "the gain is larger than the choice of images explains. It does not cover other training "
        "seeds.",
        "",
        "| Run | Compared with | Difference (95 %) |",
        "| --- | --- | --- |",
    ]
    for gain in analysis["gains"]:
        low, high = gain["interval_95"]
        run, over = (NAMES.get(gain[k], gain[k]) for k in ("run", "over"))
        lines.append(
            f"| {run} | {over} | {100 * gain['difference']:+.1f} "
            f"({100 * low:+.1f} to {100 * high:+.1f}) |"
        )
    focus = NAMES.get(analysis["focus"], analysis["focus"])
    lines += ["", f"## Answers of the run “{focus}”", ""]
    for kind in kinds:
        lines += [f"### {kind}", "", *_confusion(analysis["answers"][kind], COUNT_CLASSES), ""]
    return "\n".join(lines)


def main() -> None:
    """Write ``results/<split>.{json,md}``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--focus", default="lora-10pct", help="Run whose answers are described.")
    args = parser.parse_args()
    verify(DATA, [f"LR_split_{args.split}_{part}.json" for part in ("questions", "answers")])
    examples = select(load_split(DATA, args.split), args.split)
    runs = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((RESULTS / args.split).glob("*.json"))
    }
    analysis = analyze(examples, runs, args.focus)
    for suffix, text in (
        ("json", json.dumps(analysis, indent=1) + "\n"),
        ("md", to_markdown(args.split, analysis)),
    ):
        path = RESULTS / f"{args.split}.{suffix}"
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
