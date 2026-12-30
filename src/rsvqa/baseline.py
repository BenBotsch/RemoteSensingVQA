"""The most frequent training answer per question type, without looking at the image."""

import argparse
from collections import Counter
from collections.abc import Sequence

from rsvqa.dataset import DATA, Example, load_split, verify
from rsvqa.metrics import normalize
from rsvqa.report import SPLITS, select, write


def most_frequent(train: Sequence[Example]) -> dict[str, str]:
    """The most frequent normalised answer of each question type."""
    counts: dict[str, Counter[str]] = {}
    raw: dict[tuple[str, str], str] = {}
    for example in train:
        answer = normalize(example.question_type, example.answer)
        counts.setdefault(example.question_type, Counter())[answer] += 1
        # A class like "1-10" is not an answer itself, so give one that falls into it.
        raw.setdefault((example.question_type, answer), example.answer)
    return {kind: raw[kind, counter.most_common(1)[0][0]] for kind, counter in counts.items()}


def main() -> None:
    """Score the baseline on ``--split``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    split = parser.parse_args().split
    parts = ("questions", "answers")
    verify(DATA, [f"LR_split_{s}_{p}.json" for s in ("train", split) for p in parts])
    answers = most_frequent(load_split(DATA, "train"))
    examples = select(load_split(DATA, split), split)
    write("most-frequent", split, examples, [answers[e.question_type] for e in examples])


if __name__ == "__main__":
    main()
