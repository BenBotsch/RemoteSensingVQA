"""Answer normalisation, accuracy and confidence intervals."""

import random
import re
from collections.abc import Sequence

_NUMBER = re.compile(r"\d+")
_WORD = re.compile(r"[a-z]+")


def count_bin(number: int) -> str:
    """The classes the RSVQA paper uses for counting questions."""
    if number == 0:
        return "0"
    for upper in (10, 100, 1000):
        if number <= upper:
            return f"{upper // 10 if upper > 10 else 1}-{upper}"
    return ">1000"


def normalize(question_type: str, answer: str) -> str:
    """Comparable form of a reference or predicted answer; empty if it names none."""
    text = answer.strip().lower()
    if question_type == "count":
        number = _NUMBER.search(text.replace(",", ""))
        return count_bin(int(number[0])) if number else ""
    word = _WORD.search(text)
    return word[0] if word else ""


def bootstrap_interval(
    values: Sequence[float], groups: Sequence[int], rounds: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95 % interval of the mean, resampling whole images since their questions correlate."""
    by_group: dict[int, list[float]] = {}
    for value, group in zip(values, groups, strict=True):
        by_group.setdefault(group, []).append(value)
    sums = [(sum(members), len(members)) for members in by_group.values()]
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        drawn = rng.choices(sums, k=len(sums))
        means.append(sum(total for total, _ in drawn) / sum(size for _, size in drawn))
    means.sort()
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def is_correct(question_type: str, prediction: str, answer: str) -> bool:
    """Whether a prediction and the reference are the same after normalisation."""
    return normalize(question_type, prediction) == normalize(question_type, answer)


def paired_difference(
    first: Sequence[bool], second: Sequence[bool], groups: Sequence[int]
) -> tuple[float, tuple[float, float]]:
    """How much more often ``first`` is right than ``second``, with its 95 % interval."""
    differences = [float(a) - float(b) for a, b in zip(first, second, strict=True)]
    return sum(differences) / len(differences), bootstrap_interval(differences, groups)
