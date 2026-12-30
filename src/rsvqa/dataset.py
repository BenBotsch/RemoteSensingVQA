"""RSVQA Low Resolution (Zenodo 6344334, CC BY 4.0)."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

DATA = Path("data/rsvqa-lr")
CHECKSUMS = Path(__file__).with_name("checksums.json")


@dataclass(frozen=True, slots=True)
class Example:
    """One question about one image with its answer."""

    image_id: int
    question_type: str
    question: str
    answer: str


def verify(directory: Path, names: Iterable[str] | Mapping[str, Path]) -> None:
    """Fail if a file differs from the pinned SHA-256.

    A mapping gives the path of a file that does not have its final name yet.

    Raises:
        ValueError: If a checksum does not match.
    """
    expected: dict[str, str] = json.loads(CHECKSUMS.read_text(encoding="utf-8"))
    for name in names:
        path = names[name] if isinstance(names, Mapping) else directory / name
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected[name]:
            raise ValueError(f"checksum mismatch: {name}")


def load_split(directory: Path, split: str) -> list[Example]:
    """The active questions of ``split`` (``train``, ``val`` or ``test``) with their answers."""
    questions = json.loads((directory / f"LR_split_{split}_questions.json").read_bytes())
    answers = json.loads((directory / f"LR_split_{split}_answers.json").read_bytes())
    by_id = {item["id"]: item["answer"] for item in answers["answers"] if item.get("active")}
    return [
        Example(
            image_id=item["img_id"],
            question_type=item["type"],
            question=item["question"],
            answer=str(by_id[item["answers_ids"][0]]),
        )
        for item in questions["questions"]
        if item.get("active")
    ]
