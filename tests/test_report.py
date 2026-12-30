from pathlib import Path

import pytest

from rsvqa.dataset import Example
from rsvqa.report import answered

EXAMPLES = [Example(1, "presence", f"question {n}", "yes") for n in range(3)]


def test_a_run_continues_after_the_last_complete_answer(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    assert answered(path, EXAMPLES) == []
    line = '{"question": "question 0", "answer": "yes"}\n'
    path.write_text(line + '{"question": "quest', encoding="utf-8", newline="\n")

    assert [r["answer"] for r in answered(path, EXAMPLES)] == ["yes"]
    assert path.read_text(encoding="utf-8") == line


def test_answers_to_other_questions_are_an_error(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    path.write_text('{"question": "another one", "answer": "yes"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="other questions"):
        answered(path, EXAMPLES)
