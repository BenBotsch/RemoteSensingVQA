import json
from pathlib import Path

from rsvqa.dataset import Example, load_split


def test_load_split_joins_active_questions_with_their_answers(tmp_path: Path) -> None:
    questions = [
        {"img_id": 3, "type": "count", "question": "How many?", "answers_ids": [7], "active": True},
        {"active": False},
    ]
    answers = [{"id": 7, "answer": "2", "active": True}]
    (tmp_path / "LR_split_val_questions.json").write_text(json.dumps({"questions": questions}))
    (tmp_path / "LR_split_val_answers.json").write_text(json.dumps({"answers": answers}))

    assert load_split(tmp_path, "val") == [Example(3, "count", "How many?", "2")]
