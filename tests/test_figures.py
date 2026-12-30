from rsvqa.dataset import Example
from rsvqa.figures import first_errors


def test_first_wrong_answer_of_each_question_type_is_chosen() -> None:
    examples = [
        Example(1, "count", "?", "5"),
        Example(1, "presence", "?", "yes"),
        Example(2, "presence", "?", "no"),
        Example(3, "presence", "?", "no"),
        Example(3, "rural_urban", "?", "rural"),
    ]

    # 7 is in the same class as 5, so the count is right.
    chosen = first_errors(examples, ["7", "yes", "yes", "yes", "urban"])

    assert chosen == [2, 4]
