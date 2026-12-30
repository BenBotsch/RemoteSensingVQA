from rsvqa.baseline import most_frequent
from rsvqa.dataset import Example
from rsvqa.metrics import normalize


def test_most_frequent_answer_per_type_stays_in_its_class() -> None:
    train = [
        Example(1, "presence", "?", "yes"),
        Example(1, "count", "?", "3"),
        Example(1, "count", "?", "7"),
        Example(1, "count", "?", "40"),
    ]

    answers = most_frequent(train)

    assert answers["presence"] == "yes"
    assert normalize("count", answers["count"]) == "1-10"
