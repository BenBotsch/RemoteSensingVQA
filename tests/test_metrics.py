import pytest

from rsvqa.metrics import bootstrap_interval, count_bin, normalize, paired_difference


@pytest.mark.parametrize(
    ("number", "expected"),
    [(0, "0"), (1, "1-10"), (10, "1-10"), (11, "10-100"), (101, "100-1000"), (1001, ">1000")],
)
def test_count_bin_follows_the_paper(number: int, expected: str) -> None:
    assert count_bin(number) == expected


def test_normalize_reads_numbers_and_words() -> None:
    assert normalize("count", "There are 1,200.") == ">1000"
    assert normalize("presence", " Yes.") == "yes"
    assert normalize("count", "many") == ""


def test_interval_of_a_constant_result_has_no_width() -> None:
    assert bootstrap_interval([True] * 4, [1, 1, 2, 2], rounds=100) == (1.0, 1.0)


def test_paired_difference_is_zero_for_equal_runs() -> None:
    hits = [True, False, True]

    assert paired_difference(hits, hits, [1, 1, 2]) == (0.0, (0.0, 0.0))
