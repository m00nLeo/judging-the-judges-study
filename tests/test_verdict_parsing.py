import pytest

from src.judges.clients import DryRunJudge, parse_verdict


@pytest.mark.parametrize(
    "text, expected",
    [
        ("A", "A"),
        ("a", "A"),
        ("B", "B"),
        ("tie", "tie"),
        ("Tie.", "tie"),
        ("TIE", "tie"),
        ("A\n", "A"),
        ("B, because the second is clearer", "B"),
        ("**A**", "A"),
        ('"B"', "B"),
        ("Verdict: A", "A"),
        ("Final verdict: **tie**", "tie"),
        ("  \n B", "B"),
    ],
)
def test_parse_verdict_accepts_clean_answers(text, expected):
    assert parse_verdict(text) == (expected, True)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Both responses are equally good",  # used to be read as "B"
        "Assistant A is better",  # used to be read as "A"
        "Based on the question",  # used to be read as "B"
        "Answer: A",
        "I cannot compare these responses.",
        "AB",
    ],
)
def test_parse_verdict_flags_unreadable_output_instead_of_guessing(text):
    verdict, ok = parse_verdict(text)
    assert ok is False
    assert verdict == "tie"  # still a usable placeholder downstream, but flagged


def test_dry_run_judge_reports_parse_ok():
    result = DryRunJudge(seed=1).judge("q", "a", "b")
    assert result.parse_ok is True
    assert result.verdict in {"A", "B", "tie"}
