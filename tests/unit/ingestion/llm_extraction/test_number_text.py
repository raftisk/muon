import pytest

from muon.ingestion.llm_extraction.number_text import find_numbers, parse_number


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("2", 2.0),
        ("-1", -1.0),
        ("+2", 2.0),
        ("1.3", 1.3),
        (".5", 0.5),
        ("30%", 0.3),
        ("12.5%", 0.125),
        ("1/16", 0.0625),
        ("1\u204416", 0.0625),
        ("-1/8", -0.125),
        ("\u22121/8", -0.125),
        ("1/3", 0.3333),
        ("2/3", 0.6667),
        (" 0.33 ", 0.33),
        ("\u2153", 0.3333),
        ("\u00bc", 0.25),
        ("-\u215b", -0.125),
        ("2 1/4", 2.25),
        ("-2 1/4", -2.25),
        ("1 1352/4096", 1.3301),
        ("1 819\u20444096", 1.2),
    ],
)
def test_a_written_number_is_read(text: str, value: float) -> None:
    assert parse_number(text) == value


@pytest.mark.parametrize(
    "text",
    ["", "1/0", "half", "1/2 or 1/4", "1/2%", "50 percent", "1,5", "1\u00bd", "2 1/0", "2 3"],
)
def test_other_text_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="number|division by 0"):
        parse_number(text)


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("heals 1/16 of max HP", ("1/16",)),
        ("loses \u22121/8 and 30% more", ("\u22121/8", "30%")),
        ("hits 2-5 times at 1.5x power.", ("2", "5", "1.5")),
        ("lowers Attack by -1.", ("-1",)),
        ("\u2153 of its HP, then 1\u00bd", ("\u2153", "1", "\u00bd")),
        ("no number here", ()),
    ],
)
def test_the_written_numbers_of_a_sentence_are_found(text: str, numbers: tuple[str, ...]) -> None:
    assert find_numbers(text) == numbers
