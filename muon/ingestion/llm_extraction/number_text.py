"""Reads numbers as a text writes them: integer, decimal, percentage or fraction."""

import re

NUMBER_DECIMALS = 4
PERCENT_SIGN = "%"
FRACTION_BAR = "/"
PERCENT_DIVISOR = 100
# The page texts write both characters for their ASCII forms.
ASCII_SIGNS = str.maketrans({"\u2044": FRACTION_BAR, "\u2212": "-"})
NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+/\d+|(?:\d+(?:\.\d+)?|\.\d+)%?)")
# A sign counts only when no letter or digit stands before it, so "2-5" holds 2 and 5.
WRITTEN_NUMBER_PATTERN = re.compile(
    "(?:(?<![\\w.])[+\\-\u2212])?\\d+(?:\\.\\d+)?(?:[/\u2044]\\d+|%)?"
)


def parse_number(text: str) -> float:
    """Return the value of 1 written number, rounded to 4 decimal places.

    A percentage is divided by 100. Raises `ValueError` for any other text.
    """
    written = text.strip().translate(ASCII_SIGNS)
    if not NUMBER_PATTERN.fullmatch(written):
        raise ValueError(f"not 1 number: {text!r}")
    if FRACTION_BAR in written:
        numerator, denominator = written.split(FRACTION_BAR)
        if int(denominator) == 0:
            raise ValueError(f"division by 0: {text!r}")
        value = int(numerator) / int(denominator)
    elif written.endswith(PERCENT_SIGN):
        value = float(written.removesuffix(PERCENT_SIGN)) / PERCENT_DIVISOR
    else:
        value = float(written)
    return round(value, NUMBER_DECIMALS)


def find_numbers(text: str) -> tuple[str, ...]:
    """Return the written numbers of a sentence, in order."""
    return tuple(WRITTEN_NUMBER_PATTERN.findall(text))
