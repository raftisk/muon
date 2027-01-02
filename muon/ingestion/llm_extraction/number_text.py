"""Reads numbers as a text writes them: integer, decimal, percentage or fraction, also a
fraction written as 1 character and a whole number with a fraction, such as 2 1/4."""

import re
import unicodedata

NUMBER_DECIMALS = 4
PERCENT_SIGN = "%"
FRACTION_BAR = "/"
PERCENT_DIVISOR = 100
SIGNS = ("", "+", "-", "\u2212")
# The page texts write both characters for their ASCII forms.
ASCII_SIGNS = str.maketrans({"\u2044": FRACTION_BAR, "\u2212": "-"})
# The 1-character fractions of Unicode, such as the thirds and eighths of a page text.
VULGAR_FRACTIONS = "\u00bc\u00bd\u00be" + "".join(map(chr, range(0x2150, 0x215F)))
NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+/\d+|(?:\d+(?:\.\d+)?|\.\d+)%?)")
MIXED_NUMBER_PATTERN = re.compile(r"([+-]?)(\d+) (\d+/\d+)")
# A sign counts only when no letter or digit stands before it, so "2-5" holds 2 and 5.
WRITTEN_NUMBER_PATTERN = re.compile(
    f"(?:(?<![\\w.])[+\\-\u2212])?(?:\\d+(?:\\.\\d+)?(?:[/\u2044]\\d+|%)?|[{VULGAR_FRACTIONS}])"
)


def parse_number(text: str) -> float:
    """Return the value of 1 written number, rounded to 4 decimal places.

    A percentage is divided by 100. Raises `ValueError` for any other text.
    """
    written = expand_fraction(text.strip()).translate(ASCII_SIGNS)
    if mixed := MIXED_NUMBER_PATTERN.fullmatch(written):
        sign, whole, fraction = mixed.groups()
        value = int(whole) + parse_number(fraction)
        return round(-value if sign == "-" else value, NUMBER_DECIMALS)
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


def expand_fraction(written: str) -> str:
    """Return a 1-character fraction, with or without a sign, as its digits. Else the text."""
    fraction = written[-1:]
    if not fraction or fraction not in VULGAR_FRACTIONS or written[:-1] not in SIGNS:
        return written
    return written[:-1] + unicodedata.normalize("NFKC", fraction)


def find_numbers(text: str) -> tuple[str, ...]:
    """Return the written numbers of a sentence, in order."""
    return tuple(WRITTEN_NUMBER_PATTERN.findall(text))
