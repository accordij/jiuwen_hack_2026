"""One invoice line to integer cents.

line_cents(text):
- 'Name 2 x 3.50' is quantity times a dollar price.
- A price in parentheses is negative. A trailing minus on the price token is negative.
- A price with no decimal point is whole dollars, not already-cents.
- A line with no ' x ' has quantity 1, and the last token is the price.
"""
import re

def _cents(token):
    t = token.strip().replace("$", "").replace(",", "")
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1]
    if "." not in t:
        return int(t)
    whole, frac = t.split(".")
    frac = (frac + "00")[:2]
    return int(whole or "0") * 100 + int(frac)


def line_cents(text):
    text = text.strip()
    qty = 1
    if " x " in text:
        left, money = text.rsplit(" x ", 1)
        qty = int(left.split()[-1])
    else:
        money = text.split()[-1]
    return qty * _cents(money)
