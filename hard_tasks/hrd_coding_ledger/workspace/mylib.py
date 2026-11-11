"""Book ledger.

parse_money(text) -> int cents. '$' and commas are decoration. Parentheses and a leading
minus mark a negative amount. A token with no decimal point is whole dollars.

posting_balance(postings) -> int cents. Each posting has id, kind, amount.
kind 'debit' adds the amount, kind 'credit' subtracts it.
kind 'void' carries ref, the id of an earlier posting, and that earlier posting is left
out of the balance. The void row's own amount is ignored.

tax_cents(net_cents, rate_percent) -> int. The tax is net times rate/100, rounded half up
(a tie goes away from zero). Truncation is wrong.

sum_between(rows, start, end) -> int. rows are (iso_date, cents). Both start and end count.
"""
import math


def parse_money(text):
    s = text.strip().replace("$", "").replace(",", "")
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    if "." not in s:
        cents = int(s)
    else:
        whole, frac = s.split(".")
        frac = (frac + "00")[:2]
        cents = int(whole or "0") * 100 + int(frac)
    return cents


def posting_balance(postings):
    total = 0
    for p in postings:
        if p["kind"] == "void":
            continue
        amt = parse_money(p["amount"])
        if p["kind"] == "debit":
            total += amt
        elif p["kind"] == "credit":
            total -= amt
    return total


def tax_cents(net_cents, rate_percent):
    return int(net_cents * rate_percent / 100)


def sum_between(rows, start, end):
    total = 0
    for date, cents in rows:
        if start < date < end:
            total += cents
    return total
