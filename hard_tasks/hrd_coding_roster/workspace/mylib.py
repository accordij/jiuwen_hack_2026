"""Shift roster, times as HH:MM on a 24-hour clock.

duration_minutes(start, end): minutes on duty. If end is later the same day, subtract.
If end is earlier than start, or equal to it, the shift crosses midnight. Equal clock
times mean a full 24 hours, not zero.

rest_minutes(end, nxt): minutes from the end of one shift to the start of the next.
If nxt is earlier than end, or equal to it, the next start is on the following day.

roster_ok(shifts): shifts is a list of (start, end) already in order. True only when
every shift lasts at most 12 hours and every rest between neighbors is at least 11 hours.
A shift of exactly 12 hours is allowed. A rest of exactly 11 hours is allowed.
"""

def _mins(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def duration_minutes(start, end):
    a, b = _mins(start), _mins(end)
    if b < a:
        b += 24 * 60
    return b - a


def rest_minutes(end, nxt):
    return _mins(nxt) - _mins(end)


def roster_ok(shifts):
    for i, (start, end) in enumerate(shifts):
        if duration_minutes(start, end) >= 12 * 60:
            return False
        if i and rest_minutes(shifts[i - 1][1], start) <= 11 * 60:
            return False
    return True
