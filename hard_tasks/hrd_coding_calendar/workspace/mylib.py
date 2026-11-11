"""Academic calendar.

teaching_days(start, end, holidays) -> int.
start and end are YYYY-MM-DD, both included.
Count Monday through Friday. Drop any date that appears in holidays.
Saturday and Sunday never count.
"""
from datetime import datetime, timedelta

def teaching_days(start, end, holidays):
    d = datetime.strptime(start, "%Y-%m-%d")
    last = datetime.strptime(end, "%Y-%m-%d")
    n = 0
    while d < last:
        if d.weekday() < 5:
            n += 1
        d += timedelta(days=1)
    return n
