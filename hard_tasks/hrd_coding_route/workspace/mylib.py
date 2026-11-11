"""Delivery windows, all arguments are integer minutes from midnight.

wait_start(arrival, open_at, close_at): the customer accepts a start anywhere from
open_at through close_at, both ends included. If arrival is after close_at, return None.
Otherwise the van waits: the start is the later of arrival and open_at.

finish_minute(arrival, open_at, close_at, service): the minute service ends, or None if
the van missed the window. Service may run past close_at. The window limits the start
only, not the finish.
"""

def wait_start(arrival, open_at, close_at):
    if arrival >= close_at:
        return None
    return arrival


def finish_minute(arrival, open_at, close_at, service):
    start = wait_start(arrival, open_at, close_at)
    if start is None:
        return None
    return start + service
