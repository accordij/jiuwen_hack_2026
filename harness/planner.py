"""MVP planner pieces: global budget tracker and a static reward/cost ranking.

The static priors are placeholders taken from a handful of test-stand runs and are meant to be
replaced by the learned estimator and the online relay scheduler.
"""

# rough budget units per task by type, from the first test-stand runs (noreason 27b)
PRIOR_COST = {"math": 300, "data_analysis": 500, "search": 650, "coding": 800}
DEFAULT_COST = 1000


class Budget:
    def __init__(self, total: int, reserve_fraction: float = 0.0):
        self.total = total
        self.safety = total * reserve_fraction  # never planned for, protects from overshoot
        self.used = 0.0
        self.reserved = 0.0

    def available(self) -> int:
        return int(max(0.0, self.total - self.safety - self.used - self.reserved))

    def reserve(self, n: float):
        self.reserved += n

    def release(self, n: float):
        self.reserved = max(0.0, self.reserved - n)

    def spend(self, n: float):
        self.used += n


def estimate_cost(task: dict) -> float:
    return PRIOR_COST.get(task.get("task_type"), DEFAULT_COST)


def rank_tasks(tasks: list) -> list:
    """Highest reward per expected token first."""
    return sorted(tasks, key=lambda t: -(float(t.get("reward") or 0) / estimate_cost(t)))
