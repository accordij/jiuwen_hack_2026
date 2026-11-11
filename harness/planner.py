"""Planner before the learned model exists.

Each task gets three cost estimates in budget units (output tokens + input tokens / 10):
low, mid, and high. The queue is sorted by reward / mid. A task is started only when the
remaining budget can pay a portion. The portion is the minimum needed to start, not the
amount the agent is allowed to spend. Until pause-and-revise exists, one attempt may spend
up to the task ceiling.

The three numbers for known types are a spread around the old single priors from the first
test-stand runs. They are replaced after a solvable-only statistics run. Unknown types use
a wide fixed range.
"""

# (low, mid, high) budget units by task_type. Mid is the old PRIOR_COST point.
PRIOR_RANGE = {
    "math": (150, 300, 600),
    "data_analysis": (250, 500, 1000),
    "search": (325, 650, 1300),
    "coding": (400, 800, 1600),
}
UNKNOWN_RANGE = (800, 2500, 8000)

PORTION = 600
CEILING_FLOOR = 1500
CEILING_CAP = 10_000
CEILING_CAP_FRACTION = 0.15
SHARE_FACTOR = 1.5
# The first tasks are the cheapest ones, and the model underprices those. Their ceiling
# is fixed: high enough to finish one hard task, low enough that three traps cannot
# spend the run before the reward order starts.
CALIBRATION_COUNT = 3
CALIBRATION_CEILING = 5_000


class Budget:
    def __init__(self, total: int, reserve_fraction: float = 0.0):
        self.total = total
        self.safety = total * reserve_fraction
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


def category(task: dict) -> str:
    task_type = task.get("task_type")
    if task_type in PRIOR_RANGE:
        return task_type
    return "unknown"


def estimate_range(task: dict, metrics: dict | None = None) -> tuple[int, int, int]:
    """Known types with a saved model use it. Unknown types stay on the wide fixed range."""
    if metrics is not None and category(task) != "unknown":
        from harness.cost_model import model_ready, predict_range
        if model_ready():
            return predict_range(metrics)
    low, mid, high = PRIOR_RANGE.get(task.get("task_type"), UNKNOWN_RANGE)
    return int(low), int(mid), int(high)


def task_kind(task_id: str) -> str:
    return "trap" if str(task_id).startswith("uns_") else "solvable"


def assign_ceilings(tasks: list, budget_total: int, floor: int = CEILING_FLOOR,
                     cap: int = CEILING_CAP, cap_fraction: float = CEILING_CAP_FRACTION,
                     share_factor: float = SHARE_FACTOR) -> None:
    """Set _ceiling on each task from the reward distribution. Call before any model request."""
    rewards = [float(t.get("reward") or 0) for t in tasks]
    reward_sum = sum(rewards)
    hard_max = min(cap, budget_total * cap_fraction)
    for task, reward in zip(tasks, rewards):
        share = (reward / reward_sum) if reward_sum else 0.0
        raw = share * budget_total * share_factor
        task["_share_ceiling"] = int(min(hard_max, max(floor, raw)))
        task["_ceiling"] = task["_share_ceiling"]


def order_tasks(tasks: list, calibration_count: int = CALIBRATION_COUNT,
                calibration_ceiling: int = CALIBRATION_CEILING) -> tuple[list, list]:
    """Cheapest tasks first, each with the calibration ceiling. The rest are ranked by reward / mid."""
    for task in tasks:
        task["_ceiling"] = task.get("_share_ceiling", task.get("_ceiling", CEILING_FLOOR))
        task["_phase"] = "ranked"
        task["_ceiling_from"] = "reward"
        task.setdefault("_spent", 0.0)
        task.setdefault("_correction", "none")
    easiest = sorted(tasks, key=lambda t: (t["_mid"], str(t.get("task_id"))))
    for task in easiest[:max(0, calibration_count)]:
        task["_phase"] = "calibration"
        task["_ceiling_from"] = "calibration"
        task["_ceiling"] = calibration_ceiling
    calibration = [t for t in easiest if t["_phase"] == "calibration"]
    ranked = [t for t in tasks if t["_phase"] == "ranked"]
    ranked.sort(key=lambda t: (
        -(float(t.get("reward") or 0) / max(t["_mid"] - t["_spent"], 1)),
        str(t.get("task_id")),
    ))
    return calibration, ranked


def prepare_tasks(tasks: list, budget_total: int, calibration_count: int = CALIBRATION_COUNT,
                   calibration_ceiling: int = CALIBRATION_CEILING) -> list:
    """Attach metrics and a starting range, then order the queue.

    The starting range is the saved model. run_agent replaces it with a fit on the
    eight organizer tasks when that file is present, then calls order_tasks again.
    """
    from harness.features import extract

    assign_ceilings(tasks, budget_total)
    for task in tasks:
        metrics = extract(task["_dir"], run_tests=False) if task.get("_dir") else None
        task["_metrics"] = metrics
        low, mid, high = estimate_range(task, metrics)
        task["_low"], task["_mid"], task["_high"] = low, mid, high
        task["_spent"] = 0.0
        task["_category"] = category(task)
        task["_kind"] = task_kind(task.get("task_id", ""))
        task["_started"] = False
        task["_done"] = False
    calibration, ranked = order_tasks(tasks, calibration_count, calibration_ceiling)
    return calibration + ranked
