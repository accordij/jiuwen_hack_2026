"""Container entry point: python /app/run_agent.py --tasks-dir /data/tasks

The cheapest tasks run first, at most CALIBRATION_COUNT of them, and their ceiling is
CALIBRATION_CEILING. They finish before the rest. The rest are ranked by reward / mid.
A task starts only when the remaining budget can pay PORTION. One attempt may spend up
to the task ceiling (and TASK_CAP, if set). After the first finished task, a task that
has not started yet keeps its reward-share ceiling. The high estimate may raise that
ceiling, up to 10000. It does not lower it. The three calibration tasks keep 5000.
Hitting the ceiling ends the task, unless it has progress. Then it may receive one
small top-up, and only when that top-up is a better spend than starting the next task.
giveup and a detected loop are never resumed.

The opening forecast is a CatBoost fit on the baked rows in the image: 8 organizer
tasks and 15 hard ones.
After every finished task whose cost is above zero, including traps, that row is appended
in memory and the model is fit again. The new rows are not written back into the image.
Tasks that have already started keep the forecast they started with.

PARALLEL_MODE:
  step  one task at a time, then five once 20 minutes have passed and at least a third
        of the tasks are still unfinished
  3     three tasks at a time
  5     five tasks at a time

Forecasts go to REPORT_DIR/forecasts.jsonl.

The contest environment provides LLM_BASE_URL, LLM_API_KEY and BUDGET.
Optional knobs: TOKEN_BUDGET if BUDGET is absent, PORTION, TASK_CAP, CALIBRATION_COUNT,
CALIBRATION_CEILING, PARALLEL_MODE,
MAX_STEPS, MODEL, REPORT_DIR, TASK_SET.
"""
import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

# The root FS is read-only in the contest; openJiuwen writes ./logs relative to the cwd.
os.chdir(tempfile.gettempdir())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json  # noqa: E402

from harness import agent  # noqa: E402
from harness.cost_model import (  # noqa: E402
    fit_live, load_trusted_rows, observation, predict_live,
)
from harness.planner import (  # noqa: E402
    CALIBRATION_CEILING, CALIBRATION_COUNT, CEILING_CAP, CEILING_FLOOR, PORTION,
    Budget, order_tasks, prepare_tasks,
)

# step mode opens five workers after this much time, if enough tasks are still open.
STEP_AFTER_S = 20 * 60
STEP_UNSOLVED = 1 / 3


def load_tasks(tasks_dir: Path):
    tasks = []
    for d in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
        tj = d / "task.json"
        if not tj.exists():
            continue
        try:
            t = json.loads(tj.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        t["_dir"] = d
        tasks.append(t)
    return tasks


def forecast_row(task: dict, order: int, set_name: str, actual, status: str) -> dict:
    return {
        "order": order,
        "task_id": task.get("task_id"),
        "task_type": task.get("task_type"),
        "category": task["_category"],
        "kind": task["_kind"],
        "set_name": set_name,
        "low": task["_low"],
        "mid": task["_mid"],
        "high": task["_high"],
        "predicted_before": task.get("_before_mid", task["_mid"]),
        "predicted_used": task["_mid"],
        "actual": None if actual is None else round(float(actual), 1),
        "correction": task.get("_correction") or "none",
        "reward": task.get("reward"),
        "ceiling": task["_ceiling"],
        "ceiling_from": task.get("_ceiling_from", "reward"),
        "phase": task.get("_phase"),
        "status": status,
    }


def worker_limit(mode: str, n_tasks: int, n_done: int, started_at: float) -> int:
    if mode == "3":
        return 3
    if mode == "5":
        return 5
    unsolved = n_tasks - n_done
    if time.time() - started_at >= STEP_AFTER_S and unsolved >= n_tasks * STEP_UNSOLVED:
        return 5
    return 1


class LiveForecast:
    """In-memory sample. The image file is only the baked starting rows."""

    def __init__(self, rows: list[dict], models: dict):
        self.rows = rows
        self.models = models
        self.fitted_n = len(rows) if models else 0
        self.dirty = False
        self.fitting = False
        self.lock = asyncio.Lock()
        self.idle = asyncio.Condition(self.lock)

    def publish(self, tasks: list[dict], mark: str):
        if not self.models:
            return
        retied = 0
        for task in tasks:
            metrics = task.get("_metrics")
            if not metrics or task.get("_started"):
                continue
            pred = predict_live(self.models, metrics)
            if pred is None:
                continue
            low, mid, high = pred
            task["_low"], task["_mid"], task["_high"] = low, mid, high
            task["_correction"] = mark
            # The reward share is the floor. A high estimate may raise it, up to the cap.
            # An optimistic high estimate must not pull a valuable task down to 1500.
            # Calibration tasks keep the ceiling they started with.
            if mark == "refit" and task.get("_phase") != "calibration":
                share = int(task.get("_share_ceiling") or CEILING_FLOOR)
                bound = int(min(CEILING_CAP, max(share, high)))
                if bound != task.get("_ceiling"):
                    task["_ceiling"] = bound
                    retied += 1
                if high > share:
                    task["_ceiling_from"] = "high"
        if retied:
            print(f"[plan] ceiling raised to the high estimate for {retied} tasks not yet started", flush=True)

    async def add(self, row: dict, tasks: list[dict]):
        async with self.lock:
            self.rows.append(row)
            self.dirty = True
            target = len(self.rows)
        await self._fit(tasks)
        async with self.lock:
            while self.fitted_n < target:
                await self.idle.wait()

    async def _fit(self, tasks: list[dict]):
        async with self.lock:
            if self.fitting:
                return
            self.fitting = True
        try:
            while True:
                async with self.lock:
                    snapshot = [dict(row) for row in self.rows]
                    self.dirty = False
                t0 = time.perf_counter()
                try:
                    fitted = await asyncio.to_thread(fit_live, snapshot)
                except Exception as exc:  # noqa: BLE001  a bad fit must not stop the run
                    print(f"[refit] failed: {type(exc).__name__}: {exc}", flush=True)
                    async with self.lock:
                        self.fitted_n = len(self.rows)
                        self.fitting = False
                        self.idle.notify_all()
                    return
                async with self.lock:
                    if fitted:
                        self.models = fitted
                        self.publish(tasks, "refit")
                    self.fitted_n = len(snapshot)
                    print(
                        f"[refit] rows={len(snapshot)} in {time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
                    if not self.dirty:
                        self.fitting = False
                        self.idle.notify_all()
                        return
        except Exception:
            async with self.lock:
                self.fitting = False
                self.idle.notify_all()
            raise


def freeze_opening(tasks: list[dict]):
    for task in tasks:
        task["_before_low"] = task["_low"]
        task["_before_mid"] = task["_mid"]
        task["_before_high"] = task["_high"]
        task["_correction"] = "none"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    args = ap.parse_args()

    # The contest publishes the token budget as BUDGET. TOKEN_BUDGET remains the local override.
    raw_budget = os.environ.get("BUDGET") or os.environ.get("TOKEN_BUDGET") or "100000"
    budget = Budget(int(raw_budget), reserve_fraction=0.03)
    portion = int(os.environ.get("PORTION", PORTION))
    calibration_count = int(os.environ.get("CALIBRATION_COUNT", CALIBRATION_COUNT))
    calibration_ceiling = int(os.environ.get("CALIBRATION_CEILING", CALIBRATION_CEILING))
    task_cap = int(os.environ["TASK_CAP"]) if os.environ.get("TASK_CAP") else None
    mode = os.environ.get("PARALLEL_MODE", "step")
    max_steps = int(os.environ.get("MAX_STEPS", 15))
    model = os.environ.get("MODEL", "qwen3.8-27b-noreason")
    set_name = os.environ.get("TASK_SET", "unspecified")
    report_dir = Path(os.environ["REPORT_DIR"]) if os.environ.get("REPORT_DIR") else Path(tempfile.gettempdir()) / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / "results.jsonl"
    forecasts = report_dir / "forecasts.jsonl"

    tasks = prepare_tasks(
        load_tasks(Path(args.tasks_dir)), budget.total,
        calibration_count=calibration_count, calibration_ceiling=calibration_ceiling,
    )
    trusted = load_trusted_rows()
    opening = fit_live(trusted) if trusted else {}
    live = LiveForecast(list(trusted), opening)
    if opening:
        live.publish(tasks, "none")
    freeze_opening(tasks)
    calibration, ranked = order_tasks(tasks, calibration_count, calibration_ceiling)

    print(
        f"[run_agent] {len(tasks)} tasks, set={set_name}, budget={budget.total}, "
        f"portion={portion}, model={model}, parallel={mode}, trusted={len(trusted)}",
        flush=True,
    )
    for t in calibration + ranked:
        print(
            f"[plan] {t.get('task_id')} {t['_phase']} {t['_category']} {t['_kind']} "
            f"reward={t.get('reward')} range={t['_low']}/{t['_mid']}/{t['_high']} ceiling={t['_ceiling']}",
            flush=True,
        )

    lock = asyncio.Lock()
    order = 0
    n_done = 0
    t_start = time.time()

    def write_both(rec: dict, row: dict):
        with report.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with forecasts.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def grant_extra(task: dict):
        """One small top-up. Denied when the next queued task pays more points per unit."""
        async with lock:
            reward = float(task.get("reward") or 0)
            ceiling = int(task.get("_ceiling") or 0)
            extra = min(budget.available(), max(400, int(ceiling * 0.2)))
            if extra < 200 or reward <= 0:
                return 0
            waiting = [t for t in tasks if not t.get("_started") and not t.get("_done")]
            if waiting:
                nxt = max(waiting, key=lambda t: float(t.get("reward") or 0) / max(t["_mid"] - t.get("_spent", 0), 1))
                next_reward = float(nxt.get("reward") or 0)
                next_mid = max(float(nxt.get("_mid") or 1), 1.0)
                if reward * next_mid <= next_reward * extra:
                    return 0
            budget.reserve(extra)
            task["_extra"] = int(task.get("_extra") or 0) + extra
            print(f"[plan] extra {extra} for {task.get('task_id')} reward={reward}", flush=True)
            return extra

    async def finish(task: dict, cap: int):
        nonlocal order, n_done
        try:
            rec = await agent.solve_task(
                task["_dir"], model_name=model, max_steps=max_steps, max_cost=cap,
                trace_path=report_dir / "traces" / f"{task['task_id']}.jsonl", verbose=False,
                grant_extra=lambda: grant_extra(task))
        except Exception as exc:  # noqa: BLE001  never let one task kill the run
            rec = {"task_id": task["task_id"], "status": f"crash: {type(exc).__name__}: {exc}"[:200], "cost": 0}
        async with lock:
            budget.release(cap + int(task.get("_extra") or 0))
            budget.spend(rec.get("cost") or 0)
            order += 1
            n_done += 1
            task["_done"] = True
            rec["reward"] = task.get("reward")
            rec["budget_used"] = round(budget.used, 1)
            row = forecast_row(task, order, set_name, rec.get("cost") or 0, rec.get("status", ""))
            write_both(rec, row)
            print(
                f"[run_agent] {rec['task_id']}: {rec.get('status')} "
                f"predicted={row['predicted_used']} before={row['predicted_before']} "
                f"actual={row['actual']} correction={row['correction']} used={rec['budget_used']}",
                flush=True,
            )
            cost = float(rec.get("cost") or 0)
            metrics = task.get("_metrics")
        if cost > 0 and metrics:
            await live.add(observation(metrics, cost), tasks)

    async def run_phase(pending: list[dict]):
        nonlocal order, n_done
        inflight: set[asyncio.Task] = set()
        while pending or inflight:
            limit = worker_limit(mode, len(tasks), n_done, t_start)
            while pending and len(inflight) < limit:
                pending.sort(key=lambda t: (
                    -(float(t.get("reward") or 0) / max(t["_mid"] - t["_spent"], 1)),
                    str(t.get("task_id")),
                ))
                launched = False
                index = 0
                while index < len(pending) and len(inflight) < limit:
                    task = pending[index]
                    async with lock:
                        cap = min(task["_ceiling"], budget.available())
                        if task_cap is not None:
                            cap = min(cap, task_cap)
                        if cap < portion:
                            cap = None
                        else:
                            budget.reserve(cap)
                            task["_started"] = True
                    if cap is None:
                        index += 1
                        continue
                    pending.pop(index)
                    inflight.add(asyncio.create_task(finish(task, cap)))
                    launched = True
                if not launched:
                    break
            if not inflight:
                async with lock:
                    while pending:
                        task = pending.pop(0)
                        order += 1
                        n_done += 1
                        task["_done"] = True
                        rec = {"task_id": task["task_id"], "status": "skipped_budget", "cost": None}
                        rec["reward"] = task.get("reward")
                        rec["budget_used"] = round(budget.used, 1)
                        row = forecast_row(task, order, set_name, None, "skipped_budget")
                        write_both(rec, row)
                        print(f"[run_agent] {task['task_id']}: skipped_budget used={rec['budget_used']}", flush=True)
                break
            _done, inflight = await asyncio.wait(inflight, return_when=asyncio.FIRST_COMPLETED)
            for item in _done:
                exc = item.exception()
                if exc is not None:
                    print(f"[run_agent] worker crash: {type(exc).__name__}: {exc}", flush=True)

    await run_phase(calibration)
    await run_phase(ranked)
    print(f"[run_agent] done in {time.time() - t_start:.0f}s, budget used {budget.used:.0f}/{budget.total}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
