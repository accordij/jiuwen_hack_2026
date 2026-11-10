"""Container entry point: python /app/run_agent.py --tasks-dir /data/tasks

MVP policy: rank tasks by reward / static prior cost, run up to CONCURRENCY agents in parallel,
cap every task, stop when the global token budget is used. answer.txt is written by the agent
into the task directory as soon as a task is solved.

Only LLM_BASE_URL and LLM_API_KEY come from the environment. Optional tuning knobs (env):
TOKEN_BUDGET, TASK_CAP, CONCURRENCY, MAX_STEPS, MODEL, REPORT_DIR.
"""
import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# The root FS is read-only in the contest; openJiuwen writes ./logs relative to the cwd.
os.chdir(tempfile.gettempdir())
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import agent  # noqa: E402
from harness.planner import Budget, rank_tasks  # noqa: E402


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


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    args = ap.parse_args()

    budget = Budget(int(os.environ.get("TOKEN_BUDGET", 100_000)), reserve_fraction=0.03)
    task_cap = int(os.environ.get("TASK_CAP", 5000))
    concurrency = int(os.environ.get("CONCURRENCY", 3))
    max_steps = int(os.environ.get("MAX_STEPS", 15))
    model = os.environ.get("MODEL", "qwen3.8-27b-noreason")
    report_dir = Path(os.environ["REPORT_DIR"]) if os.environ.get("REPORT_DIR") else Path(tempfile.gettempdir()) / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / "results.jsonl"

    tasks = rank_tasks(load_tasks(Path(args.tasks_dir)))
    print(f"[run_agent] {len(tasks)} tasks, budget={budget.total}, cap/task={task_cap}, model={model}", flush=True)
    sem = asyncio.Semaphore(concurrency)
    t_start = time.time()

    async def worker(t):
        async with sem:
            cap = min(task_cap, budget.available())
            if cap < 500:
                rec = {"task_id": t["task_id"], "status": "skipped_budget"}
            else:
                budget.reserve(cap)
                try:
                    rec = await agent.solve_task(
                        t["_dir"], model_name=model, max_steps=max_steps, max_cost=cap,
                        trace_path=report_dir / "traces" / f"{t['task_id']}.jsonl", verbose=False)
                except Exception as e:  # noqa: BLE001  never let one task kill the run
                    rec = {"task_id": t["task_id"], "status": f"crash: {type(e).__name__}: {e}"[:200], "cost": 0}
                finally:
                    budget.release(cap)
                budget.spend(rec.get("cost", 0))
            rec["reward"] = t.get("reward")
            rec["budget_used"] = round(budget.used, 1)
            with report.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[run_agent] {rec['task_id']}: {rec.get('status')} cost={rec.get('cost')} used={rec['budget_used']}", flush=True)

    await asyncio.gather(*(worker(t) for t in tasks))
    print(f"[run_agent] done in {time.time() - t_start:.0f}s, budget used {budget.used:.0f}/{budget.total}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
