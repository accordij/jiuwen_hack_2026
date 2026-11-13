"""Minimal universal agent: openJiuwen `Model` + a thin tool loop (bash / read_file / write_file).

Test-stand version: one task per call, full trace to disk, token accounting in budget units
(out + in/10). Later this loop is wrapped by the planner that picks tasks and enforces budgets.
"""
import asyncio
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

logging.disable(logging.INFO)  # silence openJiuwen INFO noise (usage is read from the response)

from openjiuwen.core.foundation.llm import (  # noqa: E402
    Model, ModelClientConfig, ModelRequestConfig, SystemMessage, ToolMessage, UserMessage,
)

_PROMPTS = {
    "math": (
        "Compute the expression in the instruction. Follow its rounding rule. "
        "Use bash for the arithmetic. If a number the expression needs is missing, call giveup and stop. "
        "Write only the final value to answer.txt, then stop."
    ),
    "data_analysis": (
        "Read the named tables and apply every filter and date bound exactly as written. "
        "If a named column or file is missing, call giveup and stop. "
        "Write only the requested value to answer.txt, then stop."
    ),
    "search": (
        "The answer is in the files. Follow names from one file to the next. "
        "If the chain breaks or the files contradict each other, call giveup and stop. Do not invent a value. "
        "Write only the requested value to answer.txt, then stop."
    ),
    "coding": (
        "Fix mylib.py so test_mylib.py passes. Do not edit the tests. "
        "If the tests cannot all pass, call giveup and stop. "
        "When they pass, write exactly DONE to answer.txt and stop."
    ),
}
_GENERAL = (
    "Solve the task from the files in this directory. "
    "If a file, column, fact, or number it needs is missing, call giveup and stop. "
    "Write only the final answer to answer.txt, then stop."
)


def system_prompt(task_type: str, budget_units: int) -> str:
    """Type-specific instructions plus the budget this attempt is allowed to spend."""
    body = _PROMPTS.get(task_type, _GENERAL)
    allowance = max(0, int(budget_units))
    return (
        f"{body} Budget for this task: {allowance} units. "
        "One output token costs 1 unit and ten input tokens cost 1. "
        "Write the answer before the budget runs out."
    )

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a bash command in the working directory. Output is truncated.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file (relative path) in the working directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write (overwrite) a text file (relative path) in the working directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "giveup", "description": "Stop now: the task cannot be solved with the files and numbers present. Call as soon as that is clear.",
        "parameters": {"type": "object", "properties": {}}}},
]

MAX_OBS_CHARS = 2500


def _bash_exe():
    if os.name != "nt":
        return "/bin/bash"
    for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if os.path.exists(p):
            return p
    return shutil.which("bash")


def _safe_path(cwd: Path, rel: str) -> Path:
    p = (cwd / rel).resolve()
    if cwd.resolve() not in p.parents and p != cwd.resolve():
        raise ValueError("path outside working directory")
    return p


def _clip(s: str, n: int = MAX_OBS_CHARS) -> str:
    return s if len(s) <= n else s[: n // 2] + f"\n...[truncated {len(s) - n} chars]...\n" + s[-n // 2:]


def run_tool(name: str, args: dict, cwd: Path) -> str:
    try:
        if name == "bash":
            cmd = args["command"]
            env = dict(os.environ)
            if os.name == "nt":  # local Windows convenience: python3 -> current interpreter
                import tempfile
                shim = Path(tempfile.gettempdir()) / "jiuwen_bin"
                shim.mkdir(exist_ok=True)
                (shim / "python3").write_text(f'#!/bin/bash\nexec "{Path(sys.executable).as_posix()}" "$@"\n')
                env["PATH"] = str(shim) + os.pathsep + env["PATH"]
            r = subprocess.run([_bash_exe(), "-c", cmd], cwd=cwd, capture_output=True, text=True,
                               timeout=60, env=env, encoding="utf-8", errors="replace")
            out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
            return _clip(out.strip() or f"(no output, exit {r.returncode})") + (f"\n[exit {r.returncode}]" if r.returncode else "")
        if name == "read_file":
            return _clip(_safe_path(cwd, args["path"]).read_text(encoding="utf-8", errors="replace"))
        if name == "write_file":
            p = _safe_path(cwd, args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"], encoding="utf-8")
            return f"wrote {len(args['content'])} chars to {args['path']}"
        return f"unknown tool {name}"
    except subprocess.TimeoutExpired:
        return "[error] command timed out after 60s"
    except Exception as e:  # noqa: BLE001
        return f"[error] {type(e).__name__}: {e}"


def work_dir(task_dir: Path) -> Path:
    ws = task_dir / "workspace"
    return ws if ws.is_dir() else task_dir


def _answer_text(cwd: Path, task_dir: Path) -> str:
    for path in (cwd / "answer.txt", task_dir / "answer.txt"):
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    return ""


def _coding_failures(cwd: Path) -> int | None:
    """None when this directory has no tests. Otherwise the number of failures and errors."""
    from harness.features import _run_tests
    _n_tests, failed, ran = _run_tests(cwd)
    if not ran:
        return None
    return failed


def make_model(model_name: str, max_tokens: int = 4096) -> Model:
    return Model(
        ModelClientConfig(client_provider="OpenAI", api_key=os.environ["LLM_API_KEY"],
                          api_base=os.environ["LLM_BASE_URL"]),
        ModelRequestConfig(model=model_name, max_tokens=max_tokens, temperature=0),
    )


async def solve_task(task_dir, model_name="qwen3.8-27b-noreason", max_steps=15, max_cost=20000,
                     trace_path=None, verbose=True, grant_extra=None):
    """Run the agent on one task directory. Returns a result dict (never raises on model errors).

    grant_extra, when set, is asked once after a cost cap or the step limit. It may return
    a few extra budget units. giveup and a detected loop never ask.
    """
    task_dir = Path(task_dir)
    task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    cwd = work_dir(task_dir)
    model = make_model(model_name)
    messages = [SystemMessage(content=system_prompt(task.get("task_type"), max_cost)),
                UserMessage(content=task["instruction"])]
    tin = tout = retries = 0
    status, steps, last_calls = "max_steps", 0, []
    trace = []
    t0 = time.time()
    original_cost = max_cost
    extra_budget = 0
    extended = False
    start_failed = _coding_failures(cwd) if task.get("task_type") == "coding" else None

    def log(ev):
        trace.append(ev)
        if verbose:
            print(json.dumps(ev, ensure_ascii=False)[:600])

    def has_progress(hit_cost: bool, cost: float) -> bool:
        # A written answer can already score. Another turn can overwrite it.
        if _answer_text(cwd, task_dir):
            return False
        if task.get("task_type") == "coding":
            now = _coding_failures(cwd)
            if start_failed is None or now is None:
                return False
            if now < start_failed:
                return True
            return now == 0 and start_failed == 0
        if not hit_cost:
            return True
        room = max(400, original_cost * 0.2)
        return cost - original_cost <= room

    while steps < max_steps:
        steps += 1
        try:
            msg = None
            for attempt in range(8):  # 429/5xx do not consume tokens: wait and retry
                try:
                    msg = await model.invoke(messages, tools=TOOLS)
                    break
                except Exception as e:  # noqa: BLE001
                    txt = str(e)
                    transient = any(k in txt for k in ("429", "RateLimit", "502", "503", "504", "timed out", "Timeout"))
                    if not transient or attempt == 7:
                        raise
                    retries += 1
                    await asyncio.sleep(min(2 ** attempt, 20) + random.random() * 2)
        except Exception as e:  # noqa: BLE001
            status = f"model_error: {type(e).__name__}: {str(e)[:200]}"
            log({"step": steps, "error": status})
            break
        u = msg.usage_metadata
        i_, o_ = (u.input_tokens, u.output_tokens) if u else (0, 0)
        tin, tout = tin + i_, tout + o_
        calls = msg.tool_calls or []
        log({"step": steps, "in": i_, "out": o_, "content": (msg.content or "")[:300],
             "reasoning_chars": len(msg.reasoning_content or ""),
             "tool_calls": [{"name": c.name, "args": c.arguments[:400]} for c in calls]})
        messages.append(msg)
        if not calls:
            status = "finished"
            break
        if any(c.name == "giveup" for c in calls):
            status = "giveup"  # terminal: the task is not resumed, whatever answer.txt already contains
            break
        sig = [(c.name, c.arguments) for c in calls]
        last_calls.append(sig)
        if len(last_calls) >= 3 and last_calls[-1] == last_calls[-2] == last_calls[-3]:
            status = "loop_detected"
            break
        for c in calls:
            try:
                args = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                obs = "[error] invalid JSON arguments"
            else:
                obs = run_tool(c.name, args, cwd)
            log({"step": steps, "tool": c.name, "observation": obs[:500]})
            messages.append(ToolMessage(content=obs, tool_call_id=c.id))
        cost = tout + tin / 10
        hit_cost = cost >= max_cost
        hit_steps = steps >= max_steps
        if not hit_cost and not hit_steps:
            continue
        if not extended and grant_extra is not None and has_progress(hit_cost, cost):
            try:
                extra = int(await grant_extra() or 0)
            except Exception:  # noqa: BLE001
                extra = 0
            if extra > 0:
                max_cost += extra
                extra_budget += extra
                extended = True
                if hit_steps:
                    max_steps += 5
                messages.append(UserMessage(content=(
                    f"Additional budget: {extra} units, one time. "
                    "Write answer.txt now and stop."
                )))
                log({"step": steps, "extra_budget": extra})
                continue
        status = "cost_cap" if hit_cost else "max_steps"
        break

    # make the answer visible where the checker looks (task dir) as well as in the working dir
    ans_ws, ans_td = cwd / "answer.txt", task_dir / "answer.txt"
    if ans_ws.exists() and cwd != task_dir:
        shutil.copyfile(ans_ws, ans_td)
    elif ans_td.exists() and cwd != task_dir and not ans_ws.exists():
        shutil.copyfile(ans_td, ans_ws)

    result = {"task_id": task["task_id"], "task_type": task["task_type"], "reward": task.get("reward"),
              "model": model_name, "status": status, "steps": steps, "retries": retries, "in": tin, "out": tout,
              "cost": round(tout + tin / 10, 1), "sec": round(time.time() - t0, 1),
              "extra_budget": extra_budget,
              "answer": ans_td.read_text(encoding="utf-8").strip() if ans_td.exists() else None}
    if trace_path:
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in trace + [{"result": result}]),
                              encoding="utf-8")
    return result
