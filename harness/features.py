"""Numeric metrics of a task, taken before the agent runs.

Counts come from task.json and from the files on disk. No model call. The working copy
in a run may already contain the agent's edits, so metrics_for_run prefers _pristine.
"""
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_NAMES = {"answer.txt", "__pycache__", ".DS_Store"}
FILE_MENTION = re.compile(r"[\w./\\-]+\.(?:csv|py|md|txt|json)", re.I)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
SENTENCE = re.compile(r"[.!?]+")
DEF_TEST = re.compile(r"^\s*def\s+test_", re.M)
DEF_ANY = re.compile(r"^\s*def\s+\w+", re.M)
CLASS_ANY = re.compile(r"^\s*class\s+\w+", re.M)

# Wider than the tasks we have already seen. Russian and English.
TRIGGERS = {
    "then": r"\b(?:then|затем|потом|после этого)\b",
    "split": r"\b(?:split|раздел\w*|поровну|equally)\b",
    "round": r"\b(?:round\w*|округл\w*|rounded down)\b",
    "remainder": r"\b(?:remainder|остат\w*|leftover|mod)\b",
    "group": r"\b(?:group\w*|групп\w*|among)\b",
    "merge": r"\b(?:merge|merging|объедин\w*|удво\w*|doubl\w*)\b",
    "per": r"\b(?:per|кажд\w*|в день)\b",
    "filter": r"\b(?:filter|where|статус|status|month|месяц)\b",
    "aggregate": r"\b(?:sum|total|average|mean|count|сколько|сумм\w*|средн\w*)\b",
    "lookup": r"\b(?:find|born|year|год|родил\w*|who|когда)\b",
    "code": r"\b(?:fix|bug\w*|test\w*|fail\w*|исправ\w*|тест\w*)\b",
}


def _workspace(task_dir: Path) -> Path:
    ws = task_dir / "workspace"
    return ws if ws.is_dir() else task_dir


def _files(root: Path) -> list[Path]:
    out = []
    if not root.is_dir():
        return out
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_NAMES or part.endswith(".pyc") for part in p.parts):
            continue
        out.append(p)
    return out


def _csv_shape(path: Path) -> tuple[int, int, int]:
    """Return rows (without header), columns, and how many columns look numeric."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, 0, 0
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        return 0, 0, 0
    header, body = rows[0], rows[1:]
    numeric = 0
    for col in range(len(header)):
        values = [r[col].strip() for r in body if col < len(r) and r[col].strip()]
        if values and sum(_is_number(v) for v in values) >= max(1, len(values) // 2):
            numeric += 1
    return len(body), len(header), numeric


def _is_number(value: str) -> bool:
    try:
        float(value.replace(",", ""))
        return True
    except ValueError:
        return False


def _py_text(paths: list[Path]) -> str:
    parts = []
    for p in paths:
        if p.suffix == ".py":
            try:
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    return "\n".join(parts)


def _run_tests(workspace: Path) -> tuple[int, int, int]:
    """Return (n_tests, n_failed, tests_ran). tests_ran is 0 when there is no test file."""
    tests = [p for p in workspace.glob("test_*.py")]
    if not tests:
        return 0, 0, 0
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(workspace), "-p", "test_*.py"],
            cwd=str(workspace), env=env, capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0, 0, 0
    log = (proc.stderr or "") + (proc.stdout or "")
    ran = re.search(r"Ran (\d+) test", log)
    n_tests = int(ran.group(1)) if ran else len(DEF_TEST.findall(_py_text(tests)))
    failed = 0
    summary = re.search(r"FAILED \((.+)\)", log)
    if summary:
        for kind in ("failures", "errors"):
            m = re.search(rf"{kind}=(\d+)", summary.group(1))
            if m:
                failed += int(m.group(1))
    return n_tests, failed, 1


def extract(task_dir: Path, run_tests: bool = True) -> dict:
    task_dir = Path(task_dir)
    task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    instruction = task.get("instruction") or ""
    low = instruction.lower()
    words = re.findall(r"\w+", instruction, flags=re.U)
    numbers = [float(n) for n in NUMBER.findall(instruction)]
    workspace = _workspace(task_dir)
    files = _files(workspace)
    py_files = [p for p in files if p.suffix == ".py" and not p.name.startswith("test_")]
    test_files = [p for p in files if p.name.startswith("test_") and p.suffix == ".py"]
    csv_files = [p for p in files if p.suffix.lower() == ".csv"]
    md_files = [p for p in files if p.suffix.lower() == ".md"]
    sizes = [p.stat().st_size for p in files]
    py_src = _py_text(py_files)
    test_src = _py_text(test_files)
    md_src = "\n".join(
        p.read_text(encoding="utf-8", errors="replace") for p in md_files
    ) if md_files else ""

    csv_rows, csv_cols, csv_numeric = [], [], []
    for p in csv_files:
        rows, cols, numeric = _csv_shape(p)
        csv_rows.append(rows)
        csv_cols.append(cols)
        csv_numeric.append(numeric)

    mentioned = FILE_MENTION.findall(instruction)
    missing = 0
    for name in mentioned:
        rel = name.replace("\\", "/").split("/")[-1]
        if not any(p.name == rel for p in files):
            missing += 1

    depths = []
    for p in files:
        try:
            depths.append(len(p.relative_to(workspace).parts))
        except ValueError:
            continue

    row = {
        "task_id": task.get("task_id") or task_dir.name,
        "task_type": task.get("task_type") or "",
        "reward": task.get("reward") or 0,
        "instr_chars": len(instruction),
        "instr_words": len(words),
        "instr_sentences": len(SENTENCE.findall(instruction)) or (1 if instruction else 0),
        "instr_numbers": len(numbers),
        "instr_max_number": max(numbers) if numbers else 0,
        "instr_questions": instruction.count("?"),
        "instr_quoted": len(re.findall(r"['\"][^'\"]+['\"]", instruction)),
        "mentioned_files": len(mentioned),
        "mentioned_files_missing": missing,
        "n_files": len(files),
        "n_dirs": sum(1 for p in workspace.rglob("*") if p.is_dir()) if workspace.is_dir() else 0,
        "total_bytes": sum(sizes),
        "max_bytes": max(sizes) if sizes else 0,
        "depth_max": max(depths) if depths else 0,
        "n_csv": len(csv_files),
        "n_md": len(md_files),
        "n_py": len(py_files),
        "n_test_files": len(test_files),
        "csv_rows_sum": sum(csv_rows),
        "csv_rows_max": max(csv_rows) if csv_rows else 0,
        "csv_cols_max": max(csv_cols) if csv_cols else 0,
        "csv_numeric_cols": max(csv_numeric) if csv_numeric else 0,
        "py_lines": py_src.count("\n") + (1 if py_src else 0),
        "py_defs": len(DEF_ANY.findall(py_src)),
        "py_classes": len(CLASS_ANY.findall(py_src)),
        "test_defs": len(DEF_TEST.findall(test_src)),
        "test_lines": test_src.count("\n") + (1 if test_src else 0),
        "md_lines": md_src.count("\n") + (1 if md_src else 0),
        "md_headings": len(re.findall(r"^#+\s", md_src, re.M)),
        "md_links": len(re.findall(r"\]\([^)]+\)|\[\[[^\]]+\]\]", md_src)),
    }
    trigger_total = 0
    for name, pattern in TRIGGERS.items():
        count = len(re.findall(pattern, low, flags=re.I))
        row[f"trig_{name}"] = count
        trigger_total += count
    row["trig_total"] = trigger_total
    if run_tests:
        n_tests, n_failed, ran = _run_tests(workspace)
        row["tests_ran"] = ran
        row["n_tests_ran"] = n_tests
        row["n_tests_failed"] = n_failed
    else:
        row["tests_ran"] = 0
        row["n_tests_ran"] = 0
        row["n_tests_failed"] = 0
    return row


def _bin_label(value: float, values: list[float]) -> str:
    ordered = sorted(values)
    if not ordered:
        return "средне"
    if len(set(ordered)) == 1:
        return "средне"
    rank = sum(1 for v in ordered if v <= value) / len(ordered)
    top = ordered[-1]
    spread = top - ordered[0]
    if spread and value == top and (value - ordered[-2]) > 0.25 * spread and rank > 0.9:
        return "пиковое"
    if rank <= 0.25:
        return "мало"
    if rank <= 0.5:
        return "средне"
    if rank <= 0.75:
        return "много"
    return "очень много"


BIN_COLUMNS = (
    "instr_words", "instr_numbers", "n_files", "total_bytes",
    "csv_rows_max", "py_lines", "test_defs", "n_md", "trig_total",
)


def add_word_bins(rows: list[dict]) -> None:
    """Add a word for the size of a few metrics, using this pool's own distribution."""
    for column in BIN_COLUMNS:
        values = [float(r.get(column) or 0) for r in rows]
        for row, value in zip(rows, values):
            row[f"bin_{column}"] = _bin_label(value, values)


def metrics_for_run(run_dir: Path, run_tests: bool = True) -> list[dict]:
    """Join pristine task metrics with forecasts.jsonl and write report/metrics.jsonl."""
    run_dir = Path(run_dir)
    source = run_dir / "_pristine"
    if not source.is_dir():
        source = run_dir / "tasks"
    forecasts = {}
    forecast_path = run_dir / "report" / "forecasts.jsonl"
    if forecast_path.exists():
        for line in forecast_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                forecasts[item["task_id"]] = item
    rows = []
    for task_dir in sorted(p for p in source.iterdir() if (p / "task.json").is_file()):
        if not (task_dir / "task.json").is_file():
            continue
        row = extract(task_dir, run_tests=run_tests)
        forecast = forecasts.get(row["task_id"], {})
        row["actual"] = forecast.get("actual")
        row["predicted"] = forecast.get("predicted_used")
        row["status"] = forecast.get("status")
        row["kind"] = forecast.get("kind")
        row["set_name"] = forecast.get("set_name")
        if row["predicted"]:
            row["ratio_actual_over_predicted"] = round((row["actual"] or 0) / row["predicted"], 3)
        else:
            row["ratio_actual_over_predicted"] = None
        rows.append(row)
    add_word_bins(rows)
    out = run_dir / "report" / "metrics.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def correlation_report(rows: list[dict], min_abs: float = 0.25) -> str:
    """Pearson of each numeric metric with actual cost, overall and inside each task type."""
    numeric = []
    skip = {"reward", "actual", "predicted", "ratio_actual_over_predicted"}
    for key, value in rows[0].items():
        if key in skip or key.startswith("bin_") or isinstance(value, str):
            continue
        if all(isinstance(r.get(key), (int, float)) for r in rows):
            numeric.append(key)
    lines = []

    def section(title: str, subset: list[dict]):
        scored = []
        ys = [float(r["actual"]) for r in subset if r.get("actual") is not None]
        usable = [r for r in subset if r.get("actual") is not None]
        for key in numeric:
            xs = [float(r[key]) for r in usable]
            if len(set(xs)) < 2:
                continue
            value = _pearson(xs, ys)
            if value is not None and abs(value) >= min_abs:
                scored.append((abs(value), value, key))
        scored.sort(reverse=True)
        lines.append(title)
        if not scored:
            lines.append("  no metric above the threshold")
        for _, value, key in scored[:12]:
            lines.append(f"  {value:+.2f}  {key}")

    with_actual = [r for r in rows if r.get("actual") is not None]
    section(f"all tasks with a cost ({len(with_actual)})", with_actual)
    types = sorted({r.get("task_type") or "" for r in with_actual})
    for task_type in types:
        subset = [r for r in with_actual if r.get("task_type") == task_type]
        section(f"{task_type} ({len(subset)})", subset)
    return "\n".join(lines)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    table = metrics_for_run(target)
    print(f"wrote {len(table)} rows")
    print(correlation_report(table))
