"""Task sets and run folders for the test stand.

synth_out/orig/tasks/   the 8 original samples (extracted from task-dir.zip, never modified)
synth_out/bNNN/tasks/   synthetic batches (ids start with syn_)
runs/<run>/tasks/       working copies the agent is allowed to modify/answer
runs/<run>/_pristine/   untouched copies (to detect edited tests)
"""
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNTH = ROOT / "synth_out"
RUNS = ROOT / "runs"
JUNK = ("__pycache__", ".DS_Store", "answer.txt")


def _ignore(_dir, names):
    return [n for n in names if n in JUNK or n.endswith(".pyc") or n == "__MACOSX"]


def import_originals():
    """Extract the originals from task-dir.zip (the working task-dir may have been modified)."""
    dest = SYNTH / "orig" / "tasks"
    if dest.exists():
        print("already imported:", dest)
        return
    dest.mkdir(parents=True)
    with zipfile.ZipFile(ROOT / "task-dir.zip") as z:
        for n in z.namelist():
            parts = n.split("/")
            if "__MACOSX" in parts or n.endswith(".DS_Store") or "__pycache__" in parts or n.endswith(".pyc"):
                continue
            if len(parts) < 3 or not parts[-1]:
                continue
            rel = Path(*parts[1:])  # drop the top 'task-dir/'
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(n))
    metas = []
    for d in sorted(dest.iterdir()):
        t = json.loads((d / "task.json").read_text(encoding="utf-8"))
        metas.append({"batch": "orig", "task_id": t["task_id"], "type": t["task_type"], "generator": "organizer",
                      "difficulty": None, "seed": None, "reward": t["reward"]})
    (SYNTH / "orig" / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in metas), encoding="utf-8")
    print(f"imported {len(metas)} original tasks -> {dest}")


def list_tasks():
    """All known tasks: {task_id: path}."""
    out = {}
    for tdir in sorted(SYNTH.glob("*/tasks")):
        for d in sorted(tdir.iterdir()):
            if (d / "task.json").exists():
                out[d.name] = d
    return out


def prepare_run(run, task_ids):
    """Fresh working copies for a run. Refuses to reuse a run name that already exists."""
    base = RUNS / run
    if base.exists():
        raise FileExistsError(f"run {run} exists; use another name or clean_run('{run}')")
    src = list_tasks()
    paths = {}
    for tid in task_ids:
        shutil.copytree(src[tid], base / "tasks" / tid, ignore=_ignore)
        shutil.copytree(src[tid], base / "_pristine" / tid, ignore=_ignore)
        paths[tid] = base / "tasks" / tid
    return paths


def prepare_run_dir(run, folder):
    """Fresh working copies of EVERY task found in a folder (any dir with task.json inside). Returns {id: path}."""
    base = RUNS / run
    if base.exists():
        raise FileExistsError(f"run {run} exists; use another name or clean_run('{run}')")
    paths = {}
    for d in sorted(Path(folder).iterdir()):
        if (d / "task.json").exists():
            shutil.copytree(d, base / "tasks" / d.name, ignore=_ignore)
            shutil.copytree(d, base / "_pristine" / d.name, ignore=_ignore)
            paths[d.name] = base / "tasks" / d.name
    return paths


def clean_run(run):
    """Delete one run folder completely (task sets themselves are never touched by agents)."""
    shutil.rmtree(RUNS / run, ignore_errors=True)


def clean_all_runs():
    shutil.rmtree(RUNS, ignore_errors=True)


def clean_answers(task_set_dir):
    """Safety net for a task set that was run in place: remove answer.txt and caches."""
    n = 0
    for p in Path(task_set_dir).rglob("*"):
        if p.name == "answer.txt" or p.name == "__pycache__" or p.suffix == ".pyc":
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            n += 1
    return n
