"""CatBoost ranges for task cost, in budget units.

Three quantile models predict a low, middle and high cost from the numeric metrics in
harness.features. The target is the log of the actual cost. Unknown task types keep the
wide fixed range in the planner: this file has not seen them.

The saved models live in harness/models so the contest image can load them offline.
"""
import json
import math
from pathlib import Path

from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
META_NAME = "cost_meta.json"

# Static counts only. Running the tests is not required at prediction time.
NUMERIC = (
    "instr_words", "instr_numbers", "trig_then", "trig_round", "trig_split", "trig_total",
    "n_files", "n_md", "md_lines", "total_bytes",
    "csv_rows_max", "csv_cols_max",
    "py_lines", "py_defs", "test_defs", "test_lines",
)
LOG_OF = ("n_files", "n_md", "md_lines", "total_bytes", "csv_rows_max", "py_lines", "test_lines")
QUANTILES = (("low", 0.2), ("mid", 0.5), ("high", 0.8))


def _meta_path() -> Path:
    return MODEL_DIR / META_NAME


def model_ready() -> bool:
    meta = _meta_path()
    if not meta.is_file():
        return False
    info = json.loads(meta.read_text(encoding="utf-8"))
    return all((MODEL_DIR / name).is_file() for name in info["files"].values())


def _number(row: dict, key: str) -> float:
    value = row.get(key) or 0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def feature_names() -> list[str]:
    names = ["task_type", *NUMERIC]
    names.extend(f"log_{key}" for key in LOG_OF)
    return names


def vector(row: dict, caps: dict | None = None) -> list:
    values = [_number(row, key) for key in NUMERIC]
    if caps:
        values = [min(value, caps.get(key, value)) for key, value in zip(NUMERIC, values)]
    raw = [_number(row, key) for key in LOG_OF]
    if caps:
        raw = [min(value, caps.get(key, value)) for key, value in zip(LOG_OF, raw)]
    logs = [math.log1p(value) for value in raw]
    return [str(row.get("task_type") or "unknown"), *values, *logs]


def _caps(rows: list[dict]) -> dict:
    """High percentile of each numeric feature. One huge file should not set the scale."""
    out = {}
    for key in NUMERIC:
        values = sorted(_number(row, key) for row in rows)
        if not values:
            out[key] = 0.0
            continue
        index = min(len(values) - 1, max(0, int(round(0.95 * (len(values) - 1)))))
        out[key] = values[index]
    return out


def _fit_one(pool_x, pool_y, alpha: float) -> CatBoostRegressor:
    model = CatBoostRegressor(
        loss_function=f"Quantile:alpha={alpha}",
        iterations=80,
        depth=3,
        learning_rate=0.08,
        l2_leaf_reg=8,
        random_seed=0,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(pool_x, pool_y, cat_features=[0])
    return model


def _load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("actual"):
            rows.append(row)
    return rows


def train(metrics_path: Path, model_dir: Path = MODEL_DIR) -> dict:
    rows = _load_rows(Path(metrics_path))
    if len(rows) < 10:
        raise SystemExit(f"need at least 10 labeled tasks, got {len(rows)}")
    caps = _caps(rows)
    x = [vector(row, caps) for row in rows]
    y = [math.log(float(row["actual"])) for row in rows]
    report = _cross_validate(x, y)
    model_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, alpha in QUANTILES:
        model = _fit_one(x, y, alpha)
        filename = f"cost_{name}.cbm"
        model.save_model(str(model_dir / filename))
        files[name] = filename
    info = {"files": files, "features": feature_names(), "caps": caps, "n_train": len(rows), "cv": report}
    (model_dir / META_NAME).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def _cross_validate(x, y) -> dict:
    n = len(x)
    folds = 5
    errors = []
    for fold in range(folds):
        test = [i for i in range(n) if i % folds == fold]
        train_idx = [i for i in range(n) if i % folds != fold]
        model = _fit_one([x[i] for i in train_idx], [y[i] for i in train_idx], 0.5)
        for i in test:
            pred = math.exp(float(model.predict([x[i]])[0]))
            errors.append(abs(pred - math.exp(y[i])))
    errors.sort()
    return {
        "mae_mid": round(sum(errors) / len(errors), 1),
        "median_abs_mid": round(errors[len(errors) // 2], 1),
        "folds": folds,
    }


TRUSTED_NAME = "trusted_rows.jsonl"


def load_trusted_rows() -> list[dict]:
    """Rows baked into the image: 8 organizer tasks plus 15 hard ones.

    Costs are from the no-reasoning agent. Easy synthetic tasks and traps are not here.
    The container refits CatBoost on this file at start, so the saved .cbm files must
    be trained from the same list.
    """
    path = MODEL_DIR / TRUSTED_NAME
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if float(row.get("actual") or 0) > 0:
            rows.append(row)
    return rows


def observation(metrics: dict, actual: float) -> dict:
    """One finished task, ready to append to the in-memory sample. Not written to the image."""
    row = {
        "task_id": metrics.get("task_id"),
        "task_type": metrics.get("task_type") or "unknown",
        "actual": float(actual),
    }
    for key in NUMERIC:
        row[key] = metrics.get(key) or 0
    return row


def fit_live(rows: list[dict]) -> dict:
    """Fit the three quantile models on an equal-weight copy of the rows.

    Numbers are not clipped. A cap here would hide a task whose file count is
    larger than the baked sample, and the chart would not show that spike.
    """
    usable = [row for row in rows if float(row.get("actual") or 0) > 0]
    if len(usable) < 4:
        return {}
    points = [vector(row, caps=None) for row in usable]
    target = [math.log(float(row["actual"])) for row in usable]
    return {name: _fit_one(points, target, alpha) for name, alpha in QUANTILES}


def predict_live(models: dict, row: dict) -> tuple[int, int, int] | None:
    if not models:
        return None
    point = vector(row, caps=None)
    costs = []
    for name, _alpha in QUANTILES:
        raw = float(models[name].predict([point])[0])
        # Only stops a broken exp() from becoming infinite. It is not a smoothness cap.
        costs.append(min(1_000_000.0, max(50.0, math.exp(min(raw, 20.0)))))
    low, mid, high = sorted(costs)
    high = max(high, mid, low)
    return int(round(low)), int(round(mid)), int(round(high))


def predict_range(row: dict) -> tuple[int, int, int]:
    info = json.loads(_meta_path().read_text(encoding="utf-8"))
    caps = info["caps"]
    point = vector(row, caps)
    costs = []
    for name, _alpha in QUANTILES:
        model = CatBoostRegressor()
        model.load_model(str(MODEL_DIR / info["files"][name]))
        costs.append(math.exp(float(model.predict([point])[0])))
    low, mid, high = sorted(max(50.0, value) for value in costs)
    high = max(high, mid, low)
    return int(round(low)), int(round(mid)), int(round(high))


if __name__ == "__main__":
    import sys
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/d1111_175858/report/metrics.jsonl")
    info = train(source)
    print(json.dumps({"n_train": info["n_train"], "cv": info["cv"]}, ensure_ascii=False, indent=2))
