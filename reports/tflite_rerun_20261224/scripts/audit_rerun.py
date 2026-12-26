"""Audit new models, complete test evaluations, and changes from the prior batch."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]
PREVIOUS = LOCAL / "tflite_backfill_20261224" / "all_model_metrics.csv"
SPECIAL = {"2026-12-17-input-color-space-hsv-v1", "2026-12-16-depth-entrance-distance-regression-v1",
           "2026-12-16-integrated-depth-entrance-regression-v1", "2026-12-17-depth-entrance-dense-supervision-v1"}
METRICS = ("RMSE", "2-5m_RMSE", "point_angle_mae_deg", "direct_angle_mae_deg",
           "light_macro_f1", "external_light_macro_f1", "entrance_2-5m_MAE_m")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def main():
    with PREVIOUS.open(encoding="utf-8-sig", newline="") as handle:
        previous = {(row["run"], str(row["seed"]), row["precision"]): row for row in csv.DictReader(handle)}
    rows, errors = [], []
    for path in sorted((HERE / "exports").rglob("tflite_report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        branch, run, seed = report["branch"], report["run"], report["seed"]
        for precision in ("fp32", "fp16"):
            meta = report["formats"][precision]
            model = path.parent / f"multitask_{precision}.tflite"
            test = HERE / "evaluation" / branch
            if branch not in SPECIAL:
                test = test / branch
            test = test / run / f"seed_{seed}" / f"{precision}_test.json"
            try:
                if digest(model) != meta["sha256"]:
                    raise ValueError("model sha256 differs from export report")
                evaluated = json.loads(test.read_text(encoding="utf-8"))
                if branch in SPECIAL:
                    metrics = evaluated["metrics"]
                    n = metrics["n_samples"]
                    eval_hash = evaluated["tflite_sha256"]
                    mismatches = evaluated["source_hash_mismatches"]
                else:
                    metrics = dict(evaluated["final"])
                    outside = evaluated.get("imvisible")
                    if outside is not None:
                        if evaluated.get("imvisible_test_images") != 1044:
                            raise ValueError("external test size differs")
                        metrics["external_light_macro_f1"] = outside["light_macro_f1"]
                    n = evaluated["final_test_images"]
                    eval_hash = evaluated["identity"]["model_sha256"]
                    mismatches = {}
                if n != 1074 or eval_hash != meta["sha256"] or mismatches:
                    raise ValueError(f"bad evaluation identity n={n}, sha={eval_hash}, sources={mismatches}")
                old = previous.get((run, str(seed), precision))
                if old is None:
                    raise ValueError("not found in prior inventory")
                row = {"branch": branch, "run": run, "seed": seed, "precision": precision,
                       "checkpoint_sha256": report["checkpoint_sha256"],
                       "tflite_sha256": meta["sha256"], "bytes": meta["bytes"],
                       "same_binary_as_previous": meta["sha256"] == old["tflite_sha256"],
                       "depth_drift_flag": meta.get("depth_drift_exceeds_reference"),
                       "depth_max_abs_vs_pytorch_m": meta.get("max_abs_vs_pytorch", {}).get("depth"),
                       "depth_image_p99_abs_vs_pytorch_m": meta.get("depth_max_image_p99_abs_vs_pytorch_m"),
                       "entrance_max_abs_vs_pytorch_m": meta.get("max_abs_vs_pytorch", {}).get("entrance_distance"),
                       "source_hash_mismatches": len(mismatches), "test_images": n}
                for metric in METRICS:
                    val = number(metrics.get(metric))
                    before = number(old.get(metric))
                    row[metric] = val
                    row[f"delta_prior_{metric}"] = val - before if val is not None and before is not None else None
                rows.append(row)
            except Exception as exc:
                errors.append({"branch": branch, "run": run, "seed": seed,
                               "precision": precision, "reason": str(exc), "model": str(model), "test": str(test)})
    fields = list(rows[0]) if rows else []
    with (HERE.parent / "model_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["branch"], row["run"], row["precision"])].append(row)
    means = []
    for (branch, run, precision), subset in sorted(grouped.items()):
        entry = {"branch": branch, "run": run, "precision": precision, "seeds": len(subset)}
        for metric in METRICS:
            values = [row[metric] for row in subset]
            entry[metric] = mean(values) if all(value is not None for value in values) else None
        means.append(entry)
    with (HERE.parent / "run_means.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(means[0]) if means else [])
        writer.writeheader()
        writer.writerows(means)
    summary = {"models_evaluated": len(rows), "expected": len(previous),
               "exact_same_binary": sum(row["same_binary_as_previous"] for row in rows),
               "depth_drift_flags": dict(Counter(row["precision"] for row in rows if row["depth_drift_flag"])),
               "source_hash_mismatches": sum(row["source_hash_mismatches"] for row in rows),
               "max_abs_metric_delta_prior": {metric: max((abs(row[f"delta_prior_{metric}"])
                   for row in rows if row[f"delta_prior_{metric}"] is not None), default=None) for metric in METRICS},
               "errors": errors}
    (HERE.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"} | {"error_count": len(errors)}, indent=2))
    return int(bool(errors) or len(rows) != len(previous))


if __name__ == "__main__":
    raise SystemExit(main())




