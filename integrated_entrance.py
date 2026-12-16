"""Train the integrated multitask model with one scalar entrance distance per slot."""
import argparse
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import torch

from aux_ablation import COMPARISON_METRICS, VARIANTS, teacher_manifest
from encoder_comparison import choose_conditions, workspace_paths
from entrance_distance import METRICS, MIN_PIXELS, RADIUS
from evaluate_v3 import evaluate_ckpt
import final_baseline as baseline
import integration_grid as grid
from integrated_multitask import evaluate_external
from integrated_multitask_v2 import Archive, read_archive
from model import MultiTaskNet
from signal_imvisible import ExternalSignalTraining, external_inputs


SCALAR_EXPERIMENT = "integrated_depth_entrance_regression_v1"
EXPERIMENT = "depth_entrance_dense_supervision_v1"
DENSE = replace(grid.rank_configurations("total", (1,))[0], decoder="lightweight")
SCALAR_SETTINGS = DENSE.settings()
OPTIONS = {key: value for key, value in SCALAR_SETTINGS["model_options"].items() if key != "depth_decoder"}
SCALAR_SETTINGS.update(model_options={**OPTIONS, "entrance_regression": True},
                       entrance_near_range=SCALAR_SETTINGS["near_depth_range"], near_depth_range=None)
SETTINGS = dict(SCALAR_SETTINGS, model_options={**SCALAR_SETTINGS["model_options"], "entrance_aux_dense": True,
                                               "depth_decoder": "lightweight"},
                entrance_aux_dense_weight=0.05)
LABEL = "regression-with-dense-supervision"
CONTROL_KEYS = ("main-only", "integrated-regression", "standalone-regression", "integrated-dense")
REPORT_KEYS = (
    *(key for key in COMPARISON_METRICS if "RMSE" not in key),
    "parameters", "direct_angle_mae_deg", "mean_iou",
    *(f"entrance_{band}_{name}" for band in ("all", "2-5m")
      for name in ("eligible", "count", "MAE_m", "RMSE_m", "P90_m")),
    *(f"external_{name}" for name in ("light_macro_f1", "light_acc",
      *(f"light_{label}_{metric}" for label in ("No-Light", "Red", "Green")
        for metric in ("precision", "recall", "f1")))),
)


def discover_controls(local, output, identity):
    condition = identity["condition"]
    slug = condition.replace("/", "_")
    reference_hash = identity["reference_lock_sha256"]
    expected = {key: identity[key] for key in ("dataset", "seeds", "epochs", "batch_size", "precision",
                "torch_version", "effective_csv_sha256", "depth_source", "kpt_order", "teacher_coverage_sha256")}
    controls = {
        "main-only": read_archive(local / "auxiliary_task_ablation_v1/main-only" / slug,
                                  condition, reference_hash, model_options=VARIANTS["main-only"], **expected),
    }
    protocol = output / "protocol.json"
    wanted = baseline.read_json(protocol)["controls"] if protocol.is_file() else CONTROL_KEYS
    scalar = local / SCALAR_EXPERIMENT / slug
    if "integrated-regression" in wanted and (scalar / "test_summary.json").is_file():
        manifest = scalar / "final_dataset.csv"
        saved = baseline.read_json(scalar / "protocol.json")
        lock = baseline.read_json(scalar / "selection_lock.json")
        matched = {**identity, **SCALAR_SETTINGS, "combination": dict(DENSE.record(), decoder="entrance-regression")}
        if (any(saved.get(key) != value for key, value in matched.items())
                or baseline.digest(manifest) != identity["effective_csv_sha256"]):
            raise ValueError("Integrated scalar control differs from the matched training protocol")
        controls["integrated-regression"] = Archive(
            scalar, manifest, SCALAR_SETTINGS["model_options"],
            baseline.checked_test_results(scalar, condition, lock), lock)
    standalone = local / "entrance_distance_regression_v1" / slug
    if "standalone-regression" in wanted and (standalone / "test_summary.json").is_file():
        opts = {**VARIANTS["main-only"], "entrance_regression": True}
        manifest = standalone / "final_dataset.csv"
        saved = baseline.read_json(standalone / "protocol.json")
        lock = baseline.read_json(standalone / "selection_lock.json")
        if (any(saved.get(k) != v for k, v in expected.items()) or saved["model_options"] != opts
                or saved["control_selection_sha256"] != baseline.digest(controls["main-only"].folder / "selection_lock.json")
                or baseline.digest(manifest) != expected["effective_csv_sha256"]):
            raise ValueError("Standalone regression protocol differs from the matched control")
        controls["standalone-regression"] = Archive(
            standalone, manifest, opts, baseline.checked_test_results(standalone, condition, lock), lock)
    dense_folder = local / grid.EXPERIMENT / "runs" / slug / grid.config_id(identity)
    if "integrated-dense" in wanted and (archive := grid.saved_result(dense_folder, identity)) is not None:
        controls["integrated-dense"] = archive
    if protocol.is_file() and set(wanted) != set(controls):
        raise ValueError("A control from the locked integrated experiment is unavailable")
    return controls


def control_paths(controls):
    paths, hashes, pools = {}, {}, {}
    primary = controls["main-only"]
    for seed in baseline.SEEDS:
        key = str(seed)
        epochs = {baseline.EPOCHS, primary.lock["selected"][key]["epoch"]}
        by_control = {}
        for label, archive in controls.items():
            chosen = archive.lock["selected"][key]
            saved = {}
            for epoch in sorted(epochs):
                path = (archive.folder / chosen["evaluation_weights"] if epoch == chosen["epoch"] else
                        archive.folder / f"seed_{seed}/epochs/epoch_{epoch:03d}.pt")
                if path.is_file():
                    saved[epoch] = path
            by_control[label] = saved
        pool = sorted(set.intersection(*(set(available) for available in by_control.values())))
        if baseline.EPOCHS not in pool:
            raise FileNotFoundError(f"Missing a matched final control checkpoint for seed {seed}")
        pools[key] = pool
        for label, saved in by_control.items():
            paths.setdefault(label, {})[key] = {str(epoch): saved[epoch] for epoch in pool}
            hashes.setdefault(label, {})[key] = {str(epoch): baseline.digest(saved[epoch]) for epoch in pool}
    return paths, hashes, pools


def evaluate(path, options, csv_path, coco, condition, split):
    source, order = condition.split("/")
    name = baseline.run_name(dict(baseline.BASE_CFG, depth_source=source, kpt_order=order))
    values = evaluate_ckpt(str(path), str(csv_path), str(coco), split=split, model_options=options,
                           checkpoint_name=name, common_entrance=True, named_angle=True,
                           final_breakdown=True, angle_length_breakdown=split == "test")
    if (values["n_samples"] != baseline.SPLIT_SIZES[split]
            or any(values.get(key) is None or not isfinite(values[key]) for key in METRICS)):
        raise ValueError(f"Incomplete {split} evaluation for {path}")
    if options.get("entrance_regression"):
        values["loss"] = "entrance-smooth-l1"
    return values


def control_validation(output, controls, paths, csv_path, coco, condition):
    file = output / "control_validation.json"
    if file.is_file():
        return baseline.read_json(file)
    values = {}
    for label, seeds in paths.items():
        values[label] = {
            seed: [{"epoch": int(epoch), **evaluate(path, controls[label].options, csv_path, coco, condition, "val")}
                   for epoch, path in saved.items()]
            for seed, saved in seeds.items()
        }
        print(f"Measured shared validation metrics: {label}", flush=True)
    baseline.write_json(file, values)
    return values


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(path)


def report(output, condition, rows):
    summary = {}
    for label in dict.fromkeys(row["control"] for row in rows):
        subset = [row for row in rows if row["control"] == label]
        scores = {}
        for key in REPORT_KEYS:
            pairs = [(row[f"control_{key}"], row[f"integrated_{key}"]) for row in subset
                     if row[f"delta_{key}"] is not None]
            if pairs:
                deltas = [after - before for before, after in pairs]
                scores[key] = dict(control=mean(before for before, _ in pairs),
                                   integrated=mean(after for _, after in pairs), paired_seeds=len(pairs),
                                   paired_delta_mean=mean(deltas), paired_delta_sd=stdev(deltas) if len(pairs) > 1 else None)
        summary[label] = scores
    first = summary["main-only"]
    baseline.write_json(output / "test_summary.json", dict(
        dataset_id=baseline.DATASET_ID, condition=condition, seeds=list(baseline.SEEDS),
        test_images=baseline.SPLIT_SIZES["test"], test_mean={key: row["integrated"] for key, row in first.items()},
    ))
    write_csv(output / "comparison.csv", rows)
    baseline.write_json(output / "comparison.json", dict(condition=condition, model=LABEL,
                        test_images=baseline.SPLIT_SIZES["test"], delta="integrated_minus_control", comparisons=summary))


def save_inference_weights(output, lock):
    """Save a checkpoint that loads into the original scalar inference model."""
    manifest = output / "inference_weights.json"
    if manifest.is_file():
        saved = baseline.read_json(manifest)
        if all(seed in saved["weights"] and saved["weights"][seed]["training_sha256"] == entry["sha256"]
               and (output / saved["weights"][seed]["weights"]).is_file()
               and baseline.digest(output / saved["weights"][seed]["weights"]) == saved["weights"][seed]["sha256"]
               for seed, entry in lock["selected"].items()):
            return
    opts = SCALAR_SETTINGS["model_options"]
    model = MultiTaskNet(encoder_name=DENSE.encoder, pretrained=False, **SETTINGS["model_options"])
    weights = {}
    for seed, entry in lock["selected"].items():
        source = output / entry["evaluation_weights"]
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        target = source.with_name(source.stem.removesuffix("_last") + "_inference.pt")
        baseline.save(target, model.inference_state_dict())
        weights[seed] = dict(epoch=entry["epoch"], weights=str(target.relative_to(output)),
                             sha256=baseline.digest(target), training_sha256=entry["sha256"])
    baseline.write_json(manifest, dict(encoder=DENSE.encoder, model_options=opts, weights=weights,
                                       parameters=model.inference_parameter_count()))


def finalize(output, controls, paths, pools, validation, runs, csv_path, coco, condition, test_images):
    reference = {key: mean(next(row[key] for row in rows if row["epoch"] == baseline.EPOCHS)
                           for rows in validation["main-only"].values()) for key in METRICS}
    if not all(isfinite(value) and value > 0 for value in reference.values()):
        raise ValueError("Invalid shared validation reference")
    lock = dict(reference_epoch=baseline.EPOCHS, reference_validation_mean=reference,
                eligible_epochs_by_seed=pools, metrics=list(METRICS), selected={})
    options = {**{label: entry.options for label, entry in controls.items()}, LABEL: SETTINGS["model_options"]}
    picked = {label: {} for label in options}
    for seed, (history, weights, name) in runs.items():
        key = str(seed)
        pool = pools[key]
        trial = [{"epoch": row["epoch"], **row["validation"]} for row in history if row["epoch"] in pool]
        if set(pool) != {row["epoch"] for row in trial}:
            raise ValueError(f"Candidate does not contain the common epochs for seed {seed}")
        for label in options:
            row = baseline.select(trial if label == LABEL else validation[label][key], reference, METRICS)
            epoch = row["epoch"]
            path = weights / f"epoch_{epoch:03d}.pt" if label == LABEL else paths[label][key][str(epoch)]
            record = dict(epoch=epoch, validation={metric: row[metric] for metric in METRICS},
                          relative_improvement_mean=baseline.score(row, reference, METRICS), sha256=baseline.digest(path))
            if label == LABEL:
                target = weights.parent / f"{name}_last.pt"
                if not target.is_file() or baseline.digest(target) != record["sha256"]:
                    temp = target.with_suffix(".tmp")
                    temp.write_bytes(path.read_bytes())
                    temp.replace(target)
                record.update(epoch_weights=str(path.relative_to(output)), evaluation_weights=str(target.relative_to(output)))
                path = target
                lock["selected"][key] = record
            picked[label][key] = {**record, "evaluation_weights": str(path)}
    lock["controls"] = {label: picked[label] for label in controls}
    lock_path = output / "selection_lock.json"
    if lock_path.is_file() and baseline.read_json(lock_path) != lock:
        raise ValueError("The validation selection differs from the locked selection")
    baseline.write_json(lock_path, lock)
    save_inference_weights(output, lock)
    results = {}
    for label, selections in picked.items():
        folder = output if label == LABEL else output / label
        folder.mkdir(exist_ok=True)
        evaluate_external(folder, {"selected": selections}, test_images, options[label])
        external = {int(row["seed"]): row for row in baseline.read_rows(folder / "external_test_results.csv")}
        rows = []
        for seed, entry in selections.items():
            metrics = evaluate(Path(entry["evaluation_weights"]), options[label], csv_path, coco, condition, "test")
            signal = {f"external_{key}": float(value) for key, value in external[int(seed)].items()
                      if f"external_{key}" in REPORT_KEYS and value != ""}
            rows.append(dict(seed=int(seed), selected_epoch=entry["epoch"], **metrics, **signal))
        write_csv(folder / "test_results.csv", rows)
        results[label] = rows
        print(f"Completed final and ImVisible tests: {label}", flush=True)
    rows = []
    for label, control in results.items():
        if label == LABEL:
            continue
        for before, after in zip(control, results[LABEL], strict=True):
            row = dict(control=label, seed=after["seed"], control_epoch=before["selected_epoch"],
                       integrated_epoch=after["selected_epoch"])
            if before["seed"] != after["seed"] or any(before[f"entrance_{band}_eligible"] != after[f"entrance_{band}_eligible"]
                                                       for band in ("all", "2-5m")):
                raise ValueError("The test comparisons do not use the same seed and entrance targets")
            for key in REPORT_KEYS:
                a, b = before.get(key), after.get(key)
                row.update({f"control_{key}": a, f"integrated_{key}": b,
                            f"delta_{key}": b - a if a is not None and b is not None and isfinite(a) and isfinite(b) else None})
            rows.append(row)
    report(output, condition, rows)


def run(local, rows, coco, dataset, condition, reference_hash, teacher_hash, external, verify):
    identity = grid.training_identity(DENSE, condition, dataset, reference_hash, teacher_hash, external[2],
                                      sha256(baseline.csv_data(rows)).hexdigest())
    output = local / EXPERIMENT / condition.replace("/", "_")
    controls = discover_controls(local, output, identity)
    paths, hashes, pools = control_paths(controls)
    print(f"{condition}: saved controls {', '.join(controls)} | common epochs {pools} | output {output}", flush=True)
    if verify:
        return
    output.mkdir(parents=True, exist_ok=True)
    train_images, test_images, _ = external
    with FileLock(str(output / "run.lock"), timeout=0):
        combination = dict(DENSE.record(), decoder="entrance-regression-dense-supervision")
        protocol = {**grid.schema_settings(identity), **SETTINGS, "combination": combination,
                    "controls": list(controls), "control_checkpoint_sha256": hashes, "eligible_epochs_by_seed": pools,
                    "entrance_radius": RADIUS, "entrance_minimum_pixels": MIN_PIXELS}
        csv_path = baseline.prepare_run(output, rows, dataset, extra_sources=("integrated_entrance.py",
                                        "integration_grid.py", "geometry_supervision.py", "signal_imvisible.py",
                                        "entrance_distance.py", "augmentation.py"), **protocol)
        if (output / "comparison.csv").is_file() and (output / "comparison.json").is_file():
            lock = baseline.read_json(output / "selection_lock.json")
            baseline.checked_test_results(output, condition, lock)
            save_inference_weights(output, lock)
            print(f"Completed comparison: {output / 'comparison.csv'}", flush=True)
            return
        val = control_validation(output, controls, paths, csv_path, coco, condition)
        steps = baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]
        source, order = condition.split("/")
        runs = {}
        for seed in baseline.SEEDS:
            signal = ExternalSignalTraining(train_images, steps, seed, version=identity["external_signal_version"])
            runs[seed] = baseline.train_seed(seed, csv_path, coco, output_root=output, depth_source=source,
                                             kpt_order=order, external_signal=signal, metric_keys=METRICS, **SETTINGS)
        finalize(output, controls, paths, pools, val, runs, csv_path, coco, condition, test_images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Default: gt/raw")
    parser.add_argument("--verify", action="store_true", help="Verify data and saved controls without training")
    args = parser.parse_args()
    conditions = choose_conditions(parser, args.condition or ["gt/raw"])
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local, data = workspace_paths(args)
    rows, coco, dataset = baseline.final_inputs(data)
    _, _, ref_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    external = external_inputs(data, rows)
    pseudodata = teacher_manifest(rows, grid=local / baseline.GRID.name) if any(
        condition.startswith("pseudo/") for condition in conditions) else None
    for condition in conditions:
        train_rows, teacher_hash = pseudodata if condition.startswith("pseudo/") else (rows, None)
        run(local, train_rows, coco, dataset, condition, ref_hash, teacher_hash, external, args.verify)


if __name__ == "__main__":
    main()
