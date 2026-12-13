"""Enumerate matched integration trials and share results across ranking policies."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

from filelock import FileLock
import torch

from aux_ablation import teacher_manifest
from depth_near_range import NEAR_RANGE
from encoder_comparison import choose_conditions, workspace_paths
import final_baseline as baseline
from integrated_multitask import evaluate_external
from integrated_multitask_v2 import Archive, read_archive
from signal_imvisible import EXTERNAL_PER_CLASS, EXTERNAL_WEIGHT, ExternalSignalTraining, external_inputs


EXPERIMENT = "integrated_search"
RANKS = {
    "auxiliary": ("bbox-only", "bbox-height", "main-only"),
    "augmentation": ("none", "photometric", "photometric-flip"),
    "signal": ("imvisible-v2", "none", "imvisible-v1"),
    "angle": ("four-point-direct", "midpoint-direct", "grid-direct"),
    "depth": ("near-2x", "entrance", "uniform"),
    "encoder": ("efficientnet_b0", "mobileone_s0", "tf_efficientnet_lite0"),
    "decoder": ("standard", "lightweight"),
    "schedule": ("joint", "depth-first"),
}
TASK_ANGLE = ("four-point-direct", "grid-direct", "midpoint-direct")
V3_CHOICES = tuple(values[0] for values in RANKS.values())
V2_ANGLE_ARCHIVES = {
    "four-point-direct": ("angle_four_point_main_only_v2", "four-point-direct", "four-point-angle"),
    "midpoint-direct": ("angle_native_geometry_main_only_v2", "midpoint-derived-direct", "midpoint-angle"),
    "grid-direct": ("angle_spatial_grid_main_only_v2", "grid-direct", "four-point-angle"),
}
ENTRANCE = {"radius": 4, "min_pixels": 10, "beta": 0.5, "weight": 1.0}
LABELS = ("No-Light", "Red", "Green")


@dataclass(frozen=True)
class Configuration:
    auxiliary: str
    augmentation: str
    signal: str
    angle: str
    depth: str
    encoder: str
    decoder: str
    schedule: str

    def settings(self):
        options = dict(predict_bbox=self.auxiliary != "main-only",
                       predict_height=self.auxiliary == "bbox-height",
                       depth_decoder=self.decoder, direct_angle=True)
        weights = {"angle": 0.1, "direct_angle": 1.0}
        if self.angle == "midpoint-direct":
            options["midpoint_output"] = True
            weights["midpoint"] = baseline.BASE_CFG["w_kpt"]
        if self.angle == "grid-direct":
            options["keypoint_grid"] = True
        return dict(
            model_options=options, geometry_weights=weights, encoder_name=self.encoder,
            augmentation_profile=None if self.augmentation == "none" else self.augmentation,
            near_depth_range=list(NEAR_RANGE) if self.depth == "near-2x" else None,
            entrance_depth_settings=ENTRANCE if self.depth == "entrance" else None,
            detection_start_epoch=0 if self.schedule == "joint" else 5, external_signal_start_epoch=5,
            named_angle=True,
        )

    def record(self):
        return {field: getattr(self, field) for field in RANKS}


def combinations(strategy, top):
    levels = dict(RANKS)
    if strategy == "task":
        levels["angle"] = TASK_ANGLE
    return [Configuration(*choices) for choices in product(*(rank[:top] for rank in levels.values()))]


def training_identity(config, condition, dataset, reference_hash, teacher_hash, external_id, manifest_hash):
    version = {"none": 0, "imvisible-v1": 1, "imvisible-v2": 2}[config.signal]
    per_class = ({}, {"Red": 8, "Green": 8}, EXTERNAL_PER_CLASS)[version]
    source, order = condition.split("/")
    return dict(
        combination=config.record(), condition=condition, dataset=dataset,
        reference_lock_sha256=reference_hash, effective_csv_sha256=manifest_hash,
        teacher_coverage_sha256=teacher_hash, external=external_id, external_per_class=per_class,
        external_weight=EXTERNAL_WEIGHT if version else 0.0, external_signal_version=version,
        depth_source=source, kpt_order=order, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
        precision="FP32", batch_size=baseline.BASE_CFG["batch_size"], torch_version=str(torch.__version__),
        **config.settings(),
    )


def config_id(identity):
    return sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def schema_settings(identity):
    fields = ("dataset", "seeds", "epochs", "batch_size", "precision", "torch_version", "effective_csv_sha256")
    return {key: value for key, value in identity.items() if key not in fields}


def archive_for(local, config, identity):
    """Recognize complete earlier trials with the same model and training treatment."""
    if identity["kpt_order"] != "raw":
        return None
    study = local / EXPERIMENT
    slug = identity["condition"].replace("/", "_")
    if config == Configuration(*V3_CHOICES):
        folder = study / "archives/integrated_multitask_v3" / slug / "integrated-v3"
        if not folder.is_dir():
            folder = local / "integrated_multitask_v3" / slug / "integrated-v3"
        fields = (
            "model_options", "geometry_weights", "near_depth_range", "detection_start_epoch",
            "external_signal_start_epoch", "external", "external_per_class", "external_weight",
        )
        variant = {key: identity[key] for key in fields}
    elif (config.auxiliary, config.augmentation, config.signal, config.depth, config.encoder, config.decoder,
          config.schedule) == ("main-only", "none", "none", "uniform", "efficientnet_b0", "standard", "depth-first"):
        experiment, profile, geometry = V2_ANGLE_ARCHIVES[config.angle]
        folder = local / experiment / slug / profile
        options = {"predict_bbox": False, "predict_height": False}
        if config.angle == "grid-direct":
            options["keypoint_grid"] = True
        geometry_weights = {"point_angle": 0.1, "direct_angle": 1.0}
        if config.angle == "midpoint-direct":
            geometry_weights["midpoint"] = baseline.BASE_CFG["w_kpt"]
        variant = dict(model_options=options, geometry_representation=geometry, geometry_weights=geometry_weights,
                       named_angle=True)
    else:
        return None

    if not (folder / "test_summary.json").is_file():
        return None
    common = ("dataset", "seeds", "epochs", "batch_size", "precision", "torch_version", "effective_csv_sha256",
              "teacher_coverage_sha256", "reference_lock_sha256", "depth_source", "kpt_order")
    expected = {key: identity[key] for key in common}
    archive = read_archive(folder, identity["condition"], identity["reference_lock_sha256"], **expected, **variant)
    archive_settings = config.settings()
    fields = ("encoder_name", "augmentation_profile", "near_depth_range", "entrance_depth_settings",
              "detection_start_epoch")
    for seed in baseline.SEEDS:
        files = tuple((folder / f"seed_{seed}").glob("*_config.json"))
        if len(files) != 1:
            raise ValueError(f"Archived training configuration is missing or ambiguous: {folder}, seed {seed}")
        recorded = baseline.read_json(files[0])["config"]
        if (any(recorded.get(key) != archive_settings[key] for key in fields)
                or bool(recorded.get("external_signal")) != bool(identity["external_signal_version"])):
            raise ValueError(f"Archived training settings differ: {folder}, seed {seed}")
    return archive


def train_configuration(folder, config, identity, rows, coco, reference, external):
    train_images, test_images, _ = external
    csv_path = baseline.prepare_run(
        folder, rows, identity["dataset"], extra_sources=("integration_grid.py", "geometry_supervision.py",
        "signal_imvisible.py", "entrance_depth.py", "augmentation.py"), **schema_settings(identity),
    )
    lock_path = folder / "selection_lock.json"
    if not (folder / "test_summary.json").is_file():
        runs = {}
        steps = baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]
        for seed in baseline.SEEDS:
            version = identity["external_signal_version"]
            signal = ExternalSignalTraining(train_images, steps, seed, version=version) if version else None
            runs[seed] = baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=identity["depth_source"], kpt_order=identity["kpt_order"],
                                             external_signal=signal, **config.settings())
            del signal
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=identity["reference_lock_sha256"], model_options=identity["model_options"],
                          entrance_breakdown=True, angle_length_breakdown=True, named_angle=True)
    lock = baseline.read_json(lock_path)
    if lock.get("imported_reference_lock_sha256") != identity["reference_lock_sha256"]:
        raise ValueError(f"The stored selection used a different reference: {folder}")
    if identity["encoder_name"] != "efficientnet_b0":
        # Checkpoint names and the test evaluator carry the encoder name.
        for item in lock["selected"].values():
            if f"_{identity['encoder_name']}_" not in item["evaluation_weights"]:
                raise ValueError(f"Unexpected encoder checkpoint: {folder}")
    scored = baseline.checked_test_results(folder, identity["condition"], lock)
    evaluate_external(folder, lock, test_images, {**identity["model_options"], "encoder_name": identity["encoder_name"]})
    return Archive(folder, csv_path, identity["model_options"], scored, lock)


def result_row(identifier, config, archive, reference, *, reused):
    metrics = (*baseline.METRICS, "direct_angle_mae_deg", "point_angle_nonshort_mae_deg", "RMSE", "mean_iou",
               "entrance_2-5m_predicted_position_mae_m",
               *(f"light_{label}_{name}" for label in LABELS for name in ("precision", "recall", "f1")))
    rows = archive.results
    test_mean = {key: mean(float(r[key]) for r in rows) for key in metrics if all(r.get(key) not in ("", None) for r in rows)}
    selected = archive.lock["selected"]
    scores = [item["relative_improvement_mean"] for item in selected.values()]
    outside = archive.folder / "external_test_results.csv"
    external_f1 = None
    if outside.is_file():
        values = baseline.read_rows(outside)
        if len(values) == len(baseline.SEEDS) and all(v.get("light_macro_f1") for v in values):
            external_f1 = mean(float(v["light_macro_f1"]) for v in values)
    return dict(config_id=identifier, **config.record(), archived=reused,
                result_path=str(archive.folder), validation_score=mean(scores),
                test_score=baseline.score(test_mean, reference), external_light_macro_f1=external_f1,
                selected_epochs=" ".join(str(selected[str(seed)]["epoch"]) for seed in baseline.SEEDS), **test_mean)


def write_table(path, rows):
    """Write a rectangular table atomically, including metrics absent from old archives."""
    columns = tuple(dict.fromkeys(key for row in rows for key in row))
    rectangular = [{key: row.get(key) for key in columns} for row in rows]
    temp = path.with_suffix(".tmp")
    temp.write_bytes(baseline.csv_data(rectangular))
    temp.replace(path)


def saved_result(folder, identity):
    if (folder / "test_summary.json").is_file() and (folder / "external_test_results.csv").is_file():
        expected = dict(identity)
        expected.pop("reference_lock_sha256")
        expected.pop("condition")
        return read_archive(folder, identity["condition"], identity["reference_lock_sha256"], **expected)
    return None


def run_grid(args, configs, condition, rows, coco, dataset, reference, reference_hash, teacher_hash, external, local):
    root = local / EXPERIMENT
    slug = condition.replace("/", "_")
    catalogue = root / args.strategy / f"top_{args.top}" / slug
    manifest_hash = sha256(baseline.csv_data(rows)).hexdigest()
    items = []
    for config in configs:
        identity = training_identity(config, condition, dataset, reference_hash, teacher_hash, external[2], manifest_hash)
        identifier = config_id(identity)
        items.append((identifier, config, identity))
    selected = [item for item in items if not args.config or item[0] in args.config]
    if args.config and set(args.config) != {item[0] for item in selected}:
        raise ValueError(f"Configuration IDs must exist in the plan for {condition}")
    archive = {name: archive_for(local, config, info) for name, config, info in items}
    paths = {name: root / "runs" / slug / name for name, _, _ in items}
    saved = {name: saved_result(paths[name], info) for name, _, info in items if archive[name] is None}
    finished = sum(archive[k] is not None or saved.get(k) is not None for k, _, _ in selected)
    print(json.dumps(dict(strategy=args.strategy, top=args.top, condition=condition, configurations=len(selected),
                          archived_reuse=sum(archive[k] is not None for k, _, _ in selected), finished=finished,
                          new_configurations=len(selected) - finished, seeds=baseline.SEEDS, epochs=baseline.EPOCHS,
                          new_seed_runs_upper_bound=(len(selected) - finished) * len(baseline.SEEDS),
                          cuda_available=torch.cuda.is_available(), report=str(catalogue)), ensure_ascii=False), flush=True)
    if args.verify:
        return
    catalogue.mkdir(parents=True, exist_ok=True)
    with FileLock(str(catalogue / "run.lock"), timeout=0):
        write_table(catalogue / "plan.csv", [
            dict(config_id=name, **config.record(), result_path=str(archive[name].folder if archive[name] else paths[name]))
            for name, config, _ in items
        ])
        if args.plan:
            return
        results = {}
        for name, config, _ in items:
            stored = archive[name] or saved.get(name)
            if stored is not None:
                results[name] = result_row(name, config, stored, reference, reused=archive[name] is not None)

        def report():
            if results:
                write_table(catalogue / "comparison.csv", sorted(results.values(), key=lambda r: -r["validation_score"]))

        report()
        for n, (name, config, info) in enumerate(selected, 1):
            if name in results:
                print(f"[{n}/{len(selected)}] Reusing {condition} {name}", flush=True)
                continue
            folder = paths[name]
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(str(folder / "run.lock")):
                stored = saved_result(folder, info)
                if stored is None:
                    print(f"[{n}/{len(selected)}] Training {condition} {name} {config.record()}", flush=True)
                    stored = train_configuration(folder, config, info, rows, coco, reference, external)
            results[name] = result_row(name, config, stored, reference, reused=False)
            report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=("total", "task"), help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--top", type=int, choices=(2, 3), default=2)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Training supervision (default: gt/raw)")
    parser.add_argument("--config", nargs="+", help="Run only the listed configuration IDs from the plan")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify and count without writing files or training")
    mode.add_argument("--plan", action="store_true", help="Write plan.csv without training")
    args = parser.parse_args()
    if args.plan and args.config:
        parser.error("--plan lists every configuration. Omit --config.")
    conditions = choose_conditions(parser, args.condition or ["gt/raw"])
    if args.config and len(conditions) != 1:
        parser.error("Select exactly one condition with --config")
    if not (args.verify or args.plan) and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local, data = workspace_paths(args)
    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    external = external_inputs(data, rows)
    pseudodata = teacher_manifest(rows, grid=local / baseline.GRID.name) if any(c.startswith("pseudo/") for c in conditions) else None
    configs = combinations(args.strategy, args.top)
    for condition in conditions:
        run_rows, teacher_hash = pseudodata if condition.startswith("pseudo/") else (rows, None)
        run_grid(args, configs, condition, run_rows, coco, dataset, reference, reference_hash, teacher_hash, external, local)


if __name__ == "__main__":
    main()
