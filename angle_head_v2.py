"""Train matched four-point, midpoint and spatial-grid head comparisons."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from filelock import FileLock
import torch

import angle_four_point as four
from evaluate_v3 import evaluate_ckpt
import final_baseline as baseline
from model import MultiTaskNet


@dataclass(frozen=True)
class Head:
    representation: str
    weights: dict
    grid: bool = False

    def options(self):
        return {**four.MODEL_OPTIONS, **({"keypoint_grid": True} if self.grid else {})}

    def settings(self):
        return dict(geometry_representation=self.representation, geometry_weights=self.weights,
                    model_options=self.options(), named_angle=True)


POINT_ANGLE = {"point_angle": 0.1}
DIRECT_ANGLE = {"direct_angle": 1.0}
MIDPOINT = {"midpoint": baseline.BASE_CFG["w_kpt"], **POINT_ANGLE}
FAMILIES = {
    "four-point": {"four-point-direct": Head("four-point-angle", {**POINT_ANGLE, **DIRECT_ANGLE})},
    "native-geometry": {
        "midpoint-derived": Head("midpoint", MIDPOINT),
        "midpoint-derived-direct": Head("midpoint-angle", {**MIDPOINT, **DIRECT_ANGLE}),
    },
    "spatial-grid": {
        "grid-angle": Head("four-point", POINT_ANGLE, grid=True),
        "grid-direct": Head("four-point-angle", {**POINT_ANGLE, **DIRECT_ANGLE}, grid=True),
    },
}
STUDIES = {
    "four-point": "angle_four_point_main_only_v2",
    "native-geometry": "angle_native_geometry_main_only_v2",
    "spatial-grid": "angle_spatial_grid_main_only_v2",
}
FOUR_ANGLE = "four-point-v1-angle-loss"
LEGACY = {
    "four-point-v1-midpoint-loss": ("angle_four_point_main_only_v1", "midpoint"),
    FOUR_ANGLE: ("angle_four_point_main_only_v1", "angle"),
    "four-point-v1-midpoint-angle-loss": ("angle_four_point_main_only_v1", "midpoint-angle"),
    "native-v1-midpoint": ("angle_native_geometry_main_only_v1", "midpoint"),
    "native-v1-direct": ("angle_native_geometry_main_only_v1", "angle"),
    "native-v1-midpoint-direct": ("angle_native_geometry_main_only_v1", "midpoint-angle"),
    "spatial-grid-v1": ("angle_spatial_grid_main_only_v1", "spatial-grid"),
}
METRICS = (*four.METRICS, "direct_angle_mae_deg", "direct_angle_count",
           "direct_angle_nonshort_mae_deg", "direct_angle_invalid_predictions",
           *(f"direct_angle_{label}_{metric}" for label, _, _ in four.ANGLE_LENGTH_BANDS
             for metric in ("count", "invalid_predictions", "mae_deg", "p90_deg")))


@dataclass
class Archive:
    folder: Path
    protocol: dict
    lock: dict
    rows: list

    def describe(self):
        changed_order = self.rows[0]["kpt_order"] == "canonical" and self.legacy_four_points()
        return {"path": str(self.folder), "selection_sha256": baseline.digest(self.folder / "selection_lock.json"),
                "test_sha256": baseline.digest(self.folder / "test_results.csv"),
                "test_metrics": "remeasured named angles" if changed_order else "saved",
                "selection": "legacy canonical validation score" if changed_order else "stored validation score"}

    def legacy_four_points(self):
        return (self.protocol.get("geometry_representation", "four-point") == "four-point"
                and not self.protocol.get("named_angle"))


def read_archive(folder, condition, expected, reference_hash, settings=None):
    protocol = baseline.read_json(folder / "protocol.json")
    lock = baseline.read_json(folder / "selection_lock.json")
    if (any(protocol.get(key) != value for key, value in {**expected, **(settings or {})}.items())
            or baseline.digest(folder / "final_dataset.csv") != protocol["effective_csv_sha256"]
            or lock["imported_reference_lock_sha256"] != reference_hash):
        raise ValueError(f"Comparison protocol or dataset differs: {folder}")
    return Archive(folder, protocol, lock, baseline.checked_test_results(folder, condition, lock))


def archives_for(local, family, condition, main_control, reference_hash):
    main_folder, main_rows = main_control
    main_protocol = baseline.read_json(main_folder / "protocol.json")
    shared = {key: main_protocol.get(key) for key in (
        "dataset", "seeds", "epochs", "precision", "batch_size", "torch_version", "effective_csv_sha256",
        "depth_source", "kpt_order", "teacher_coverage_sha256", "reference_lock_sha256",
    )}
    archives = {four.CONTROL: Archive(main_folder, main_protocol,
                                      baseline.read_json(main_folder / "selection_lock.json"), main_rows)}
    slug = condition.replace("/", "_")
    for name, (study, profile) in LEGACY.items():
        folder = local / study / slug / profile
        if (folder / "test_summary.json").is_file():
            options = {**four.MODEL_OPTIONS, **({"keypoint_grid": True} if name == "spatial-grid-v1" else {})}
            archives[name] = read_archive(folder, condition, shared, reference_hash,
                                          {"model_options": options})
    for other, profiles in FAMILIES.items():
        if other == family:
            continue
        for name, head in profiles.items():
            folder = local / STUDIES[other] / slug / name
            if (folder / "test_summary.json").is_file():
                archives[name] = read_archive(folder, condition, shared, reference_hash, head.settings())
    return archives


def comparison_rows(archive, condition, coco, cache):
    if not condition.endswith("/canonical") or not archive.legacy_four_points():
        return archive.rows
    identity = {**archive.describe(), "evaluator_sha256": baseline.digest(baseline.ROOT / "evaluate_v3.py"),
                "geometry_sha256": baseline.digest(baseline.ROOT / "geometry_supervision.py")}
    if cache.is_file():
        previous = baseline.read_json(cache)
        if previous["identity"] == identity:
            return previous["rows"]
    records = []
    for row in archive.rows:
        weight = archive.folder / archive.lock["selected"][row["seed"]]["evaluation_weights"]
        scored = evaluate_ckpt(str(weight), str(archive.folder / "final_dataset.csv"), str(coco),
                               final_breakdown=True, geometry_breakdown=True, named_angle=True)
        records.append({**row, **{key: value for key, value in scored.items()
                                  if key.startswith(("point_angle_", "angle_", "midpoint_", "end_midpoint_", "start_midpoint_"))}})
    cache.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_json(cache, {"identity": identity, "rows": records})
    return records


def run_condition(output, condition, family, profiles, rows, coco, dataset, reference, reference_hash,
                  teacher_hash, archives):
    source, order = condition.split("/")
    results = {}
    for profile, head in FAMILIES[family].items():
        folder = output / profile
        completed = (folder / "test_summary.json").is_file()
        if not completed and profile not in profiles:
            continue
        settings = head.settings()
        csv_path = baseline.prepare_run(
            folder, rows, dataset, extra_sources=("angle_head_v2.py", "geometry_supervision.py"),
            depth_source=source, kpt_order=order, teacher_coverage_sha256=teacher_hash,
            reference_lock_sha256=reference_hash, **settings,
        )
        if completed:
            print(f"Reusing {condition} | {profile}", flush=True)
        else:
            print(f"Training {condition} | {profile}", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=source, kpt_order=order, **settings)
                    for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, geometry_breakdown=True,
                              geometry_representation=head.representation, named_angle=True)
        lock = baseline.read_json(folder / "selection_lock.json")
        if lock.get("imported_reference_lock_sha256") != reference_hash:
            raise ValueError(f"Selection used a different validation reference: {folder}")
        results[profile] = baseline.checked_test_results(folder, condition, lock)

    comparisons = {name: comparison_rows(archive, condition, coco, output / "archives" / f"{name}.json")
                   for name, archive in archives.items()}
    baseline.write_json(output / "archives.json", {name: archive.describe() for name, archive in archives.items()})
    four.report_comparison(output, condition, {**comparisons, **results}, reference_hash, metrics=METRICS,
                           control_profile=FOUR_ANGLE if FOUR_ANGLE in comparisons else four.CONTROL)
    pairs = {
        "midpoint-direct": ("midpoint-derived", "midpoint-derived-direct"),
        "grid-direct": ("grid-angle", "grid-direct"),
        "grid-features": ("four-point-direct", "grid-direct"),
    }
    groups = {**comparisons, **results}
    for label, (control, treatment) in pairs.items():
        if control in groups and treatment in groups and {control, treatment}.intersection(results):
            path = output / "effects" / label
            path.mkdir(parents=True, exist_ok=True)
            four.report_comparison(path, condition, {k: groups[k] for k in (control, treatment)}, reference_hash,
                                   metrics=METRICS, control_profile=control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES, help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"))
    parser.add_argument("--profile", nargs="+", action="extend")
    parser.add_argument("--verify", action="store_true", help="Verify the data, comparison arms and output shapes")
    args = parser.parse_args()
    family = args.family
    heads = FAMILIES[family]
    if unknown := set(args.profile or ()) - {*heads, "all"}:
        parser.error(f"Unknown profiles: {', '.join(sorted(unknown))}. Choose from: {', '.join(heads)}")
    profiles = four.selected(heads, args.profile, parser, "--profile")
    conditions = four.selected(baseline.CONDITIONS, args.condition, parser, "--condition")
    workspace = args.workspace.resolve()
    local = workspace / ".local"
    data = workspace / "data"
    data = (args.data_root or (data if data.is_dir() else workspace.parent / "SparseCompletion_data")).resolve()
    rows, coco, dataset = baseline.final_inputs(data)
    controls, reference, reference_hash, teachers, teacher_hash = four.checked_controls(
        rows, dataset, conditions, local=local,
    )
    archives = {condition: archives_for(local, family, condition, controls[condition], reference_hash)
                for condition in conditions}
    root = local / STUDIES[family]
    if args.verify:
        details = {}
        for name in profiles:
            head = heads[name]
            model = MultiTaskNet(pretrained=False, geometry_representation=head.representation, **head.options()).eval()
            with torch.inference_mode():
                outputs = model(torch.zeros(1, 3, 64, 32))
            details[name] = {**head.settings(), "outputs": {key: list(value.shape) for key, value in outputs.items()},
                             "parameters": sum(parameter.numel() for parameter in model.parameters())}
        print(json.dumps(dict(conditions=conditions, profiles=details, seeds=baseline.SEEDS, epochs=baseline.EPOCHS,
                              precision="FP32", batch_size=baseline.BASE_CFG["batch_size"], output=str(root),
                              new_runs_if_untrained=len(conditions) * len(profiles) * len(baseline.SEEDS),
                              comparisons={k: list(v) for k, v in archives.items()},
                              cuda_available=torch.cuda.is_available()), indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock"), timeout=0):
        for condition in conditions:
            pseudo = condition.startswith("pseudo/")
            run_condition(root / condition.replace("/", "_"), condition, family, profiles,
                          teachers if pseudo else rows, coco, dataset, reference, reference_hash,
                          teacher_hash if pseudo else None, archives[condition])


if __name__ == "__main__":
    main()
