"""Integrated candidate E: candidate color processing on top of D."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from filelock import FileLock
import torch

from aux_ablation import teacher_manifest
from encoder_comparison import choose_conditions, workspace_paths
import final_baseline as baseline
import integration_grid as grid
from signal_imvisible import external_inputs
from color_processing import PROFILES

STUDY = "integrated_color_processing_v1"
CONTROL = grid.rank_configurations("total", (1,))[0]
MODEL = replace(CONTROL, decoder="lightweight")
HARD_NEGATIVE = {"hard_negative_fraction": 0.25, "hard_negative_weight": 0.5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Default: gt/raw")
    parser.add_argument("--color-profile", required=True, choices=PROFILES,
                        help="One of the six isolated color candidates")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Inspect without training or writes")
    mode.add_argument("--plan", action="store_true", help="Write the planned configuration")
    args = parser.parse_args()
    conditions = choose_conditions(parser, args.condition or ["gt/raw"])
    if not (args.verify or args.plan) and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local, data = workspace_paths(args)
    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    external = external_inputs(data, rows)
    pseudo = teacher_manifest(rows, grid=local / baseline.GRID.name) if any(
        condition.startswith("pseudo/") for condition in conditions) else None
    for condition in conditions:
        run_rows, teacher_hash = pseudo if condition.startswith("pseudo/") else (rows, None)
        manifest_hash = sha256(baseline.csv_data(run_rows)).hexdigest()
        identity = grid.training_identity(
            MODEL, condition, dataset, reference_hash, teacher_hash, external[2], manifest_hash)
        identity.update(study=STUDY, training_options=HARD_NEGATIVE, color_profile=args.color_profile)
        name = grid.config_id(identity)
        output = local / STUDY / condition.replace("/", "_") / name
        saved = grid.saved_result(output, identity)
        print(json.dumps({"condition": condition, "configuration": name,
                          "saved": saved is not None, "path": str(output),
                          "seeds": baseline.SEEDS, "epochs": baseline.EPOCHS,
                          "batch": baseline.BASE_CFG["batch_size"],
                          "model": MODEL.record(), "hard_negative": HARD_NEGATIVE,
                          "color_profile": args.color_profile},
                         ensure_ascii=False), flush=True)
        if args.verify:
            continue
        output.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output / "run.lock"), timeout=0):
            baseline.write_json(output / "plan.json", identity)
            if args.plan:
                continue
            if saved is None:
                saved = grid.train_configuration(
                    output, MODEL, identity, run_rows, coco, reference, external)
            result = grid.result_row(name, MODEL, saved, reference, reused=False)
            baseline.write_json(output / "comparison.json", result)


if __name__ == "__main__":
    main()

