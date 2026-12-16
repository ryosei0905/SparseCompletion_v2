"""Compare encoder and decoder changes to the shared integrated V3/V4 winner."""
import argparse
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from aux_ablation import teacher_manifest
from encoder_comparison import choose_conditions, workspace_paths
import final_baseline as baseline
import integration_grid as grid
from signal_imvisible import external_inputs


BRANCH = "2026-12-15-integrated-mobile-comparison-v1"
STUDY = "encoder_decoder"
CONTROL = grid.rank_configurations("total", (1,))[0]
PROFILES = {
    "baseline": CONTROL,
    "encoder": replace(CONTROL, encoder="mobileone_s0"),
    "decoder": replace(CONTROL, decoder="lightweight"),
    "encoder-decoder": replace(CONTROL, encoder="mobileone_s0", decoder="lightweight"),
}
STAGE_PROFILES = {"decoder": PROFILES["decoder"], "decoder-three-stage": replace(CONTROL, decoder="lightweight-three-stage")}
STAGE_STUDY = "decoder_stages"
STAGE_BRANCH = "2026-12-17-depth-decoder-three-stage-v1"


def evaluate_exports(local, data, condition, candidates, export_only, *, study=STUDY, branch=BRANCH):
    """Keep the TFLite CPU runtime separate from the training environment."""
    python = Path(os.environ.get("SPARSECOMPLETION_CONVERTER", Path.home() /
                  "anaconda3/envs/sparsecompletion-v5-convert/python.exe")).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Set SPARSECOMPLETION_CONVERTER to the conversion Python: {python}")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(python.parent), str(python.parent / "Library/bin"),
                                  str(python.parent / "Scripts"), env.get("PATH", "")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    slug = condition.replace("/", "_")
    catalogue = local / grid.EXPERIMENT / "mobile" / study / slug
    output = catalogue / "tflite"
    output.mkdir(parents=True, exist_ok=True)
    manifest = local / grid.EXPERIMENT / "runs" / slug / candidates[0] / "final_dataset.csv"
    with FileLock(str(catalogue.parent.parent / "tflite.lock"), timeout=0):
        subprocess.run([
            str(python), "-u", str(baseline.ROOT / "export_branch_tflite.py"),
            "--local", str(local), "--output", str(output), "--branch", branch,
            "--condition", condition, "--profile", *candidates, "--manifest", str(manifest),
        ], cwd=baseline.ROOT, env=env, check=True)
        if not export_only:
            subprocess.run([
                str(python), "-u", str(baseline.ROOT / "evaluate_branch_tflite.py"),
                "--local", str(local), "--data-root", str(data), "--condition", condition,
                "--exports", str(output), "--output", str(catalogue / "tflite_test"),
                "--cache", str(local / grid.EXPERIMENT / "mobile" / ".test_cache"),
                "--workers", "1", "--threads", "4", "--benchmark",
            ], cwd=baseline.ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path, help="Shared final data directory")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Default: gt/raw")
    parser.add_argument("--profile", nargs="+", action="extend", choices=(*PROFILES, "decoder-three-stage", "all"),
                        help="Architectures to run (default: all profiles in the study)")
    parser.add_argument("--compare-decoder-stages", action="store_true", help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Verify the inputs and count available runs")
    modes.add_argument("--plan", action="store_true", help="Write the selected configurations without training")
    modes.add_argument("--tflite", action="store_true", help="Export and evaluate trained checkpoints")
    parser.add_argument("--export-only", action="store_true", help="With --tflite, stop after conversion")
    args = parser.parse_args()
    if args.export_only and not args.tflite:
        parser.error("--export-only requires --tflite")
    if args.profile and "all" in args.profile and args.profile != ["all"]:
        parser.error("Use --profile all on its own or list individual profiles")
    conditions = choose_conditions(parser, args.condition or ["gt/raw"])
    profiles = STAGE_PROFILES if args.compare_decoder_stages else PROFILES
    selected = dict.fromkeys(args.profile) if args.profile and args.profile != ["all"] else profiles
    if any(name not in profiles for name in selected):
        parser.error("The selected profile is unavailable in this study")
    if not (args.verify or args.plan or args.tflite) and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local, data = workspace_paths(args)
    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    external = external_inputs(data, rows)
    pseudodata = teacher_manifest(rows, grid=local / baseline.GRID.name) if any(
        c.startswith("pseudo/") for c in conditions) else None
    args.strategy, args.study, args.config = "mobile", STAGE_STUDY if args.compare_decoder_stages else STUDY, None
    for condition in conditions:
        run_rows, teacher_hash = pseudodata if condition.startswith("pseudo/") else (rows, None)
        manifest_hash = sha256(baseline.csv_data(run_rows)).hexdigest()
        slug = condition.replace("/", "_")
        candidates = {}
        for name in selected:
            identity = grid.training_identity(profiles[name], condition, dataset, reference_hash,
                                              teacher_hash, external[2], manifest_hash)
            identifier = grid.config_id(identity)
            folder = local / grid.EXPERIMENT / "runs" / slug / identifier
            candidates[identifier] = name
            saved = grid.saved_result(folder, identity)
            print(f"{condition} {name}: {identifier} ({'saved' if saved else 'training pending'})", flush=True)
            if args.tflite and not saved:
                raise SystemExit(f"Train {condition} {name} before export: {folder}")
        if args.tflite:
            export_branch = STAGE_BRANCH if args.compare_decoder_stages else BRANCH
            evaluate_exports(local, data, condition, tuple(candidates), args.export_only,
                             study=args.study, branch=export_branch)
        else:
            grid.run_grid(args, [profiles[name] for name in selected], condition, run_rows, coco, dataset,
                          reference, reference_hash, teacher_hash, external, local)


if __name__ == "__main__":
    main()
