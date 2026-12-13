"""Select same-ranked signal, angle and depth candidates for integrated V2."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import torch

from aux_ablation import teacher_manifest
from encoder_comparison import choose_conditions, workspace_paths
import final_baseline as baseline
import integration_grid as grid
from signal_imvisible import external_inputs


TASK_FACTORS = {"signal", "angle", "depth"}


def task_rank_configurations(ranks):
    levels = {**grid.RANKS, "angle": grid.TASK_ANGLE}
    return [
        grid.Configuration(**{factor: choices[rank - 1 if factor in TASK_FACTORS else 0]
                              for factor, choices in levels.items()})
        for rank in sorted(set(ranks))
    ]


def main():
    if "--task-rank" not in sys.argv[1:]:
        sys.argv.insert(1, "task")
        grid.main()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--task-rank", nargs="+", action="extend", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Training supervision (default: gt/raw)")
    parser.add_argument("--verify", action="store_true", help="Verify and count without writing files or training")
    args = parser.parse_args()
    conditions = choose_conditions(parser, args.condition or ["gt/raw"])
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    local, data = workspace_paths(args)
    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    external = external_inputs(data, rows)
    pseudodata = teacher_manifest(rows, grid=local / baseline.GRID.name) if any(c.startswith("pseudo/") for c in conditions) else None

    # Use the same catalogue, configuration IDs and checkpoint protocol as a manual --config selection.
    args.strategy, args.top, args.plan = "task", 3, False
    selected = task_rank_configurations(args.task_rank)
    all_configs = grid.combinations(args.strategy, args.top)
    for condition in conditions:
        run_rows, teacher_hash = pseudodata if condition.startswith("pseudo/") else (rows, None)
        manifest_hash = sha256(baseline.csv_data(run_rows)).hexdigest()
        args.config = [
            grid.config_id(grid.training_identity(config, condition, dataset, reference_hash, teacher_hash,
                                                  external[2], manifest_hash))
            for config in selected
        ]
        grid.run_grid(args, all_configs, condition, run_rows, coco, dataset, reference, reference_hash,
                      teacher_hash, external, local)


if __name__ == "__main__":
    main()
