"""Fresh, checkpoint-verified FP32/FP16 re-export and fixed-test re-evaluation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import export_branch_tflite as ex

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]
DATA = LOCAL.parent.parent / "SparseCompletion_data"
CACHE = LOCAL / "tflite_backfill_20261224" / "test_cache"
SPECIAL = {
    "2026-12-17-input-color-space-hsv-v1": "input_color_space_hsv_v1",
    "2026-12-16-depth-entrance-distance-regression-v1": "entrance_distance_regression_v1",
    "2026-12-16-integrated-depth-entrance-regression-v1": "integrated_depth_entrance_regression_v1",
    "2026-12-17-depth-entrance-dense-supervision-v1": "depth_entrance_dense_supervision_v1",
}
ENV = os.environ.copy()
ENV["PYTHONPATH"] = str(ex.ROOT) + os.pathsep + ENV.get("PYTHONPATH", "")
ENV["TF_CPP_MIN_LOG_LEVEL"] = "3"


def stamp(message):
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


def command(args, log):
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n" + datetime.now().isoformat() + " COMMAND " + " ".join(map(str, args)) + "\n")
        return subprocess.run(args, env=ENV, stdout=handle, stderr=subprocess.STDOUT).returncode


def verify_special_source(branch, run):
    protocol = ex.read_json(LOCAL / run / "gt_raw" / "protocol.json")
    staged = HERE.parent / "followup" / "source" / branch
    for name, expected in protocol["source_sha256"].items():
        file = staged / name
        raw = file.read_bytes()
        valid = {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()}
        if expected not in valid:
            raise ValueError(f"Source hash differs from training: {branch}/{name}")
    if branch == "2026-12-17-input-color-space-hsv-v1":
        assert ex.digest(staged / "color_space.py") == ex.digest(HERE / "source" / branch / "color_space.py")


def main():
    jobs_by_branch = {}
    samples = ex.sample_paths(LOCAL / "final_baseline_gt_raw_100_fp32" / "final_dataset.csv")
    for branch in ex.EXPERIMENTS:
        output = HERE / "exports" / branch
        jobs_by_branch[branch] = ex.collect_jobs([branch], LOCAL, output, list(ex.CONDITIONS.values()),
                                                  [42, 43, 44], None, samples)
        if not jobs_by_branch[branch]:
            raise ValueError(f"No selected checkpoints: {branch}")
        if branch in SPECIAL:
            verify_special_source(branch, SPECIAL[branch])
    stamp(f"PREFLIGHT_OK branches={len(jobs_by_branch)} checkpoints={sum(map(len, jobs_by_branch.values()))}")
    branches = list(jobs_by_branch)
    priority = ["2026-12-23-depth-lightweight-selective-width-v1",
                "2026-12-16-depth-entrance-distance-regression-v1",
                "2026-12-16-integrated-depth-entrance-regression-v1"]
    branches = priority + [branch for branch in branches if branch not in priority]
    results = []
    log = HERE / "run.log"
    for branch in branches:
        jobs = jobs_by_branch[branch]
        output = HERE / "exports" / branch
        evaluation = HERE / "evaluation" / branch
        result = {"branch": branch, "selected": len(jobs), "verified": 0,
                  "evaluated": 0, "status": "failed"}
        stamp(f"START {branch} checkpoints={len(jobs)}")
        result["export_exit"] = command([sys.executable, "-u", HERE / "export_branch_tflite.py", "--branch", branch,
                                         "--local", LOCAL, "--output", output, "--workers", "4"], log)
        verified = [job for job in jobs if ex.exported_report(job)]
        result["verified"] = len(verified)
        if verified:
            ex.write_summary(output, verified)
            if branch in SPECIAL:
                run = SPECIAL[branch]
                calls = [[sys.executable, "-u", HERE / "evaluate_special.py", branch, run, str(job.seed), precision]
                         for job in verified for precision in ex.FORMATS]
                with ThreadPoolExecutor(max_workers=3) as pool:
                    codes = list(pool.map(lambda args: command(args, log), calls))
                result["evaluation_exit"] = int(any(codes))
                paths = [evaluation / run / "gt_raw" / f"seed_{job.seed}" / f"{precision}_test.json"
                         for job in verified for precision in ex.FORMATS]
            else:
                script = HERE / ("retry_signal.py" if branch == "2026-12-15-signal-imvisible-v3"
                                  else "evaluate_branch_tflite.py")
                result["evaluation_exit"] = command([sys.executable, "-u", script, "--branch", branch,
                                                     "--local", LOCAL, "--exports", output, "--output", evaluation,
                                                     "--cache", CACHE, "--data-root", DATA,
                                                     "--workers", "8", "--threads", "1"], log)
                paths = [evaluation / job.output.relative_to(output) / f"{precision}_test.json"
                         for job in verified for precision in ex.FORMATS]
            result["evaluated"] = sum(path.is_file() for path in paths)
        if result["export_exit"] == 0 and result["evaluation_exit"] == 0 and \
           result["verified"] == result["selected"] and result["evaluated"] == 2 * result["selected"]:
            result["status"] = "complete"
        results.append(result)
        (HERE / "progress.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        stamp(f"END {branch} {result['status']} verified={result['verified']} evaluated={result['evaluated']}")
    stamp(f"DONE complete={sum(r['status']=='complete' for r in results)}/{len(results)}")
    return int(any(r["status"] != "complete" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())


