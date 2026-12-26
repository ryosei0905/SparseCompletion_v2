"""Export the validation-selected weights for one or all experiment branches."""

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import traceback


ROOT = Path(r'C:\Users\user\.codex\worktrees\integrated-mobile-comparison-v1\SparseCompletion_v2')
CONDITIONS = {f"{source}_{order}": f"{source}/{order}"
              for source in ("gt", "pseudo") for order in ("raw", "canonical")}
FORMATS = ("fp32", "fp16")
EXPORT_SCHEMA = 1
EXPERIMENTS = {
    "2026-12-01-import-godofinvoker44-main": ("final_baseline_gt_raw_100_fp32", "final_import_grid_100_fp32"),
    "2026-12-01-auxiliary-task-ablation-v1": ("auxiliary_task_ablation_v1",),
    "2026-12-04-augmentation-v1": ("augmentation_v1",),
    "2026-12-04-signal-imvisible-v1": ("signal_imvisible_v1",),
    "2026-12-05-signal-imvisible-v2": ("signal_imvisible_v2",),
    "2026-12-05-angle-four-point-v2-bbox-height": ("angle_four_point_v1",),
    "2026-12-06-angle-native-geometry-v2-bbox-height": ("angle_native_geometry_v1",),
    "2026-12-07-angle-four-point-v1": ("angle_four_point_main_only_v1",),
    "2026-12-07-angle-native-geometry-v1": ("angle_native_geometry_main_only_v1",),
    "2026-12-07-angle-spatial-grid-v1": ("angle_spatial_grid_main_only_v1",),
    "2026-12-08-depth-near-range-v1": ("depth_near_range_v1",),
    "2026-12-09-depth-entrance-loss-v1": ("depth_entrance_loss_v1",),
    "2026-12-09-depth-lightweight-v1": ("depth_lightweight_v1",),
    "2026-12-10-encoder-comparison-v1": ("encoder_comparison_v1",),
    "2026-12-11-integrated-multitask-v1": ("integrated_multitask_v1", "integrated_search/runs"),
    "2026-12-12-integrated-multitask-v2": ("integrated_multitask_v2", "integrated_search/runs"),
    "2026-12-13-integrated-multitask-v3": ("integrated_search/archives/integrated_multitask_v3",),
}
EXPERIMENTS.update({
    "2026-12-14-integrated-depth-mask-v3": ("integrated_search_depth_mask/runs/gt_raw/225dc4fbfc54de6f1c47",),
    "2026-12-14-integrated-depth-mask-v4": ("integrated_search_depth_mask/runs/gt_raw/3498d9f58b24f939cd76",
                                          "integrated_search_depth_mask/runs/gt_raw/be08ed204bff53cf5c09"),
})
EXPERIMENTS.update({'2026-12-17-input-color-space-hsv-v1': ('input_color_space_hsv_v1',), '2026-12-16-depth-entrance-distance-regression-v1': ('entrance_distance_regression_v1',), '2026-12-16-integrated-depth-entrance-regression-v1': ('integrated_depth_entrance_regression_v1',), '2026-12-17-depth-entrance-dense-supervision-v1': ('depth_entrance_dense_supervision_v1',)})
SEARCH_RUN_OWNER = {
    "c45ac4469f8fb3f4098a": "2026-12-11-integrated-multitask-v1",
    "d21508ea0eae35a732a4": "2026-12-11-integrated-multitask-v1",
    "0c74447ac61a7cdab97c": "2026-12-12-integrated-multitask-v2",
    "b9f6f284ff2ae6c061c5": "2026-12-12-integrated-multitask-v2",
}
ARCHIVED_REFS = {"2026-12-13-integrated-multitask-v3": "refs/tags/archive/integrated-multitask-v3"}
OUTPUT_KEYS = {
    "entrance_distance": "entrance_distance",
    "depth": "depth", "bbox": "bbox", "objectness": "objectness",
    "keypoints": "keypoints_reg", "midpoints": "midpoints_reg", "angle_vector": "angle_vector",
    "light": "light", "log_height": "log_height",
}
FP32_ATOL = {"entrance_distance": .005, "depth": .005, "objectness": .002, "keypoints": .0002, "midpoints": .0002,
             "angle_vector": .002, "light": .002, "bbox": .0002, "log_height": .002}
IMAGE_SHAPE = (512, 256)
SAMPLE_CLASSES = ("No-Light", "Green", "Red")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(handle)


def _digest(handle):
    result = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


@dataclass(frozen=True)
class Job:
    branch: str
    run: str
    condition: str
    seed: int
    epoch: int
    checkpoint: Path
    sha256: str
    model_sha256: str
    model_source: Path
    output: Path
    options: dict
    samples: tuple
    sample_hashes: dict
    converter_hash: str

    def identity(self):
        return {
            "branch": self.branch, "run": self.run, "condition": self.condition,
            "seed": self.seed, "selected_epoch": self.epoch, "checkpoint_sha256": self.sha256,
            "architecture_sha256": self.model_sha256, "model_options": self.options,
            "sample_image_sha256": self.sample_hashes, "converter_sha256": self.converter_hash,
        }


def collect_jobs(branches, local, output, conditions, seeds, profile, samples):
    model_cache = output / ".model_sources"
    model_cache.mkdir(parents=True, exist_ok=True)
    converter_hash = ":".join(digest(path) for path in (Path(__file__), Path(__file__).parent / "tflite_conversion.py"))
    sample_hashes = {sample.name: digest(sample) for sample in samples}
    jobs = []
    visited_experiments = set()
    for branch in branches:
        ref = ARCHIVED_REFS.get(branch, f"refs/heads/{branch}")
        model = git("show", f"{ref}:model.py")
        model_sha = hashlib.sha256(model).hexdigest()
        module = model_cache / f"{model_sha}.py"
        if not module.exists():
            module.write_bytes(model)
        for experiment in EXPERIMENTS[branch]:
            if experiment != "integrated_search/runs" and experiment in visited_experiments:
                continue
            visited_experiments.add(experiment)
            for lock_path in sorted((local / experiment).rglob("selection_lock.json")):
                folder = lock_path.parent
                run = folder.relative_to(local)
                condition = next((CONDITIONS[p] for p in run.parts if p in CONDITIONS), "gt/raw")
                if condition not in conditions or (profile and profile not in run.parts):
                    continue
                if experiment == "integrated_search/runs" and (SEARCH_RUN_OWNER.get(folder.name) != branch or not (folder / "external_test_results.csv").is_file()):
                    continue
                summary = read_json(folder / "test_summary.json")
                protocol_path = folder / "protocol.json"
                if not protocol_path.is_file():
                    protocol_path = local / experiment / "protocol.json"
                protocol = read_json(protocol_path)
                recorded = (protocol.get("source_sha256") or {}).get("model.py")
                candidate = model
                if recorded and recorded not in (model_sha, hashlib.sha256(candidate.replace(b"\n", b"\r\n")).hexdigest()):
                    candidate = git("show", "c566086:model.py")
                hashes = (hashlib.sha256(candidate).hexdigest(), hashlib.sha256(candidate.replace(b"\n", b"\r\n")).hexdigest())
                if recorded and recorded not in hashes:
                    raise ValueError(f"Model definition hash mismatch: {branch} {run}")
                chosen_sha = hashes[0]
                chosen_module = model_cache / f"{chosen_sha}.py"
                if not chosen_module.exists():
                    chosen_module.write_bytes(candidate)
                options = dict(protocol.get("model_options") or {})
                if "encoder_name" in protocol:
                    options["encoder_name"] = protocol["encoder_name"]
                if protocol.get("geometry_representation"):
                    options["geometry_representation"] = protocol["geometry_representation"]
                for seed, entry in read_json(lock_path)["selected"].items():
                    if int(seed) not in seeds:
                        continue
                    if "selected_epochs" in summary:
                        evaluated_epoch = summary["selected_epochs"][seed]
                    else:
                        with (folder / "test_results.csv").open(encoding="utf-8-sig", newline="") as f:
                            matches = [row for row in csv.DictReader(f) if row["seed"] == seed]
                        if len(matches) != 1 or int(matches[0]["n_samples"]) != 1074:
                            raise ValueError("Missing complete test evidence")
                        evaluated_epoch = int(matches[0]["selected_epoch"])
                    if evaluated_epoch != entry["epoch"]:
                        raise ValueError(f"Selection differs from completed test: {folder}, seed {seed}")
                    checkpoint = folder / entry["evaluation_weights"]
                    if not checkpoint.is_file():
                        checkpoint = folder / entry["epoch_weights"]
                    if digest(checkpoint) != entry["sha256"]:
                        raise ValueError(f"Selection weight hash mismatch: {checkpoint}")
                    jobs.append(Job(branch, run.as_posix(), condition, int(seed), entry["epoch"],
                                    checkpoint, entry["sha256"], chosen_sha, chosen_module,
                                    output / branch / run / f"seed_{seed}", options, samples,
                                    sample_hashes, converter_hash))
    return jobs


def sample_paths(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return tuple(next(Path(row["img_path"]).resolve() for row in rows
                      if row["split"] == "val" and row["light"] == label
                      and Path(row["img_path"]).is_file()) for label in SAMPLE_CLASSES)


def exported_report(job):
    path = job.output / "tflite_report.json"
    if not path.is_file():
        return None
    report = read_json(path)
    if report.get("export_schema", 1) != EXPORT_SCHEMA or any(
            report.get(key) != value for key, value in job.identity().items() if key != "converter_sha256"):
        return None
    for precision in FORMATS:
        model = job.output / f"multitask_{precision}.tflite"
        if not model.is_file() or digest(model) != report["formats"][precision]["sha256"]:
            return None
    return report


def network_for(job):
    import torch

    spec = importlib.util.spec_from_file_location("export_training_model", job.model_source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    network = module.MultiTaskNet(pretrained=False, **job.options).eval()
    network.load_state_dict(torch.load(job.checkpoint, map_location="cpu", weights_only=True), strict=True)
    return network


def border_bilinear_gather(image, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    # Export-equivalent, finite-coordinate border bilinear interpolation (align_corners=False).
    import torch
    if mode != "bilinear" or padding_mode != "border" or align_corners is not False:
        raise ValueError("Unexpected GridSample contract")
    B,C,H,W=image.shape
    _,OH,OW,_=grid.shape
    x=(((grid[...,0]+1)*W-1)*0.5).clamp(0,W-1)
    y=(((grid[...,1]+1)*H-1)*0.5).clamp(0,H-1)
    x0=x.floor(); y0=y.floor()
    x1=(x0+1).clamp(max=W-1); y1=(y0+1).clamp(max=H-1)
    wx=x-x0; wy=y-y0
    flat=image.permute(0,2,3,1).reshape(-1,C)
    batch=torch.arange(B,device=grid.device).reshape(B,1,1)*(H*W)
    def fetch(xx,yy):
        indices=(batch+yy.to(torch.int64)*W+xx.to(torch.int64)).reshape(-1)
        return torch.index_select(flat,0,indices).reshape(B,OH,OW,C)
    v00=fetch(x0,y0);v01=fetch(x1,y0);v10=fetch(x0,y1);v11=fetch(x1,y1)
    wx=wx.unsqueeze(-1);wy=wy.unsqueeze(-1)
    value=(1-wx)*(1-wy)*v00+wx*(1-wy)*v01+(1-wx)*wy*v10+wx*wy*v11
    return value.permute(0,3,1,2).contiguous()


def build_onnx(job, samples, directory):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    network = network_for(job)
    with torch.inference_mode():
        available = network(samples[:1]).keys()
    outputs = {name: key for name, key in OUTPUT_KEYS.items() if key in available}
    if not {"objectness", "light"} <= outputs.keys() or not ({"depth", "entrance_distance"} & outputs.keys()) or not (
            {"keypoints", "midpoints", "angle_vector"} & outputs.keys()):
        raise ValueError(f"Missing essential outputs: {outputs}")

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = network

        def forward(self, image):
            prediction = self.network(image, use_geometry=False)
            return tuple(prediction[key] for key in outputs.values())

    path = directory / "multitask.onnx"
    wrapped = Wrapper().eval()
    deployment = wrapped
    if job.options.get("encoder_name") == "mobileone_s0":
        from timm.utils import reparameterize_model

        deployment = reparameterize_model(deepcopy(wrapped), inplace=True).eval()
    import torch.nn.functional as F
    original_grid_sample = F.grid_sample
    try:
        if "entrance_distance" in outputs:
            F.grid_sample = border_bilinear_gather
        torch.onnx.export(deployment, samples[:1], str(path), input_names=["image"],
                          output_names=list(outputs), opset_version=17, dynamo=False)
    finally:
        F.grid_sample = original_grid_sample
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    reference = []
    for image in samples:
        image = image[None]
        with torch.inference_mode():
            expected = {name: value.numpy() for name, value in zip(outputs, wrapped(image))}
        for name, actual in zip(outputs, session.run(list(outputs), {"image": image.numpy()})):
            np.testing.assert_allclose(actual, expected[name], atol=FP32_ATOL[name], rtol=1e-4)
        reference.append(expected)
    return path, tuple(outputs), reference


def check_tflite(binary, images, reference, outputs, precision):
    import numpy as np
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema

    flatbuffer = schema.Model.GetRootAsModel(binary, 0)
    graph = flatbuffer.Subgraphs(0)
    fp16 = sum(graph.Tensors(i).Type() == schema.TensorType.FLOAT16 for i in range(graph.TensorsLength()))
    if (fp16 > 0) != (precision == "fp16"):
        raise ValueError(f"Incorrect weight precision for {precision}: {fp16} FP16 tensors")
    interpreter = tf.lite.Interpreter(model_content=binary, num_threads=2)
    interpreter.allocate_tensors()
    signatures = interpreter.get_signature_list()
    if len(signatures) != 1:
        raise ValueError(f"Expected one serving signature: {signatures}")
    signature, = signatures
    expected_signature = {"inputs": ["image"], "outputs": sorted(outputs)}
    actual_signature = signatures[signature]
    if actual_signature["inputs"] != ["image"] or sorted(actual_signature["outputs"]) != expected_signature["outputs"]:
        raise ValueError(f"Unexpected TFLite signature: {actual_signature}")
    predict = interpreter.get_signature_runner(signature)
    max_error = dict.fromkeys(outputs, 0.0)
    depth_p99 = 0.0
    shapes = {}
    signal_matches = 0
    for image, expected in zip(images, reference):
        predictions = predict(image=image[None])
        for name, actual in predictions.items():
            shapes[name] = list(actual.shape)
            if name == "depth" and actual.shape[-1] == 1:
                actual = actual.transpose(0, 3, 1, 2)
            if actual.shape != expected[name].shape or not np.isfinite(actual).all():
                raise ValueError(f"Invalid output {name}: {actual.shape}")
            error = np.abs(actual - expected[name])
            if name == "depth":
                depth_p99 = max(depth_p99, float(np.quantile(error, .99)))
            elif precision == "fp32":
                np.testing.assert_allclose(actual, expected[name], atol=FP32_ATOL[name], rtol=1e-4,
                                           err_msg=f"TFLite output {name}")
            max_error[name] = max(max_error[name], float(error.max()))
        signal_matches += int(predictions["light"].argmax() == expected["light"].argmax())
    return {"bytes": len(binary), "sha256": hashlib.sha256(binary).hexdigest(),
            "output_shapes": shapes, "fp16_tensor_count": fp16, "max_abs_vs_pytorch": max_error,
            "depth_max_image_p99_abs_vs_pytorch_m": depth_p99, "signal_argmax_matches": signal_matches,
            "depth_drift_exceeds_reference": (max_error["depth"] > .05 or depth_p99 > .01) if "depth" in max_error else None}


def init_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OMP_NUM_THREADS"] = "2"
    from tflite_conversion import configure_threads

    configure_threads(2)


def run_job(job):
    import gc
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    import torch
    from tflite_conversion import convert

    try:
        height, width = IMAGE_SHAPE
        images = []
        for path in job.samples:
            with Image.open(path) as image:
                images.append(np.asarray(image.convert("RGB").resize((width, height), Image.BILINEAR),
                                         dtype=np.float32) / 255.0)
        images = np.stack(images)
        samples = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
        is_hsv = job.branch == "2026-12-17-input-color-space-hsv-v1"
        if is_hsv:
            import importlib.util
            spec = importlib.util.spec_from_file_location("hsv_source", Path(__file__).parent / "source" / job.branch / "color_space.py")
            hsv = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(hsv)
            samples = hsv.rgb_to_hsv(samples).contiguous()
            images = samples.permute(0,2,3,1).contiguous().numpy()
        job.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="convert-", dir=job.output.parent) as tmp:
            directory = Path(tmp)
            onnx_path, outputs, reference = build_onnx(job, samples, directory)
            binaries = convert(onnx_path, images, directory, outputs)
            formats = {precision: check_tflite(binary, images, reference, outputs, precision)
                       for precision, binary in binaries.items()}
            report = job.identity() | {
                "export_schema": EXPORT_SCHEMA,
                "input": {"shape": [1, height, width, 3], "dtype": "float32", "color": "HSV" if is_hsv else "RGB", "range": [0, 1]},
                "export_transform": "border-bilinear primitive gather; original PyTorch reference" if "entrance_distance" in outputs else None, "outputs": list(outputs), "light_class_order": list(SAMPLE_CLASSES),
                "named_signature": "serving_default", "validation_samples": len(images), "formats": formats,
            }
            for precision, binary in binaries.items():
                name = f"multitask_{precision}.tflite"
                (directory / name).write_bytes(binary)
                (directory / name).replace(job.output / name)
            (directory / "tflite_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
            (directory / "tflite_report.json").replace(job.output / "tflite_report.json")
        return job.run, job.seed, None
    except (Exception, SystemExit):
        return job.run, job.seed, traceback.format_exc()
    finally:
        tf.keras.backend.clear_session()
        gc.collect()


def write_summary(output, jobs):
    rows = []
    for job in jobs:
        report = exported_report(job)
        row = {key: value for key, value in job.identity().items()
               if key not in ("model_options", "sample_image_sha256", "converter_sha256")}
        row.update({"output": job.output.relative_to(output).as_posix(), "status": "verified" if report else "pending"})
        for precision in FORMATS:
            entry = report["formats"][precision] if report else {}
            row[f"{precision}_bytes"] = entry.get("bytes")
            maximum = entry.get("max_abs_vs_pytorch", {}).get("depth")
            row[f"{precision}_max_depth_error_m"] = maximum
            row[f"{precision}_max_image_depth_p99_m"] = entry.get("depth_max_image_p99_abs_vs_pytorch_m")
            row[f"{precision}_depth_drift_exceeds_reference"] = entry.get(
                "depth_drift_exceeds_reference", maximum > .05 if maximum is not None else None)
        rows.append(row)
    path = output / "summary.csv"
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def export_jobs(output, jobs, workers):
    pending = [job for job in jobs if not exported_report(job)]
    failed = []
    if pending:
        with multiprocessing.get_context("spawn").Pool(workers, initializer=init_worker,
                                                       maxtasksperchild=8) as pool:
            for count, (run, seed, error) in enumerate(pool.imap_unordered(run_job, pending), 1):
                if error:
                    failed.append((run, seed, error))
                print(f"{count}/{len(pending)} {'FAILED' if error else 'verified FP32+FP16'} {run} seed {seed}",
                      flush=True)
                if error:
                    print(error, flush=True)
    write_summary(output, jobs)
    if failed:
        raise SystemExit(f"{len(failed)} exports failed; see {output / 'summary.csv'}")
    print(f"Verified {len(jobs)} pairs: {output / 'summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--all-branches", action="store_true")
    select.add_argument("--branch", choices=tuple(EXPERIMENTS), nargs="+")
    parser.add_argument("--condition", choices=sorted(CONDITIONS.values()), nargs="+",
                        default=list(CONDITIONS.values()))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), nargs="+", default=[42, 43, 44])
    parser.add_argument("--profile", help="Exact saved profile directory name, e.g. midpoint-angle")
    parser.add_argument("--local", type=Path, default=ROOT / ".local")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--list", action="store_true", help="Verify checkpoints and show the conversion plan")
    args = parser.parse_args()
    local = args.local.resolve()
    output = args.output.resolve() if args.output else local / "tflite_v2"
    branch = git("branch", "--show-current").decode().strip()
    branches = tuple(EXPERIMENTS) if args.all_branches or (not args.branch and branch == "main") else (
        tuple(dict.fromkeys(args.branch)) if args.branch else (branch,))
    if any(value not in EXPERIMENTS for value in branches):
        parser.error("Choose a supported experiment with --branch or --all-branches")
    manifest = args.manifest or local / "final_baseline_gt_raw_100_fp32" / "final_dataset.csv"
    jobs = collect_jobs(branches, local, output, args.condition, args.seed, args.profile, sample_paths(manifest))
    if not jobs:
        parser.error("No finished selected checkpoints matched the requested branches and filters")
    pending = [job for job in jobs if not exported_report(job)]
    for ref in branches:
        ref_jobs = [job for job in jobs if job.branch == ref]
        print(f"{ref}: {len(ref_jobs)} selected checkpoints, {sum(j.branch == ref for j in pending)} pending", flush=True)
    if not args.list:
        export_jobs(output, jobs, args.workers)


EXPERIMENTS.update({"2026-12-23-depth-lightweight-final-conv-v1":["depth_lightweight_final_conv_v1"],"2026-12-23-depth-lightweight-hybrid-v1":["depth_lightweight_hybrid_v1"],"2026-12-23-depth-lightweight-selective-width-v1":["depth_lightweight_selective_width_v1"],"2026-12-22-depth-dilated-decoder-v2":["depth_dilated_decoder_v2"],"2026-12-22-depth-dilated-decoder-v1":["depth_dilated_decoder_v1"],"2026-12-22-depth-decoder-width-v1":["depth_decoder_width_v1"],"2026-12-18-depth-hsv-fusion-v2":["depth_hsv_fusion_v2"],"2026-12-17-depth-hsv-fusion-v1":["depth_hsv_fusion_v1"],"2026-12-17-depth-decoder-three-stage-v1":["integrated_search_depth_mask/runs/gt_raw/db3e3d634ae60d81cc83"],"2026-12-16-augmentation-v2":["augmentation_v2"],"2026-12-14-depth-missing-mask-v1":["depth_missing_mask_v1"],"2026-12-14-depth-zoned-rmse-v1":["depth_zoned_rmse_main_only_v1"],"2026-12-07-angle-four-point-v2":["angle_four_point_main_only_v2"],"2026-12-07-angle-native-geometry-v2":["angle_native_geometry_main_only_v2"],"2026-12-07-angle-spatial-grid-v2":["angle_spatial_grid_main_only_v2"],"2026-12-15-signal-imvisible-v3":["signal_imvisible_mixing_v1"],"2026-12-10-pipeline-schedule-v1":["pipeline_schedule_v1"],"2026-12-10-encoder-comparison-v1":["encoder_comparison_v1"],"2026-12-15-integrated-mobile-comparison-v1":["integrated_search_depth_mask/runs/gt_raw/4a713284503a8c2fc5d6","integrated_search_depth_mask/runs/gt_raw/bd70fec94447186eef01"]})

EXPERIMENTS["2026-12-15-integrated-mobile-comparison-v1"].append("integrated_search_depth_mask/runs/gt_raw/cba54ab97556df5a8042")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()

