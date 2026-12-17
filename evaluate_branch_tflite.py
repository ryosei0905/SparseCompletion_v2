"""Evaluate exported floating-point and quantized models on the fixed final and ImVisible tests."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
import traceback

from export_branch_tflite import CONDITIONS, EXPERIMENTS, FORMATS, ROOT, digest, git, read_json


DATASET_KEYS = ("image", "depth", "depth_mask", "bbox", "obj_mask", "keypoints", "light", "height_cm")
EXTERNAL_COUNTS = {"No-Light": 420, "Green": 380, "Red": 244}
GEOMETRY_REF = "2026-12-07-angle-native-geometry-v1"
NAMED_ANGLE_RUNS = ("integrated_search/runs/", "integrated_search_depth_mask/runs/")
FULL_EVALUATOR_RUNS = ("integrated_multitask_v3/", "integrated_search/", "integrated_search_depth_mask/")
OUT_NAMES = {"keypoints": "keypoints_reg", "midpoints": "midpoints_reg"}
SAMPLES = 1074
_worker = {}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def cache_array(directory, name, size, first):
    import numpy as np

    return np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+",
                                    shape=(size, *first.shape), dtype=first.dtype)


def prepare_cache(data_root, cachedir, *, include_external=True):
    import numpy as np
    from PIL import Image
    import torch
    from dataset import CrossingDataset, IMG_SIZE, LIGHT_MAP
    from final_baseline import final_inputs

    torch.set_num_threads(1)
    rows, coco, dataset = final_inputs(data_root)
    manifest = data_root / "annotations/imvisible_reviewed/records.json"
    identity = {"final": dataset, "dataset_source_sha256": digest(ROOT / "dataset.py")}
    if include_external:
        identity["external_manifest_sha256"] = digest(manifest)
    cachedir.mkdir(parents=True, exist_ok=True)
    metadata = cachedir / "cache.json"
    if metadata.is_file() and read_json(metadata) == identity:
        return identity

    # final_inputs validates the published split, then rewrites paths for this PC.
    final_manifest = cachedir / "final_paths.csv"
    write_rows(final_manifest, rows)
    dataset = CrossingDataset(final_manifest, "test", coco, kpt_order="raw")
    canonical_dataset = CrossingDataset(final_manifest, "test", coco, kpt_order="canonical", return_raw_order=True)
    if len(dataset) != SAMPLES:
        raise ValueError(f"Unexpected number of final test images: {len(dataset)}")

    shape = (len(dataset), dataset.max_objects, 4)
    canonical = np.empty((*shape, 3), dtype=np.float32)
    raw_order = np.empty(shape, dtype=np.int64)
    arrays = {}
    for i in range(len(dataset)):
        sample = dataset[i]
        for name in DATASET_KEYS:
            item = sample[name].numpy()
            if name == "image":
                item = np.rint(item.transpose(1, 2, 0) * 255).astype(np.uint8)
            elif name == "depth_mask":
                item = item.astype(np.uint8)
            if i == 0:
                arrays[name] = cache_array(cachedir, name, len(dataset), item)
            arrays[name][i] = item
        canon = canonical_dataset[i]
        canonical[i] = canon["keypoints"].numpy()
        raw_order[i] = canon["raw_order"].numpy()
    for array in arrays.values():
        array.flush()
    np.save(cachedir / "canonical_keypoints.npy", canonical)
    np.save(cachedir / "raw_order.npy", raw_order)

    if include_external:
        data = read_json(manifest)
        records = [row for row in data["records"] if row["split"] == "test"]
        if Counter(row["light"] for row in records) != EXTERNAL_COUNTS:
            raise ValueError("ImVisible test class counts differ from the recorded split")
        external = cache_array(cachedir, "external_images", len(records),
                               np.empty((*IMG_SIZE, 3), dtype=np.uint8))
        image_dir = data_root / "shared_data" / data["dataset_id"] / "images"
        for i, row in enumerate(records):
            path = image_dir / row["file"]
            if digest(path) != row["file_sha256"]:
                raise ValueError(f"ImVisible test image differs from the reviewed record: {path}")
            with Image.open(path) as source:
                if source.size != IMG_SIZE[::-1]:
                    raise ValueError(f"Unexpected size for the reviewed image: {path}")
                external[i] = np.asarray(source.convert("RGB"))
        external.flush()
        np.save(cachedir / "external_light.npy", [LIGHT_MAP[row["light"]] for row in records])
    write_json(metadata, identity)
    return identity


class CachedDataset:
    def __init__(self, cache, order):
        self.cache = cache
        self.kpt_order = order

    def __len__(self):
        return len(self.cache["image"])

    def __getitem__(self, i):
        import torch

        row = {name: torch.from_numpy(self.cache[name][i].copy())
               for name in DATASET_KEYS if name != "light"}
        row["image"] = row["image"].permute(2, 0, 1)
        row["light"] = torch.tensor(int(self.cache["light"][i]), dtype=torch.long)
        if self.kpt_order == "canonical":
            row["raw_keypoints"] = row["keypoints"]
            row["keypoints"] = torch.from_numpy(self.cache["canonical_keypoints"][i].copy())
            row["raw_order"] = torch.from_numpy(self.cache["raw_order"][i].copy())
        row["teacher"] = row["depth"]
        row["has_teacher"] = row["height_cm"].new_zeros(1)
        row["frame_id"] = str(i)
        return row


def stage_geometry_evaluator(cache):
    directory = cache / "evaluator"
    directory.mkdir(exist_ok=True)
    for name in ("evaluate_v3.py", "geometry_supervision.py"):
        (directory / name).write_bytes(git("show", f"{GEOMETRY_REF}:{name}"))
    return directory


def init_worker(cache, evaluator_directory, threads, benchmark):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import torch
    import tensorflow as tf
    from evaluate_v3 import evaluate_model as evaluate_integrated

    torch.set_num_threads(1)
    sys.path.insert(0, str(evaluator_directory))
    spec = importlib.util.spec_from_file_location("tflite_existing_evaluator", evaluator_directory / "evaluate_v3.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    arrays = {path.stem: np.load(path, mmap_mode="r") for path in cache.glob("*.npy")}
    _worker.update(arrays=arrays, evaluate=evaluator.evaluate_model, evaluate_integrated=evaluate_integrated,
                   interpreter=tf.lite.Interpreter, threads=threads, benchmark=benchmark)


class TFLiteModel:
    def __init__(self, path, outputs, order):
        from entrance_depth import EntranceDepthMetrics

        self.interpreter = _worker["interpreter"](model_path=str(path), num_threads=_worker["threads"])
        self.interpreter.allocate_tensors()
        signatures = self.interpreter.get_signature_list()
        signature = signatures.get("serving_default", {})
        if signature.get("inputs") != ["image"] or set(signature.get("outputs", ())) != set(outputs):
            raise ValueError(f"Unsupported model signature: {path}")
        for out, attr in {"bbox": "bbox_head", "log_height": "height_head",
                          "midpoints": "midpoint_head", "angle_vector": "angle_head"}.items():
            if out in outputs:
                setattr(self, attr, True)
        self.predict = self.interpreter.get_signature_runner("serving_default")
        self.outputs = set(outputs)
        self.position = 0
        self.invoke_ms = []
        self.order = order
        self.entrance = EntranceDepthMetrics() if self.outputs & {"keypoints", "midpoints"} else None

    def eval(self):
        return self

    def __call__(self, images):
        import numpy as np
        import torch

        inputs = images.permute(0, 2, 3, 1).contiguous().numpy().astype(np.float32) / 255
        outputs = []
        for image in inputs:
            image = image[None]
            if _worker["benchmark"]:
                start = perf_counter()
                output = self.predict(image=image)
                self.invoke_ms.append((perf_counter() - start) * 1000)
            else:
                output = self.predict(image=image)
            outputs.append(output)
        merged = {OUT_NAMES.get(name, name): torch.from_numpy(np.concatenate([out[name] for out in outputs]))
                  for name in self.outputs}
        if merged["depth"].shape[-1] == 1:
            merged["depth"] = merged["depth"].permute(0, 3, 1, 2)
        if self.entrance is not None:
            c = _worker["arrays"]
            frames = slice(self.position, self.position + len(images))
            labels = torch.from_numpy(c["keypoints"][frames].copy())
            selected = torch.from_numpy(c["obj_mask"][frames].copy()).bool() & (labels[..., 2] > 0.5).all(-1)
            if "midpoints_reg" in merged:
                points = merged["midpoints_reg"].repeat_interleave(2, dim=-2)
                order = None
            else:
                points = merged["keypoints_reg"]
                order = torch.from_numpy(c["raw_order"][frames].copy()) if self.order == "canonical" else None
            self.entrance.add(points, labels, merged["depth"], torch.from_numpy(c["depth"][frames].copy()),
                              torch.from_numpy(c["depth_mask"][frames].copy()), selected, raw_order=order)
        self.position += len(images)
        return merged

    def evaluate_external(self):
        import numpy as np
        from dataset import LIGHT_MAP

        counts = np.zeros((3, 3), dtype=np.int64)
        c = _worker["arrays"]
        for image, label in zip(c["external_images"], c["external_light"]):
            prediction = self.predict(image=image[None].astype(np.float32) / 255)["light"]
            counts[label, prediction.argmax()] += 1
        res = {"light_cm": counts.tolist(), "light_acc": float(np.trace(counts) / counts.sum())}
        for name, i in LIGHT_MAP.items():
            tp, support, predicted = counts[i, i], counts[i, :].sum(), counts[:, i].sum()
            res[f"light_{name}_precision"] = float(tp / max(predicted, 1))
            res[f"light_{name}_recall"] = float(tp / max(support, 1))
            res[f"light_{name}_f1"] = float(2 * tp / max(support + predicted, 1))
            res[f"light_{name}_support"] = int(support)
        res["light_macro_f1"] = mean(res[f"light_{name}_f1"] for name in LIGHT_MAP)
        return res


@dataclass(frozen=True)
class Evaluation:
    branch: str
    run: str
    condition: str
    seed: int
    selected_epoch: int
    precision: str
    model: Path
    model_sha256: str
    outputs: tuple
    dataset_id: str
    destination: Path

    def identity(self):
        return {"branch": self.branch, "run": self.run, "condition": self.condition,
                "seed": self.seed, "selected_epoch": self.selected_epoch, "precision": self.precision,
                "model_sha256": self.model_sha256, "dataset_identity": self.dataset_id}


def cached_result(job):
    if job.destination.is_file():
        result = read_json(job.destination)
        if result["identity"] == job.identity() and result["final_test_images"] == SAMPLES:
            return result
    return None


def matches_filters(row, args):
    return ((not args.branch or row["branch"] in args.branch)
            and row["condition"] in args.condition and int(row["seed"]) in args.seed)


def has_external_test(run):
    return run.startswith(("signal_imvisible_", "integrated_multitask_v1/", "integrated_multitask_v2/", *FULL_EVALUATOR_RUNS))


def jobs_for(args, identity, source, output):
    dataset_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    group = defaultdict(list)
    for row in read_rows(source / "summary.csv"):
        if not matches_filters(row, args):
            continue
        if row["status"] != "verified":
            raise ValueError(f"Missing verified model: {row['output']}")
        folder = source / row["output"]
        report = read_json(folder / "tflite_report.json")
        for fmt in args.precision:
            model = folder / f"multitask_{fmt}.tflite"
            expected = report["formats"][fmt]["sha256"]
            if digest(model) != expected or report["checkpoint_sha256"] != row["checkpoint_sha256"]:
                raise ValueError(f"Exported file differs from the saved conversion: {model}")
            job = Evaluation(row["branch"], row["run"], row["condition"], int(row["seed"]),
                             int(row["selected_epoch"]), fmt, model, expected, tuple(report["outputs"]),
                             dataset_id, output / row["output"] / f"{fmt}_test.json")
            group[row["branch"]].append(job)
    # First complete one FP32/FP16 pair per branch, then the rest of the saved models.
    priority = []
    rest = []
    for jobs in group.values():
        priority.extend(jobs[:len(args.precision)])
        rest.extend(jobs[len(args.precision):])
    return priority + rest


def run_job(job):
    try:
        order = job.condition.split("/")[1]
        model = TFLiteModel(job.model, job.outputs, order)
        data = CachedDataset(_worker["arrays"], order)
        if job.run.startswith(FULL_EVALUATOR_RUNS):
            result = _worker["evaluate_integrated"](model, data, device="cpu", batch_size=4, num_workers=0,
                                                    final_breakdown=True, angle_length_breakdown=True,
                                                    named_angle=job.run.startswith(NAMED_ANGLE_RUNS))
        else:
            result = _worker["evaluate"](model, data, device="cpu", batch_size=4, num_workers=0,
                                         final_breakdown=True, geometry_breakdown=True)
        if model.position != SAMPLES:
            raise ValueError(f"Incomplete final test evaluation: {model.position}")
        if "keypoints" not in job.outputs:
            result = {k: v for k, v in result.items() if not k.startswith("kpt_")}
        if model.entrance:
            result.update(model.entrance.summary())
        result["tflite_bytes"] = job.model.stat().st_size
        if _worker["benchmark"]:
            import numpy as np

            measured = model.invoke_ms[10:]
            result.update(pc_threads=_worker["threads"], pc_invoke_median_ms=float(np.median(measured)),
                          pc_invoke_p90_ms=float(np.percentile(measured, 90)))
        result = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in result.items()}
        outside = model.evaluate_external() if has_external_test(job.run) else None
        job.destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(job.destination, {"identity": job.identity(), "final_test_images": SAMPLES,
                                     "final": result, "imvisible": outside,
                                     "imvisible_test_images": sum(EXTERNAL_COUNTS.values()) if outside else None})
        return job, None
    except Exception:
        return job, traceback.format_exc()


def parse_num(value):
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    return num if math.isfinite(num) else None


def reference_row(local, job, filename):
    file = local / job.run / filename
    rows = [r for r in read_rows(file) if int(r["seed"]) == job.seed
            and int(r["selected_epoch"]) == job.selected_epoch and r.get("model") != "final-only"]
    if len(rows) != 1:
        raise ValueError(f"Could not uniquely identify PyTorch baseline for {job.run}/{job.seed}: {filename}")
    return rows[0]


def summary(output, local, done, all_jobs):
    rows = []
    for job in all_jobs:
        if job.destination not in done:
            continue
        scored = done[job.destination]
        pair = [("final", "test_results.csv")]
        if scored["imvisible"]:
            pair.append(("imvisible", "external_test_results.csv"))
        for name, filename in pair:
            pt = reference_row(local, job, filename)
            row = {k: v for k, v in job.identity().items() if k not in ("model_sha256", "dataset_identity")}
            row.update(dataset=name, images=scored[f"{name}_test_images"])
            for key, value in scored[name].items():
                row[key] = json.dumps(value) if isinstance(value, list) else value
                actual, original = parse_num(value), parse_num(pt.get(key))
                if actual is not None and original is not None:
                    row[f"pytorch_{key}"] = original
                    row[f"delta_{key}"] = actual - original
            rows.append(row)
    if rows:
        write_rows(output / "test_comparison.csv", rows)
        models = defaultdict(list)
        for row in rows:
            keys = ("branch", "run", "condition", "precision", "dataset")
            models[tuple(row[k] for k in keys)].append(row)
        means = []
        for values in models.values():
            row = {key: values[0][key] for key in keys}
            row["seeds"] = len(values)
            for key in dict.fromkeys(k for r in values for k in r):
                if key in (*keys, "seed", "selected_epoch", "light_cm"):
                    continue
                nums = [parse_num(r.get(key)) for r in values]
                if all(n is not None for n in nums):
                    row[key] = mean(nums)
            means.append(row)
        write_rows(output / "test_mean_by_condition.csv", means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=tuple(EXPERIMENTS), nargs="+")
    parser.add_argument("--condition", choices=tuple(CONDITIONS.values()), nargs="+", default=list(CONDITIONS.values()))
    parser.add_argument("--precision", choices=(*FORMATS, "int8", "int8-int16"), nargs="+", default=list(FORMATS))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), nargs="+", default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--benchmark", action="store_true", help="Measure per-image CPU invoke time after warmup")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "SparseCompletion_data")
    parser.add_argument("--local", type=Path, default=ROOT / ".local")
    parser.add_argument("--exports", type=Path, help="Directory containing the conversion summary.csv")
    parser.add_argument("--output", type=Path, help="Directory for the full-test reports")
    parser.add_argument("--cache", type=Path, help="Shared, fingerprinted test input cache")
    args = parser.parse_args()
    if args.benchmark and args.workers != 1:
        parser.error("--benchmark requires --workers 1 to avoid competing model invocations")
    local = args.local.resolve()
    output = args.output or local / "tflite_test"
    cache = args.cache or output / ".test_cache"
    source = args.exports or local / "tflite_v2"
    include_external = any(has_external_test(row["run"]) and matches_filters(row, args)
                           for row in read_rows(source / "summary.csv"))
    identity = prepare_cache(args.data_root, cache, include_external=include_external)
    evaluator_directory = stage_geometry_evaluator(cache)
    identity["evaluator_sha256"] = [digest(path) for path in sorted(evaluator_directory.glob("*.py"))]
    if any(row["run"].startswith(FULL_EVALUATOR_RUNS) and matches_filters(row, args)
           for row in read_rows(source / "summary.csv")):
        identity["integrated_evaluator_sha256"] = digest(ROOT / "evaluate_v3.py")
    identity["evaluation_source_sha256"] = digest(Path(__file__).resolve())
    identity["benchmark"] = {"threads": args.threads, "warmup_images": 10} if args.benchmark else None
    jobs = jobs_for(args, identity, source, output)
    if not jobs:
        parser.error("No exported models match the requested filters")
    done, pending = {}, []
    for job in jobs:
        if result := cached_result(job):
            done[job.destination] = result
        else:
            pending.append(job)
    print(f"{len(jobs)} models, {len(done)} reused, {len(pending)} pending", flush=True)
    failures = []
    if pending:
        pool_args = (cache, evaluator_directory, args.threads, args.benchmark)
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=init_worker,
                                                       initargs=pool_args) as pool:
            for job, error in pool.imap_unordered(run_job, pending):
                if error:
                    failures.append(job)
                    print(f"FAILED {job.run} {job.seed} {job.precision}\n{error}", flush=True)
                    continue
                done[job.destination] = cached_result(job)
                print(f"{len(done)}/{len(jobs)} {job.run} {job.seed} {job.precision}", flush=True)
                if len(done) % 4 == 0:
                    summary(output, local, done, jobs)
    summary(output, local, done, jobs)
    if failures:
        raise SystemExit(f"{len(failures)} models failed. Completed results are in {output}")
    print(f"Evaluated {len(done)} models: {output}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
