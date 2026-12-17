"""Compare quantization of the saved GT/raw four-stage lightweight model."""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock
from PIL import Image

from evaluate_branch_tflite import read_rows, write_json, write_rows
from export_branch_tflite import IMAGE_SHAPE, ROOT, SAMPLE_CLASSES, digest, git, read_json
from final_baseline import final_inputs


SOURCE_BRANCH = "2026-12-15-integrated-mobile-comparison-v1"
RUN = Path("integrated_search_depth_mask/runs/gt_raw/cba54ab97556df5a8042")
CATALOGUE = Path("integrated_search_depth_mask/mobile/encoder_decoder/gt_raw/tflite")
EXPERIMENT = "integrated_tflite_quantization_v1"
RECIPES = {"int8": "static_wi8_ai8", "int8-int16": "static_wi8_ai16"}
PRECISIONS = ("fp16", *RECIPES)
CALIBRATION_PER_CLASS = 32
FLOAT_DEPTH_SCOPE = r"(?i)softplus"


def read_sources(local, seeds):
    run = local / RUN
    lock = read_json(run / "selection_lock.json")["selected"]
    catalogue = local / CATALOGUE
    sources = []
    for seed in seeds:
        row, = [row for row in read_rows(catalogue / "summary.csv")
                if row["run"] == RUN.as_posix() and int(row["seed"]) == seed]
        folder = catalogue / row["output"]
        report = read_json(folder / "tflite_report.json")
        entry = lock[str(seed)]
        if (row["status"] != "verified" or report["branch"] != SOURCE_BRANCH
                or report["condition"] != "gt/raw" or report["run"] != RUN.as_posix()
                or report["seed"] != seed or report["selected_epoch"] != entry["epoch"]
                or report["checkpoint_sha256"] != entry["sha256"]):
            raise ValueError(f"Export does not match the saved selection for seed {seed}")
        for precision in ("fp32", "fp16"):
            source = folder / f"multitask_{precision}.tflite"
            if digest(source) != report["formats"][precision]["sha256"]:
                raise ValueError(f"Source export hash differs: {source}")
        sources.append((row, folder, report))
    return sources


def calibration_records(rows):
    rng = random.Random(42)
    selected = []
    for light in SAMPLE_CLASSES:
        eligible = sorted((row for row in rows if row["split"] == "train" and row["light"] == light),
                          key=lambda row: row["frame_id"])
        selected.extend(rng.sample(eligible, CALIBRATION_PER_CLASS))
    rng.shuffle(selected)
    if len({row["pixel_sha256"] for row in selected}) != len(selected):
        raise ValueError("Repeated image in calibration data")
    return selected


def load_image(row):
    height, width = IMAGE_SHAPE
    with Image.open(row["img_path"]) as image:
        pixels = image.convert("RGB").resize((width, height), Image.BILINEAR)
        return np.asarray(pixels, dtype=np.float32)[None] / 255


def inspect_graph(path, precision):
    """Record actual operator precision, including unsupported operations kept in float."""
    from tensorflow.lite.python import schema_py_generated as schema

    graph = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    names = {value: name for name, value in vars(schema.BuiltinOperator).items() if name.isupper()}
    tensor_names = {value: name for name, value in vars(schema.TensorType).items() if name.isupper()}
    expected = schema.TensorType.INT16 if precision == "int8-int16" else schema.TensorType.INT8
    layers = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"}
    casts = {"QUANTIZE", "DEQUANTIZE"}
    counts, floats, core = Counter(), Counter(), Counter()
    for index in range(graph.SubgraphsLength()):
        subgraph = graph.Subgraphs(index)
        for number in range(subgraph.OperatorsLength()):
            op = subgraph.Operators(number)
            code = graph.OperatorCodes(op.OpcodeIndex())
            name = names[max(code.DeprecatedBuiltinCode(), code.BuiltinCode())]
            counts[name] += 1
            in_types = [subgraph.Tensors(i).Type() for i in op.InputsAsNumpy() if i >= 0]
            out_types = [subgraph.Tensors(i).Type() for i in op.OutputsAsNumpy() if i >= 0]
            if name in layers:
                core[f"{name}:{tensor_names[in_types[0]]}/{tensor_names[in_types[1]]}"] += 1
                if precision in RECIPES and in_types[:2] != [expected, schema.TensorType.INT8]:
                    raise ValueError(f"{path}: {name} does not use the requested activations/weights")
            if precision in RECIPES and name == "ADD":
                output_names = [subgraph.Tensors(i).Name().decode().lower() for i in op.OutputsAsNumpy()]
                if any("softplus" in name for name in output_names) and schema.TensorType.FLOAT32 not in out_types:
                    raise ValueError(f"{path}: depth Softplus sums must remain float32")
            if name not in casts and schema.TensorType.FLOAT32 in in_types + out_types:
                floats[name] += 1
    if precision in RECIPES and not core:
        raise ValueError(f"No quantized convolution or dense operator found: {path}")
    return {"operator_count": dict(counts), "float32_operators": dict(floats), "core_precision": dict(core)}


def interpreter(path, outputs):
    import tensorflow as tf

    model = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    model.allocate_tensors()
    signature = model.get_signature_list().get("serving_default")
    if signature != {"inputs": ["image"], "outputs": sorted(outputs)}:
        raise ValueError(f"Serving signature changed: {path}: {signature}")
    runner = model.get_signature_runner("serving_default")
    input_detail = runner.get_input_details()["image"]
    if tuple(input_detail["shape"]) != (1, *IMAGE_SHAPE, 3) or input_detail["dtype"] != np.float32:
        raise ValueError(f"RGB float32 input contract changed: {path}")
    if any(detail["dtype"] != np.float32 for detail in runner.get_output_details().values()):
        raise ValueError(f"Float32 output contract changed: {path}")
    return runner


def verify_outputs(path, baseline, precision, images, source_report):
    outputs = source_report["outputs"]
    shapes = source_report["formats"]["fp32"]["output_shapes"]
    predict = interpreter(path, outputs)
    delta = dict.fromkeys(outputs, 0.0)
    depth_p99 = 0.0
    signal_matches = 0
    for image in images:
        got, reference = predict(image=image), baseline(image=image)
        for name in outputs:
            if list(got[name].shape) != shapes[name] or not np.isfinite(got[name]).all():
                raise ValueError(f"Invalid {name} output: {path}")
            difference = np.abs(got[name] - reference[name])
            delta[name] = max(delta[name], float(difference.max()))
            if name == "depth":
                depth_p99 = max(depth_p99, float(np.quantile(difference, .99)))
        signal_matches += int(got["light"].argmax() == reference["light"].argmax())
    return {"sha256": digest(path), "bytes": path.stat().st_size, **inspect_graph(path, precision),
            "smoke_inputs": len(images), "max_abs_vs_fp32": delta, "depth_max_image_p99_abs_vs_fp32_m": depth_p99,
            "signal_argmax_matches": signal_matches}


def export_models(sources, root, precisions, calibration, smoke, identity):
    from litert_quantizer import qtyping, quantizer, recipe

    summaries = []
    for row, source, original in sources:
        output = root / f"seed_{row['seed']}"
        output.mkdir(parents=True, exist_ok=True)
        report_path = output / "tflite_report.json"
        provenance = {**identity, "source_fp32_sha256": original["formats"]["fp32"]["sha256"],
                      "source_fp16_sha256": original["formats"]["fp16"]["sha256"],
                      "checkpoint_sha256": original["checkpoint_sha256"], "outputs": original["outputs"],
                      "input": original["input"], "selected_epoch": original["selected_epoch"], "recipes": RECIPES}
        report = read_json(report_path) if report_path.is_file() else {}
        formats = report["formats"] if report.get("provenance") == provenance else {}
        fp32 = source / "multitask_fp32.tflite"
        predict = interpreter(fp32, original["outputs"])
        for precision in precisions:
            path = output / f"multitask_{precision}.tflite"
            if precision in formats and path.is_file() and digest(path) == formats[precision]["sha256"]:
                print(f"Seed {row['seed']}: reused {precision}", flush=True)
                continue
            with TemporaryDirectory(dir=output) as temporary:
                candidate = Path(temporary) / path.name
                if precision == "fp16":
                    shutil.copyfile(source / path.name, candidate)
                else:
                    converter = quantizer.Quantizer(fp32)
                    converter.load_quantization_recipe(getattr(recipe, RECIPES[precision])())
                    for endpoint in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):
                        converter.update_quantization_recipe(".*", endpoint, algorithm_key="no_quantize")
                    # EXP in exported Softplus spans orders of magnitude. Quantizing
                    # its intermediate sum erased meter-scale depth in validation.
                    converter.update_quantization_recipe(FLOAT_DEPTH_SCOPE, qtyping.TFLOperationName.ALL_SUPPORTED,
                                                         algorithm_key="no_quantize")
                    ranges = converter.calibrate({"serving_default": ({"image": image} for image in calibration)},
                                                 num_threads=4)
                    converter.quantize(ranges, enable_progress_report=False).export_model(candidate)
                formats[precision] = verify_outputs(candidate, predict, precision, smoke, original)
                candidate.replace(path)
            write_json(report_path, {"checkpoint_sha256": original["checkpoint_sha256"],
                                     "outputs": original["outputs"], "light_class_order": original["light_class_order"],
                                     "provenance": provenance, "formats": formats})
            print(f"Seed {row['seed']}: {precision} {formats[precision]['bytes'] / 2**20:.2f} MiB", flush=True)
        summaries.append({**row, "output": output.name})
    write_rows(root / "summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("gt/raw",), default="gt/raw")
    parser.add_argument("--precision", choices=(*PRECISIONS, "all"), nargs="+", default=["all"])
    parser.add_argument("--seed", choices=(42, 43, 44), type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--data-root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if "all" in args.precision and args.precision != ["all"]:
        parser.error("--precision all must be used alone")
    precisions = PRECISIONS if args.precision == ["all"] else tuple(dict.fromkeys(args.precision))
    git_dir = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip())
    workspace = git_dir.parent
    local = workspace / ".local"
    data = args.data_root or workspace / "data"
    output = local / EXPERIMENT
    sys.path.insert(0, str(output / "quantizer_deps"))
    rows, _, dataset = final_inputs(data)
    sources = read_sources(local, tuple(dict.fromkeys(args.seed)))
    selected = calibration_records(rows)
    samples = [{key: row[key] for key in ("frame_id", "session", "light", "split", "pixel_sha256")}
               | {"jpeg_sha256": digest(Path(row["img_path"]))} for row in selected]
    identity = {"dataset": dataset, "calibration": samples, "litert_quantizer": version("litert-quantizer"),
                "calibration_runtime": version("ai-edge-litert"), "tensorflow": version("tensorflow"), "conversion_source_sha256": digest(Path(__file__))}
    print(f"GT/raw: {len(sources)} seeds, {', '.join(precisions)}, {len(selected)} training images for calibration",
          flush=True)
    if args.verify:
        return
    smoke = [np.zeros((1, *IMAGE_SHAPE, 3), dtype=np.float32)]
    smoke.extend(load_image(next(row for row in rows if row["split"] == "val" and row["light"] == light))
                 for light in SAMPLE_CLASSES)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        write_json(output / "calibration.json", identity)
        export_models(sources, output / "exports", precisions, [load_image(row) for row in selected], smoke, identity)
        if not args.export_only:
            subprocess.run([sys.executable, "-u", str(ROOT / "evaluate_branch_tflite.py"),
                            "--local", str(local), "--data-root", str(data), "--condition", args.condition,
                            "--exports", str(output / "exports"), "--output", str(output / "test"),
                            "--cache", str(output / ".test_cache"), "--precision", *precisions,
                            "--workers", "1", "--threads", "4", "--benchmark"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
