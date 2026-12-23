"""Export matched main-only models and evaluate TFLite on the same sensor test split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from time import perf_counter

import numpy as np
import torch

from dataset import CrossingDataset, IMG_SIZE
from depth_lightweight import MODELS
from evaluate_v3 import evaluate_model
from export_onnx import ExportWrapper
from final_baseline import CONDITIONS, digest, write_json
from model import MultiTaskNet


OUTPUTS = ("depth", "objectness", "keypoints", "light")
THREADS = 4
FP32_TOLERANCE = {"depth": .005, "objectness": .002, "keypoints": .0002, "light": .002}


def export_onnx(weights, samples, directory, decoder_ch):
    import onnx
    import onnxruntime as ort

    options = {**MODELS["lightweight"], "decoder_ch": decoder_ch}
    network = MultiTaskNet(pretrained=False, **options).eval()
    network.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    wrapper = ExportWrapper(network, OUTPUTS).eval()
    path = directory / "multitask.onnx"
    torch.onnx.export(wrapper, samples[:1], str(path), input_names=["image"],
                      output_names=list(OUTPUTS), opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = THREADS
    session = ort.InferenceSession(str(path), session_options, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        refs = [dict(zip(OUTPUTS, (v.numpy() for v in wrapper(image[None])))) for image in samples]
    for image, expected in zip(samples, refs):
        result = session.run(list(OUTPUTS), {"image": image[None].numpy()})
        for name, actual in zip(OUTPUTS, result):
            np.testing.assert_allclose(actual, expected[name], atol=FP32_TOLERANCE[name], rtol=0)
    return path, refs


def convert(onnx_path, samples, directory):
    import tensorflow as tf
    from onnx2tf import convert as onnx_to_tf

    # onnx2tf uses this local calibration filename for conversion checks.
    np.save(directory / "calibration_image_sample_data_20x128x128x3_float32.npy",
            np.asarray(samples.permute(0, 2, 3, 1)).copy())
    previous = Path.cwd()
    try:
        os.chdir(directory)
        sys.setrecursionlimit(10000)
        threading.stack_size(64 * 1024 * 1024)
        with ThreadPoolExecutor(max_workers=1) as pool:
            keras = pool.submit(onnx_to_tf, input_onnx_file_path=str(onnx_path),
                                output_folder_path=str(directory), output_signaturedefs=True,
                                disable_model_save=True, verbosity="warn").result()
    finally:
        os.chdir(previous)

    module = tf.Module()
    module.model = keras
    height, width = IMG_SIZE

    @tf.function(input_signature=[tf.TensorSpec([1, height, width, 3], tf.float32, name="image")])
    def predict(image):
        return dict(zip(OUTPUTS, module.model(image, training=False)))

    saved = str(directory / "named_saved_model")
    tf.saved_model.save(module, saved, signatures={"serving_default": predict.get_concrete_function()})
    binaries = {}
    for precision in ("fp32", "fp16"):
        converter = tf.lite.TFLiteConverter.from_saved_model(saved)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if precision == "fp16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        binaries[precision] = converter.convert()
    return binaries


class TFLiteModel:
    def __init__(self, binary):
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(model_content=binary, num_threads=THREADS)
        self.interpreter.allocate_tensors()
        signatures = self.interpreter.get_signature_list()
        signature, = signatures
        if (signatures[signature]["inputs"] != ["image"]
                or set(signatures[signature]["outputs"]) != set(OUTPUTS)):
            raise ValueError(f"Unexpected TFLite signature: {signatures}")
        self.predict = self.interpreter.get_signature_runner(signature)
        self.seconds = []

    def eval(self):
        return self

    def infer(self, image):
        image = image.permute(0, 2, 3, 1).contiguous().numpy()
        start = perf_counter()
        out = self.predict(image=image)
        self.seconds.append(perf_counter() - start)
        if out["depth"].shape[-1] == 1:
            out["depth"] = out["depth"].transpose(0, 3, 1, 2)
        return out

    def __call__(self, image):
        out = self.infer(image)
        out["keypoints_reg"] = out.pop("keypoints")
        return {key: torch.from_numpy(value.copy()) for key, value in out.items()}


def verify_signatures(model, samples, expected, precision):
    errors = {name: 0.0 for name in OUTPUTS}
    for image, reference in zip(samples, expected):
        output = model.infer(image[None])
        for name in OUTPUTS:
            actual = output[name]
            if actual.shape != reference[name].shape or not np.isfinite(actual).all():
                raise ValueError(f"TFLite output {name} is nonfinite or has the wrong shape: {actual.shape}")
            if precision == "fp32":
                np.testing.assert_allclose(actual, reference[name], atol=FP32_TOLERANCE[name], rtol=0)
            errors[name] = max(errors[name], float(np.abs(actual - reference[name]).max()))
    model.seconds.clear()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    for name in ("weights", "manifest", "coco", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--decoder-ch", type=int, nargs=4, default=(256, 128, 64, 32))
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    validation = CrossingDataset(args.manifest, "val", args.coco)
    samples = torch.stack([validation[i]["image"] for i in np.linspace(0, len(validation)-1, 20, dtype=int)])
    order = args.condition.split("/")[1]
    test = CrossingDataset(args.manifest, "test", args.coco, kpt_order=order,
                           return_raw_order=order == "canonical")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tflite-", dir=args.output) as temp:
        directory = Path(temp).resolve()
        onnx_path, refs = export_onnx(args.weights, samples, directory, args.decoder_ch)
        binaries = convert(onnx_path, samples, directory)
        formats = {}
        for precision, binary in binaries.items():
            model = TFLiteModel(binary)
            differences = verify_signatures(model, samples, refs, precision)
            result = evaluate_model(model, test, device="cpu", batch_size=1, num_workers=0,
                                    final_breakdown=True, entrance_breakdown=True)
            elapsed = np.asarray(model.seconds) * 1000
            formats[precision] = {
                "bytes": len(binary), "max_abs_conversion_error": differences,
                "test": result, "pc_invoke_median_ms": float(np.median(elapsed)),
                "pc_invoke_p90_ms": float(np.percentile(elapsed, 90)),
            }
        for precision, binary in binaries.items():
            temporary = directory / f"multitask_{precision}.tflite"
            temporary.write_bytes(binary)
            temporary.replace(args.output / temporary.name)
        write_json(args.output / "tflite_report.json", {
            "model": "lightweight", "decoder_ch": args.decoder_ch, "condition": args.condition,
            "checkpoint_sha256": digest(args.weights), "test_images": len(test),
            "input": "NHWC float32 RGB [0,1]", "outputs": list(OUTPUTS),
            "pc_cpu_threads": THREADS, "formats": formats,
        })
        print(f"TFLite and comparison saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
