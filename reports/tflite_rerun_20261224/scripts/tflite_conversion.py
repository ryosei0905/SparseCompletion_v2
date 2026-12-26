"""Convert a fixed-shape RGB ONNX model into named, builtin-only TFLite models."""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading

import numpy as np


def convert(onnx_path, images_nhwc, directory, outputs):
    import tensorflow as tf
    import onnx
    from onnxsim import simplify
    from onnx2tf import convert as onnx_to_tf

    # Providing the check images locally also keeps conversion offline.
    sample_path = directory / "calibration_image_sample_data_20x128x128x3_float32.npy"
    np.save(sample_path, images_nhwc[np.arange(20) % len(images_nhwc)])
    simplified, valid = simplify(str(onnx_path))
    if not valid:
        raise ValueError(f"ONNX simplification failed: {onnx_path}")
    onnx.save(simplified, str(onnx_path))
    previous = os.getcwd()
    previous_stack_size = threading.stack_size(64 * 1024 * 1024)
    try:
        os.chdir(directory)
        with ThreadPoolExecutor(max_workers=1) as pool:
            keras = pool.submit(onnx_to_tf, input_onnx_file_path=str(onnx_path),
                                output_folder_path=str(directory), output_signaturedefs=True,
                                disable_model_save=True, not_use_onnxsim=True, verbosity="error").result()
    finally:
        os.chdir(previous)
        threading.stack_size(previous_stack_size)

    module = tf.Module()
    module.model = keras
    signature = tf.TensorSpec((1, *images_nhwc.shape[1:]), tf.float32, name="image")

    @tf.function(input_signature=[signature])
    def predict(image):
        return dict(zip(outputs, module.model(image, training=False)))

    # The Windows MLIR/FlatBuffer pipeline is exercised through a SavedModel.
    # Both conversions use the same trained graph and serving signature.
    saved = str(directory / "named_saved_model")
    module.captured_variables = list(predict.get_concrete_function().variables)
    tf.saved_model.save(module, saved, signatures={"serving_default": predict})
    binaries = {}
    for precision in ("fp32", "fp16"):
        converter = tf.lite.TFLiteConverter.from_saved_model(saved)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if precision == "fp16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        binaries[precision] = converter.convert()
    return binaries


def configure_threads(threads):
    import tensorflow as tf
    import torch

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    torch.set_num_threads(threads)
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
