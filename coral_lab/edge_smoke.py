#!/usr/bin/env python3
"""Measure warm invoke latency for Coral's uint8 MobileNet bird classifier."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path


def require_edge_op(model):
    """The CPU interpreter must encounter the compiled Edge TPU custom op."""
    from tflite_runtime.interpreter import Interpreter

    try:
        cpu = Interpreter(model_content=model)
        cpu.allocate_tensors()
    except (RuntimeError, ValueError) as exc:
        if "edgetpu-custom-op" not in str(exc):
            raise
    else:
        raise ValueError("The model initialized on CPU alone. Supply the compiled "
                         "MobileNet file ending in _edgetpu.tflite.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default=":0", help="PyCoral selector, e.g. usb:0 or pci:0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--output", type=Path, help="Save the JSON also at this path")
    args = parser.parse_args()
    if min(args.runs, args.warmup) < 1:
        parser.error("--runs and --warmup must be positive")
    if args.output and args.output.resolve() in (args.model.resolve(), args.image.resolve()):
        parser.error("Choose an output file distinct from the model and image")

    import numpy as np
    from PIL import Image
    from pycoral.adapters import classify, common
    from pycoral.utils import edgetpu

    model = args.model.read_bytes()
    require_edge_op(model)
    interpreter = edgetpu.make_interpreter(model, device=args.device)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()[0]
    shape = details["shape"]
    if details["dtype"] != np.uint8 or len(shape) != 4 or shape[0] != 1 or shape[-1] != 3:
        raise ValueError("Expected the uint8 batch-one NHWC RGB MobileNet classifier")
    scale, zero = details["quantization"]
    if scale <= 0:
        raise ValueError("Expected a quantized MobileNet input")
    with Image.open(str(args.image)) as image:
        resized = image.convert("RGB").resize(common.input_size(interpreter),
                                              getattr(Image, "Resampling", Image).LANCZOS)
    # Coral's iNaturalist bird model uses (pixel - 128) / 128 before quantization.
    pixels = np.asarray(resized, dtype=np.float32)
    image_tensor = np.clip((pixels - 128.0) / (128.0 * scale) + zero, 0, 255).astype(np.uint8)
    common.set_input(interpreter, image_tensor)

    for _ in range(args.warmup):
        interpreter.invoke()
    samples = []
    for _ in range(args.runs):
        start = time.perf_counter()
        interpreter.invoke()
        samples.append((time.perf_counter() - start) * 1000.0)

    top = classify.get_classes(interpreter, top_k=1)[0]
    report = {
        "model": args.model.name, "model_sha256": hashlib.sha256(model).hexdigest(),
        "image": args.image.name, "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
        "device_selector": args.device, "edgetpu_runtime": str(edgetpu.get_runtime_version()),
        "warmup": args.warmup, "runs": args.runs,
        "timing_scope": "Synchronous interpreter.invoke(); includes any CPU ops in the compiled graph.",
        "warm_median_ms": statistics.median(samples), "warm_p95_ms": float(np.percentile(samples, 95)),
        "samples_ms": samples, "top1_id": int(top.id), "top1_score": float(top.score),
    }
    result = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
