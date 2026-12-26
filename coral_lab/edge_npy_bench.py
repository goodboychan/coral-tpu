#!/usr/bin/env python3
"""Measure first and warm invoke latency for a preprocessed .npy input.

Use a model compiled for the Edge TPU with --device usb:0 or pci:0, or the
uncompiled .tflite with --device cpu to get a reference on the host CPU.
The CPU reference needs ai-edge-litert: tflite_runtime 2.5 gives wrong results
for models whose fully connected weights are quantized per channel.
"""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from edge_smoke import require_edge_op


def elapsed_ms(function):
    start = time.perf_counter()
    result = function()
    return (time.perf_counter() - start) * 1000.0, result


def make_interpreter(model, device):
    """Return an interpreter with its tensors allocated, and the runtime version."""
    if device == "cpu":
        from ai_edge_litert.interpreter import Interpreter

        interpreter, runtime = Interpreter(model_content=model), None
    else:
        from pycoral.utils import edgetpu

        interpreter = edgetpu.make_interpreter(model, device=device)
        runtime = str(edgetpu.get_runtime_version())
    interpreter.allocate_tensors()
    return interpreter, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path, help="Preprocessed input tensor saved as .npy")
    parser.add_argument("--labels", type=Path, help='JSON file with a "labels" list')
    parser.add_argument("--device", default="usb:0", help="usb:0, pci:0, or cpu")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed runs after the first one")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--output", type=Path, help="Save the full result as JSON")
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must not be negative and --runs must be positive")
    sources = [path.resolve() for path in (args.model, args.input, args.labels) if path]
    if args.output and args.output.resolve() in sources:
        parser.error("Choose an output file distinct from the input files")

    model = args.model.read_bytes()
    tensor = np.load(str(args.input), allow_pickle=False)
    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"] if args.labels else None
    if args.device != "cpu":
        require_edge_op(model)

    load_ms, (interpreter, runtime) = elapsed_ms(lambda: make_interpreter(model, args.device))
    source = interpreter.get_input_details()[0]
    target = interpreter.get_output_details()[0]
    if tensor.shape != tuple(source["shape"]) or tensor.dtype != source["dtype"]:
        raise ValueError("The input is {} {}, but the model expects {} {}".format(
            tensor.shape, tensor.dtype, tuple(source["shape"]), np.dtype(source["dtype"])))

    def run():
        # The Edge TPU runtime converts int8 inputs in place, so a reused input
        # buffer gives a wrong result on every second run. Set it each time.
        interpreter.set_tensor(source["index"], tensor)
        duration, _ = elapsed_ms(interpreter.invoke)
        return duration, interpreter.get_tensor(target["index"])[0].copy()

    first_ms, raw = run()
    for _ in range(args.warmup):
        run()
    samples, changed = [], 0
    for _ in range(args.runs):
        duration, output = run()
        samples.append(duration)
        changed += not np.array_equal(output, raw)
    scale, zero = target["quantization"]
    top = [{"id": int(i), "raw": int(raw[i]), "score": float(scale * (int(raw[i]) - zero)),
            "label": labels[i] if labels else None}
           for i in np.argsort(-raw.astype(np.int32), kind="stable")[:5]]
    report = {
        "model": args.model.name, "model_sha256": hashlib.sha256(model).hexdigest(),
        "input": args.input.name, "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "platform": platform.platform(), "python": platform.python_version(),
        "device": args.device, "edgetpu_runtime": runtime,
        "timing_scope": "Synchronous interpreter.invoke(); excludes setting and reading tensors.",
        "load_ms": load_ms, "first_invoke_ms": first_ms,
        "warmup": args.warmup, "runs": args.runs,
        "warm_median_ms": statistics.median(samples), "warm_mean_ms": statistics.mean(samples),
        "warm_min_ms": min(samples), "warm_max_ms": max(samples),
        "warm_p95_ms": float(np.percentile(samples, 95)),
        "warm_stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "samples_ms": samples, "runs_with_different_output": changed, "top5": top,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("model         {} ({})".format(report["model"], report["model_sha256"][:8]))
    print("device        {}".format(args.device))
    print("load          {:.3f} ms".format(load_ms))
    print("first invoke  {:.3f} ms".format(first_ms))
    print("warm invoke   " + "  ".join("{} {:.3f}".format(name, report["warm_{}_ms".format(name)])
                                         for name in ("median", "p95", "min", "max", "stdev"))
          + " ms ({} runs after {} warm-up)".format(args.runs, args.warmup))
    for item in top:
        print("  {:>4}  {:.6f} ({:>4})  {}".format(item["id"], item["score"], item["raw"],
                                                    item["label"] or ""))
    if changed:
        print("WARNING: {} of {} runs gave a different output from the first run.".format(
            changed, args.runs))
    if raw.min() == raw.max():
        print("WARNING: every output value is the same, so the classification is not valid.")


if __name__ == "__main__":
    main()
