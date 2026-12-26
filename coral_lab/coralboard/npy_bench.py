#!/usr/bin/env python3
"""Measure first and warm inference latency on the Coralboard for a preprocessed .npy input.

This is the Coralboard counterpart of edge_npy_bench.py: same input file, same number of
runs, same JSON keys. Run it on the board inside the sl2610-examples virtual environment,
after image_classification/setup_demo.py has downloaded the model.

Two times are reported for each run:
  infer  the runtime's inference call, the section run_cli.py prints as "Time:"
  total  copying the input to a device buffer + infer + reading the output
The mean CPU time of this process during "total", over all threads, is also reported.
"""
import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

MODEL_DIR = Path("models/Synaptics/mobilenet_v2-int8-torq")
NPU = Path("/sys/class/devfreq/f7600000.synpu")
TEMPERATURE = Path("/sys/class/thermal/thermal_zone0/temp")
# Output quantization used by run_cli.py; the .vmfb does not carry it.
OUTPUT_SCALE, OUTPUT_ZERO = 1 / 256, -128


def elapsed_ms(function):
    start = time.perf_counter()
    result = function()
    return (time.perf_counter() - start) * 1000.0, result


def read_number(path, divisor):
    try:
        return int(path.read_text()) / divisor
    except (OSError, ValueError):
        return None


def summary(samples):
    return {"median_ms": statistics.median(samples), "mean_ms": statistics.mean(samples),
            "min_ms": min(samples), "max_ms": max(samples),
            "p95_ms": float(np.percentile(samples, 95)),
            "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0}


def measure(model, tensor, warmup, runs):
    from torq.runtime import VMFBInferenceRunner

    load_ms, runner = elapsed_ms(lambda: VMFBInferenceRunner(model, device_outputs=True))
    if runner.inputs_info:
        expected = runner.inputs_info[0]
        if tensor.shape != tuple(expected.shape) or tensor.dtype != expected.dtype:
            raise SystemExit(f"The input is {tensor.shape} {tensor.dtype}, but the model expects "
                             f"{tuple(expected.shape)} {np.dtype(expected.dtype)}")

    def run():
        cpu_start = time.process_time()
        # The default dmabuf allocator needs inputs in device buffers.
        copy_ms, source = elapsed_ms(lambda: runner.allocate_device_array(tensor))
        infer_ms, outputs = elapsed_ms(lambda: runner.infer([source]))
        read_ms, output = elapsed_ms(lambda: np.array(outputs[0].to_host()).reshape(-1))
        cpu_ms = (time.process_time() - cpu_start) * 1000.0
        return infer_ms, copy_ms + infer_ms + read_ms, cpu_ms, output

    first_infer, first_total, _, raw = run()
    for _ in range(warmup):
        run()
    infer, total, cpu, changed = [], [], [], 0
    for _ in range(runs):
        infer_ms, total_ms, cpu_ms, output = run()
        infer.append(infer_ms)
        total.append(total_ms)
        cpu.append(cpu_ms)
        changed += not np.array_equal(output, raw)
    return {
        "load_ms": load_ms, "first_invoke_ms": first_infer, "first_total_ms": first_total,
        **{f"warm_{key}": value for key, value in summary(infer).items()},
        **{f"warm_total_{key}": value for key, value in summary(total).items()},
        "warm_cpu_mean_ms": statistics.mean(cpu),
        "samples_ms": infer, "samples_total_ms": total, "runs_with_different_output": changed,
    }, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Preprocessed input tensor saved as .npy")
    parser.add_argument("--examples", type=Path, default=Path("/home/root/sl2610-examples"))
    parser.add_argument("--model", type=Path, help="Default: the MobileNetV2 of the examples")
    parser.add_argument("--labels", type=Path, help="Default: labels.json next to that model")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed runs after the first one")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--output", type=Path, help="Save the full result as JSON")
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must not be negative and --runs must be positive")
    model = args.model or args.examples / MODEL_DIR / "MobileNetv2_int8.vmfb"
    labels_path = args.labels or args.examples / MODEL_DIR / "labels.json"
    if args.output and args.output.resolve() in [p.resolve() for p in (args.input, model, labels_path)]:
        parser.error("Choose an output file distinct from the input files")

    tensor = np.load(args.input, allow_pickle=False)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]
    model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()

    sys.path.insert(0, str(args.examples.resolve()))
    from app_utils.npu import configure_npu_userspace_frequency

    # The runtime raises min_freq itself while it is active, so configure_npu_userspace_frequency("min")
    # called right after inference keeps the clock at its maximum. Remember the idle value instead.
    idle_hz = read_number(NPU / "min_freq", 1)
    ok, message = configure_npu_userspace_frequency("max")
    if not ok:
        raise SystemExit(f"Could not raise the NPU clock: {message}")
    try:
        temperature_before = read_number(TEMPERATURE, 1000)
        result, raw = measure(model, tensor, args.warmup, args.runs)
        npu_mhz, temperature_after = read_number(NPU / "cur_freq", 1e6), read_number(TEMPERATURE, 1000)
    finally:
        (NPU / "userspace" / "set_freq").write_text(str(int(idle_hz)))

    top = [{"id": int(i), "raw": int(raw[i]), "score": OUTPUT_SCALE * (int(raw[i]) - OUTPUT_ZERO),
            "label": labels[i]}
           for i in np.argsort(-raw.astype(np.int32), kind="stable")[:5]]
    report = {
        "model": model.name, "model_sha256": model_sha256,
        "input": args.input.name, "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "platform": platform.platform(), "python": platform.python_version(),
        "device": "torq", "torq_runtime": version("torq-runtime"), "npu_mhz": npu_mhz,
        "temperature_before_c": temperature_before, "temperature_after_c": temperature_after,
        "timing_scope": "Synchronous VMFBInferenceRunner.infer(); warm_total_* also include "
                        "copying the input to a device buffer and reading the output.",
        "warmup": args.warmup, "runs": args.runs, **result, "top5": top,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"model         {model.name} ({model_sha256[:8]})")
    print(f"input         {args.input.name} ({report['input_sha256'][:8]})")
    print(f"runtime       torq {report['torq_runtime']}, NPU {npu_mhz} MHz, "
          f"{temperature_before} -> {temperature_after} C")
    print(f"load          {result['load_ms']:.3f} ms")
    print(f"first infer   {result['first_invoke_ms']:.3f} ms (total {result['first_total_ms']:.3f} ms)")
    for name, prefix in (("infer", "warm_"), ("total", "warm_total_")):
        print(f"warm {name}    " + "  ".join(f"{key} {result[f'{prefix}{key}_ms']:.3f}"
                                            for key in ("median", "p95", "min", "max", "stdev"))
              + f" ms ({args.runs} runs after {args.warmup} warm-up)")
    print(f"warm CPU time mean {result['warm_cpu_mean_ms']:.3f} ms per run")
    for item in top:
        print(f"  {item['id']:>4}  {item['score']:.6f} ({item['raw']:>4})  {item['label']}")
    if result["runs_with_different_output"]:
        print(f"WARNING: {result['runs_with_different_output']} of {args.runs} runs gave a "
              "different output from the first run.")
    if raw.min() == raw.max():
        print("WARNING: every output value is the same, so the classification is not valid.")


if __name__ == "__main__":
    main()
