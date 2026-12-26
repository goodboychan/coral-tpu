#!/usr/bin/env python3
"""Classify live camera frames on the Mendel Dev Board and time each step.

Run it on the board with the uint8 bird model from fetch_assets.py. No display is needed:
results are printed as text. Stop it with Ctrl+C, or set --seconds.

Times reported for each frame, after a short warm-up:
  input   copying the RGB frame into the model's input tensor
  invoke  the synchronous interpreter.invoke() call
  output  reading the scores and picking the top class
  age     from the camera driver's timestamp to the finished result, which also covers
          cropping, scaling, color conversion, and waiting for the previous frame

"clip" is the share of pixels with a color channel at 250 or more. A high value means the
image is overexposed, which can make the class wrong.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

import numpy as np  # noqa: E402
from pycoral.utils import edgetpu  # noqa: E402

CAPTURE = (640, 480, 30)  # width, height, frames per second
WARMUP_FRAMES = 10


def pipeline_text(device, width, height, rotate):
    capture_width, capture_height, fps = CAPTURE
    side = (capture_width - capture_height) // 2
    return (
        f"v4l2src device={device} ! "
        f"video/x-raw,format=YUY2,width={capture_width},height={capture_height},framerate={fps}/1 ! "
        # Keep only the newest frame, so a slow step drops frames instead of adding delay.
        "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
        f"videocrop left={side} right={side} ! videoscale ! "
        f"video/x-raw,width={width},height={height} ! videoconvert ! "
        + ("videoflip method=rotate-180 ! " if rotate else "")
        + f"video/x-raw,format=RGB,width={width},height={height} ! "
        "appsink name=sink max-buffers=1 drop=true sync=false"
    )


def milliseconds(start, end):
    return (end - start) * 1000.0


def summarize(name, samples):
    return {"median_" + name + "_ms": statistics.median(samples),
            "p95_" + name + "_ms": float(np.percentile(samples, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("labels", type=Path, help="Text file with one class name per line")
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--rotate", action="store_true", help="Turn the image by 180 degrees")
    parser.add_argument("--threshold", type=float, default=0.5, help="Hide classes below this score")
    parser.add_argument("--seconds", type=float, default=20.0, help="0 runs until Ctrl+C")
    parser.add_argument("--save-frame", type=Path, help="Save the last model input as an image")
    parser.add_argument("--output", type=Path, help="Save the timing summary as JSON")
    args = parser.parse_args()

    labels = args.labels.read_text(encoding="utf-8").splitlines()
    interpreter = edgetpu.make_interpreter(str(args.model), device="pci:0")
    interpreter.allocate_tensors()
    source = interpreter.get_input_details()[0]
    target = interpreter.get_output_details()[0]
    _, height, width, channels = source["shape"]
    # With this quantization the camera's 0-255 values are already the model's input values.
    if source["dtype"] != np.uint8 or channels != 3 or source["quantization"] != (0.0078125, 128):
        parser.error("The model needs uint8 RGB input with scale 1/128 and zero point 128")
    if len(labels) != target["shape"][-1]:
        parser.error("The label file has {} lines, but the model has {} classes".format(
            len(labels), target["shape"][-1]))
    scale, zero = target["quantization"]

    Gst.init(None)
    pipeline = Gst.parse_launch(pipeline_text(args.camera, width, height, args.rotate))
    sink = pipeline.get_by_name("sink")
    bus = pipeline.get_bus()
    times = {"input": [], "invoke": [], "output": [], "age": []}
    frame, frames, measured_from, last_shown, last_label = None, 0, None, 0.0, None
    pipeline.set_state(Gst.State.PLAYING)
    begin = time.monotonic()
    try:
        while not args.seconds or time.monotonic() - begin < args.seconds:
            sample = sink.emit("try-pull-sample", 3 * Gst.SECOND)
            if sample is None:
                message = bus.pop_filtered(Gst.MessageType.ERROR)
                reason = message.parse_error()[0].message if message else "no frame for 3 seconds"
                raise SystemExit("Camera stopped: " + reason)
            buffer = sample.get_buffer()
            frame = np.frombuffer(buffer.extract_dup(0, buffer.get_size()), np.uint8)
            frame = frame.reshape(1, height, width, 3)

            start = time.perf_counter()
            interpreter.set_tensor(source["index"], frame)
            ready = time.perf_counter()
            interpreter.invoke()
            done = time.perf_counter()
            raw = interpreter.get_tensor(target["index"])[0]
            best = int(raw.argmax())
            end = time.perf_counter()
            age = (pipeline.get_clock().get_time() - pipeline.get_base_time() - buffer.pts) / 1e6

            frames += 1
            if frames <= WARMUP_FRAMES:
                measured_from = time.monotonic()
                continue
            for name, value in (("input", milliseconds(start, ready)), ("invoke", milliseconds(ready, done)),
                                ("output", milliseconds(done, end)), ("age", age)):
                times[name].append(value)
            score = float(scale * (int(raw[best]) - zero))
            label = labels[best] if score >= args.threshold else "(nothing above the threshold)"
            now = time.monotonic()
            # Print when the class changes, and otherwise once per second.
            if now - last_shown >= 1.0 or (label != last_label and now - last_shown >= 0.2):
                clipped = (frame[0].max(axis=2) >= 250).mean()
                print("{:6.1f} s  {:.2f}  {:<50} invoke {:5.2f} ms  age {:5.1f} ms  clip {:3.0%}".format(
                    now - begin, score, label, times["invoke"][-1], age, clipped), flush=True)
                last_shown, last_label = now, label
    except KeyboardInterrupt:
        print()
    finally:
        pipeline.set_state(Gst.State.NULL)

    count = len(times["invoke"])
    if count < 2:
        sys.exit("Too few frames to summarize")
    report = {"model": args.model.name, "camera": args.camera, "capture": "{}x{} at {} fps".format(*CAPTURE),
              "edgetpu_runtime": str(edgetpu.get_runtime_version()), "frames": count,
              "frames_per_second": count / (time.monotonic() - measured_from)}
    for name, samples in times.items():
        report.update(summarize(name, samples))
    print("\n{} frames, {:.1f} per second".format(count, report["frames_per_second"]))
    for name in times:
        print("{:<7} median {:6.2f} ms  p95 {:6.2f} ms".format(
            name, report["median_" + name + "_ms"], report["p95_" + name + "_ms"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.save_frame:
        from PIL import Image

        Image.fromarray(frame[0]).save(str(args.save_frame))


if __name__ == "__main__":
    main()
