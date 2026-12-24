#!/usr/bin/env python3
"""Compare three int8 input conversions of sl2610-examples' image_classification/run_cli.py.

Run on the board inside the sl2610-examples virtual environment, after
image_classification/setup_demo.py has downloaded the model. The example files are not changed.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ORIGINAL = "input_data - 127"
VARIANTS = {
    "-127": ORIGINAL,
    "-127 + clip": "np.clip(input_data - 127, -128, 127)",
    "-128": "input_data - 128",
}


def top1(demo, source, image):
    # run_cli.py finds app_utils relative to __file__, so keep its path while running the edited text.
    path = demo / "run_cli.py"
    code = f"exec(compile({source!r}, {str(path)!r}, 'exec'), {{'__name__': '__main__', '__file__': {str(path)!r}}})"
    done = subprocess.run([sys.executable, "-c", code, "--image", f"../samples/{image}.jpg"],
                          cwd=demo, capture_output=True, text=True)
    match = re.search(r"^ +1\. (.+) : ([0-9.]+)$", done.stdout, re.MULTILINE)
    if done.returncode or not match:
        raise SystemExit(f"run_cli.py failed for {image}:\n{done.stdout}{done.stderr}")
    return match[1], float(match[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path, nargs="?", default=Path("/home/root/sl2610-examples"))
    parser.add_argument("--images", nargs="+", default=["goldfish", "cat"], help="Names in samples/, without .jpg")
    args = parser.parse_args()

    demo = args.examples.resolve() / "image_classification"
    original = (demo / "run_cli.py").read_text(encoding="utf-8")
    if original.count(ORIGINAL) != 1:
        raise SystemExit(f"Expected one '{ORIGINAL}' in {demo / 'run_cli.py'}. The example may already be fixed.")

    print("| image | conversion | top-1 | score | int8 output |")
    print("| --- | --- | --- | ---: | ---: |")
    for image in args.images:
        for name, expression in VARIANTS.items():
            label, score = top1(demo, original.replace(ORIGINAL, expression), image)
            # The example converts the int8 output q to a score with (q + 128) / 256.
            print(f"| {image} | {name} | {label} | {score:.6f} | {round(score * 256) - 128} |", flush=True)


if __name__ == "__main__":
    main()
