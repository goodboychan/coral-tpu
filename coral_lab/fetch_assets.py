"""Fetch the official precompiled bird classifier, sample image, and labels."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

REVISION = "104342d2d3480b3e66203073dac24f4e2dbb4c41"
URL = f"https://raw.githubusercontent.com/google-coral/test_data/{REVISION}/"
FILES = {
    "mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite": "5b468dfe63ce4d79056bb19b953529e25df0a8d841b204c626576a1b8bd36afe",
    "inat_bird_labels.txt": "a16108dfe3f8daff015b87a97ab6a17e717b9b1bccd719f6d8f747746d7b9277",
    "parrot.jpg": "a8fba9e7e29439fa414c13129aad661f2289ff891231920a7c33641b076f1833",
}


def fetch(directory, name, expected):
    target = directory / name
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Existing file differs from the official asset: {target}")
        return
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        part = Path(temp.name)
    try:
        digest = hashlib.sha256()
        with urlopen(URL + name, timeout=60) as response, part.open("wb") as output:
            while chunk := response.read(256 * 1024):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Downloaded file failed its SHA-256 check: {name}")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        fetch(directory, name, expected)
        print(f"Verified {directory / name}")


if __name__ == "__main__":
    main()
