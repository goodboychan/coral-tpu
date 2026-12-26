#!/bin/sh
# Compare the built-in Torq NPU with a USB Accelerator plugged into the Coralboard.
# Usage: sh compare_edgetpu.sh [rounds]     (setup: coral_lab/CORALBOARD.md)
# Everything it needs must be in this script's folder, except the sl2610-examples environment.
set -eu
cd "$(dirname "$0")"
rounds=${1:-2}
examples=${EXAMPLES:-/home/root/sl2610-examples}

device=
for path in /sys/bus/usb/devices/*; do
    [ -f "$path/idVendor" ] || continue
    # The ID is 1a6e:089a until the runtime first loads its firmware, then 18d1:9302.
    case "$(cat "$path/idVendor"):$(cat "$path/idProduct")" in
        1a6e:089a | 18d1:9302) device=$path ;;
    esac
done
if [ -z "$device" ]; then
    echo "No USB Accelerator found. Plug it into the board's USB host port." >&2
    exit 1
fi
echo "USB Accelerator: $(cat "$device/speed") Mb/s"

mkdir -p results
round=1
while [ "$round" -le "$rounds" ]; do
    echo
    echo "=== Torq, round $round"
    "$examples/.venv/bin/python" npy_bench.py sample_input.npy --examples "$examples" \
        --model MobileNetV2_int8_sl2610.vmfb --labels labels.json --output "results/torq$round.json"
    echo
    echo "=== USB Accelerator, round $round"
    PYTHONPATH=python python3 edge_npy_bench.py MobileNetV2_uint8io_edgetpu.tflite \
        sample_input_uint8.npy --labels labels.json --device usb:0 --library ./libedgetpu.so.1 \
        --output "results/edgetpu$round.json"
    round=$((round + 1))
done
