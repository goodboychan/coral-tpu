# Week 1 · First Inference on the GX10 and Coral

Running the setup script on the GX10 creates a workspace in `~/workspace/coral-tpu`. This week, record separate results for JAX on the GX10, two physical Edge TPU devices, and an SL2610-series Coralboard. The text around each command block says which machine to run it on.

| Where to run | First check | Result to keep |
| --- | --- | --- |
| GX10 | JAX operations and StableHLO generation | Host results in `results/host/` |
| Linux host with the USB Accelerator | USB entry in the PyCoral device list, bird photo classification | USB connection type and MobileNetV2 inference time |
| First-generation Coral Dev Board | The same photo classified on the built-in Edge TPU from the Mendel shell | Inference time with the same model and input |
| Synaptics Coralboard | Cat photo classified with Torq on Astra Linux | Board model, SDK, VMFB, classification result |

## Starting on the GX10

```bash
cd ~/workspace/coral-tpu
source .venv-coral/bin/activate
python -c 'import jax; print(jax.__version__, jax.devices())'
ls results/host/
```

The `cpu` or `gpu` shown in the host results is the GX10 device that JAX used. Run the next two experiments on the host with the accelerator and on the board, respectively. Files on the GX10 are not copied to the boards automatically.

## USB Accelerator and Mendel Dev Board

On the USB host, use **Python 3.6–3.9** with the Coral runtime and PyCoral installed. On a new Debian-based host, follow the official USB guide: register the Coral package repository, install `libedgetpu1-std` and `python3-pycoral`, and then reconnect the USB device. On December 25, 2026, the guide's `coral-edgetpu-stable` apt repository returned 404, so check that it is available first. If it is not, the same runtime is available from the [libedgetpu release](https://github.com/google-coral/libedgetpu/releases/tag/release-grouper) on GitHub. For Windows, see [Edge TPU inference result](#edge-tpu-inference-result). Boot the Dev Board into its existing Mendel system, then run `mdt devices` and `mdt shell` on the connected PC to open a shell on the board. If SSH is already set up, you can use that instead. [USB get-started guide](https://coral.ai/docs/accelerator/get-started/) · [Dev Board get-started guide](https://coral.ai/docs/dev-board/get-started/)

The repository on the GX10 has the official MobileNetV2 bird classification model, its labels, and `parrot.jpg` in `assets/edgetpu/`. **On the GX10**, bundle them with the measurement script as shown below. The example sends the bundle to the USB host over SSH, and to Mendel over MDT from the PC connected by USB. If the PC running MDT is not the GX10, copy the bundle to that PC first.

```bash
cd ~/workspace/coral-tpu
mkdir -p results/usb results/devboard
tar -czf results/edge-inputs.tar.gz coral_lab/edge_smoke.py assets/edgetpu
read -r -p 'USB host SSH address (user@host): ' usb_host
scp results/edge-inputs.tar.gz "$usb_host:coral-week1-inputs.tar.gz"
# Run the MDT commands below in a shell on the PC connected to the Dev Board.
mdt devices
mdt push results/edge-inputs.tar.gz
```

On each device, use a `python3` that can import PyCoral. On the **USB host**, set `bundle=~/coral-week1-inputs.tar.gz` and `selector=usb:0`. On the **Dev Board**, connect with `mdt shell`, then set `bundle=~/edge-inputs.tar.gz` and `selector=pci:0`. Then run the following block on both. [Mendel file transfer](https://coral.ai/docs/dev-board/mdt/)

```bash
mkdir -p ~/coral-week1
cd ~/coral-week1
tar -xzf "$bundle"
python3 -c 'from pycoral.utils.edgetpu import list_edge_tpus; print(list_edge_tpus())'
model=assets/edgetpu/mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite
python3 coral_lab/edge_smoke.py "$model" assets/edgetpu/parrot.jpg \
  --device "$selector" --warmup 5 --runs 50 --output mobilenet.json
```

The JSON contains the SHA-256 of the model and image, the class ID, the 50 individual times after warm-up, and p50 and p95. Each measurement covers one synchronous `interpreter.invoke()` call, including any CPU operations in the graph. Look up the class ID in `inat_bird_labels.txt` to compare it with the official example's expected result, `Ara macao (Scarlet Macaw)`. On the USB host, also record the link speed from `lsusb -t`. [Official classification example](https://github.com/google-coral/pycoral/blob/master/examples/classify_image.py)

To collect the USB host result, run `scp "$usb_host:coral-week1/mobilenet.json" results/usb/` on the GX10. For the Dev Board, run `mdt pull coral-week1/mobilenet.json .` on the PC connected through MDT, then put the file in `results/devboard/` in the GX10 repository.

## Running MobileNetV2 on the Synaptics Coralboard

On the PC connected with a USB data cable, find the board with `adb devices -l` and log in with `adb shell`. If several Android devices are connected, pass the Coralboard's identifier with `adb -s SERIAL shell`. In the board's shell, check the current image and free space.

```sh
cat /etc/astra_version
df -h /home/root
```

The vendor's current examples target Astra SDK 2.5.0 on the I/O Edition and 2.7.0 on the Coralboard SL (`c8c7712`, 2026-12-14). On an older image, use the example release that matches the installed SDK. The commands below assume **the board is online and runs a compatible version**. Run them in `/home/root`, which has more storage. [Connecting to the board](https://developers.google.com/coral/products/SL2610-get-started) · [Synaptics supported images and base environment](https://github.com/synaptics-astra-demos/sl2610-examples) · [Image classification example](https://github.com/synaptics-astra-demos/sl2610-examples/blob/main/image_classification/README.md)

```sh
cd /home/root
test -d sl2610-examples/.git || git clone --recurse-submodules https://github.com/synaptics-astra-demos/sl2610-examples.git
cd sl2610-examples
git submodule update --init --recursive
git rev-parse HEAD
./setup_demos.sh
. .venv/bin/activate
cd image_classification
python setup_demo.py
python run_cli.py --image ../samples/cat.jpg > /home/root/coral-mobilenet.log
cat /home/root/coral-mobilenet.log
```

Results and network setup for the Coralboard SL are in the [Coralboard SL lab notes](CORALBOARD.md).

If your Torq runtime supports repeated inference, run the following from the `sl2610-examples` directory in the same board shell. The code sets the NPU clock to its maximum before measuring. The default dmabuf allocator needs inputs in device buffers, so it sets `device_io=True`. The output is the mean of 30 runs after one warm-up run, using input prepared by the profiler. The bird and cat classification demos use different model weights and inputs, so match the model and input before calculating a speed ratio between the two generations. [Torq profiler](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/torq_runtime.html)

```sh
cd /home/root/sl2610-examples
python - <<'PY'
from app_utils.npu import cleanup_npu_after_inference, setup_npu_for_inference
from torq.runtime import profile_vmfb_inference_time

model = "models/Synaptics/mobilenet_v2-int8-torq/MobileNetv2_int8.vmfb"
setup_npu_for_inference()
try:
    average = profile_vmfb_inference_time(model, n_iters=30, do_warmup=True, device="torq", device_io=True)
finally:
    cleanup_npu_after_inference()
print(f"SL2610 MobileNetV2 warm mean (30 iterations) = {average:.3f} ms")
PY
```

To collect the log from a board connected to the GX10 over USB, run `mkdir -p results/sl2610` in the GX10 repository, then `adb pull /home/root/coral-mobilenet.log results/sl2610/`.

## Compiling models yourself

The official releases of both the first-generation `edgetpu_compiler` and Synaptics `torq-compiler` run on **x86-64 Linux**. The GX10 is ARM64. The two hardware demos above include a precompiled `.tflite` and `.vmfb`, respectively. [Edge TPU Compiler requirements](https://coral.ai/docs/edgetpu/compiler/) · [Torq compiler requirements](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/introduction.html)

- **Edge TPU** · Get `edgetpu_compiler` on an x86-64 PC as shown in [Edge TPU compile result](#edge-tpu-compile-result). To compile the bird model used above, download the uncompiled [bird_quant.tflite](https://github.com/google-coral/test_data/blob/master/mobilenet_v2_1.0_224_inat_bird_quant.tflite) to a lab directory on that PC. Run `mkdir -p compiled`, then the same compiler command with `mobilenet_v2_1.0_224_inat_bird_quant.tflite` as the input. Keep the model and the operation placement log from the output directory.
- **Torq** · On an x86-64 PC, create a separate Python 3.12 virtual environment and install `torq-compiler` and `torq-runtime` versions that match the board's runtime. In the directory with the vendor's MobileNetV2 MLIR file, build with `torq-compile MobileNetV2_int8.mlir -o mobilenetv2_int8.vmfb`. Before deploying to hardware, check the model guide for the `--torq-hw` option and runtime version specified for your board. The commands used for the Coralboard SL are in the [lab notes](CORALBOARD.md#same-model-and-input-on-three-coral-devices). [Torq Quickstart](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/getting_started.html)
- **Google Coral NPU simulator** · Clone the [public source](https://github.com/google-coral/coralnpu-compiler) into a separate Linux build directory and follow that commit's README for submodule initialization, patches, and the Bazel build. The README we checked lists Bazel 9.1.0, Clang/LLD 19, CMake 3.26 or later, and Python 3.13. An ARM64 target label alone does not prove that a native GX10 build will work. After building, run `./examples/mobilenetv2-jax-aot/test_classify.sh` from the repository root. It converts a JAX MobileNetV2 to StableHLO and VMFB, then classifies an image using the host and simulator. Label this time as a simulation result. [Google example](https://developers.google.com/coral/guides/software/using-mlir-compiler)

### Edge TPU compile result

On December 25, 2026, the vendor's int8 MobileNetV2 was compiled for the first-generation Edge TPU on WSL2 (x86-64). The official docs install the compiler from the `coral-edgetpu-stable` apt repository, but that repository returned 404 that day. These commands use compiler 14.1 from Google's GitHub repository instead and do not need `sudo`.

```bash
mkdir -p ~/coral-week1/edgetpu
cd ~/coral-week1/edgetpu
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-coral/edgetpu edgetpu-repo
git -C edgetpu-repo sparse-checkout set compiler/x86_64
curl -fL -o MobileNetV2_int8.tflite \
  https://huggingface.co/Synaptics/MobileNetV2/resolve/9c382aa74bac5525556a8c8c20bee2c71078fb17/MobileNetV2_int8.tflite
echo '0071f08139e4415ffffa8f5e87ae634490d3e1d1d94badc0249e8f085e07fe4c  MobileNetV2_int8.tflite' | sha256sum -c

mkdir -p compiled
./edgetpu-repo/compiler/x86_64/edgetpu_compiler --show_operations --out_dir compiled \
  MobileNetV2_int8.tflite | tee compiled/stdout.txt
```

| Item | Value |
| --- | --- |
| Compiler | 14.1.317412892 (`google-coral/edgetpu` commit `5020de9`) |
| Input model | 4,016,080 bytes, SHA-256 `0071f081…` |
| Output model | 4,215,360 bytes |
| Operations mapped to the Edge TPU | 65 of 65 |
| Edge TPU subgraphs | 1 |
| On-chip memory used for parameters | 3.89 MiB |
| On-chip memory remaining for parameters | 3.02 MiB |
| Off-chip memory for parameters | 0 B |

No operations fall back to the CPU, and all parameters fit in on-chip memory, so none need to be streamed to the device on every inference. This is the compiler's placement plan, not a speed or accuracy measurement. Measurements on a device are in [Edge TPU inference result](#edge-tpu-inference-result).

A second compile gave the same placement and memory figures but a different SHA-256 for the output file. When comparing devices, copy the same compiled file to each one instead of compiling again.

Two parts of the log point to different causes when a model is slow:

- **Operations on the CPU** · The model contains something the Edge TPU does not support. By default, the compiler also leaves everything after the first unsupported operation on the CPU, so the subgraph count can still be 1.
- **Off-chip memory above 0 B** · The parameters do not all fit on the chip. The rest are sent again on every inference, which costs more over a slow USB link.

### Edge TPU inference result

On December 26, 2026, the compiled model ran on a Coral USB Accelerator connected to a Windows PC over USB 3 (5 Gbps). Windows was used because `usbipd-win` could not pass the device to WSL2 on this PC: Windows had reserved the TCP port it needs (3240).

#### Setting up Windows

The runtime is still available from Google's [libedgetpu release](https://github.com/google-coral/libedgetpu/releases/tag/release-grouper), and PyCoral from its [GitHub release](https://github.com/google-coral/pycoral/releases/tag/v2.0.0). These commands put a portable Python 3.9 and both packages in one folder. Run them in WSL from the root of this repository, after the compile step above. They need [uv](https://docs.astral.sh/uv/). Replace `YOUR_NAME` with your Windows user name.

```bash
win=/mnt/c/Users/YOUR_NAME/coral-edgetpu
mkdir -p "$win/downloads" "$win/lab"
curl -fL -o "$win/downloads/runtime.zip" \
  https://github.com/google-coral/libedgetpu/releases/download/release-grouper/edgetpu_runtime_20221024.zip
curl -fL -o "$win/downloads/python.zip" \
  https://www.python.org/ftp/python/3.9.13/python-3.9.13-embed-amd64.zip
echo "7f17d85e6f21ec861af3f9168043a7ec351b80e08c9f168013ab68e99410aee2  $win/downloads/runtime.zip" | sha256sum -c
echo "938a1f3b80d580320836260612084d74ce094a261e36f9ff3ac7b9463df5f5e4  $win/downloads/python.zip" | sha256sum -c
python3 -m zipfile -e "$win/downloads/runtime.zip" "$win/downloads"
python3 -m zipfile -e "$win/downloads/python.zip" "$win/python39"

release=https://github.com/google-coral/pycoral/releases/download/v2.0.0
uv pip install --target "$win/python39/Lib/site-packages" --link-mode copy \
  --python-platform x86_64-pc-windows-msvc --python-version 3.9 --only-binary :all: \
  "numpy==1.26.4" "Pillow==11.3.0" \
  "$release/pycoral-2.0.0-cp39-cp39-win_amd64.whl" \
  "$release/tflite_runtime-2.5.0.post1-cp39-cp39-win_amd64.whl"
printf '%s\r\n' 'python39.zip' '.' 'Lib\site-packages' '..\lab' > "$win/python39/python39._pth"

runtime="$win/downloads/edgetpu_runtime"
cp "$runtime/libedgetpu/throttled/x64_windows/edgetpu.dll" \
   "$runtime/third_party/libusb_win/libusb-1.0.dll" "$win/python39/"
cp coral_lab/edge_smoke.py coral_lab/edge_npy_bench.py "$win/lab/"
cp ~/coral-week1/edgetpu/compiled/MobileNetV2_int8_edgetpu.tflite "$win/lab/"
samples=https://huggingface.co/Synaptics/mobilenet_v2-int8-torq/resolve/4ab242ac3dec8afc59bf54cc5904230e86f403c0
for file in sample_input.npy labels.json; do
  curl -fL -o "$win/lab/$file" "$samples/$file"
done
```

The `throttled` library uses the standard clock. On Windows, the runtime also needs the UsbDk driver. Install `downloads\edgetpu_runtime\third_party\usbdk\UsbDk_1.0.22_x64.msi` from that folder, then restart the PC. UsbDk is a system-wide USB driver, so save your work first. On this PC, the Google driver for the USB Accelerator was already installed, but the runtime listed no devices until UsbDk was installed and the PC was restarted.

```bash
"$win/python39/python.exe" -c 'from pycoral.utils.edgetpu import list_edge_tpus; print(list_edge_tpus())'
```

#### Measuring

[`edge_npy_bench.py`](edge_npy_bench.py) times the first run and 50 runs after warm-up, and prints the top five classes. The second block runs the uncompiled model on the CPU as a reference for the expected classes.

```bash
(cd "$win/lab" && ../python39/python.exe edge_npy_bench.py MobileNetV2_int8_edgetpu.tflite sample_input.npy \
  --labels labels.json --device usb:0 --output results/usb.json)
```

```bash
uv run --no-project --python 3.11 --with ai-edge-litert==2.5.0 --with numpy \
  python coral_lab/edge_npy_bench.py ~/coral-week1/edgetpu/MobileNetV2_int8.tflite "$win/lab/sample_input.npy" \
  --labels "$win/lab/labels.json" --device cpu
```

| Item | USB Accelerator (Windows) | CPU reference (WSL2) |
| --- | ---: | ---: |
| Load model | 4143.963 ms | 45.198 ms |
| First inference | 12.924 ms | 8.492 ms |
| Median after warm-up (50 runs) | 4.206 ms | 8.385 ms |
| p95 after warm-up | 4.251 ms | 8.501 ms |
| Top class | 281, tabby cat | 281, tabby cat |
| Top score | 0.558594 | 0.554688 |

The times cover only `interpreter.invoke()`, not setting the input or reading the output. The first inference took about 8.7 ms longer than later ones. Sending 3.89 MiB of parameters over USB once would explain a gap of that size, but the transfer was not measured separately. Loading took about 4.1 seconds on each repeated run, and the cause has not been found. The [Dev Board](#same-model-on-the-mendel-dev-board) loaded the same model in about 0.27 seconds with the same runtime version, so the delay seems specific to the USB or Windows setup.

#### Set int8 inputs before every run

An early version of the benchmark set the input once and then called `invoke()` repeatedly. Every even-numbered run gave a wrong class without any error, while the times looked normal. The Edge TPU runtime flips the top bit of each int8 input value in the input buffer itself, so the next run starts from changed data.

| Run | Input buffer at the start | Top class |
| --- | --- | --- |
| Odd | Original | 281, tabby cat (correct) |
| Even | Top bit flipped | 89, cockatoo, tied with 723, pinwheel (wrong) |

The benchmark now sets the input before every run, outside the timed section, and warns if any output differs from the first one. When measuring latency, always check the output against a reference as well.

The CPU reference uses `ai-edge-litert` because `tflite_runtime` 2.5 gave a score of 0 for every class of this model on the CPU. Its fully connected layer returned wrong values; that layer's weights are quantized per channel.

#### Same model on the Mendel Dev Board

On December 26, 2026, the same compiled model, input, and script ran on a first-generation Coral Dev Board, where the Edge TPU is connected over PCIe. The board had Mendel 5.3, Python 3.7.3, PyCoral 2.0.0, and runtime version 14 already installed. The host name of its Mendel apt repository (`mendel-linux.org`) did not resolve that day, and `coral-edgetpu-stable` returned 404, so a missing package would have to come from the GitHub releases above.

With the board connected over USB and an MDT key registered (`mdt shell` does this on first use), run these commands in WSL from the root of this repository:

```bash
board=mendel@192.168.101.2
key=~/.config/mdt/keys/mdt.key
ssh -i $key $board 'mkdir -p coral-week1'
scp -i $key coral_lab/edge_npy_bench.py coral_lab/edge_smoke.py \
  ~/coral-week1/edgetpu/compiled/MobileNetV2_int8_edgetpu.tflite \
  ~/coral-week1/edgetpu/sample_input.npy ~/coral-week1/edgetpu/labels.json $board:coral-week1/
ssh -i $key $board 'cd coral-week1 && python3 edge_npy_bench.py MobileNetV2_int8_edgetpu.tflite \
  sample_input.npy --labels labels.json --device pci:0 --output results/run1.json'
```

| Item | Dev Board, run 1 | Dev Board, run 2 | USB Accelerator |
| --- | ---: | ---: | ---: |
| Load model | 272.738 ms | 260.176 ms | 4143.963 ms |
| First inference | 15.163 ms | 13.861 ms | 12.924 ms |
| Median after warm-up (50 runs) | 8.011 ms | 8.274 ms | 4.206 ms |
| Min to max after warm-up | 6.081–9.325 ms | 6.083–9.749 ms | 4.181–4.260 ms |
| Top class (int8 output) | 281, tabby cat (15) | 281, tabby cat (15) | 281, tabby cat (15) |

The top five classes and scores matched the USB Accelerator exactly. The Dev Board was slower and less steady, and both effects come from its CPU rather than its Edge TPU.

- **The int8 conversion runs on the CPU.** To flip the top bit of each input value, the runtime [loops over the input one byte at a time](https://github.com/google-coral/libedgetpu/blob/3164995622300286ef2bb14d7fdc2792dae045b7/api/layer_information.cc#L127), and this happens inside `invoke()`. The input has 150,528 bytes.
- **The CPU clock changes with load.** The board's default `ondemand` governor moves between 500 MHz and 1.5 GHz.

Two follow-up tests support this. The first compared this model with Google's bird model, which has uint8 input and output and needs no conversion. A temporary busy loop on another core held the clock at 1.5 GHz.

| Median per inference | This model (int8) | Bird model (uint8) |
| --- | ---: | ---: |
| Dev Board, default clock | 7.99 ms (CPU time 5.62) | 3.28 ms (CPU time 0.58) |
| Dev Board, clock held at 1.5 GHz | 6.13 ms (CPU time 3.94) | 2.84 ms (CPU time 0.38) |
| USB Accelerator, Windows PC | 4.231 ms | 4.139 ms |

Without the CPU time, both models wait about 2.2–2.7 ms on the Dev Board. On the fast PC the conversion hardly shows. In the second test, with 200 runs of this model, holding the clock reduced the standard deviation from about 1.1 ms to 0.26 ms.

The 8 ms figure is therefore a result for this model on this board, not the speed of the Edge TPU over PCIe. The next section confirms this with a uint8 version of the same model.

#### Same model with uint8 input and output

[`uint8_io.py`](uint8_io.py) adds a `QUANTIZE` operation at the input and output of the uncompiled model. The zero points move from -128 to 0 and the scales stay the same, so no precision is lost. The change needs no retraining or original training code. Run these commands on the x86-64 PC from the root of this repository, with `board` and `key` set as above:

```bash
week1=~/coral-week1/edgetpu
uv run --no-project --python 3.12 --with ai-edge-litert --with flatbuffers \
  python coral_lab/uint8_io.py $week1/MobileNetV2_int8.tflite $week1/MobileNetV2_uint8io.tflite
uv run --no-project --with numpy python -c "import sys, numpy as np; x = np.load(sys.argv[1]); np.save(sys.argv[2], (x.astype(int) + 128).astype(np.uint8))" \
  $week1/sample_input.npy $week1/sample_input_uint8.npy
$week1/edgetpu-repo/compiler/x86_64/edgetpu_compiler --show_operations --out_dir $week1/compiled \
  $week1/MobileNetV2_uint8io.tflite
scp -i $key $week1/compiled/MobileNetV2_uint8io_edgetpu.tflite $week1/sample_input_uint8.npy $board:coral-week1/
ssh -i $key $board 'cd coral-week1 && python3 edge_npy_bench.py MobileNetV2_uint8io_edgetpu.tflite \
  sample_input_uint8.npy --labels labels.json --device pci:0 --output results/uint8io1.json'
```

The compiler mapped all 67 operations to the Edge TPU, including both `QUANTIZE` operations, and the on-chip memory use did not change. The two models were then measured in turn on the Dev Board on December 26, with the default CPU clock setting:

| Item | int8, run 1 | uint8, run 1 | int8, run 2 | uint8, run 2 |
| --- | ---: | ---: | ---: | ---: |
| First inference | 13.330 ms | 13.456 ms | 13.726 ms | 13.436 ms |
| Median after warm-up (50 runs) | 8.483 ms | 2.798 ms | 7.985 ms | 3.291 ms |
| p95 after warm-up | 9.078 ms | 3.818 ms | 9.378 ms | 3.331 ms |
| Top class score | 0.558594 | 0.558594 | 0.558594 | 0.558594 |

- **Speed** · Over 200 more runs each, the median fell from 8.12 ms to 2.86 ms, and the CPU time per inference from 5.65 ms to 0.78 ms. This confirms that the int8 conversion on the CPU caused most of the 8 ms.
- **Same results** · All 1,000 outputs matched exactly, after allowing for the shift of 128, for nine inputs: the sample, four random tensors, and four shifted or mirrored copies of the sample. The uncompiled models also matched for the same kinds of input on the PC.
- **First inference** · It did not improve, because it also includes sending the parameters to the Edge TPU.

If an int8 model is slow on a board with a slow CPU, check the input type before looking for unsupported operations. The compiler log does not show this conversion.

#### Live camera on the Mendel Dev Board

[`camera_classify.py`](devboard/camera_classify.py) classifies frames from the Coral Camera with Google's bird model and prints the result as text, so no display is needed. Camera frames converted to RGB are already uint8, and this model's quantization matches the 0–255 pixel range, so frames go in without any conversion.

Fetch the model and labels on the PC, copy them with the script, and run it. `board` and `key` are the variables set above. Use `--rotate` only if the camera is upside down, and check `last_frame.png` after the first run: the scene in it must be upright.

```bash
python3 coral_lab/fetch_assets.py assets/edgetpu
scp -i $key coral_lab/devboard/camera_classify.py assets/edgetpu/inat_bird_labels.txt \
  assets/edgetpu/mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite $board:coral-week1/
ssh -t -i $key $board 'cd coral-week1 && python3 camera_classify.py \
  mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite inat_bird_labels.txt \
  --rotate --seconds 30 --save-frame last_frame.png --output results/camera1.json'
```

A 12-second test on December 26, with 316 frames after warm-up, gave:

| Step | Median | p95 |
| --- | ---: | ---: |
| Copy the frame into the input tensor | 0.20 ms | 0.24 ms |
| `invoke()` | 3.48 ms | 3.54 ms |
| Read the output and pick the top class | 0.05 ms | 0.07 ms |
| Camera timestamp to finished result | 24.73 ms | 28.01 ms |

- The script processed 30.0 frames per second, which is the camera's own rate at 640×480. Inference is a small part of the total delay. The rest covers frame transfer, cropping, scaling, and color conversion, which were not timed separately.
- The model only knows birds, so it can name a bird when none is in view. In this test, an empty room scored up to 0.43 for one species. The default threshold is therefore 0.5, and a score near it should not be trusted.
- Orientation matters. In a 30-second run with `--rotate` on a camera that was already upright, a parrot photo on a monitor was never recognized, and other species scored up to 0.76. Turning the saved last frame by 180 degrees changed the Scarlet Macaw score from 0.00 to 0.49 and made it the top class.
- Exposure and size matter too. In a second run without `--rotate`, the parrot was upright but still not recognized. It filled only part of the frame, and 79% of the pixels in the photo had a color channel at 250 or more, probably because the camera exposed for the dark screen around it. Tests with the original photo on a dark background separated the two effects:

  | Photo height in the 224-pixel input | Normal exposure | Simulated 2× | Simulated 4× |
  | --- | ---: | ---: | ---: |
  | 144 pixels | 0.01 | 0.00 | 0.00 |
  | 220 pixels | 0.65 | 0.54 | 0.02 |

  The values are Scarlet Macaw scores. This camera driver lists no exposure controls in `v4l2-ctl`, so fill the frame with the bird, use a light background, and lower the monitor brightness. The script prints the overexposed share as `clip`.
- With those changes, live recognition worked. In a third run, once the camera was pointed at the photo on a light page (`clip` 7%), Scarlet Macaw was the only class shown for the last 9 seconds, with printed scores from 0.34 to 0.76. A few printed frames fell below the 0.3 threshold used for that run. The bird was off center and its head was partly cut off in the last frame, so better framing may raise the score.
- Only the center square of the frame is used, so keep the whole bird inside it. With Google's `parrot.jpg`, the full picture squeezed to a square scored 0.75 for Scarlet Macaw, but a center crop that cut off part of the bird scored 0.34.
- Use GStreamer to read this camera. In the same session, `v4l2-ctl --stream-mmap` stopped after the first frame, while GStreamer received 30 frames per second at 640×480, 1280×720, and 1920×1080.
