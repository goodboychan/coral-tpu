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

On the USB host, use **Python 3.6–3.9** with the Coral runtime and PyCoral installed. On a new Debian-based host, follow the official USB guide: register the Coral package repository, install `libedgetpu1-std` and `python3-pycoral`, and then reconnect the USB device. On December 25, 2026, the guide's `coral-edgetpu-stable` apt repository returned 404, so check that it is available first. Boot the Dev Board into its existing Mendel system, then run `mdt devices` and `mdt shell` on the connected PC to open a shell on the board. If SSH is already set up, you can use that instead. [USB get-started guide](https://coral.ai/docs/accelerator/get-started/) · [Dev Board get-started guide](https://coral.ai/docs/dev-board/get-started/)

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

If your Torq runtime supports repeated inference, run the following from the `sl2610-examples` directory in the same board shell. `run_cli.py` lowers the NPU clock to its minimum on exit, so the code raises it again before measuring. The default dmabuf allocator needs inputs in device buffers, so it sets `device_io=True`. The output is the mean of 30 runs after one warm-up run, using input prepared by the profiler. The bird and cat classification demos use different model weights and inputs, so match the model and input before calculating a speed ratio between the two generations. [Torq profiler](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/torq_runtime.html)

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
- **Torq** · On an x86-64 PC, create a separate Python 3.12 virtual environment and install `torq-compiler` and `torq-runtime` versions that match the board's runtime. In the directory with the vendor's MobileNetV2 MLIR file, build with `torq-compile MobileNetV2_int8.mlir -o mobilenetv2_int8.vmfb`. Before deploying to hardware, check the model guide for the `--torq-hw` option and runtime version specified for your board. [Torq Quickstart](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/getting_started.html)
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

No operations fall back to the CPU, and all parameters fit in on-chip memory, so none need to be streamed to the device on every inference. This is the compiler's placement plan, not a speed or accuracy measurement. The compiled model has not yet been run on an Edge TPU.

A second compile gave the same placement and memory figures but a different SHA-256 for the output file. When comparing devices, copy the same compiled file to each one instead of compiling again.

Two parts of the log point to different causes when a model is slow:

- **Operations on the CPU** · The model contains something the Edge TPU does not support. By default, the compiler also leaves everything after the first unsupported operation on the CPU, so the subgraph count can still be 1.
- **Off-chip memory above 0 B** · The parameters do not all fit on the chip. The rest are sent again on every inference, which costs more over a slow USB link.
