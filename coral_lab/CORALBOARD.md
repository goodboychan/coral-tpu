# Coralboard SL Lab Notes

These notes cover booting the Synaptics Coralboard SL (SL2619, 1 TOPS) from a microSD card and running inference on its NPU. All measurements were taken on one board on December 24, 2026, except the warm-up measurements (December 26); the network and driver notes were updated on December 25. Anything not yet run on the board is listed under [Next checks](#next-checks).

## Test environment

| Item | Value |
| --- | --- |
| Board | Coralboard SL rev. F, 2 GB memory |
| Astra SDK | `scarthgap_6.12_v2.7.0`, kernel 6.12.113 |
| Python | 3.12.9 |
| Examples | [sl2610-examples](https://github.com/synaptics-astra-demos/sl2610-examples) `c8c7712` (2026-12-14) |
| `torq-runtime` | 2.3.2 |
| Maximum NPU clock | 1 GHz |
| Host | Windows + WSL2 |

To record an environment in the same format, copy [`env_report.sh`](coralboard/env_report.sh) to the board and run `sh env_report.sh | tee env_report.txt`.

## Setup

1. Download **SD card image for sl2619_coralboard_oobe_scarthgap** from the [Astra SDK v2.7.0 release](https://github.com/synaptics-astra/sdk/releases/tag/scarthgap_6.12_v2.7.0) and write it to a microSD card. The similarly named `sl2619_scarthgap` image is for a different board.
2. Connect the board to the PC over USB-C and log in with `adb shell`. From WSL2, use the Windows `adb.exe` and `ssh.exe`.
3. Share the host's internet connection. The SL has no built-in Wi-Fi or Ethernet.
4. Install the examples and run the test.

### Network

On every boot, this board waited about 32 seconds for DHCP and then fell back to the static address `192.168.137.2`. That fallback sets no default route, so the board has no internet access. Turn on Internet Connection Sharing in Windows, then enable two lines in the board's configuration file.

```sh
sed -i -e 's/^# *IP_MODE=.*/IP_MODE=static/' \
       -e 's/^# *STATIC_GATEWAY=.*/STATIC_GATEWAY=192.168.137.1/' \
       /etc/ncm-gadget-setup.machine
grep -vE '^(#|$)' /etc/ncm-gadget-setup.machine
```

After a reboot, `ip route` should show `default via 192.168.137.1`. In a reboot test, `adb` reconnected in about 38 seconds, and the route and internet access came up automatically. `192.168.137.1` is the address used by Windows sharing, so do not reuse it as is on a Linux or macOS host.

#### No internet after restarting the PC

After a PC restart, the board could reach `192.168.137.1` but not the internet. Windows still showed sharing as enabled, but it had to be turned off and on again before the connection worked (observed on 2026-12-25).

1. Run `ncpa.cpl` and open **Properties → Sharing** for the adapter that is connected to the internet.
2. Turn sharing off and click OK. Then turn it back on and select the board's adapter (UsbNcm Host Device).

The following settings were applied in an administrator PowerShell to keep sharing active across PC restarts. After one PC restart with these settings, the board still had internet access without toggling sharing. The board stayed powered on during that restart.

```powershell
$key = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\SharedAccess'
if (-not (Test-Path $key)) { New-Item $key | Out-Null }
New-ItemProperty $key -Name EnableRebootPersistConnection -PropertyType DWord -Value 1 -Force
Set-Service SharedAccess -StartupType Automatic
```

### Installing and testing the examples

```sh
cd /home/root
git clone --recurse-submodules https://github.com/synaptics-astra-demos/sl2610-examples
cd sl2610-examples
./setup_demos.sh
. .venv/bin/activate
python tests/smoke_cli_apps.py --only image_classification
```

Setup took about 56 seconds. The test took 18.3 seconds, including the model download, and reported PASS.

## MobileNetV2 int8

### Latency

```sh
cd /home/root/sl2610-examples/image_classification
for i in $(seq 10); do
  python3 run_cli.py --image ../samples/goldfish.jpg | grep '^Time'
done
```

| Measurement | Median | Min | Max | Std. dev. |
| --- | ---: | ---: | ---: | ---: |
| `Time:`, 10 runs (ms) | 8.022 | 7.974 | 8.092 | 0.05 |

`Time:` covers only the runtime's inference call, not preprocessing or input/output copies. Each run started a new process, so all ten values are the first inference after loading the model. The board was at about 48 °C right after the measurement.

The 7.248 ms in the example README was recorded on [April 17, 2026](https://github.com/synaptics-astra-demos/sl2610-examples/commit/1e51d2a684ac99aeaddae5a729a9ea35cf030ef2). The runtime, model file, and measured section have changed since then, so the two values are not directly comparable. A new build of the model runs in about 2.8 ms; see [below](#the-examples-model-file-is-slower-than-a-new-build).

### Same model and input on three Coral devices

On December 26, the Coralboard was compared with the two first-generation devices using the same source model and the same input:

- **Model** · `MobileNetV2_int8.tflite` (SHA-256 `0071f081…`), compiled for each device. The Edge TPU build is described in the [week 1 guide](WEEK1.md#edge-tpu-compile-result).
- **Input** · the preprocessed `sample_input.npy` (SHA-256 `0f4458e9…`).

Build the Coralboard model on an x86-64 PC. The compiler version matches the board's runtime, and the build takes about 50 seconds.

```bash
mkdir -p ~/coral-week1/torq
cd ~/coral-week1/torq
uv venv --python 3.12 venv
uv pip install --python venv/bin/python 'torq-compiler[tflite]==2.3.2'
venv/bin/tosa-converter-for-tflite ../edgetpu/MobileNetV2_int8.tflite --text -o MobileNetV2_int8.mlir
venv/bin/torq-compile MobileNetV2_int8.mlir -o MobileNetV2_int8_sl2610.vmfb --torq-hw=SL2610
```

Copy the `.vmfb`, the input, and [`npy_bench.py`](coralboard/npy_bench.py) to `/home/root` on the board, then run:

```sh
cd /home/root
sl2610-examples/.venv/bin/python npy_bench.py sample_input.npy --model MobileNetV2_int8_sl2610.vmfb --output bench/same1.json
```

| First run on each device | Coralboard SL | USB Accelerator | Mendel Dev Board |
| --- | ---: | ---: | ---: |
| First inference call | 3.476 ms | 12.924 ms | 15.163 ms |
| Median after warm-up (50 runs) | 3.165 ms | 4.206 ms | 8.011 ms |
| p95 after warm-up | 3.198 ms | 4.251 ms | 9.130 ms |
| Top class (int8 output) | 281, tabby cat (9) | 281, tabby cat (15) | 281, tabby cat (15) |

- The Coralboard model file is `MobileNetV2_int8_sl2610.vmfb` (SHA-256 `f109e6f3…`).
- The warm Coralboard figures include copying the input to a device buffer and reading the output. The inference call alone had a median of 2.822 ms. The first inference is the call alone; with the copies it took 4.287 ms. The other two columns time `invoke()`, which includes the transfer to the Edge TPU. The timed sections are close but not identical.
- These are results for one model on complete systems, not a ranking of the accelerators. The Dev Board figure is mostly [int8 conversion on its CPU](WEEK1.md#same-model-on-the-mendel-dev-board). With [uint8 input and output](WEEK1.md#same-model-with-uint8-input-and-output), the same model took about 3 ms there and gave the same results.
- The reference CPU run gave an int8 output of 14 for the same class. The devices round differently, so small differences are expected. One image says nothing about accuracy.

#### The example's model file is slower than a new build

`setup_demo.py` downloads a precompiled `MobileNetv2_int8.vmfb` (tag `v2.3.0`, SHA-256 `b1566abf…`). On the same board, runtime, and input, it took more than twice as long as the build above. The two files were measured in turn, twice each, and all outputs within each run were identical.

| Median after warm-up (ms) | Example's file, run 1 | New build, run 1 | Example's file, run 2 | New build, run 2 |
| --- | ---: | ---: | ---: | ---: |
| Inference call | 7.788 | 2.822 | 7.795 | 2.814 |
| With copies | 8.356 | 3.165 | 8.368 | 3.141 |

The runtime's `--torq_profile_host` log shows that the extra time is spent waiting for the NPU: 6.85 ms for the example's file and 2.28 ms for the new build in one inference. CPU work and copies were about the same.

The reason is not confirmed. Compiler version 2.3.0 gave a file with the same size and outputs as 2.3.2, so the compiler version alone does not explain it. The example's file also gives slightly different outputs (12 instead of 9 for the top class), so it was probably built from a different intermediate file. Its first 9 or 10 calls after warm-up are about 0.5 ms faster than the rest, which the new build does not show.

### Torq and a USB Accelerator on the same board

Plugging the USB Accelerator into the Coralboard removes the differences in CPU, operating system, and input from the table above. It answers which accelerator to use for this model on this board. It does not compare the chips alone: the board's USB host port runs at 480 Mb/s (USB 2.0), so the Edge TPU also pays for a slower link.

[`compare_edgetpu.sh`](coralboard/compare_edgetpu.sh) runs both in turn and times the same section for each: setting the input, inference, and reading the output. The Edge TPU uses the [uint8 version](WEEK1.md#same-model-with-uint8-input-and-output) of the model, so the CPU does not convert the input.

Google's own runtime releases date from 2021 and do not cover Python 3.12. This setup uses community builds from [`feranick/libedgetpu`](https://github.com/feranick/libedgetpu) (standard speed) and [`feranick/TFlite-builds`](https://github.com/feranick/TFlite-builds). They stay in one folder and are not installed on the system. NumPy 1.26.4 is included as a precaution, because the board's environment has NumPy 2 and `tflite_runtime` 2.17.1 may have been built for NumPy 1. Prepare the folder on the PC from the root of this repository:

```bash
bundle=~/coral-week1/edgetpu-arm64/edgetpu-usb
week1=~/coral-week1
mkdir -p $bundle/python $week1/edgetpu-arm64/dl
(
  cd $week1/edgetpu-arm64/dl
  curl -fLO https://github.com/feranick/libedgetpu/releases/download/16.0TF2.17.1-1/libedgetpu1-std_16.0tf2.17.1-1.ubuntu24.04_arm64.deb
  curl -fLO https://github.com/feranick/TFlite-builds/releases/download/v2.17.1/tflite_runtime-2.17.1-cp312-cp312-linux_aarch64.whl
  uv run --no-project --with pip python -m pip download --no-deps --only-binary=:all: \
    --platform manylinux2014_aarch64 --python-version 312 numpy==1.26.4
  sha256sum -c <<'EOF'
6d53b6f6f9a19a6685a488e0c262aed2b11b6ff8c953f10e0aa14a16122f0d37  libedgetpu1-std_16.0tf2.17.1-1.ubuntu24.04_arm64.deb
8e544b9001d713dec0c220626ded61e25d7e60b8485e3c78c9a2ff652dbfbd00  tflite_runtime-2.17.1-cp312-cp312-linux_aarch64.whl
EOF
  dpkg-deb -x libedgetpu1-std_*.deb deb
  cp -L deb/usr/lib/aarch64-linux-gnu/libedgetpu.so.1 $bundle/
  for wheel in *.whl; do python3 -m zipfile -e "$wheel" $bundle/python; done
)
cp $week1/edgetpu/{sample_input.npy,sample_input_uint8.npy,labels.json} \
  $week1/edgetpu/compiled/MobileNetV2_uint8io_edgetpu.tflite \
  $week1/torq/MobileNetV2_int8_sl2610.vmfb \
  coral_lab/edge_npy_bench.py coral_lab/edge_smoke.py \
  coral_lab/coralboard/npy_bench.py coral_lab/coralboard/compare_edgetpu.sh $bundle/
tar -C $week1/edgetpu-arm64 -czf $week1/edgetpu-arm64/edgetpu-usb.tgz edgetpu-usb
```

Copy `edgetpu-usb.tgz` to `/home/root` on the board with `adb push`. Then plug the USB Accelerator into the board's USB host port and run:

```sh
cd /home/root
tar --no-same-owner -xzf edgetpu-usb.tgz
sh edgetpu-usb/compare_edgetpu.sh
```

To undo the setup, delete the `edgetpu-usb` folder.

Results from December 26, 2026, with 50 runs after warm-up in each round:

| Item | Torq, round 1 | USB Accelerator, round 1 | Torq, round 2 | USB Accelerator, round 2 |
| --- | ---: | ---: | ---: | ---: |
| Load model | 10.290 ms | 3209.027 ms | 10.956 ms | 3233.927 ms |
| First inference call | 3.539 ms | 126.201 ms | 3.434 ms | 127.190 ms |
| Median, inference call | 2.825 ms | 12.216 ms | 2.818 ms | 12.233 ms |
| **Median with input and output** | **3.166 ms** | **12.498 ms** | **3.148 ms** | **12.511 ms** |
| p95 with input and output | 3.297 ms | 12.925 ms | 3.203 ms | 12.591 ms |
| Mean CPU time per run | 0.947 ms | 3.363 ms | 0.922 ms | 3.430 ms |

For this model on this board, the built-in NPU is about four times as fast and uses less CPU time. The USB Accelerator took 4.2 ms on the PC and gave the same top five scores in both places.

#### Where the 12 ms goes

A small preload library logged the size and time of each USB request the runtime made. These are medians over 35 inferences in a separate run:

| Phase of one `invoke()` | Time | Data |
| --- | ---: | ---: |
| Before the first transfer | 0.38 ms | |
| Send instructions | 3.93 ms | 128,960 bytes |
| Send the input | 4.30 ms | 150,528 bytes |
| Wait for the first output data | 3.13 ms | |
| Receive the output and finish | 0.44 ms | 1,000 bytes |

- **About two thirds of the time is USB transfer.** The link delivered about 35 MB/s, below the nominal 60 MB/s of USB 2.0.
- **The instructions are sent on every inference.** They are almost as large as the input. The compiler log only reports parameters, which stay on the chip after the first inference. Zero off-chip memory therefore does not mean that only the input is sent.
- **The first inference also sends 4,048,192 bytes of parameters**, which accounts for the extra 114 ms or so.
- **The chips cannot be ranked from this.** After the last input byte, the Edge TPU needed about 3.1 ms, close to the 2.8 ms of the Torq inference call. It may start computing before the transfer ends, so 3.1 ms is not its exact compute time.
- **The long load time is not specific to Windows.** It was 3.2 seconds here and 4.1 seconds on the Windows PC, but 0.27 seconds for the Dev Board over PCIe.

### Do faster builds change the output?

The top class had a raw int8 score of 9 with the new Torq build, 12 with the example's file, 14 on the CPU, and 15 on the Edge TPU. To see whether this is a pattern, all 1,000 outputs were compared for 64 inputs on December 26, 2026: the sample, `parrot.jpg`, and 20 scikit-image pictures, with a mirrored and a zoomed copy of each picture. The reference is the uncompiled `.tflite` on the PC with LiteRT's default CPU kernels. One step is 1/256 of the score range.

| Compared with the CPU | Edge TPU | Example's Torq file | New Torq build |
| --- | ---: | ---: | ---: |
| Same top class | 61 of 64 | 61 of 64 | 61 of 64 |
| Outputs that differ, median per image (of 1,000) | 4 | 10 | 9 |
| Largest difference, median per image | 2 steps | 7 steps | 6 steps |
| Largest difference, all images | 9 steps | 25 steps | 22 steps |
| Mean signed difference at the CPU's top class | +0.25 steps | -7.19 steps | -7.56 steps |

- **The new build is not less faithful than the slower example file.** Both differ from the CPU by a similar amount, so the speedup did not cost agreement in this test.
- **Torq scores are lower in a consistent direction.** The top score is about 7 steps, or 0.03, below the CPU on average. The Edge TPU shows no such offset. The stage that causes it has not been identified. If an application uses a fixed score threshold, set it separately for each device.
- **The top class changed only in close cases.** Where the devices disagreed with the CPU, its two best classes were at most 6 steps apart.
- **The CPU is not an exact reference either.** LiteRT's reference kernels agreed with its default kernels on 62 of 64 top classes, and one output differed by 103 steps for a black-and-white silhouette.

This measures agreement with the CPU, not accuracy. Many of these pictures do not belong to any ImageNet class, and there are no labels.

### Input conversion wraps 255 to −128

`run_cli.py` subtracts 127 from each pixel and converts the result to int8. A value of 255 becomes 128, which is outside the int8 range and wraps to −128. The model card (`main`) says to subtract 128. This table compares the top-1 score for three conversions, with the int8 output in parentheses.

| Image | Values equal to 255 | −127 (original) | −127 + clip | −128 |
| --- | ---: | ---: | ---: | ---: |
| `goldfish.jpg` | 52.6% | 0.527344 (7) | 0.789062 (74) | 0.800781 (77) |
| `cat.jpg` | 0.01% | 0.433594 (−17) | 0.410156 (−23) | 0.347656 (−39) |

The top-1 class is the same in all three cases, so the test alone does not reveal the problem. These scores are not accuracy, and two images are not enough to tell which conversion is more accurate. The problem is reported in the examples repository as [issue #16](https://github.com/synaptics-astra-demos/sl2610-examples/issues/16).

To print the same comparison, copy [`compare_offsets.py`](coralboard/compare_offsets.py) to the board and run it. It does not modify the example files.

## EmbeddingGemma-2

This example searches text, images, video, and sound in a single index. Both indexing and search ran to completion on the NPU.

| Item | This board | Official README |
| --- | ---: | ---: |
| Text search (9 queries) | 414 ms mean (396–448) | about 0.4 s |
| Image encoder, one image | about 2.74 s | 2.73 s |
| Audio encoder, 5.6 s window | about 0.94 s | 0.94 s |
| Indexing 14 files | 158 s | about 2 min |
| Search startup | 14 s | about 10 s |

During indexing, available memory dropped to a low of 581 MB and the temperature peaked at 54 °C.

Each subject was searched once in English and once in Korean.

| Subject | Top result | English | Korean |
| --- | --- | ---: | ---: |
| Dog barking | `dog_barking.wav` | 0.782 | 0.773 |
| Piano | `piano_keyboard.jpg` | 0.748 | 0.738 |
| Swimming turtle | `sea_turtle.ogv` | 0.758 | 0.729 |
| Train | `train_locomotive.jpg` | 0.703 | 0.703 |

For all four subjects, English and Korean returned the same top result. The test used only 14 files on clearly different subjects, so it says nothing about accuracy when many files are similar. Unrelated files also score 0.55–0.69, so judge results by rank rather than by score.

### `failed to writeXram()` error

With its default settings, the EmbeddingGemma-2 example (`f99b491`) bundled with examples commit `c8c7712` stopped with this error. The dmabuf allocator needs inputs in device buffers, but this version passes NumPy arrays directly. Setting `--torq_device_allocator=cpu` in the runtime fixed it, and the results above were measured with that setting.

The upstream repository [fixed the same problem](https://github.com/synaptics-torq/torq-examples/commit/b7cb09e3fd8da6ea071569a3fd390d279dc49502) on December 22, 2026. The fixed version lets you choose between `--tda dmabuf` (the default) and `--tda cpu`.

## Good to know

- `apt update` fails because the package repository configured in the image does not exist in public DNS. Install Python packages in a virtual environment.
- `run_cli.py` raises the NPU clock to its maximum (1 GHz) at startup. It reports setting the minimum on exit, but the clock stayed at 1 GHz: while the runtime is active, `min_freq` itself reads 1 GHz, and the example writes that value back. To return to 800 MHz, wait a second after the program ends and run `cat min_freq > userspace/set_freq` in `/sys/class/devfreq/f7600000.synpu`. Set the clock first when measuring with your own script.
- The image does not include the `cdc_acm` USB serial driver. The driver used by `setup/patch_usb_cdc.sh` in the examples repository is built for kernel 6.12.62 and does not match 6.12.113. See [Installing the cdc_acm driver](#installing-the-cdc_acm-driver) for the 6.12.113 module.
- This is a development image: the `root` password is empty and network `adb` (port 5555) is open. Do not connect the board to a public network.

## Installing the cdc_acm driver

[`build_cdc_acm.sh`](coralboard/build_cdc_acm.sh) can build the module for kernel 6.12.113. Copy a `cdc-acm.ko` built for 6.12.113 to `/home/root` on the board, then run these commands there.

```sh
modinfo /home/root/cdc-acm.ko | grep vermagic   # should show 6.12.113
dir=/lib/modules/$(uname -r)/kernel/drivers/usb/class
mkdir -p "$dir"
cp /home/root/cdc-acm.ko "$dir/"
depmod -a
modprobe cdc_acm
lsmod | grep cdc_acm
```

The module loaded without errors, and the file was still in place after a reboot. It was not loaded right after the reboot. Because it is registered with `depmod`, it should load automatically when a matching USB device is plugged in, but this has not been tested with a real device. Install it again after writing a new board image.

## Next checks

- [ ] **Fixed EmbeddingGemma-2** · Compare the dmabuf and cpu allocators with [`embeddinggemma_allocators.sh`](coralboard/embeddinggemma_allocators.sh). It leaves the existing examples folder unchanged.
- [ ] **Five-second sound files** · By calculation from the code, these take 129 tokens and therefore use the 512-token model (2185 ms in the README) instead of the 128-token model (389 ms). Measure whether trimming them to 4.96 seconds is faster.
- [ ] **Why indexing and startup are slower than the official figures** · microSD read speed is one candidate.
- [ ] **`cdc_acm` with a real device** · Loading the driver is confirmed. Check that it loads automatically and creates `/dev/ttyACM0` when a USB serial device is plugged in.
- [ ] **Slow example model** · Find out how the example's `MobileNetv2_int8.vmfb` was built and which operations take the extra NPU time.
