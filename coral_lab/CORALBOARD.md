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

The 7.248 ms in the example README was recorded on [April 17, 2026](https://github.com/synaptics-astra-demos/sl2610-examples/commit/1e51d2a684ac99aeaddae5a729a9ea35cf030ef2). The runtime, model file, and measured section have changed since then, so the two values are not directly comparable.

### Latency after warm-up, compared with the USB Accelerator

On December 26, [`npy_bench.py`](coralboard/npy_bench.py) ran the model with the same preprocessed input, `sample_input.npy`, that was used for the [USB Accelerator](WEEK1.md#edge-tpu-inference-result). It times the first inference, then 50 more after 5 warm-up runs. Copy the script and the input to `/home/root` on the board, then run:

```sh
cd /home/root
sl2610-examples/.venv/bin/python npy_bench.py sample_input.npy --output bench/run1.json
```

Each run is a new process. *Inference call* is the section that `run_cli.py` prints as `Time:`. *With copies* also includes copying the input to a device buffer and reading the output.

| Measurement (ms) | Run 1 | Run 2 |
| --- | ---: | ---: |
| Load model | 38.421 | 10.897 |
| First inference call | 8.117 | 8.052 |
| Inference call, median | 7.935 | 7.909 |
| Inference call, p95 | 7.975 | 7.990 |
| With copies, median | 8.513 | 8.492 |
| With copies, p95 | 8.573 | 8.576 |

All outputs within each run were identical. The NPU ran at 1 GHz and the board stayed below 42 °C.

| Run 1 on each device | Coralboard SL | USB Accelerator |
| --- | ---: | ---: |
| First inference call | 8.117 ms | 12.924 ms |
| Median after warm-up | 8.513 ms (with copies) | 4.206 ms (includes USB transfer) |
| Top class | 281, tabby cat | 281, tabby cat |
| Top score (int8 output) | 0.546875 (12) | 0.558594 (15) |

- After warm-up, the USB Accelerator took about half as long. The first inference was faster on the Coralboard.
- The first call on the Coralboard was only about 2% slower than the later ones. The first call on the USB Accelerator took about three times as long as the later ones.
- The timed sections are close but not identical: the USB figure leaves out copying the input into the interpreter and reading the output from it.
- The input is the same, but each device needs its own compiled model file. It is not confirmed that the board's `.vmfb` was compiled from the same `.tflite`, so the small score difference says nothing about accuracy.
- In both runs, the first 9 or 10 measured calls took 7.3–7.7 ms before settling at 7.8–8.0 ms. The cause is unknown.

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
- [ ] **Comparison with first-generation Coral** · The input now matches. Compile the board's `.vmfb` from the same `.tflite` as the Edge TPU model, then measure again. Also run the Mendel Dev Board.
- [ ] **Faster first calls** · Find out why the first 9 or 10 calls after warm-up are about 0.5 ms faster than the rest.
