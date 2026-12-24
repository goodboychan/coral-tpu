# Coral TPU Labs

Hands-on labs for training JAX models on a GX10 and measuring inference on Coral boards. The first lab checks the host setup with a small Flax CNN, then runs the same MobileNetV2 model and parrot photo on a Coral USB Accelerator and a first-generation Dev Board.

The guides linked below are written in Korean.

## Getting started on the GX10

You need Linux, Git, and Python 3.12 with venv (or uv).

```bash
mkdir -p ~/workspace
git clone https://github.com/goodboychan/coral-tpu.git ~/workspace/coral-tpu
cd ~/workspace/coral-tpu
bash setup-gx10-coral.sh
```

The setup script creates a project virtual environment and runs one CNN training step on the CPU. It then checks inference and the StableHLO export, and downloads the official Edge TPU model and photo, verifying them with SHA-256.

```bash
.venv-coral/bin/python -m json.tool results/host/baseline.json
```

In the report, `backend` shows which device ran the model, and `training` shows the loss before and after the training step. `latency_ms.median` is the CNN's inference time on the host. To test the GX10's NVIDIA GPU as well, run `bash setup-gx10-coral.sh --gpu` with driver 580 or newer. GPU results are saved in `results/host-gpu/`.

## Guides

| Document | Contents |
| --- | --- |
| [Eight-week guide by track](coral_lab/TRACKS.md) · [PDF](docs/coral-8week-guide-ko.pdf) | Weekly practice in coding, compression and number formats, JAX and Coral, and explaining technical experience. |
| [Week 1 hardware labs](coral_lab/WEEK1.md) | Commands to run on the USB Accelerator, the Mendel Dev Board, and the Synaptics Coralboard, and how to collect the results. |
| [Coralboard SL lab notes](coral_lab/CORALBOARD.md) | Coralboard SL setup, MobileNetV2 latency, an input preprocessing comparison, and EmbeddingGemma-2 search results. |

The official compiler releases for the first-generation Edge TPU and for Synaptics Torq both run on x86-64 Linux. Use the GX10 to train and export models, and run a model compiled for the target on each board. [Edge TPU Compiler](https://coral.ai/docs/edgetpu/compiler/) · [Torq compiler](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/introduction.html)
