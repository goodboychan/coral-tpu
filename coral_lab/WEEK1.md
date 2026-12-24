# 1주차 · GX10과 Coral에서 첫 추론 실행하기

GX10에서 설치 스크립트를 실행하면 `~/workspace/coral-tpu`에 작업 환경이 생긴다. GX10의 JAX 실행, Edge TPU 실물 두 대, SL2610 계열 Coralboard의 실행 결과를 각각 기록한다. 모든 명령 블록에는 실행할 기계를 표시했다.

| 실행 위치 | 첫 확인 | 남길 결과 |
| --- | --- | --- |
| GX10 | JAX 연산과 StableHLO 생성 | `results/host/`의 호스트 결과 |
| USB Accelerator를 연결한 Linux 호스트 | PyCoral 장치 목록에 USB 표시, 새 사진 분류 | USB 방식과 MobileNetV2 추론 시간 |
| 1세대 Coral Dev Board | Mendel 셸에서 내장 Edge TPU로 같은 사진 분류 | 동일한 모델·입력의 추론 시간 |
| Synaptics Coralboard | Astra Linux에서 Torq로 고양이 사진 분류 | 보드 모델, SDK, VMFB, 분류 결과 |

## GX10에서 시작

```bash
cd ~/workspace/coral-tpu
source .venv-coral/bin/activate
python -c 'import jax; print(jax.__version__, jax.devices())'
ls results/host/
```

호스트 결과에 표시되는 `cpu` 또는 `gpu`는 JAX가 사용한 GX10 장치다. 다음 두 실험은 가속기를 연결한 호스트와 보드에서 각각 실행한다. GX10에 있는 파일은 보드에 자동으로 복사되지 않는다.

## USB Accelerator와 Mendel Dev Board

USB 호스트에서는 Coral 런타임과 PyCoral이 설치된 **Python 3.6~3.9**를 사용한다. 새로 준비하는 Debian 계열 호스트에서는 공식 USB 가이드에 따라 Coral 패키지 저장소를 등록한 뒤 `libedgetpu1-std`, `python3-pycoral`을 설치하고 USB를 다시 연결한다. Dev Board는 기존 Mendel로 부팅하고, 연결한 PC에서 `mdt devices`와 `mdt shell`을 차례로 실행해 보드 셸에 들어간다. 이미 SSH를 설정했다면 그 경로로 접속해도 된다. [USB 시작 가이드](https://coral.ai/docs/accelerator/get-started/) · [Dev Board 시작 가이드](https://coral.ai/docs/dev-board/get-started/)

GX10 저장소에는 공식 MobileNetV2 새 분류 모델, 레이블, `parrot.jpg`가 `assets/edgetpu/`에 있다. **GX10에서** 아래처럼 측정 스크립트와 함께 묶는다. USB 호스트에는 SSH로, Mendel에는 USB에 연결된 PC에서 MDT로 전송하는 예다. MDT를 쓰는 PC가 GX10과 다르면 묶음 파일을 그 PC로 먼저 옮긴다.

```bash
cd ~/workspace/coral-tpu
mkdir -p results/usb results/devboard
tar -czf results/edge-inputs.tar.gz coral_lab/edge_smoke.py assets/edgetpu
read -r -p 'USB 호스트 SSH 주소 (사용자@호스트): ' usb_host
scp results/edge-inputs.tar.gz "$usb_host:coral-week1-inputs.tar.gz"
# 아래 MDT 명령은 Dev Board가 연결된 PC의 셸에서 실행한다.
mdt devices
mdt push results/edge-inputs.tar.gz
```

각 장비의 셸에서 PyCoral을 읽을 수 있는 `python3`로 실행한다. **USB 호스트**는 `bundle=~/coral-week1-inputs.tar.gz`와 `selector=usb:0`를 설정한다. **Dev Board**는 `mdt shell`로 접속한 뒤 `bundle=~/edge-inputs.tar.gz`와 `selector=pci:0`를 설정한다. 두 곳 모두 다음 블록을 실행한다. [Mendel 파일 전송](https://coral.ai/docs/dev-board/mdt/)

```bash
mkdir -p ~/coral-week1
cd ~/coral-week1
tar -xzf "$bundle"
python3 -c 'from pycoral.utils.edgetpu import list_edge_tpus; print(list_edge_tpus())'
model=assets/edgetpu/mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite
python3 coral_lab/edge_smoke.py "$model" assets/edgetpu/parrot.jpg \
  --device "$selector" --warmup 5 --runs 50 --output mobilenet.json
```

JSON은 모델과 이미지의 SHA-256, 분류 ID, 워밍업 후 50회의 개별 시간과 p50·p95를 담는다. 측정 범위는 동기식 `interpreter.invoke()` 한 번이며 그래프 내 CPU 연산도 포함한다. 분류 ID를 `inat_bird_labels.txt`에서 찾으면 공식 예제의 기대값인 `Ara macao (Scarlet Macaw)`와 대조할 수 있다. USB 호스트에서는 `lsusb -t`의 링크 속도도 함께 기록한다. [공식 분류 예제](https://github.com/google-coral/pycoral/blob/master/examples/classify_image.py)

USB 호스트 결과는 GX10에서 `scp "$usb_host:coral-week1/mobilenet.json" results/usb/`로 회수한다. Dev Board는 MDT 연결 PC에서 `mdt pull coral-week1/mobilenet.json .`로 회수한 뒤 GX10 저장소의 `results/devboard/`에 둔다.

## Synaptics Coralboard에서 MobileNetV2 실행

USB 데이터 케이블을 연결한 PC에서 `adb devices -l`로 보드를 확인하고 `adb shell`로 들어간다. 연결된 Android 기기가 여럿이면 `adb -s SERIAL shell`에서 실제 Coralboard의 식별자를 지정한다. 보드 셸에서 현재 이미지와 남은 공간을 확인한다.

```sh
cat /etc/astra_version
df -h /home/root
```

제조사의 현재 예제는 I/O Edition의 Astra SDK 2.5.0과 Coralboard SL의 2.7.0을 기준으로 한다(`c8c7712`, 2026-12-14). 이전 이미지에서는 설치된 SDK에 맞는 예제 릴리스를 사용한다. 다음은 **보드에 인터넷이 연결되어 있고 해당 버전과 호환되는 경우**의 명령이다. 저장 공간이 큰 `/home/root`에서 실행한다. [보드 접속](https://developers.google.com/coral/products/SL2610-get-started) · [Synaptics의 지원 이미지와 기본 환경](https://github.com/synaptics-astra-demos/sl2610-examples) · [이미지 분류 예제](https://github.com/synaptics-astra-demos/sl2610-examples/blob/main/image_classification/README.md)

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

Coralboard SL에서 실행한 결과와 네트워크 설정은 [Coralboard SL 실습 기록](CORALBOARD.md)에 정리했다.

Torq 런타임에서 반복 추론을 지원하는 버전이면 같은 보드 셸의 `sl2610-examples` 디렉터리에서 아래를 실행한다. `run_cli.py`가 끝나면서 NPU 클럭을 최소로 내리므로 측정 전에 다시 올린다. 기본 dmabuf 할당 방식에서는 입력을 장치 버퍼로 넘겨야 하므로 `device_io=True`를 지정한다. 출력은 프로파일러가 준비한 입력으로 워밍업 1회 후 30회 측정한 평균이다. 새 분류 / 고양이 분류 데모의 모델 가중치와 입력은 서로 다르므로, 데모 시간으로 두 세대의 속도비를 계산하기 전에 동일한 모델과 입력으로 맞춘다. [Torq 프로파일러](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/torq_runtime.html)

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

GX10에 USB로 연결한 보드의 로그는 GX10 저장소에서 `mkdir -p results/sl2610`을 실행하고 `adb pull /home/root/coral-mobilenet.log results/sl2610/`로 가져온다.

## 직접 컴파일할 때

공식 배포판은 1세대 `edgetpu_compiler`와 Synaptics `torq-compiler` 모두 **x86-64 Linux**에서 컴파일한다. GX10은 ARM64다. 위 두 실기 데모에는 각각 미리 컴파일된 `.tflite`와 `.vmfb`가 들어 있다. [Edge TPU 컴파일러 요구 사항](https://coral.ai/docs/edgetpu/compiler/) · [Torq 컴파일러 요구 사항](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/introduction.html)

- **Edge TPU** · x86-64 PC에 `edgetpu_compiler`를 설치하고 미컴파일 모델인 [bird_quant.tflite](https://github.com/google-coral/test_data/blob/master/mobilenet_v2_1.0_224_inat_bird_quant.tflite)를 그 PC의 실습 디렉터리에 받는다. `mkdir -p compiled` 후 `edgetpu_compiler -s -o compiled mobilenet_v2_1.0_224_inat_bird_quant.tflite`를 실행한다. 출력 디렉터리에 생긴 모델과 연산 배치 로그를 보관한다.
- **Torq** · x86-64 PC에서 Python 3.12 가상환경을 별도로 만들고 보드 런타임과 맞는 `torq-compiler`와 `torq-runtime`을 설치한다. 제조사의 MobileNetV2 MLIR을 받은 디렉터리에서 `torq-compile MobileNetV2_int8.mlir -o mobilenetv2_int8.vmfb`로 빌드한다. 실기 배포 시에는 모델 가이드에서 보드에 지정한 `--torq-hw` 옵션과 런타임 버전을 확인한다. [Torq Quickstart](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/getting_started.html)
- **Google Coral NPU 시뮬레이터** · 독립된 Linux 빌드 디렉터리에 [공개 소스](https://github.com/google-coral/coralnpu-compiler)를 clone하고 해당 커밋 README의 서브모듈 초기화, 패치 및 Bazel 빌드 절차를 적용한다. 확인한 README의 빌드 도구는 Bazel 9.1.0, Clang/LLD 19, CMake 3.26 이상, Python 3.13이다. ARM64 대상 레이블만으로 GX10 네이티브 빌드 성공을 판단할 수 없다. 빌드 후 저장소 루트에서 `./examples/mobilenetv2-jax-aot/test_classify.sh`를 실행하면 JAX MobileNetV2를 StableHLO와 VMFB로 변환하고 호스트 + 시뮬레이터로 분류한다. 이 시간은 시뮬레이션 결과로 표시한다. [Google 예제](https://developers.google.com/coral/guides/software/using-mlir-compiler)
