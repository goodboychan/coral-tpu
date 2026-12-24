# Coral TPU 실습

GX10에서 JAX 모델을 학습하고, Coral 보드에서 추론을 측정하는 한국어 실습 저장소입니다. 첫 실습에서는 작은 Flax CNN으로 호스트 환경을 확인한 뒤, 같은 MobileNetV2 모델과 앵무새 사진을 Coral USB Accelerator와 1세대 Dev Board에서 실행합니다.

## GX10에서 시작하기

Linux, Git, Python 3.12와 venv(또는 uv)가 필요합니다.

```bash
mkdir -p ~/workspace
git clone https://github.com/goodboychan/coral-tpu.git ~/workspace/coral-tpu
cd ~/workspace/coral-tpu
bash setup-gx10-coral.sh
```

설치 스크립트는 프로젝트 가상환경을 만들고 CPU에서 CNN을 한 번 학습합니다. 이어서 추론과 StableHLO 출력을 확인하고, SHA-256을 대조해 공식 Edge TPU 모델과 사진을 준비합니다.

```bash
.venv-coral/bin/python -m json.tool results/host/baseline.json
```

`backend`에서 실행 장치를, `training`에서 학습 전후 손실을 확인하세요. `latency_ms.median`은 이 CNN의 호스트 추론 시간입니다. GX10의 NVIDIA GPU도 확인하려면 드라이버 580 이상에서 `bash setup-gx10-coral.sh --gpu`를 실행하세요. GPU 결과는 `results/host-gpu/`에 저장됩니다.

## 가이드

| 문서 | 내용 |
| --- | --- |
| [트랙별 8주 가이드](coral_lab/TRACKS.md) · [PDF](docs/coral-8week-guide-ko.pdf) | 코딩, 압축·수치 형식, JAX·Coral, 기술 경험 설명을 주차별로 연습합니다. |
| [첫 주 장비 실습](coral_lab/WEEK1.md) | USB Accelerator, Mendel Dev Board, Synaptics Coralboard에서 실행할 명령과 측정 결과를 가져오는 방법입니다. |
| [Coralboard SL 실습 기록](coral_lab/CORALBOARD.md) | Coralboard SL의 셋업, MobileNetV2 지연 시간과 전처리 비교, EmbeddingGemma-2 검색 결과입니다. |

1세대 Edge TPU 컴파일러와 Synaptics Torq 컴파일러의 공식 배포판은 x86-64 Linux에서 실행합니다. GX10은 모델 학습과 내보내기에 사용하고, 보드에서는 해당 보드용으로 컴파일한 모델을 실행합니다. [Edge TPU 컴파일러](https://coral.ai/docs/edgetpu/compiler/) · [Torq 컴파일러](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/introduction.html)
