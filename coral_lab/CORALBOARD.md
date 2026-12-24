# Coralboard SL 실습 기록

Synaptics Coralboard SL(SL2619, 1 TOPS)을 microSD로 부팅해 NPU 추론까지 실행한 기록이다. 2026년 12월 24일에 보드 한 대에서 측정했다. 보드에서 아직 실행하지 않은 항목은 [다음에 확인할 것](#다음에-확인할-것)에 따로 모았다.

## 측정 환경

| 항목 | 값 |
| --- | --- |
| 보드 | Coralboard SL rev. F, 메모리 2 GB |
| Astra SDK | `scarthgap_6.12_v2.7.0`, 커널 6.12.113 |
| Python | 3.12.9 |
| 예제 | [sl2610-examples](https://github.com/synaptics-astra-demos/sl2610-examples) `c8c7712` (2026-12-14) |
| `torq-runtime` | 2.3.2 |
| NPU 최대 클럭 | 1 GHz |
| 호스트 | Windows + WSL2 |

같은 형식의 환경 기록은 [`env_report.sh`](coralboard/env_report.sh)로 남긴다. 보드로 옮긴 뒤 `sh env_report.sh | tee env_report.txt`를 실행하면 된다.

## 셋업

1. [Astra SDK v2.7.0 릴리스](https://github.com/synaptics-astra/sdk/releases/tag/scarthgap_6.12_v2.7.0)에서 **SD card image for sl2619_coralboard_oobe_scarthgap**을 받아 microSD에 굽는다. 이름이 비슷한 `sl2619_scarthgap`은 다른 보드용이다.
2. USB-C로 PC에 연결하고 `adb shell`로 접속한다. WSL2에서는 Windows용 `adb.exe`와 `ssh.exe`를 쓴다.
3. 호스트의 인터넷을 공유한다. SL에는 Wi-Fi와 유선 랜이 없다.
4. 예제를 설치하고 테스트한다.

### 네트워크

이 보드는 부팅할 때마다 약 32초 동안 DHCP를 기다리다가 고정 주소 `192.168.137.2`로 넘어갔다. 이 주소에는 기본 경로가 없어서 인터넷이 되지 않는다. Windows의 인터넷 연결 공유를 켠 뒤 보드의 설정 파일에서 두 줄을 켠다.

```sh
sed -i -e 's/^# *IP_MODE=.*/IP_MODE=static/' \
       -e 's/^# *STATIC_GATEWAY=.*/STATIC_GATEWAY=192.168.137.1/' \
       /etc/ncm-gadget-setup.machine
grep -vE '^(#|$)' /etc/ncm-gadget-setup.machine
```

재부팅한 뒤 `ip route`에 `default via 192.168.137.1`이 보이면 된다. `192.168.137.1`은 Windows 공유 기능의 주소이므로 Linux나 macOS 호스트에서는 그대로 쓰지 않는다.

### 예제 설치와 테스트

```sh
cd /home/root
git clone --recurse-submodules https://github.com/synaptics-astra-demos/sl2610-examples
cd sl2610-examples
./setup_demos.sh
. .venv/bin/activate
python tests/smoke_cli_apps.py --only image_classification
```

설치는 약 56초, 테스트는 모델 다운로드를 포함해 18.3초가 걸렸고 결과는 PASS였다.

## MobileNetV2 int8

### 지연 시간

```sh
cd /home/root/sl2610-examples/image_classification
for i in $(seq 10); do
  python3 run_cli.py --image ../samples/goldfish.jpg | grep '^Time'
done
```

| 측정 | 중앙값 | 최소 | 최대 | 표준편차 |
| --- | ---: | ---: | ---: | ---: |
| `Time:` 10회 (ms) | 8.022 | 7.974 | 8.092 | 0.05 |

`Time:`은 런타임의 추론 호출만 잰 값이고, 전처리와 입출력 복사는 들어 있지 않다. 매번 프로세스를 새로 띄웠으므로 열 번 모두 모델을 올린 직후의 첫 추론이다. 측정 직후 보드 온도는 약 48 °C였다.

예제 README의 7.248 ms는 [2026년 4월 17일](https://github.com/synaptics-astra-demos/sl2610-examples/commit/1e51d2a684ac99aeaddae5a729a9ea35cf030ef2)에 적힌 값이다. 런타임, 모델 파일, 측정 범위가 지금과 달라 직접 비교하지 않는다.

### 입력 변환에서 255가 −128로 뒤집히는 문제

`run_cli.py`는 픽셀에서 127을 뺀 뒤 int8로 바꾼다. 255는 128이 되어 int8 범위를 넘고 −128로 바뀐다. 모델 카드(`main`)는 128을 빼도록 설명한다. 세 가지 변환의 1위 점수를 비교했다. 괄호 안은 int8 출력이다.

| 이미지 | 255인 값 | −127 (원본) | −127 + clip | −128 |
| --- | ---: | ---: | ---: | ---: |
| `goldfish.jpg` | 52.6% | 0.527344 (7) | 0.789062 (74) | 0.800781 (77) |
| `cat.jpg` | 0.01% | 0.433594 (−17) | 0.410156 (−23) | 0.347656 (−39) |

1위 클래스는 세 경우 모두 같아서 테스트만으로는 드러나지 않는다. 점수는 정답률이 아니며, 두 장의 결과로 어느 쪽이 더 정확한지 판단할 수는 없다. 예제 저장소에 [이슈 #16](https://github.com/synaptics-astra-demos/sl2610-examples/issues/16)으로 알렸다.

[`compare_offsets.py`](coralboard/compare_offsets.py)를 보드로 옮겨 실행하면 같은 비교표를 출력한다. 예제 파일은 고치지 않는다.

## EmbeddingGemma-2

텍스트, 이미지, 영상, 소리를 한 색인에서 찾는 예제다. NPU에서 색인과 검색까지 끝까지 동작했다.

| 항목 | 이 보드 | 공식 README |
| --- | ---: | ---: |
| 텍스트 검색 (9회) | 평균 414 ms (396~448) | 약 0.4초 |
| 이미지 인코더, 1장 | 약 2.74초 | 2.73초 |
| 소리 인코더, 5.6초 구간 | 약 0.94초 | 0.94초 |
| 파일 14개 색인 | 158초 | 약 2분 |
| 검색 시작 준비 | 14초 | 약 10초 |

색인하는 동안 사용 가능 메모리는 최저 581 MB, 최고 온도는 54 °C였다.

| 검색어 | 1위 | 영어 | 한국어 |
| --- | --- | ---: | ---: |
| 개 짖는 소리 | `dog_barking.wav` | 0.782 | 0.773 |
| 피아노 | `piano_keyboard.jpg` | 0.748 | 0.738 |
| 헤엄치는 거북이 | `sea_turtle.ogv` | 0.758 | 0.729 |
| 기차 | `train_locomotive.jpg` | 0.703 | 0.703 |

네 가지 모두 한국어와 영어의 1위가 같았다. 주제가 뚜렷이 다른 파일 14개로 한 시험이라 비슷한 자료가 많을 때의 정확도는 알 수 없다. 관련 없는 파일도 0.55~0.69점이 나오므로 점수보다 순위로 판단한다.

### `failed to writeXram()` 오류

예제 저장소 `c8c7712`에 포함된 EmbeddingGemma-2(`f99b491`)는 기본 설정에서 이 오류로 멈췄다. dmabuf 할당 방식은 입력을 장치 버퍼로 넘겨야 하는데, 이 버전은 NumPy 배열을 그대로 넘긴다. 런타임에 `--torq_device_allocator=cpu`를 지정하자 동작했고, 위의 결과는 이 설정으로 측정했다.

원본 저장소는 2026년 12월 22일에 [같은 문제를 고쳤다](https://github.com/synaptics-torq/torq-examples/commit/b7cb09e3fd8da6ea071569a3fd390d279dc49502). 수정된 버전은 `--tda dmabuf`(기본값)와 `--tda cpu`를 고를 수 있다.

## 알아 둘 점

- `apt update`는 실패한다. 이미지에 등록된 패키지 저장소 주소가 공개 DNS에 없다. Python 패키지는 가상환경에 설치한다.
- `run_cli.py`는 시작할 때 NPU 클럭을 최대로 올리고 끝날 때 최소로 내린다. 직접 만든 스크립트로 잴 때는 클럭을 먼저 맞춘다.
- 이미지에는 USB 시리얼 드라이버 `cdc_acm`이 없다. 예제 저장소의 `setup/patch_usb_cdc.sh`에 든 드라이버는 커널 6.12.62용이라 6.12.113과 맞지 않는다.
- 개발용 이미지라 `root` 비밀번호가 비어 있고 네트워크 `adb`(5555번 포트)도 열려 있다. 공용 네트워크에 연결하지 않는다.

## 다음에 확인할 것

- [ ] **워밍업 후 지연 시간** · [1주차 문서](WEEK1.md#synaptics-coralboard에서-mobilenetv2-실행)의 반복 측정 코드를 실행한다.
- [ ] **수정된 EmbeddingGemma-2** · [`embeddinggemma_allocators.sh`](coralboard/embeddinggemma_allocators.sh)로 dmabuf와 cpu 방식을 비교한다. 기존 예제 폴더는 바꾸지 않는다.
- [ ] **5초짜리 소리 파일** · 코드로 계산하면 129토큰이라 128토큰용 모델(README 기준 389 ms) 대신 512토큰용(2185 ms)을 쓴다. 4.96초로 잘랐을 때 빨라지는지 잰다.
- [ ] **색인과 시작 준비가 공식보다 느린 이유** · microSD 읽기 속도가 후보다.
- [ ] **`cdc_acm` 드라이버** · [`build_cdc_acm.sh`](coralboard/build_cdc_acm.sh)로 커널 6.12.113용 모듈을 빌드할 수 있다. 빌드는 확인했고 보드에서 불러오는 것은 확인하지 않았다.
- [ ] **1세대 Coral과 비교** · 모델과 전처리된 입력을 똑같이 맞춘 뒤 측정한다.
