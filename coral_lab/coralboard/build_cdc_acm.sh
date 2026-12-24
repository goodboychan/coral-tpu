#!/usr/bin/env bash
# Coralboard SL (Astra SDK v2.7.0, kernel 6.12.113)용 cdc-acm.ko 빌드
# GX10(aarch64) 또는 x86 리눅스/WSL2의 Ubuntu에서 실행한다.
#   sudo apt install build-essential flex bison bc libssl-dev libelf-dev kmod git
#   x86에서는 gcc-aarch64-linux-gnu도 설치한다.
set -euo pipefail

TAG=scarthgap_6.12_v2.7.0
BASE=https://github.com/synaptics-astra
WORK=${1:-$PWD/coralboard-kernel}

export ARCH=arm64 LOCALVERSION=
[[ $(uname -m) == aarch64 ]] || export CROSS_COMPILE=aarch64-linux-gnu-

mkdir -p "$WORK" && cd "$WORK"
[[ -d linux ]] || git clone --depth 1 --branch "$TAG" "$BASE/linux_6_12-main" linux
[[ -d linux/drivers/synaptics ]] || git clone --depth 1 --branch "$TAG" "$BASE/linux_6_12-drivers-synaptics" linux/drivers/synaptics
[[ -d meta-synaptics ]] || git clone --depth 1 --branch "$TAG" "$BASE/meta-synaptics"

cd linux
FRAG=../meta-synaptics/recipes-kernel/linux/files
make -s sl261x_defconfig
scripts/kconfig/merge_config.sh -m .config \
    "$FRAG"/{add-full-hid-support,devmem,iptables,systemd,gpio-led,usb_ethernet_adapter,syna-smp}.cfg >/dev/null
scripts/config --module USB_ACM
make -s olddefconfig
make -s -j"$(nproc)" modules_prepare

# 커널 전체를 빌드하지 않아 심볼 경고가 나오지만, 심볼은 보드의 커널에 있다.
KBUILD_MODPOST_WARN=1 make -s M=drivers/usb/class cdc-acm.ko 2>/dev/null

modinfo drivers/usb/class/cdc-acm.ko | grep -E 'vermagic|v1A86p55D3'
echo "완료: $PWD/drivers/usb/class/cdc-acm.ko"
