#!/usr/bin/env bash
# Build cdc-acm.ko for the Coralboard SL (Astra SDK v2.7.0, kernel 6.12.113).
# Run on Ubuntu on the GX10 (aarch64), x86 Linux, or WSL2.
#   sudo apt install build-essential flex bison bc libssl-dev libelf-dev kmod git
#   On x86, also install gcc-aarch64-linux-gnu.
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

# Symbol warnings appear because the full kernel is not built; the board's kernel has the symbols.
KBUILD_MODPOST_WARN=1 make -s M=drivers/usb/class cdc-acm.ko 2>/dev/null

modinfo drivers/usb/class/cdc-acm.ko | grep -E 'vermagic|v1A86p55D3'
echo "Done: $PWD/drivers/usb/class/cdc-acm.ko"
