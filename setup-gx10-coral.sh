#!/usr/bin/env bash
# Prepare the checked-in Coral labs on a Linux development host.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash setup-gx10-coral.sh [--gpu] [--repo DIR]
Run from the checkout, or download this script to clone into ~/workspace/coral-tpu.
The default installs the CPU baseline using Python 3.12.
  --gpu       Also install CUDA 13 JAX in .venv-coral-cuda13 and run the GPU baseline.
  --repo DIR  Set the destination or choose an existing clone of the same origin.
HELP
}
fail() { printf '%s\n' "$*" >&2; exit 1; }

is_coral_origin() {
    case "${1%.git}" in
        https://github.com/goodboychan/coral-tpu|git@github.com:goodboychan/coral-tpu|ssh://git@github.com/goodboychan/coral-tpu) return 0 ;;
        *) return 1 ;;
    esac
}

repo=''
gpu=0
while (($#)); do
    case "$1" in
        --repo) [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--repo needs a path"; repo=$2; shift 2 ;;
        --gpu) gpu=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; fail "Unknown argument: $1" ;;
    esac
done
[[ "$(uname -s)" == Linux ]] || fail "Run this installer in a Linux shell."
for tool in git flock; do command -v "$tool" >/dev/null || fail "Install $tool first."; done

if [[ -z "$repo" ]]; then
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    if [[ -e "$script_dir/.git" ]] && is_coral_origin "$(git -C "$script_dir" config --get remote.origin.url)"; then
        repo=$script_dir
    else
        repo="$HOME/workspace/coral-tpu"
    fi
fi

if [[ ! -e "$repo/.git" ]]; then
    mkdir -p -- "$(dirname -- "$repo")"
    git clone -- https://github.com/goodboychan/coral-tpu.git "$repo"
fi
cd -- "$repo"
repo=$(pwd -P)
git_root=$(git rev-parse --show-toplevel)
[[ "$(cd -- "$git_root" && pwd -P)" == "$repo" ]] || fail "Choose the root of the coral-tpu clone."
origin=$(git config --get remote.origin.url) || fail "Missing origin in $repo"
is_coral_origin "$origin" || fail "This directory belongs to a different repository: $repo"

kit="$repo/coral_lab"
for resource in requirements-lock.txt host_smoke.py fetch_assets.py; do
    [[ -f "$kit/$resource" ]] || fail "Missing coral_lab/$resource. Check out a revision that contains the lab."
done

exec 9>"$(git rev-parse --git-path coral-lab-setup.lock)"
flock -n 9 || fail "Another setup is running for this clone."
py=''
for candidate in python3.12 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))'; then
        py=$(command -v "$candidate")
        break
    fi
done
if [[ -z "$py" ]] && command -v uv >/dev/null; then
    uv python install 3.12
    py=$(uv python find 3.12)
fi
[[ -n "$py" ]] || fail "Install Python 3.12 with venv support (or provide uv) and rerun."

setup_env() {
    local envdir=$1
    shift
    if [[ ! -e "$envdir" ]]; then
        if command -v uv >/dev/null; then
            uv venv --seed --python "$py" "$envdir"
        else
            "$py" -m venv "$envdir" || {
                printf 'On Ubuntu install python3.12-venv and rerun.\n' >&2
                return 1
            }
        fi
    fi
    [[ -f "$envdir/pyvenv.cfg" && -x "$envdir/bin/python" ]] || fail "Expected a project virtual environment in $envdir."
    "$envdir/bin/python" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,12), "Expected an isolated Python 3.12 environment"'
    if ! "$envdir/bin/python" -m pip --version >/dev/null 2>&1; then
        if command -v uv >/dev/null; then
            uv pip install --python "$envdir/bin/python" pip
        else
            "$envdir/bin/python" -m ensurepip --upgrade
        fi
    fi
    "$envdir/bin/python" -m pip --disable-pip-version-check install --only-binary=:all: -r "$kit/requirements-lock.txt" "$@"
    "$envdir/bin/python" -m pip check
}

printf 'Host %s (%s), clone %s\n' "$(hostname)" "$(uname -m)" "$repo"
setup_env .venv-coral
JAX_PLATFORMS=cpu .venv-coral/bin/python "$kit/host_smoke.py" --train-step --backend cpu --output-dir results/host
.venv-coral/bin/python "$kit/fetch_assets.py" assets/edgetpu
if ((gpu)); then
    command -v nvidia-smi >/dev/null || fail "CPU setup finished. CUDA 13 needs an NVIDIA driver; nvidia-smi was not found."
    version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
    major=${version%%.*}
    [[ "$major" =~ ^[0-9]+$ && "$major" -ge 580 ]] || fail "CPU setup finished. CUDA 13 requires NVIDIA driver 580 or newer; found $version."
    setup_env .venv-coral-cuda13 'jax[cuda13]'
    JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-coral-cuda13/bin/python "$kit/host_smoke.py" --train-step --backend gpu --output-dir results/host-gpu
fi
printf '\nReady: %s\nStudy guide: %s/TRACKS.md\nFirst lab: %s/WEEK1.md\nCPU report: %s/results/host/baseline.json\n' "$repo" "$kit" "$kit" "$repo"
