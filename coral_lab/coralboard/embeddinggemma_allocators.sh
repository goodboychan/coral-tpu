#!/bin/sh
# Run the fixed EmbeddingGemma-2 demo with the dmabuf and the cpu allocator.
# Usage (board): sh embeddinggemma_allocators.sh [path to sl2610-examples]
# Activate the virtual environment that already runs the demo, with its model files downloaded.
set -eu

FIX=b7cb09e3fd8da6ea071569a3fd390d279dc49502
NEW=${NEW:-/home/root/torq_new}
OUT=${OUT:-/home/root/eg2_allocators}
SEARCH=${SEARCH:-/home/root}
examples=${1:-/home/root/sl2610-examples}

manifest=$(find "$SEARCH" -name embeddinggemma2_manifest.json 2>/dev/null | head -n 1)
[ -n "$manifest" ] || { echo "No EmbeddingGemma-2 model files under $SEARCH." >&2; exit 1; }
model=$(dirname "$manifest")

# Check the fixed revision out next to the examples, which stay as they are.
if [ ! -d "$NEW" ]; then
  git -C "$examples/app_utils/torq_examples" fetch -q origin
  git -C "$examples/app_utils/torq_examples" worktree add "$NEW" "$FIX"
fi

# The demo leaves the NPU clock alone, and run_cli.py lowers it to the minimum when it exits.
npu_clock() { (cd "$examples" && python3 -c "from app_utils.npu import $1; $1()"); }
trap 'npu_clock cleanup_npu_after_inference' EXIT
npu_clock setup_npu_for_inference

run() {
  python3 src/media_search.py index -m "$model" --tda "$1" --index "$OUT/$1.npz" &&
    printf 'a dog barking\n개 짖는 소리\nq\n' |
      python3 src/media_search.py search startup -m "$model" --tda "$1" --index "$OUT/$1.npz"
}

mkdir -p "$OUT"
cd "$NEW/EmbeddingGemma-2"
for tda in dmabuf cpu; do
  echo "== $tda"
  run "$tda" || echo "== $tda failed"
done 2>&1 | tee "$OUT/log.txt"
