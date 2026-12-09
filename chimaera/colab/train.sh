#!/bin/bash
# Trains a Chimaera network on a Colab GPU VM and downloads the result. Needs
# the `colab` CLI, signed in (`colab sessions` must work), and a GPU runtime:
# bullet has no CPU backend.
#
#   train.sh --data data/gen0 --name thrawn-nn-3 --out nets
#
# The trainer is built on the VM from the committed state of this repository
# (`git archive HEAD`), so commit changes to chimaera/ first. Every .vf file in
# --data is uploaded.
#
# --scale defaults to the value fitted to the data (inspect fit-scale).
# --superbatches defaults to about --epochs passes over the usable positions.
# Anything after `--` goes to the trainer unchanged, for example `-- --wdl 0.4`.
#
# The VM is released when the script exits, however it exits.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
DATA="" NAME="thrawn-nn-3" OUT="" SCALE="" SUPERBATCHES=""
EPOCHS=12 GPU="T4" SESSION="thrawn-train" POLL=120 EXTRA=""
BATCHES=1024 BATCH_SIZE=16384

usage() {
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    echo "options: --data DIR --out DIR [--name NAME] [--scale K] [--superbatches N] [--epochs N]"
    echo "         [--gpu T4] [--session NAME] [-- trainer options]"
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --data) DATA=$2 ;;
        --name) NAME=$2 ;;
        --out) OUT=$2 ;;
        --scale) SCALE=$2 ;;
        --superbatches) SUPERBATCHES=$2 ;;
        --epochs) EPOCHS=$2 ;;
        --gpu) GPU=$2 ;;
        --session) SESSION=$2 ;;
        --) shift; EXTRA="$*"; break ;;
        *) usage ;;
    esac
    shift 2
done
[ -n "$DATA" ] && [ -n "$OUT" ] || usage
ls "$DATA"/*.vf > /dev/null 2>&1 || { echo "no .vf files in $DATA" >&2; exit 2; }

mkdir -p "$OUT"
STAGE=$(mktemp -d)
git -C "$REPO" archive --format=tar.gz --prefix=chimaera/ -o "$STAGE/chimaera-src.tar.gz" HEAD:chimaera

job() {  # job <action> <seconds without output allowed> [extra --env ...]
    local action=$1 quiet=$2
    shift 2
    colab_call $(( quiet + 60 )) exec -s "$SESSION" --timeout "$quiet" --env "THRAWN_ACTION=$action" "$@" \
        -f "$HERE/train_job.py"
}

colab_call 600 new -s "$SESSION" --gpu "$GPU"
trap 'colab_call 120 stop -s "$SESSION" || true' EXIT

# One archive instead of one upload per chunk: a dataset is hundreds of files.
tar -cf "$STAGE/data.tar" -C "$DATA" $(cd "$DATA" && ls *.vf)
colab_call 900 upload -s "$SESSION" "$STAGE/chimaera-src.tar.gz" /content/chimaera-src.tar.gz
retry 2 colab_call 3600 upload -s "$SESSION" "$STAGE/data.tar" /content/data.tar

job setup 1200
job fit 1800 | tee "$STAGE/fit.txt"

if [ -z "$SCALE" ]; then
    SCALE=$(awk '$1 == "SCALE" { printf "%.0f", $2 }' "$STAGE/fit.txt")
fi
if [ -z "$SUPERBATCHES" ]; then
    KEPT=$(awk '$1 == "KEPT" { print $2 }' "$STAGE/fit.txt")
    SUPERBATCHES=$(( (EPOCHS * KEPT + BATCHES * BATCH_SIZE / 2) / (BATCHES * BATCH_SIZE) ))
    [ "$SUPERBATCHES" -ge 4 ] || SUPERBATCHES=4
fi
echo "training $NAME: scale $SCALE, $SUPERBATCHES superbatches of $BATCHES x $BATCH_SIZE positions"

job train 120 --env "THRAWN_TRAIN_ARGS=--name $NAME --scale $SCALE --superbatches $SUPERBATCHES --batches $BATCHES --batch-size $BATCH_SIZE $EXTRA"

snapshot() { job status 120 > "$STAGE/status.txt" 2> "$STAGE/status.err"; }

FAILED=0
while true; do
    sleep "$POLL"
    if ! snapshot; then
        FAILED=$(( FAILED + 1 ))
        echo "$(date '+%H:%M') could not reach the VM ($FAILED in a row)" >&2
        [ "$FAILED" -lt "$MAX_FAILED_POLLS" ] || { echo "giving the VM up for lost" >&2; exit 1; }
        continue
    fi
    FAILED=0
    grep -v '^NETWORK ' "$STAGE/status.txt" || true
    if grep -q '^DONE ' "$STAGE/status.txt"; then break; fi
done

retry 2 colab_call 300 download -s "$SESSION" /content/train.log "$OUT/$NAME.train.log" || true
if ! grep -q '^DONE 0$' "$STAGE/status.txt"; then
    echo "training failed; see $OUT/$NAME.train.log" >&2
    exit 1
fi

retry 3 colab_call 600 download -s "$SESSION" "/content/checkpoints/$NAME.nnue" "$OUT/$NAME.nnue"
retry 3 colab_call 600 download -s "$SESSION" "/content/checkpoints/$NAME-$SUPERBATCHES/raw.bin" "$OUT/$NAME.raw.bin"
echo "network: $OUT/$NAME.nnue (float weights for 'inspect compare': $OUT/$NAME.raw.bin)"
