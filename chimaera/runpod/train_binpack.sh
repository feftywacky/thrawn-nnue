#!/bin/bash
# Trains one Chimaera network on a Runpod GPU pod from a binpack
# that the pod downloads itself, and brings the network back. The data never
# touches this machine; this script only starts the run and polls it.
#
#   train_binpack.sh --gpu "GPU TYPE[,GPU TYPE...]" --url URL --name NAME --out DIR \
#                    [--superbatches N] [--hours H] [-- trainer options]
#
# A superbatch is 1024 batches of 16384 positions (16.8 million), so
# --superbatches 600 (the default) is 10 billion positions. The newest
# checkpoint is downloaded as NAME.partial.nnue on every poll. The pod is
# removed when the script exits, and removes itself after --hours (default 3)
# whatever happens here.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../colab" && pwd)
source "$HERE/common.sh"
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
GPU="" URL="" NAME="" OUT="" SUPERBATCHES=600 HOURS=3 EXTRA="" GPU_WAIT=0 SESSION=thrawn-train POLL=300
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu) GPU=$2 ;; --url) URL=$2 ;; --name) NAME=$2 ;; --out) OUT=$2 ;;
        --superbatches) SUPERBATCHES=$2 ;; --hours) HOURS=$2 ;;
        --) shift; EXTRA="$*"; break ;;
        *) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
    esac
    shift 2
done
[ -n "$GPU" ] && [ -n "$URL" ] && [ -n "$NAME" ] && [ -n "$OUT" ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
mkdir -p "$OUT"
STAGE=$(mktemp -d)
export RUNPOD_DEADLINE_SECONDS=$(printf '%.0f' "$(echo "$HOURS * 3600" | bc -l)")
source "$HERE/../runpod/backend.sh"
trap 'vm_stop; rm -rf "$STAGE"' EXIT

STARTED=$(date +%s)
git -C "$REPO" archive --format=tar.gz --prefix=chimaera/ -o "$STAGE/chimaera-src.tar.gz" HEAD:chimaera
vm_start || exit 75
vm_upload 900 "$STAGE/chimaera-src.tar.gz" "$REMOTE/chimaera-src.tar.gz" || exit 1
vm_job setup 1500 > "$OUT/$NAME.setup.log" 2>&1 || { tail -n 20 "$OUT/$NAME.setup.log"; exit 1; }
echo "$(date '+%H:%M') trainer built"

# Download and training run detached on the pod, so a lost connection here
# costs nothing but a poll.
# (Two calls: a backgrounded list reads /dev/null, not the script on stdin.)
pod_ssh 120 "cat > $REMOTE/run.sh; test -s $REMOTE/run.sh" <<REMOTE_SCRIPT || exit 1
export PATH=\$HOME/.cargo/bin:\$PATH CUDA_PATH=/usr/local/cuda
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}
cd $REMOTE
rm -f EXIT; mkdir -p data checkpoints
begin=\$(date +%s)
curl -sL --fail --retry 8 --retry-delay 10 -C - -o data/data.binpack "$URL" || { echo "download failed"; echo 1 > EXIT; exit 1; }
echo "downloaded \$(stat -c %s data/data.binpack) bytes in \$(( \$(date +%s) - begin )) s"
( while [ ! -e EXIT ]; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> gpu.log; sleep 30; done ) &
chimaera/target/release/train --data data/data.binpack --out checkpoints --name $NAME \
    --superbatches $SUPERBATCHES --batches 1024 --batch-size 16384 $EXTRA > train.log 2>&1
echo \$? > EXIT
REMOTE_SCRIPT
pod_ssh 120 "cd $REMOTE && (setsid nohup bash run.sh > run.log 2>&1 < /dev/null &); sleep 1; echo started" || exit 1

report() {
    pod_ssh 60 "cd $REMOTE; cat run.log; sed 's/\x1b\[[0-9;]*m//g' train.log 2> /dev/null | tr '\r' '\n' | grep -a 'running loss\|panicked\|rror\|Wrote' | tail -n 2 | cut -c 40-200; \
        awk -F'[ ,%]+' '{ s += \$1; n++ } END { if (n) printf \"GPU utilisation mean %.0f%% over %d samples\n\", s / n, n }' gpu.log 2> /dev/null; \
        ls -d checkpoints/$NAME-*/ 2> /dev/null | sed 's/.*-//; s/\///' | sort -n | tail -n 1 | sed 's/^/NEWEST /'; \
        if [ -e EXIT ]; then echo \"EXIT \$(cat EXIT)\"; fi"
}

FAILED=0 HAVE=""
while :; do
    sleep "$POLL"
    if ! report > "$STAGE/status.txt" 2> /dev/null; then
        FAILED=$(( FAILED + 1 ))
        echo "$(date '+%H:%M') could not reach the pod ($FAILED in a row)"
        [ "$FAILED" -lt 6 ] || { echo "giving the pod up for lost"; exit 1; }
        continue
    fi
    FAILED=0
    echo "$(date '+%H:%M') $(grep -v '^NEWEST\|^EXIT' "$STAGE/status.txt" | tr '\n' ' ' | cut -c 1-330)"
    NEWEST=$(awk '$1 == "NEWEST" { print $2 }' "$STAGE/status.txt")
    if [ -n "$NEWEST" ] && [ "$NEWEST" != "$HAVE" ]; then
        vm_download 300 "$REMOTE/checkpoints/$NAME-$NEWEST/quantised.bin" "$OUT/$NAME.partial.nnue" && HAVE=$NEWEST \
            && echo "$(date '+%H:%M') checkpoint $NEWEST downloaded"
    fi
    CODE=$(awk '$1 == "EXIT" { print $2 }' "$STAGE/status.txt")
    [ -z "$CODE" ] || break
done
vm_download 300 "$REMOTE/train.log" "$OUT/$NAME.train.log" || true
vm_download 120 "$REMOTE/gpu.log" "$OUT/$NAME.gpu.log" || true
if [ "$CODE" = 0 ] && vm_download 600 "$REMOTE/checkpoints/$NAME.nnue" "$OUT/$NAME.nnue"; then
    rm -f "$OUT/$NAME.partial.nnue"
    echo "network: $OUT/$NAME.nnue ($(stat -f %z "$OUT/$NAME.nnue") bytes) after $(( ($(date +%s) - STARTED) / 60 )) minutes"
else
    echo "training ended with exit ${CODE:-?}; see $OUT/$NAME.train.log"
    exit 1
fi
