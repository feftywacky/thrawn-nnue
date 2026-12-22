#!/bin/bash
# Trains one Chimaera network on a Runpod GPU pod from public binpacks
# that the pod downloads itself, and brings the network back. The data never
# touches this machine; this script only starts the run and polls it.
#
#   train_binpack.sh --gpu "GPU TYPE[,GPU TYPE...]" --url URL[,URL...] --name NAME --out DIR \
#                    [--superbatches N] [--resume-net FILE.nnue] [--hours H] [-- trainer options]
#
# A superbatch is 1024 batches of 16384 positions (16.8 million), so
# --superbatches 600 (the default) is 10 billion positions.
#
# --resume-net continues from an exported network (a fine-tune): its float
# weights are rebuilt here (`inspect unquantise`, so build inspect first) and
# uploaded. Before the real run the pod exports them again untrained and
# compares the result with the network, and stops if they differ.
#
# The newest checkpoint is downloaded as NAME.partial.nnue on every poll, and
# with the finished network come its float weights (NAME.weights.bin, what
# `train --resume` reads). The pod is removed when the script exits, and
# removes itself after --hours (default 3) whatever happens here.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../colab" && pwd)
source "$HERE/common.sh"
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
GPU="" URL="" NAME="" OUT="" SUPERBATCHES=600 HOURS=3 EXTRA="" GPU_WAIT=0 SESSION=thrawn-train POLL=${POLL:-300}
RESUME_NET=""
usage() { sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0"; exit 2; }
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu) GPU=$2 ;; --url) URL=$2 ;; --name) NAME=$2 ;; --out) OUT=$2 ;;
        --superbatches) SUPERBATCHES=$2 ;; --hours) HOURS=$2 ;; --resume-net) RESUME_NET=$2 ;;
        --) shift; EXTRA="$*"; break ;;
        *) usage ;;
    esac
    shift 2
done
[ -n "$GPU" ] && [ -n "$URL" ] && [ -n "$NAME" ] && [ -n "$OUT" ] || usage
mkdir -p "$OUT"
STAGE=$(mktemp -d)

RESUME=""
if [ -n "$RESUME_NET" ]; then
    INSPECT="$REPO/target/release/inspect"
    [ -x "$INSPECT" ] && [ -f "$RESUME_NET" ] || { echo "--resume-net needs the network and a built inspect" >&2; exit 2; }
    "$INSPECT" unquantise "$RESUME_NET" "$STAGE/resume" > /dev/null || exit 1
    RESUME="--resume resume"
fi

# Where each URL lands on the pod, and the trainer's --data list.
FILES="" DATA=""
IFS=',' read -r -a URLS <<< "$URL"
for url in "${URLS[@]}"; do
    FILES="$FILES 'binpacks/$(basename "$url")|$url'"
    DATA="${DATA:+$DATA,}binpacks/$(basename "$url")"
done

export RUNPOD_DEADLINE_SECONDS=$(python3 -c "print(round($HOURS * 3600))")
source "$HERE/../runpod/backend.sh"
trap 'vm_stop; rm -rf "$STAGE"' EXIT

STARTED=$(date +%s)
git -C "$REPO" archive --format=tar.gz --prefix=chimaera/ -o "$STAGE/chimaera-src.tar.gz" HEAD
vm_start || exit 75
vm_upload 900 "$STAGE/chimaera-src.tar.gz" "$REMOTE/chimaera-src.tar.gz" || exit 1
if [ -n "$RESUME" ]; then
    pod_ssh 60 "mkdir -p $REMOTE/resume/optimiser_state" || exit 1
    vm_upload 900 "$STAGE/resume/optimiser_state/weights.bin" "$REMOTE/resume/optimiser_state/weights.bin" || exit 1
    vm_upload 900 "$RESUME_NET" "$REMOTE/resume/original.nnue" || exit 1
fi
vm_job setup 1500 > "$OUT/$NAME.setup.log" 2>&1 || { tail -n 20 "$OUT/$NAME.setup.log"; exit 1; }
echo "$(date '+%H:%M') trainer built"

# Download and training run detached on the pod, so a lost connection here
# costs nothing but a poll. (Two calls: a backgrounded list reads /dev/null,
# not the script on stdin.)
pod_ssh 120 "cat > $REMOTE/run.sh; test -s $REMOTE/run.sh" <<REMOTE_SCRIPT || exit 1
export PATH=\$HOME/.cargo/bin:\$PATH CUDA_PATH=/usr/local/cuda
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}
cd $REMOTE
rm -f EXIT; mkdir -p binpacks checkpoints
fail() { echo "\$1"; echo 1 > EXIT; exit 1; }
begin=\$(date +%s)
for entry in $FILES; do
    curl -sL --fail --retry 8 --retry-delay 10 -C - -o "\${entry%%|*}" "\${entry#*|}" || fail "download failed: \${entry#*|}"
done
echo "downloaded \$(du -sh binpacks | cut -f1) in \$(( \$(date +%s) - begin )) s"
if [ -n "$RESUME" ]; then
    # The uploaded weights, exported untrained (learning rate 0), must be the
    # network they were rebuilt from.
    chimaera/target/release/train --data $DATA --out roundtrip --name roundtrip $EXTRA $RESUME \
        --superbatches 1 --batches 1 --batch-size 16384 --lr 0 --final-lr 0 --warmup-batches 0 \
        --threads 4 --buffer-mb 512 --save-rate 1 > roundtrip.log 2>&1 || fail "the untrained export failed: \$(tail -n 3 roundtrip.log)"
    python3 - <<'PY' || fail "the rebuilt weights do not export to the network they came from"
a = open("resume/original.nnue", "rb").read()[64:]
b = open("roundtrip/roundtrip.nnue", "rb").read()[64:]
differing = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
print(f"untrained export: {differing} of {len(a)} bytes differ from the network")
raise SystemExit(differing > len(a) // 2000)
PY
fi
( while [ ! -e EXIT ]; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> gpu.log; sleep 30; done ) &
chimaera/target/release/train --data $DATA --out checkpoints --name $NAME \
    --superbatches $SUPERBATCHES --batches 1024 --batch-size 16384 $RESUME $EXTRA > train.log 2>&1
echo \$? > EXIT
REMOTE_SCRIPT
pod_ssh 120 "cd $REMOTE && (setsid nohup bash run.sh > run.log 2>&1 < /dev/null &); sleep 1; echo started" || exit 1

report() {
    pod_ssh 60 "cd $REMOTE; cat run.log; sed 's/\x1b\[[0-9;]*m//g' train.log 2> /dev/null | tr '\r' '\n' | grep -a 'running loss\|panicked\|rror\|Wrote' | tail -n 1 | cut -c 40-200; \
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
    vm_download 900 "$REMOTE/checkpoints/$NAME-$SUPERBATCHES/optimiser_state/weights.bin" "$OUT/$NAME.weights.bin" \
        || echo "the float weights did not download; the network did"
    echo "network: $OUT/$NAME.nnue ($(wc -c < "$OUT/$NAME.nnue" | tr -d ' ') bytes) after $(( ($(date +%s) - STARTED) / 60 )) minutes"
else
    echo "training ended with exit ${CODE:-?}; see $OUT/$NAME.train.log"
    exit 1
fi
