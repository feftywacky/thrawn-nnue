#!/bin/bash
# Trains Chimaera networks on a rented GPU machine and downloads them: a Colab
# VM (the default; needs the `colab` CLI, signed in, so that `colab sessions`
# works) or, with --backend runpod, a Runpod pod (runpod/README.md). bullet has
# no CPU backend, so a GPU it must be.
#
#   train.sh --data data/gen0 --name thrawn-nn-3 --out nets
#   train.sh --data data/gen0 --name base --out nets \
#            --variant "long:--epochs 24" --variant "wdl5:--wdl 0.5"
#
# The trainer is built on the VM from the committed state of this repository
# (`git archive HEAD`), so commit changes to chimaera/ first.
#
# Every --holdout'th .vf file in --data (default: every 20th) is kept away from
# training, and each network's loss on those files is reported: that is the
# number to compare networks by. --holdout 0 trains on everything.
# --holdout-list FILE names the held-out files instead (one per line), which
# keeps the number comparable while a dataset grows. --subsample K trains on
# every K'th remaining file only, for measuring what more data buys.
# The run stops if more than a tenth of the late positions of the game files
# repeat earlier ones (the same games generated twice; see `inspect dedup`)
# unless --allow-repeats. Files of positions off the games (NAME.walk.vf,
# .tree.vf, .pv.vf, .dagger.vf) repeat game positions by design and are left
# out of that check.
#
# --scale defaults to the value fitted to the data (inspect fit-scale). With
# --scale given and `inspect` built here (cargo build --release), nothing is
# left to fit, and the positions are counted and the repeats checked on this
# machine before a VM is rented.
# A run makes --epochs passes (default 12) over the positions the filter keeps.
# Anything after `--` goes to the trainer unchanged, for example `-- --wdl 0.4`.
# Each --variant "NAME:OPTIONS" trains one more network in the same session,
# with OPTIONS appended to the trainer's arguments (a later option wins).
# Among the trainer options, here and after `--`, "--only-data REGEX" and
# "--skip-data REGEX" restrict that network to the training files whose names
# match, or do not match; its epochs are then passes over those files.
# --width 512 or 1024 trains another accumulator width; the engine must be
# built with the same NNUE_WIDTH.
#
# While a network trains, each checkpoint the trainer saves (every
# `--save-rate` superbatches of 40, default 10) is downloaded as
# NAME.partial.nnue: a GPU session that is taken away mid-run still leaves a
# network. The file is removed when the finished network has arrived.
#
# --gpu-wait MINUTES keeps asking for the GPU, every five minutes, when Colab
# refuses it. The free tier refuses once an account has used its share and
# does not say when it will give again. The data is packed first, so training
# starts the moment a GPU is granted. Exit status 75: none came in that time.
#
# --gpu names the GPU: T4 on Colab, a Runpod GPU id such as "NVIDIA GeForce
# RTX 4090" there (no default: it is what the pod costs).
#
# The machine is released, and the packed data removed, when the script exits,
# however it exits.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
DATA="" NAME="thrawn-nn-3" OUT="" SCALE=""
EPOCHS=12 GPU="" SESSION="thrawn-train" POLL=30 EXTRA="" HOLDOUT=20 WIDTH=768 BACKEND="colab"
HOLDOUT_LIST="" SUBSAMPLE=1 ALLOW_REPEATS=0 GPU_WAIT=0
VARIANTS=()

usage() {
    sed -n '2,51p' "$0" | sed 's/^# \{0,1\}//'
    echo "options: --data DIR --out DIR [--name NAME] [--scale K] [--epochs N]"
    echo "         [--holdout N | --holdout-list FILE] [--subsample K] [--allow-repeats]"
    echo "         [--width 512|768|1024]"
    echo "         [--variant NAME:OPTIONS]... [--backend colab|runpod] [--gpu NAME] [--gpu-wait MINUTES]"
    echo "         [--session NAME]"
    echo "         [-- trainer options]"
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --data) DATA=$2 ;;
        --name) NAME=$2 ;;
        --out) OUT=$2 ;;
        --scale) SCALE=$2 ;;
        --epochs) EPOCHS=$2 ;;
        --holdout) HOLDOUT=$2 ;;
        --holdout-list) HOLDOUT_LIST=$2 ;;
        --subsample) SUBSAMPLE=$2 ;;
        --allow-repeats) ALLOW_REPEATS=1; shift; continue ;;
        --width) WIDTH=$2 ;;
        --variant) VARIANTS+=("$2") ;;
        --gpu) GPU=$2 ;;
        --backend) BACKEND=$2 ;;
        --gpu-wait) GPU_WAIT=$2 ;;
        --session) SESSION=$2 ;;
        --) shift; EXTRA="$*"; break ;;
        *) usage ;;
    esac
    shift 2
done
[ -n "$DATA" ] && [ -n "$OUT" ] || usage
[ -f "$HERE/../$BACKEND/backend.sh" ] || { echo "no such backend: $BACKEND" >&2; exit 2; }
source "$HERE/../$BACKEND/backend.sh"
GPU=${GPU:-$DEFAULT_GPU}
[ -n "$GPU" ] || { echo "--gpu is required with --backend $BACKEND" >&2; exit 2; }
ls "$DATA"/*.vf > /dev/null 2>&1 || { echo "no .vf files in $DATA" >&2; exit 2; }

mkdir -p "$OUT"
STAGE=$(mktemp -d)
# The packed data goes with the script: a run leaves nothing in the temporary folder.
trap 'rm -rf "$STAGE"' EXIT
git -C "$REPO" archive --format=tar.gz --prefix=chimaera/ -o "$STAGE/chimaera-src.tar.gz" HEAD:chimaera

# Split the files into a training list and a held-out list. File names are
# generated by the datagen runner and contain no whitespace.
: > "$STAGE/train.list"
: > "$STAGE/holdout.list"
INDEX=0 KEPT_INDEX=0
for file in $(cd "$DATA" && ls *.vf | sort); do
    INDEX=$(( INDEX + 1 ))
    if [ -n "$HOLDOUT_LIST" ]; then
        if grep -qx "$file" "$HOLDOUT_LIST"; then HELD_OUT=1; else HELD_OUT=0; fi
    elif [ "$HOLDOUT" -gt 0 ] && [ $(( INDEX % HOLDOUT )) -eq 0 ]; then
        HELD_OUT=1
    else
        HELD_OUT=0
    fi
    if [ "$HELD_OUT" -eq 1 ]; then
        echo "$file" >> "$STAGE/holdout.list"
    else
        KEPT_INDEX=$(( KEPT_INDEX + 1 ))
        if [ $(( KEPT_INDEX % SUBSAMPLE )) -eq 0 ]; then echo "$file" >> "$STAGE/train.list"; fi
    fi
done
# Archives instead of one upload per chunk: a dataset is hundreds of files.
# An upload of 100 MB is refused (75 MB went through), so the data travels in
# compressed parts of at most 72 MB. Walk and tree files shrink to well under
# half, and every megabyte not uploaded is time a rented GPU does not wait.
# COPYFILE_DISABLE keeps macOS tar from adding a "._name" companion per file.
export COPYFILE_DISABLE=1
PART=0 PART_BYTES=0 PART_LIMIT=72000000
: > "$STAGE/part-000.list"
while read -r file; do
    SIZE=$(gzip -1 -c "$DATA/$file" | wc -c | tr -d ' ')
    if [ "$PART_BYTES" -gt 0 ] && [ $(( PART_BYTES + SIZE )) -gt "$PART_LIMIT" ]; then
        PART=$(( PART + 1 )) PART_BYTES=0
        : > "$STAGE/part-$(printf '%03d' "$PART").list"
    fi
    echo "$file" >> "$STAGE/part-$(printf '%03d' "$PART").list"
    PART_BYTES=$(( PART_BYTES + SIZE ))
done < "$STAGE/train.list"
for list in "$STAGE"/part-*.list; do
    tar -cf - -C "$DATA" -T "$list" | gzip -1 > "${list%.list}.tar.gz"
    if [ "$(wc -c < "${list%.list}.tar.gz")" -gt 74000000 ]; then
        echo "${list%.list}.tar.gz came out too large to upload" >&2
        exit 1
    fi
done
# Held-out files of positions off the games are kept out of training like any
# other but stay here: the loss reported for a network is its loss on game
# positions.
EXTRA_FILES='\.(walk|tree|pv|dagger)\.vf$'
if [ -s "$STAGE/holdout.list" ]; then cp "$STAGE/holdout.list" "$OUT/$NAME.holdout.txt"; fi
grep -v -E "$EXTRA_FILES" "$STAGE/holdout.list" > "$STAGE/holdout-games.list" || true
HELD=$(wc -l < "$STAGE/holdout-games.list" | tr -d ' ')
if [ "$HELD" -gt 0 ]; then
    tar -cf "$STAGE/holdout.tar" -C "$DATA" -T "$STAGE/holdout-games.list"
fi
echo "training on $(wc -l < "$STAGE/train.list" | tr -d ' ') files in $(( PART + 1 )) uploads," \
    "holding out $(wc -l < "$STAGE/holdout.list" | tr -d ' ') ($HELD scored on the VM)"

# Games played more than once inflate the dataset and, when one copy lands in
# the held-out files, turn the held-out loss into a training loss.
check_repeats() {  # check_repeats <file holding `inspect stats` output>
    local repeated
    repeated=$(awk '$1 == "repeated" && $2 == "late" { sub("%", "", $3); print $3; exit }' "$1")
    if [ -n "$repeated" ] && awk -v r="$repeated" 'BEGIN { exit !(r > 10) }'; then
        echo "$repeated% of the late positions repeat earlier ones: the data holds the same games more than once." >&2
        echo "Remove them with 'inspect dedup', or pass --allow-repeats." >&2
        [ "$ALLOW_REPEATS" -eq 1 ] || exit 1
    fi
}

# With a scale given nothing is fitted, and counting positions and checking
# for repeats needs no GPU: a pass over a large dataset is minutes of a GPU
# session otherwise.
INSPECT="$REPO/chimaera/target/release/inspect"
LOCAL_COUNT=0
if [ -n "$SCALE" ] && [ -x "$INSPECT" ] \
    && "$INSPECT" count "$DATA/$(head -n 1 "$STAGE/train.list")" > /dev/null 2>&1; then
    (cd "$DATA" && "$INSPECT" count $(cat "$STAGE/train.list")) > "$STAGE/count.txt"
    awk 'BEGIN { printf "{" } $1 == "FILE" { printf "%s\"%s\": %s", sep, $3, $2; sep = ", " } END { print "}" }' \
        "$STAGE/count.txt" > "$STAGE/kept-upload.json"
    grep -v -E "$EXTRA_FILES" "$STAGE/train.list" > "$STAGE/train-games.list" || true
    if [ -s "$STAGE/train-games.list" ]; then
        (cd "$DATA" && "$INSPECT" stats $(cat "$STAGE/train-games.list")) | grep -v '^FILE ' > "$STAGE/stats-local.txt"
        echo "the $(wc -l < "$STAGE/train-games.list" | tr -d ' ') game files:"
        cat "$STAGE/stats-local.txt"
        check_repeats "$STAGE/stats-local.txt"
    fi
    echo "positions the filter keeps, all files: $(awk '$1 == "KEPT" { print $2 }' "$STAGE/count.txt")"
    LOCAL_COUNT=1
fi

job() {  # job <action> <seconds without output allowed> [--env NAME=VALUE]...
    vm_job "$@"
}

# The trap comes first: a machine that was rented but never became reachable
# has to be released too.
trap 'vm_stop; rm -rf "$STAGE"' EXIT
vm_start || exit 75

vm_upload 900 "$STAGE/chimaera-src.tar.gz" "$REMOTE/chimaera-src.tar.gz"
# Three uploads side by side move 1.7 times as much as one after another
# (210 MB in 19 s against 70 MB in 11 s), and the GPU waits for all of them.
upload_part() {
    if retry 3 vm_upload 1800 "$1" "$REMOTE/data-$(basename "$1")" > "$1.log" 2>&1; then
        echo "uploaded $(basename "$1")"
    else
        tail -n 2 "$1.log" >&2
        touch "$STAGE/upload-failed"
    fi
}
SIDE_BY_SIDE=0
for part in "$STAGE"/part-*.tar.gz; do
    upload_part "$part" &
    SIDE_BY_SIDE=$(( SIDE_BY_SIDE + 1 ))
    if [ "$SIDE_BY_SIDE" -eq 3 ]; then
        wait
        SIDE_BY_SIDE=0
    fi
done
wait
if [ -e "$STAGE/upload-failed" ]; then
    echo "a part of the data did not reach the VM" >&2
    exit 1
fi
if [ "$HELD" -gt 0 ]; then
    retry 2 vm_upload 900 "$STAGE/holdout.tar" "$REMOTE/holdout.tar"
fi
if [ "$LOCAL_COUNT" -eq 1 ]; then
    retry 2 vm_upload 300 "$STAGE/kept-upload.json" "$REMOTE/kept-upload.json"
fi

FEATURES="cuda"
case "$WIDTH" in
    768) ;;
    512) FEATURES="cuda,w512" ;;
    1024) FEATURES="cuda,w1024" ;;
    *) echo "--width must be 512, 768 or 1024" >&2; exit 2 ;;
esac
job setup 1200 --env "THRAWN_FEATURES=$FEATURES"
job fit 1800 --env "THRAWN_SCALE=$SCALE" | tee "$STAGE/fit.txt"

if [ -z "$SCALE" ]; then
    SCALE=$(awk '$1 == "SCALE" { printf "%.0f", $2 }' "$STAGE/fit.txt")
fi
KEPT=$(awk '$1 == "KEPT" { print $2 }' "$STAGE/fit.txt")
[ "$LOCAL_COUNT" -eq 1 ] || check_repeats "$STAGE/fit.txt"
BASE_ARGS="--scale $SCALE --positions $KEPT --epochs $EPOCHS $EXTRA"

# train_one <name> <trainer options>: trains, scores and downloads one network.
train_one() {
    local name=$1 options=$2 failed=0 only="" skip="" words=() checkpoint="" fetched=""
    echo
    echo "=== $name: $options"
    # --only-data and --skip-data are for the job, not for the trainer.
    set -f; set -- $options; set +f
    while [ $# -gt 0 ]; do
        case "$1" in
            --only-data) only=$2; shift 2 ;;
            --skip-data) skip=$2; shift 2 ;;
            *) words+=("$1"); shift ;;
        esac
    done
    options="${words[*]}"
    job train 120 --env "THRAWN_NAME=$name" --env "THRAWN_TRAIN_ARGS=$options" \
        --env "THRAWN_DATA_ONLY=$only" --env "THRAWN_DATA_SKIP=$skip"

    while true; do
        sleep "$POLL"
        if ! job status 120 --env "THRAWN_NAME=$name" > "$STAGE/status.txt" 2> "$STAGE/status.err"; then
            failed=$(( failed + 1 ))
            echo "$(date '+%H:%M') could not reach the VM ($failed in a row)" >&2
            [ "$failed" -lt "$MAX_FAILED_POLLS" ] || { echo "giving the VM up for lost" >&2; exit 1; }
            continue
        fi
        failed=0
        grep -v '^RAW \|^DONE \|^CHECKPOINT ' "$STAGE/status.txt" | tail -1 || true
        if grep -q '^DONE ' "$STAGE/status.txt"; then break; fi
        checkpoint=$(awk '$1 == "CHECKPOINT" { print $2 }' "$STAGE/status.txt")
        if [ -n "$checkpoint" ] && [ "$checkpoint" != "$fetched" ]; then
            if vm_download 300 "$checkpoint" "$STAGE/partial.nnue" > /dev/null 2>&1; then
                mv "$STAGE/partial.nnue" "$OUT/$name.partial.nnue"
                fetched=$checkpoint
                echo "$(date '+%H:%M') saved $(basename "$(dirname "$checkpoint")") as $name.partial.nnue"
            fi
        fi
    done

    retry 2 vm_download 300 "$REMOTE/train.log" "$OUT/$name.train.log" > /dev/null || true
    if ! grep -q '^DONE 0$' "$STAGE/status.txt"; then
        echo "training $name failed; see $OUT/$name.train.log" >&2
        return 1
    fi

    retry 3 vm_download 600 "$REMOTE/checkpoints/$name.nnue" "$OUT/$name.nnue" > /dev/null
    rm -f "$OUT/$name.partial.nnue"
    retry 3 vm_download 600 "$(awk '$1 == "RAW" { print $2 }' "$STAGE/status.txt")" \
        "$OUT/$name.raw.bin" > /dev/null
    if [ "$HELD" -gt 0 ]; then
        # The network is already here: a lost connection now costs only this
        # number, which `inspect loss` can recompute from the local files.
        if retry 2 job loss 600 --env "THRAWN_NAME=$name" > "$STAGE/loss.txt"; then
            grep -v '^\$ ' "$STAGE/loss.txt" | tee "$OUT/$name.loss.txt"
        else
            echo "could not score $name on the held-out files; run 'inspect loss' on them here" >&2
        fi
    fi
}

train_one "$NAME" "$BASE_ARGS" || echo "continuing without $NAME" >&2
for variant in ${VARIANTS[@]+"${VARIANTS[@]}"}; do
    train_one "${variant%%:*}" "$BASE_ARGS ${variant#*:}" || echo "continuing without ${variant%%:*}" >&2
done

echo
echo "networks are in $OUT (NAME.nnue to embed, NAME.raw.bin for 'inspect compare', NAME.loss.txt)"
if [ "$HELD" -gt 0 ]; then
    grep -H '^loss' "$OUT"/*.loss.txt 2> /dev/null | sed "s|$OUT/||; s|\.loss\.txt:| |" || true
fi
