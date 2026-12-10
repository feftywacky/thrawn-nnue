#!/bin/bash
# Tunes Thrawn's search constants (tools/spsa.py in the engine repository) on
# a Runpod CPU pod, with matches around the tuning, and brings the results
# back. This machine only starts the job and polls it.
#
#   tune.sh --pod ID --engine ~/Code/Thrawn --rev search-tune --net A.nnue --book book.epd --out DIR \
#           [--net-b B.nnue --pick-games N] [--spsa-games N] [--check-games N] \
#           [--base REV --base-net FILE --final-games N] [--workers N] \
#           [--tc-spsa 5+0.05] [--tc-match 8+0.08] [--learning-rate R] [--only A,B] [--hours H]
#
# --pod is a running CPU pod with ssh, created beforehand: the CLI cannot
# choose a CPU pod's type or size (runpod/backend.sh, pod_attach). From then
# on the pod is this script's. It is removed when the script exits, however
# it exits; it removes itself --hours (default 6) after this script attached,
# and half an hour after the job ended if nobody came for the results.
#
# The steps, in this order, each skipped at 0 games (runpod/tune_job.sh):
#   pick   --net against --net-b in the same tuning build; the better is tuned
#   spsa   --spsa-games games of SPSA over the build's tunable constants
#   check  the tuned values against the defaults
#   final  the tuned values against --base with --base-net
# --rev must be a revision with the tuning build (make TUNE=1). The values so
# far (spsa.json) are downloaded on every poll.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../colab" && pwd)
source "$HERE/common.sh"
POD_ID="" ENGINE="" REV="" NET="" NET_B="" BOOK="" OUT="" BASE="" BASE_NET=""
PICK_GAMES=0 SPSA_GAMES=20000 CHECK_GAMES=1500 FINAL_GAMES=0 WORKERS="" TC_SPSA="5+0.05" TC_MATCH="8+0.08"
LEARNING_RATE=0.002 ONLY="" HOURS=6 SESSION=thrawn-tune POLL=${POLL:-300} GPU="" GPU_WAIT=0
usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
    case "$1" in
        --pod) POD_ID=$2 ;; --engine) ENGINE=$2 ;; --rev) REV=$2 ;; --net) NET=$2 ;; --net-b) NET_B=$2 ;;
        --book) BOOK=$2 ;; --out) OUT=$2 ;; --base) BASE=$2 ;; --base-net) BASE_NET=$2 ;;
        --pick-games) PICK_GAMES=$2 ;; --spsa-games) SPSA_GAMES=$2 ;; --check-games) CHECK_GAMES=$2 ;;
        --final-games) FINAL_GAMES=$2 ;; --workers) WORKERS=$2 ;; --tc-spsa) TC_SPSA=$2 ;; --tc-match) TC_MATCH=$2 ;;
        --learning-rate) LEARNING_RATE=$2 ;; --only) ONLY=$2 ;; --hours) HOURS=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[ -n "$POD_ID" ] && [ -n "$ENGINE" ] && [ -n "$REV" ] && [ -n "$OUT" ] || usage
[ -f "$NET" ] && [ -f "$BOOK" ] || { echo "the network or the book is missing" >&2; exit 2; }
[ -z "$NET_B" ] || [ -f "$NET_B" ] || { echo "--net-b is missing" >&2; exit 2; }
[ -z "$BASE" ] || [ -f "$BASE_NET" ] || { echo "--base needs --base-net" >&2; exit 2; }
git -C "$ENGINE" cat-file -e "$REV:tools/spsa.py" 2> /dev/null || { echo "$REV has no tools/spsa.py" >&2; exit 2; }
mkdir -p "$OUT"
STAGE=$(mktemp -d)

export RUNPOD_DEADLINE_SECONDS=$(printf '%.0f' "$(echo "$HOURS * 3600" | bc -l)")
source "$HERE/../runpod/backend.sh"
POD=$POD_ID
trap 'vm_stop; rm -rf "$STAGE"' EXIT
pod_attach || exit 75

STARTED=$(date +%s)
# nproc counts the CPUs the pod may use; getconf counts the host's (192 on a 32-vCPU pod).
CPUS=$(pod_ssh 60 "nproc" < /dev/null) || exit 1
# Leaves an eighth of the CPUs to fastchess and the system.
[ -n "$WORKERS" ] || WORKERS=$(( CPUS * 7 / 8 ))
echo "pod $POD: $CPUS CPUs, $WORKERS games at a time"

git -C "$ENGINE" archive --format=tar.gz --prefix=tune/ -o "$STAGE/tune-src.tar.gz" "$REV" || exit 1
cat > "$STAGE/job.env" <<EOF
FASTCHESS=
ARCH=x86-64-avx2
WORKERS=$WORKERS
TC_MATCH=$TC_MATCH
TC_SPSA=$TC_SPSA
PICK_GAMES=$PICK_GAMES
SPSA_GAMES=$SPSA_GAMES
CHECK_GAMES=$CHECK_GAMES
FINAL_GAMES=$FINAL_GAMES
LEARNING_RATE=$LEARNING_RATE
ONLY=$ONLY
POD=$POD
GRACE_SECONDS=1800
SEED=1
EOF
vm_upload 300 "$STAGE/tune-src.tar.gz" "$REMOTE/tune-src.tar.gz" || exit 1
vm_upload 300 "$NET" "$REMOTE/a.nnue" || exit 1
vm_upload 300 "$BOOK" "$REMOTE/book.epd" || exit 1
if [ -n "$NET_B" ]; then vm_upload 300 "$NET_B" "$REMOTE/b.nnue" || exit 1; fi
if [ -n "$BASE" ]; then
    git -C "$ENGINE" archive --format=tar.gz --prefix=base/ -o "$STAGE/base-src.tar.gz" "$BASE" || exit 1
    vm_upload 300 "$STAGE/base-src.tar.gz" "$REMOTE/base-src.tar.gz" || exit 1
    vm_upload 600 "$BASE_NET" "$REMOTE/base.nnue" || exit 1
fi
vm_upload 120 "$STAGE/job.env" "$REMOTE/job.env" || exit 1
vm_upload 120 "$HERE/../runpod/tune_job.sh" "$REMOTE/tune_job.sh" || exit 1

# The job runs detached on the pod, so a lost connection here costs a poll.
pod_ssh 120 "cd $REMOTE && test -s tune_job.sh && test -s job.env && (setsid nohup bash tune_job.sh > job.out 2>&1 < /dev/null &); sleep 1; echo started" \
    < /dev/null || exit 1

report() {
    pod_ssh 60 "cd $REMOTE; tail -n 1 status.log 2> /dev/null; grep -a '^batch' spsa.log 2> /dev/null | tail -n 1; \
        newest=\$(ls -t probe.log pick.log check.log final.log 2> /dev/null | head -n 1); \
        if [ -n \"\$newest\" ]; then grep -a '^Games:' \"\$newest\" | tail -n 1 | sed \"s/^/\$newest /\"; fi; \
        if [ -e EXIT ]; then echo \"EXIT \$(cat EXIT)\"; fi" < /dev/null
}

FAILED=0 CODE=""
while :; do
    sleep "$POLL"
    if ! report > "$STAGE/status.txt" 2> /dev/null; then
        FAILED=$(( FAILED + 1 ))
        echo "$(date '+%H:%M') could not reach the pod ($FAILED in a row)"
        [ "$FAILED" -lt 6 ] || { echo "giving the pod up for lost"; exit 1; }
        continue
    fi
    FAILED=0
    echo "$(date '+%H:%M') $(grep -v '^EXIT' "$STAGE/status.txt" | tr '\n' '|' | cut -c 1-330)"
    vm_download 60 "$REMOTE/spsa.json" "$OUT/spsa.json" 2> /dev/null || true
    CODE=$(awk '$1 == "EXIT" { print $2 }' "$STAGE/status.txt")
    [ -z "$CODE" ] || break
done

for file in status.log setup.log job.out spsa.log spsa.json chosen.txt probe.log probe.pgn pick.log check.log final.log pick.pgn check.pgn final.pgn; do
    vm_download 300 "$REMOTE/$file" "$OUT/$file" 2> /dev/null || true
done
echo "---- $OUT/status.log"
cat "$OUT/status.log" 2> /dev/null
echo "exit ${CODE:-?} after $(( ($(date +%s) - STARTED) / 60 )) minutes"
[ "$CODE" = 0 ]
