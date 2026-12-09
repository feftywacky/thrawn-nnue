#!/bin/bash
# Plays a match between two Thrawn builds on a Colab CPU VM with fastchess and
# downloads the games. Needs the `colab` CLI, signed in.
#
#   match.sh --engine ~/Code/Thrawn \
#            --new selfplay-nnue --new-net nets/thrawn-nn-3.nnue \
#            --base main --base-net ~/Code/Thrawn/nn/thrawn-nn-2.nnue \
#            --book prep/book.epd --games 200 --out matches/nn3-vs-nn2
#
# Each side is a revision of the engine repository plus the network to embed in
# it. Scores are from the point of view of "new".
#
# A free VM has two shared CPUs, so the timing is noisy and 200 games only
# resolve differences of several tens of Elo. It answers "is this network in
# the right range", not "is this patch +3": that needs a proper SPRT.
#
# The VM is released when the script exits, however it exits.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
ENGINE="" NEW="" NEW_NET="" BASE="" BASE_NET="" BOOK="" OUT=""
GAMES=200 TC="8+0.08" SESSION="thrawn-match" POLL=180

usage() {
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
    echo "options: --engine DIR --new REV --new-net FILE --base REV --base-net FILE --book FILE --out DIR"
    echo "         [--games N] [--tc BASE+INC] [--session NAME]"
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --engine) ENGINE=$2 ;;
        --new) NEW=$2 ;;
        --new-net) NEW_NET=$2 ;;
        --base) BASE=$2 ;;
        --base-net) BASE_NET=$2 ;;
        --book) BOOK=$2 ;;
        --out) OUT=$2 ;;
        --games) GAMES=$2 ;;
        --tc) TC=$2 ;;
        --session) SESSION=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[ -n "$ENGINE" ] && [ -n "$NEW" ] && [ -n "$BASE" ] && [ -n "$BOOK" ] && [ -n "$OUT" ] || usage
[ -f "$NEW_NET" ] && [ -f "$BASE_NET" ] && [ -f "$BOOK" ] || { echo "a network or the book is missing" >&2; exit 2; }

mkdir -p "$OUT"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
git -C "$ENGINE" archive --format=tar.gz --prefix=new/ -o "$STAGE/new-src.tar.gz" "$NEW"
git -C "$ENGINE" archive --format=tar.gz --prefix=base/ -o "$STAGE/base-src.tar.gz" "$BASE"

job() {  # job <action> <seconds without output allowed>
    colab_call $(( $2 + 60 )) exec -s "$SESSION" --timeout "$2" --env "THRAWN_ACTION=$1" \
        --env "THRAWN_GAMES=$GAMES" --env "THRAWN_TC=$TC" -f "$HERE/match_job.py"
}

colab_call 600 new -s "$SESSION"
trap 'colab_call 120 stop -s "$SESSION" || true; rm -rf "$STAGE"' EXIT

colab_call 900 upload -s "$SESSION" "$STAGE/new-src.tar.gz" /content/new-src.tar.gz
colab_call 900 upload -s "$SESSION" "$STAGE/base-src.tar.gz" /content/base-src.tar.gz
colab_call 1800 upload -s "$SESSION" "$NEW_NET" /content/new.nnue
colab_call 1800 upload -s "$SESSION" "$BASE_NET" /content/base.nnue
colab_call 900 upload -s "$SESSION" "$BOOK" /content/book.epd

job setup 1200
job start 120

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
    cat "$STAGE/status.txt"
    if grep -q '^DONE ' "$STAGE/status.txt"; then break; fi
done

cp "$STAGE/status.txt" "$OUT/result.txt"
retry 2 colab_call 600 download -s "$SESSION" /content/match.pgn "$OUT/match.pgn" || true
retry 2 colab_call 600 download -s "$SESSION" /content/match.log "$OUT/match.log" || true
echo "result: $OUT/result.txt"
