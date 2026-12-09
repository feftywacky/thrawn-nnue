#!/bin/bash
# Makes a training directory in which shallow search scores are mixed with the
# static evaluation of the network that produced them.
#
#   blend_labels.sh --engine ./thrawn-gen0 --src data/gen0 --dest data/gen0-blend \
#       --only '^gen0n400-' [--blend 50] [--keep-list holdout.txt]
#
# A shallow search and a static evaluation err in different ways, and their
# mean is closer to a deep search than either: at 400 nodes an even mix has a
# fifth less squared error against a 5000-node score than the search score
# alone (colab/README.md has the table). At 2000 nodes mixing only hurts, so
# --only has no default: name the files it is for.
#
# Game files whose names match --only are rewritten by
# `thrawn datagen relabel ... blend P` (P% static evaluation, the rest the
# score in the file). Everything else is hard-linked as it is: files of
# positions off the games (NAME.walk.vf, .tree.vf, .pv.vf, .dagger.vf carry
# static evaluations already), files named in --keep-list (a hold-out should
# keep its search scores, or networks stop being comparable) and game files
# that do not match.
#
# --engine is a binary of the revision and network that generated the data.
# --dest must not exist and must be on the same volume as --src.
set -euo pipefail

ENGINE="" SRC="" DEST="" ONLY="" BLEND=50 KEEP=""
usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}
while [ $# -gt 0 ]; do
    case "$1" in
        --engine) ENGINE=$2 ;;
        --src) SRC=$2 ;;
        --dest) DEST=$2 ;;
        --only) ONLY=$2 ;;
        --blend) BLEND=$2 ;;
        --keep-list) KEEP=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[ -n "$ENGINE" ] && [ -n "$SRC" ] && [ -n "$DEST" ] && [ -n "$ONLY" ] || usage
[ -x "$ENGINE" ] || { echo "engine not found: $ENGINE" >&2; exit 2; }
ls "$SRC"/*.vf > /dev/null 2>&1 || { echo "no .vf files in $SRC" >&2; exit 2; }
[ ! -e "$DEST" ] || { echo "$DEST exists already" >&2; exit 2; }
if [ -n "$KEEP" ] && [ ! -f "$KEEP" ]; then echo "list not found: $KEEP" >&2; exit 2; fi

mkdir -p "$DEST"
LOG=$(mktemp)
LINKED=0 BLENDED=0
for path in "$SRC"/*.vf; do
    name=$(basename "$path")
    blend=0
    if echo "$name" | grep -q -E "$ONLY" && ! echo "$name" | grep -q -E '\.(walk|tree|pv|dagger)\.vf$'; then
        blend=1
        if [ -n "$KEEP" ] && grep -qx "$name" "$KEEP"; then blend=0; fi
    fi
    if [ "$blend" -eq 1 ]; then
        "$ENGINE" datagen relabel in "$path" out "$DEST/$name" blend "$BLEND" > "$LOG" 2>&1 \
            || { echo "relabel failed on $name:" >&2; cat "$LOG" >&2; exit 1; }
        # Relabelling changes scores and nothing else.
        [ "$(wc -c < "$path")" -eq "$(wc -c < "$DEST/$name")" ] || { echo "size changed: $name" >&2; exit 1; }
        BLENDED=$(( BLENDED + 1 ))
    else
        ln "$path" "$DEST/$name"
        LINKED=$(( LINKED + 1 ))
    fi
done
rm -f "$LOG"
echo "$DEST: $BLENDED game files at $BLEND% static evaluation, $LINKED files linked unchanged"
