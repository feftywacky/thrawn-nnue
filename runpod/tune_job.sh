#!/bin/bash
# The machine's side of runpod/tune.sh: builds fastchess and the engines, then
# runs the steps tune.sh asked for, one after another. Settings come from
# job.env beside this script, and everything is written beside it.
#
#   probe   the build against itself, every worker busy: stops if games are
#           lost on the clock
#   pick    tune-a against tune-b, two networks in the same tuning build; the
#           one that scores better is the one tuned (PICK_GAMES, 0 skips)
#   spsa    tools/spsa.py on the chosen build (SPSA_GAMES, 0 skips)
#   check   the tuned values against the defaults, same build (CHECK_GAMES)
#   final   the tuned values against the base engine (FINAL_GAMES)
#
# status.log gets a line per event, EXIT the exit code once it is over.
# A dry run off the pod: put the inputs and a job.env in a directory, set
# FASTCHESS to a built fastchess and ARCH to nothing, and run this there.
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT" || exit 1
source ./job.env
rm -f EXIT

say() { echo "$(date '+%H:%M') $*" >> status.log; }

# Once it is over the launcher fetches the results and removes the pod. If the
# launcher is gone (a laptop asleep), the pod removes itself GRACE_SECONDS
# later instead of idling until its deadline.
finish() {
    echo "$1" > EXIT
    if [ -n "${POD:-}" ] && [ "${GRACE_SECONDS:-0}" -gt 0 ]; then
        (
            source /etc/rp_environment 2> /dev/null
            [ -n "${RUNPOD_API_KEY:-}" ] || export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')
            sleep "$GRACE_SECONDS"
            runpodctl pod remove "$POD" || runpodctl remove pod "$POD"
        ) > /dev/null 2>&1 < /dev/null &
    fi
    exit "$1"
}
die() { say "FAILED: $*"; finish 1; }

CPUS=$(nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
for tool in g++ make git python3; do
    command -v "$tool" > /dev/null && continue
    { apt-get update -qq && apt-get install -y -qq g++ make git python3; } >> setup.log 2>&1 || die "could not install $tool"
    break
done
if [ ! -x "${FASTCHESS:-}" ]; then
    rm -rf fastchess-src
    { git clone --depth 1 https://github.com/Disservin/fastchess fastchess-src && make -C fastchess-src -j"$CPUS"; } >> setup.log 2>&1 \
        || die "fastchess did not build"
    FASTCHESS=$ROOT/fastchess-src/fastchess
fi

build() {  # build <name> <source tarball> <network> [make arguments]
    local name=$1 source=$2 net=$3
    shift 3
    rm -rf "src-$name"
    mkdir "src-$name" && tar -xzf "$source" -C "src-$name" --strip-components=1 || die "could not unpack $source"
    make -C "src-$name" -j"$CPUS" ${ARCH:+ARCH=$ARCH} NNUE_FILE="$ROOT/$net" OUTPUT_NAME="$name" BUILD_DIR="$ROOT/bin" "$@" >> setup.log 2>&1 \
        || die "$name did not build"
    echo quit | "bin/$name" | grep -q "Loaded embedded default NNUE" || die "$name did not load its network"
    say "built $name: bench $(printf 'bench\nquit\n' | "bin/$name" 2>&1 | grep -a ' nodes ' | tail -n 1)"
}

build tune-a tune-src.tar.gz a.nnue TUNE=1
[ ! -f b.nnue ] || build tune-b tune-src.tar.gz b.nnue TUNE=1
[ ! -f base.nnue ] || build base base-src.tar.gz base.nnue
say "$CPUS CPUs, $WORKERS games at a time"

match() {  # match <name> <games> <time control> <fastchess engine arguments...>
    local name=$1 games=$2 tc=$3
    shift 3
    say "$name: $games games at $tc"
    "$FASTCHESS" "$@" -each tc="$tc" option.Hash=32 option.Threads=1 \
        -openings file="$ROOT/book.epd" format=epd order=random -srand "${SEED:-1}" \
        -rounds $(( games / 2 )) -games 2 -repeat -concurrency "$WORKERS" -recover -ratinginterval 50 \
        -pgnout file="$ROOT/$name.pgn" > "$name.log" 2>&1 || die "$name: fastchess failed"
    grep -aq '^Games:' "$name.log" || die "$name: no result"
    say "$name: $(grep -a '^Elo:' "$name.log" | tail -n 1) | $(grep -a '^Games:' "$name.log" | tail -n 1)"
}

# Before anything is trusted to this machine: one round of the build against
# itself at the tuning's time control, every worker busy. Games lost on the
# clock or to a crash mean the machine is overbooked at this many workers, and
# a tuning run on top of that would be tuning noise.
match probe $(( 2 * WORKERS )) "$TC_SPSA" -engine cmd="$ROOT/bin/tune-a" name=one -engine cmd="$ROOT/bin/tune-a" name=two
abnormal=$(grep -a '^\[Termination' probe.pgn | grep -avc '"normal"')
say "probe: $abnormal of $(( 2 * WORKERS )) games ended on the clock or abnormally"
[ "$abnormal" -le $(( WORKERS / 10 )) ] || die "too many games lost on the clock: fewer --workers or a slower time control"

CHOSEN=tune-a
if [ "$PICK_GAMES" -gt 0 ] && [ -x bin/tune-b ]; then
    match pick "$PICK_GAMES" "$TC_MATCH" -engine cmd="$ROOT/bin/tune-a" name=a -engine cmd="$ROOT/bin/tune-b" name=b
    points=$(grep -a '^Games:' pick.log | tail -n 1 | sed -n 's/.*(\([0-9.]*\) %).*/\1/p')
    if python3 -c "import sys; sys.exit(0 if float('${points:-50}') < 50 else 1)"; then CHOSEN=tune-b; fi
    say "pick: a scored ${points:-?} %, tuning $CHOSEN"
fi
echo "$CHOSEN" > chosen.txt

if [ "$SPSA_GAMES" -gt 0 ]; then
    say "spsa: $SPSA_GAMES games at $TC_SPSA on $CHOSEN"
    python3 -u src-tune-a/tools/spsa.py --engine "$ROOT/bin/$CHOSEN" --fastchess "$FASTCHESS" --book "$ROOT/book.epd" \
        --state "$ROOT/spsa.json" --games "$SPSA_GAMES" --workers "$WORKERS" --tc "$TC_SPSA" \
        --learning-rate "$LEARNING_RATE" ${ONLY:+--only "$ONLY"} >> spsa.log 2>&1 || die "spsa stopped: $(tail -n 2 spsa.log | tr '\n' ' ')"
    say "spsa: done"
fi

TUNED=()
if [ -f spsa.json ]; then
    while read -r option; do TUNED+=("$option"); done < <(python3 -c '
import json
for name, value in json.load(open("spsa.json"))["values"].items():
    print(f"option.{name}={round(value)}")')
fi

if [ "$CHECK_GAMES" -gt 0 ] && [ "${#TUNED[@]}" -gt 0 ]; then
    match check "$CHECK_GAMES" "$TC_MATCH" -engine cmd="$ROOT/bin/$CHOSEN" name=tuned "${TUNED[@]}" -engine cmd="$ROOT/bin/$CHOSEN" name=default
fi
if [ "$FINAL_GAMES" -gt 0 ] && [ -x bin/base ]; then
    match final "$FINAL_GAMES" "$TC_MATCH" -engine cmd="$ROOT/bin/$CHOSEN" name=tuned ${TUNED[@]+"${TUNED[@]}"} -engine cmd="$ROOT/bin/base" name=base
fi
say "all steps done"
finish 0
