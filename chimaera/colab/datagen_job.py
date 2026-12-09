"""Data generation on a Colab VM. Runs inside the VM's kernel; `datagen.sh` sends it.

THRAWN_ACTION selects what one invocation does:

  setup   unpack /content/thrawn-src.tar.gz, build the engine around
          /content/net.nnue, and start one worker per CPU
  status  print "CHUNK <file> <bytes>" for every finished output file, then a
          summary line per worker
  stop    ask the workers to finish their current chunk and wait for them

Workers never run inside this kernel: they are detached shell loops, so they
keep going between `colab exec` calls. Each writes fixed-length chunks to
/content/work and moves a chunk to /content/data only when it is complete, so
everything in /content/data is safe to download at any time and a lost VM costs
at most one chunk per worker.

Optional inputs: /content/book.epd (opening positions for part of the games)
and /content/games.txt (existing games to rescore before self-play starts; see
scripts/pgn_to_games.py).

With THRAWN_WALKS above zero every self-play chunk NAME.vf comes with
NAME.walk.vf: positions a few random moves off the games, labelled with the
network's static evaluation (the engine's `walks` option). With
THRAWN_TREE_RATE above zero it comes with NAME.tree.vf: every so-many-th
position the searches evaluated, with that evaluation (`treerate`). With
THRAWN_PV_EVERY above zero it comes with NAME.pv.vf: the principal variation
of every so-many-th search, each position with its static evaluation
(`pvevery`).

A student is a second engine, built from /content/student-src.tar.gz around
/content/student.nnue when both are there. With THRAWN_STUDENT_EVERY = N every
N'th chunk of a worker is played by the student instead, and what is kept of it
is NAME.dagger.vf: the student's games, the positions its searches evaluated
(every THRAWN_STUDENT_RATE'th) and its principal variations, all relabelled
with the first engine's static evaluation. That is where a new network is
taught about the positions its own mistakes lead it into.

For a dry run off Colab, THRAWN_ROOT replaces /content, THRAWN_ARCH the
detected build target and THRAWN_WORKERS the worker count.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(os.environ.get("THRAWN_ROOT", "/content"))
SOURCE = ROOT / "thrawn"
ENGINE = ROOT / "bin" / "thrawn"
WORK = ROOT / "work"
DATA = ROOT / "data"
LOGS = ROOT / "logs"
RESCORE = ROOT / "rescore"
STOP = ROOT / "STOP"
WORKER = ROOT / "worker.sh"

# Games per rescoring job: small enough that a lost VM loses little.
RESCORE_GAMES_PER_PART = 100

WORKER_SCRIPT = r"""#!/bin/bash
# One datagen worker. The engine runs at the lowest priority so the VM's
# notebook server, which the driver talks to, always gets the CPU it needs.
# Rescoring jobs are claimed first (a rename is atomic, so
# two workers never take the same one); after that it is self-play in chunks.
ROOT=$1
worker=$2
chunk=0
while [ ! -e "$ROOT/STOP" ]; do
    job=""
    for part in "$ROOT"/rescore/*.txt; do
        [ -e "$part" ] || continue
        if mv "$part" "$part.w$worker" 2>/dev/null; then
            job="$part.w$worker"
            break
        fi
    done

    if [ -n "$job" ]; then
        name="$THRAWN_TAG-rescore-$(basename "$job" | cut -d. -f1)"
        nice -n 19 "$ROOT/bin/thrawn" datagen rescore in "$job" out "$ROOT/work/$name.vf" \
            nodes "$THRAWN_NODES" hash 16 > "$ROOT/logs/$name.log" 2>&1 \
            && mv "$ROOT/work/$name.vf" "$ROOT/data/$name.vf" \
            && rm -f "$job"
    else
        chunk=$((chunk + 1))
        name=$(printf '%s-w%02d-%04d' "$THRAWN_TAG" "$worker" "$chunk")
        seed=$((THRAWN_SEED + worker * 1000003 + chunk))
        if [ "${THRAWN_STUDENT_EVERY:-0}" -gt 0 ] && [ $((chunk % THRAWN_STUDENT_EVERY)) -eq 0 ] \
            && [ -x "$ROOT/bin/student" ]; then
            nice -n 19 "$ROOT/bin/student" datagen selfplay out "$ROOT/work/$name.student.vf" \
                treeout "$ROOT/work/$name.student-tree.vf" treerate "$THRAWN_STUDENT_RATE" \
                pvout "$ROOT/work/$name.student-pv.vf" pvevery 1 \
                seconds "$THRAWN_CHUNK_SECONDS" nodes "$THRAWN_NODES" seed "$seed" hash 16 \
                $THRAWN_BOOK_ARGS > "$ROOT/logs/$name.log" 2>&1 \
                && nice -n 19 "$ROOT/bin/thrawn" datagen relabel in "$ROOT/work/$name.student.vf" \
                    out "$ROOT/work/$name.dagger.vf" >> "$ROOT/logs/$name.log" 2>&1 \
                && nice -n 19 "$ROOT/bin/thrawn" datagen relabel in "$ROOT/work/$name.student-tree.vf" \
                    out "$ROOT/work/$name.dagger.vf" >> "$ROOT/logs/$name.log" 2>&1 \
                && nice -n 19 "$ROOT/bin/thrawn" datagen relabel in "$ROOT/work/$name.student-pv.vf" \
                    out "$ROOT/work/$name.dagger.vf" >> "$ROOT/logs/$name.log" 2>&1 \
                && mv "$ROOT/work/$name.dagger.vf" "$ROOT/data/$name.dagger.vf" \
                || sleep 5
            rm -f "$ROOT/work/$name.student.vf" "$ROOT/work/$name.student-tree.vf" \
                "$ROOT/work/$name.student-pv.vf" "$ROOT/work/$name.dagger.vf"
            continue
        fi
        walk_args=""
        if [ "${THRAWN_WALKS:-0}" -gt 0 ]; then
            walk_args="walkout $ROOT/work/$name.walk.vf walks $THRAWN_WALKS walklen $THRAWN_WALK_LENGTH"
        fi
        if [ "${THRAWN_TREE_RATE:-0}" -gt 0 ]; then
            walk_args="$walk_args treeout $ROOT/work/$name.tree.vf treerate $THRAWN_TREE_RATE"
        fi
        if [ "${THRAWN_PV_EVERY:-0}" -gt 0 ]; then
            walk_args="$walk_args pvout $ROOT/work/$name.pv.vf pvevery $THRAWN_PV_EVERY"
        fi
        nice -n 19 "$ROOT/bin/thrawn" datagen selfplay out "$ROOT/work/$name.vf" \
            seconds "$THRAWN_CHUNK_SECONDS" nodes "$THRAWN_NODES" seed "$seed" hash 16 \
            $THRAWN_BOOK_ARGS $walk_args > "$ROOT/logs/$name.log" 2>&1 \
            && { [ ! -e "$ROOT/work/$name.walk.vf" ] || mv "$ROOT/work/$name.walk.vf" "$ROOT/data/$name.walk.vf"; } \
            && { [ ! -e "$ROOT/work/$name.tree.vf" ] || mv "$ROOT/work/$name.tree.vf" "$ROOT/data/$name.tree.vf"; } \
            && { [ ! -e "$ROOT/work/$name.pv.vf" ] || mv "$ROOT/work/$name.pv.vf" "$ROOT/data/$name.pv.vf"; } \
            && mv "$ROOT/work/$name.vf" "$ROOT/data/$name.vf" \
            || sleep 5
    fi
done
"""


def setting(name, default):
    return os.environ.get(name, default)


def cpu_arch():
    if "THRAWN_ARCH" in os.environ:
        return os.environ["THRAWN_ARCH"]
    flags = set()
    with open("/proc/cpuinfo") as cpuinfo:
        for line in cpuinfo:
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
    if {"avx512f", "avx512bw", "avx512dq", "avx512_vnni"} <= flags:
        return "x86-64-avx512"
    if {"avx2", "bmi2"} <= flags:
        return "x86-64-avx2"
    sys.exit("this VM's CPU has neither AVX2 nor AVX-512 with VNNI")


def workers_alive():
    result = subprocess.run(["pgrep", "-f", str(WORKER)], capture_output=True, text=True)
    return len(result.stdout.split())


def setup():
    if workers_alive():
        sys.exit("workers are already running in this session; use the stop action first")

    for directory in (WORK, DATA, LOGS, RESCORE, ENGINE.parent):
        directory.mkdir(parents=True, exist_ok=True)
    STOP.unlink(missing_ok=True)

    if SOURCE.exists():
        shutil.rmtree(SOURCE)
    subprocess.run(["tar", "-xzf", str(ROOT / "thrawn-src.tar.gz"), "-C", str(ROOT)], check=True)

    arch = cpu_arch()
    cpus = os.cpu_count() or 1
    workers = int(setting("THRAWN_WORKERS", str(cpus)))
    print(f"building for {arch} on {cpus} CPUs", flush=True)
    build = subprocess.run(
        ["make", f"-j{cpus}", f"ARCH={arch}", f"NNUE_FILE={ROOT / 'net.nnue'}",
         "OUTPUT_NAME=thrawn", f"BUILD_DIR={ENGINE.parent}"],
        cwd=SOURCE, capture_output=True, text=True)
    if build.returncode != 0:
        print(build.stdout[-3000:])
        print(build.stderr[-3000:])
        sys.exit("engine build failed")

    # The engine must load its network: a build that fell back to the
    # hand-crafted evaluation would silently produce useless data.
    probe = subprocess.run([str(ENGINE)], input="quit\n", capture_output=True, text=True, timeout=120)
    if "Loaded embedded default NNUE" not in probe.stdout:
        print(probe.stdout[-2000:])
        sys.exit("the engine did not load its embedded network")

    student = ROOT / "student-src.tar.gz"
    if student.exists() and (ROOT / "student.nnue").exists():
        student_source = ROOT / "student"
        if student_source.exists():
            shutil.rmtree(student_source)
        subprocess.run(["tar", "-xzf", str(student), "-C", str(ROOT)], check=True)
        build = subprocess.run(
            ["make", f"-j{cpus}", f"ARCH={arch}", f"NNUE_FILE={ROOT / 'student.nnue'}",
             "OUTPUT_NAME=student", f"BUILD_DIR={ENGINE.parent}", *setting("THRAWN_STUDENT_MAKE", "").split()],
            cwd=student_source, capture_output=True, text=True)
        if build.returncode != 0:
            print(build.stdout[-3000:])
            print(build.stderr[-3000:])
            sys.exit("student engine build failed")
        probe = subprocess.run([str(ENGINE.parent / "student")], input="quit\n", capture_output=True,
                               text=True, timeout=120)
        if "Loaded embedded default NNUE" not in probe.stdout:
            print(probe.stdout[-2000:])
            sys.exit("the student engine did not load its embedded network")
        print("built the student engine", flush=True)

    games = ROOT / "games.txt"
    if games.exists():
        lines = games.read_text().splitlines()
        for start in range(0, len(lines), RESCORE_GAMES_PER_PART):
            part = RESCORE / f"{start // RESCORE_GAMES_PER_PART:04d}.txt"
            part.write_text("\n".join(lines[start:start + RESCORE_GAMES_PER_PART]) + "\n")
        games.rename(ROOT / "games.done.txt")
        print(f"queued {len(lines)} games for rescoring")

    book = ROOT / "book.epd"
    environment = dict(
        os.environ,
        THRAWN_TAG=setting("THRAWN_TAG", "gen0"),
        THRAWN_NODES=setting("THRAWN_NODES", "5000"),
        THRAWN_CHUNK_SECONDS=setting("THRAWN_CHUNK_SECONDS", "600"),
        THRAWN_SEED=setting("THRAWN_SEED", str(int(time.time()) % 1_000_000_000)),
        THRAWN_BOOK_ARGS=f"book {book}" if book.exists() else "",
        THRAWN_WALKS=setting("THRAWN_WALKS", "0"),
        THRAWN_WALK_LENGTH=setting("THRAWN_WALK_LENGTH", "4"),
        THRAWN_TREE_RATE=setting("THRAWN_TREE_RATE", "0"),
        THRAWN_PV_EVERY=setting("THRAWN_PV_EVERY", "0"),
        THRAWN_STUDENT_EVERY=setting("THRAWN_STUDENT_EVERY", "0"),
        THRAWN_STUDENT_RATE=setting("THRAWN_STUDENT_RATE", "48"),
    )
    WORKER.write_text(WORKER_SCRIPT)
    for worker in range(workers):
        subprocess.Popen(
            ["bash", str(WORKER), str(ROOT), str(worker)], env=environment, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    print(f"started {workers_alive()} workers: tag {environment['THRAWN_TAG']}, "
          f"{environment['THRAWN_NODES']} nodes, seed {environment['THRAWN_SEED']}, "
          f"book {'yes' if book.exists() else 'no'}, "
          f"walks {environment['THRAWN_WALKS']} x {environment['THRAWN_WALK_LENGTH']}, "
          f"tree rate {environment['THRAWN_TREE_RATE']}, pv every {environment['THRAWN_PV_EVERY']}, "
          f"student every {environment['THRAWN_STUDENT_EVERY']} at rate {environment['THRAWN_STUDENT_RATE']}")


def status():
    total = 0
    for path in sorted(DATA.glob("*.vf")):
        size = path.stat().st_size
        total += size
        print(f"CHUNK {path.name} {size}")
    print(f"finished chunks: {total / 1e6:.1f} MB; workers alive: {workers_alive()}; "
          f"rescoring jobs left: {len(list(RESCORE.glob('*.txt')))}")
    # The newest log of each worker ends with its latest progress report.
    for log in sorted(LOGS.glob("*.log"), key=lambda p: p.stat().st_mtime)[-(os.cpu_count() or 1):]:
        lines = log.read_text(errors="replace").strip().splitlines()
        print(f"{log.stem}: {lines[-1] if lines else '(no output yet)'}")


def stop():
    STOP.touch()
    limit = time.time() + int(setting("THRAWN_CHUNK_SECONDS", "600")) + 300
    while workers_alive() and time.time() < limit:
        print(f"waiting for {workers_alive()} workers to finish their chunk", flush=True)
        time.sleep(20)
    if workers_alive():
        subprocess.run(["pkill", "-f", str(WORKER)])
        subprocess.run(["pkill", "-f", f"{ENGINE} datagen"])
        print(f"workers did not stop in time and were killed; unfinished chunks stay in {WORK}")
    status()


ACTIONS = {"setup": setup, "status": status, "stop": stop}
action = setting("THRAWN_ACTION", "")
if action not in ACTIONS:
    sys.exit(f"THRAWN_ACTION must be one of {sorted(ACTIONS)}, got '{action}'")
ACTIONS[action]()
