"""Engine-vs-engine match on a Colab CPU VM. Runs inside the VM's kernel; `match.sh` sends it.

THRAWN_ACTION selects what one invocation does:

  setup   build fastchess and the two engines: /content/new-src.tar.gz around
          /content/new.nnue, /content/base-src.tar.gz around /content/base.nnue
  start   start the match detached; log in /content/match.log
  status  print the latest score lines, and "DONE <exit code>" once it ended

THRAWN_ROOT replaces /content for a dry run off Colab, THRAWN_ARCH the detected
build target.
"""

import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(os.environ.get("THRAWN_ROOT", "/content"))
BIN = ROOT / "bin"
FASTCHESS = ROOT / "fastchess"
LOG = ROOT / "match.log"
PGN = ROOT / "match.pgn"
EXIT_CODE = ROOT / "match.exit"
FASTCHESS_REPOSITORY = "https://github.com/Disservin/fastchess"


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


def run(command, **kwargs):
    print("$", " ".join(str(part) for part in command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        sys.exit(f"failed: {command[0]}")
    return result


def build_engine(name, arch, cpus):
    source = ROOT / name
    if source.exists():
        shutil.rmtree(source)
    run(["tar", "-xzf", str(ROOT / f"{name}-src.tar.gz"), "-C", str(ROOT)])
    run(["make", f"-j{cpus}", f"ARCH={arch}", f"NNUE_FILE={ROOT / (name + '.nnue')}",
         f"OUTPUT_NAME={name}", f"BUILD_DIR={BIN}"], cwd=source)
    probe = subprocess.run([str(BIN / name)], input="quit\n", capture_output=True, text=True, timeout=120)
    if "Loaded embedded default NNUE" not in probe.stdout:
        print(probe.stdout[-2000:])
        sys.exit(f"engine '{name}' did not load its embedded network")


def setup():
    BIN.mkdir(parents=True, exist_ok=True)
    arch = cpu_arch()
    cpus = os.cpu_count() or 1
    print(f"building for {arch} on {cpus} CPUs", flush=True)
    if not (FASTCHESS / "fastchess").exists():
        if FASTCHESS.exists():
            shutil.rmtree(FASTCHESS)
        run(["git", "clone", "--depth", "1", FASTCHESS_REPOSITORY, str(FASTCHESS)])
        run(["make", f"-j{cpus}"], cwd=FASTCHESS)
    for name in ("new", "base"):
        build_engine(name, arch, cpus)
        print(f"built {name}", flush=True)


def start():
    if LOG.exists() and not EXIT_CODE.exists():
        sys.exit("a match is already running in this session")
    EXIT_CODE.unlink(missing_ok=True)
    PGN.unlink(missing_ok=True)

    games = int(setting("THRAWN_GAMES", "200"))
    concurrency = setting("THRAWN_CONCURRENCY", str(os.cpu_count() or 1))
    arguments = [
        str(FASTCHESS / "fastchess"),
        "-engine", f"cmd={BIN / 'new'}", "name=new",
        "-engine", f"cmd={BIN / 'base'}", "name=base",
        "-each", f"tc={setting('THRAWN_TC', '8+0.08')}", "option.Hash=32", "option.Threads=1",
        "-openings", f"file={ROOT / 'book.epd'}", "format=epd", "order=random",
        "-rounds", str(games // 2), "-games", "2", "-repeat",
        "-concurrency", concurrency, "-recover", "-ratinginterval", "10",
        "-pgnout", f"file={PGN}",
    ]
    command = " ".join(f"'{argument}'" for argument in arguments)
    subprocess.Popen(
        ["bash", "-c", f"{command} > '{LOG}' 2>&1; echo $? > '{EXIT_CODE}'"],
        start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("started:", " ".join(arguments))


def status():
    if LOG.exists():
        lines = LOG.read_text(errors="replace").splitlines()
        # fastchess prints a block per rating interval; the last block is the
        # current standing.
        starts = [index for index, line in enumerate(lines) if line.startswith("Results of")]
        block = lines[starts[-1]:starts[-1] + 8] if starts else lines[-5:]
        print("\n".join(line for line in block if line.strip()))
    if EXIT_CODE.exists():
        print(f"DONE {EXIT_CODE.read_text().strip()}")


ACTIONS = {"setup": setup, "start": start, "status": status}
action = setting("THRAWN_ACTION", "")
if action not in ACTIONS:
    sys.exit(f"THRAWN_ACTION must be one of {sorted(ACTIONS)}, got '{action}'")
ACTIONS[action]()
