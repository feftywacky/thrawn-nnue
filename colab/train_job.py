"""Chimaera training on a Colab GPU VM. Runs inside the VM's kernel; `train.sh` sends it.

THRAWN_ACTION selects what one invocation does:

  setup   install the Rust toolchain, unpack /content/chimaera-src.tar.gz,
          /content/data-part-*.tar.gz and /content/holdout.tar, and build the
          trainer with bullet's CUDA backend
  fit     print dataset statistics and the fitted eval scale for /content/data/*.vf
          ("SCALE <K>" and "KEPT <positions>"); with THRAWN_SCALE set, that
          scale is taken as given and the fit is skipped. If the driver has
          also uploaded /content/kept-upload.json (positions per file name,
          counted where it runs), nothing is read here at all
  train   start `train` detached for the network THRAWN_NAME, with
          THRAWN_TRAIN_ARGS appended; log in /content/train.log. THRAWN_DATA_ONLY
          and THRAWN_DATA_SKIP (regular expressions, searched in the file
          names) restrict the run to part of the files
  status  print the tail of the log, "CHECKPOINT <path>" for the quantised
          network of THRAWN_NAME's newest checkpoint if there is one, and once
          training ended "DONE <exit code>" and "RAW <path>", the float weights
          of the last checkpoint
  loss    print THRAWN_NAME's loss on /content/holdout/*.vf, data it never saw

Training runs detached so it survives between `colab exec` calls.

For a dry run off Colab, THRAWN_ROOT replaces /content.
"""

import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(os.environ.get("THRAWN_ROOT", "/content"))
CRATE = ROOT / "chimaera"
DATA = ROOT / "data"
HOLDOUT = ROOT / "holdout"
CHECKPOINTS = ROOT / "checkpoints"
LOG = ROOT / "train.log"
EXIT_CODE = ROOT / "train.exit"
KEPT_PER_FILE = ROOT / "kept.json"
UPLOADED_COUNTS = ROOT / "kept-upload.json"
# Files of positions off the games, written next to a chunk by datagen.
EXTRA_FILES = r"[.](walk|tree|pv|dagger)[.]vf$"
# Result weight of the held-out loss: fixed, whatever --wdl a network was
# trained with, so that the losses of different networks compare.
HOLDOUT_WDL = "0.3"
CARGO_BIN = pathlib.Path.home() / ".cargo" / "bin"
CUDA = pathlib.Path("/usr/local/cuda")


def setting(name, default):
    return os.environ.get(name, default)


def tool_environment():
    environment = dict(os.environ, PATH=f"{CARGO_BIN}:{os.environ['PATH']}", CUDA_PATH=str(CUDA))
    # A CUDA image names these directories in its own environment, which an
    # ssh session into the container does not inherit. The stubs directory
    # holds the libcuda.so the linker wants (the driver ships libcuda.so.1
    # only); it is for linking alone, never for running.
    def extended(name, directories):
        present = [str(path) for path in directories if path.exists()]
        return os.pathsep.join(filter(None, [environment.get(name, ""), *present]))
    environment["LIBRARY_PATH"] = extended("LIBRARY_PATH", [CUDA / "lib64" / "stubs", CUDA / "lib64"])
    environment["LD_LIBRARY_PATH"] = extended("LD_LIBRARY_PATH", [CUDA / "lib64"])
    return environment


def data_files(only="", skip=""):
    files = sorted(str(path) for path in DATA.glob("[!.]*.vf"))
    if only:
        files = [path for path in files if re.search(only, os.path.basename(path))]
    if skip:
        files = [path for path in files if not re.search(skip, os.path.basename(path))]
    if not files:
        sys.exit(f"no .vf files in {DATA}" + (" match the selection" if only or skip else ""))
    return files


def run(command, **kwargs):
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, env=tool_environment(), **kwargs)


def setup():
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True)
    except FileNotFoundError:
        gpu = None
    if gpu is None or gpu.returncode != 0:
        sys.exit("no NVIDIA GPU on this VM: bullet has no CPU backend, so training needs one")
    print("GPU:", gpu.stdout.strip())
    if not (CUDA / "lib64").exists():
        sys.exit(f"CUDA toolkit not found at {CUDA}")

    if not (CARGO_BIN / "cargo").exists():
        installer = ROOT / "rustup-init.sh"
        run(["curl", "--proto", "=https", "--tlsv1.2", "-sSf", "https://sh.rustup.rs", "-o", str(installer)], check=True)
        run(["sh", str(installer), "-y", "--profile", "minimal"], check=True)

    if CRATE.exists():
        shutil.rmtree(CRATE)
    run(["tar", "-xzf", str(ROOT / "chimaera-src.tar.gz"), "-C", str(ROOT)], check=True)
    # The data parts are gzip'ed; tar recognises that by itself.
    archives = [(path, DATA) for path in sorted(ROOT.glob("data-part-*.tar*"))]
    archives.append((ROOT / "holdout.tar", HOLDOUT))
    for archive, directory in archives:
        if archive.exists():
            directory.mkdir(exist_ok=True)
            run(["tar", "-xf", str(archive), "-C", str(directory)], check=True)
            archive.unlink()
    # Cargo reports each crate as it compiles, which keeps this call from
    # looking stalled.
    build = run(["cargo", "build", "--release", "--features", "cuda"], cwd=CRATE)
    if build.returncode != 0:
        sys.exit("trainer build failed")
    print("trainer built")


def fit():
    given = setting("THRAWN_SCALE", "")
    if given and UPLOADED_COUNTS.exists():
        counts = json.loads(UPLOADED_COUNTS.read_text())
        files = data_files()
        if all(os.path.basename(path) in counts for path in files):
            per_file = {path: counts[os.path.basename(path)] for path in files}
            KEPT_PER_FILE.write_text(json.dumps(per_file))
            print(f"position counts for {len(files)} files came with the upload")
            print(f"KEPT {sum(per_file.values())}")
            print(f"SCALE {given}")
            return
        print("the uploaded position counts do not cover the files here; counting")

    inspect = str(CRATE / "target" / "release" / "inspect")
    print("$", inspect, "stats", f"<{len(data_files())} files>", flush=True)
    stats = subprocess.run([inspect, "stats", *data_files()], env=tool_environment(),
                           capture_output=True, text=True, check=True).stdout
    # "FILE <kept> <path>" lines: what `train` needs to size a run on part of the files.
    per_file = {}
    for line in stats.splitlines():
        if line.startswith("FILE "):
            _, kept, path = line.split(" ", 2)
            per_file[path] = int(kept)
    KEPT_PER_FILE.write_text(json.dumps(per_file))

    # Walks, tree samples, PV lines and student chunks repeat positions of the
    # games by design. The check for games generated twice is about the game
    # files, so their repeats are counted separately and reported in place of
    # the figure for everything.
    games = [path for path in data_files() if not re.search(EXTRA_FILES, os.path.basename(path))]
    if 0 < len(games) < len(data_files()):
        print("$", inspect, "stats", f"<{len(games)} game files>", flush=True)
        of_games = subprocess.run([inspect, "stats", *games], env=tool_environment(),
                                  capture_output=True, text=True, check=True).stdout
        repeats = [line for line in of_games.splitlines() if line.startswith("repeated")]
        everything = [line for line in stats.splitlines() if line.startswith("repeated")]
        stats = "\n".join(line for line in stats.splitlines() if not line.startswith("repeated"))
        stats += "\n" + "\n".join(repeats)
        stats += "\nthe two lines above are for the game files; with the walk, tree, PV and student files:"
        stats += "".join("\n  all files: " + line for line in everything)
    print("\n".join(line for line in stats.splitlines() if not line.startswith("FILE ")))

    kept = re.search(r"kept by filter\s+(\d+)", stats)
    if not kept:
        sys.exit("could not read the statistics above")
    if given:
        fitted = given
    else:
        print("$", inspect, "fit-scale", f"<{len(data_files())} files>", flush=True)
        scale = subprocess.run([inspect, "fit-scale", *data_files()], env=tool_environment(),
                               capture_output=True, text=True, check=True).stdout
        print(scale)
        match = re.search(r"scale K\s+([0-9.]+)", scale)
        if not match:
            sys.exit("could not read the fitted scale above")
        fitted = match.group(1)
    print(f"KEPT {kept.group(1)}")
    print(f"SCALE {fitted}")


def train():
    if LOG.exists() and not EXIT_CODE.exists():
        sys.exit("a training run is already in progress in this session")

    trainer = CRATE / "target" / "release" / "train"
    files = data_files(setting("THRAWN_DATA_ONLY", ""), setting("THRAWN_DATA_SKIP", ""))
    # The loader reads the files in the order given and shuffles within a
    # window (16.8 million positions with the default --buffer-mb). Sorted by
    # name, a large dataset arrives one generation run and one kind of file
    # after another; in a fixed random order every window holds a mixture.
    all_files = len(data_files())
    random.Random(20261209).shuffle(files)
    arguments = [str(trainer), "--data", ",".join(files), "--out", str(CHECKPOINTS),
                 "--name", setting("THRAWN_NAME", "net"), *setting("THRAWN_TRAIN_ARGS", "").split()]
    if len(files) != all_files:
        # An epoch is a pass over the files this run trains on, not over all of them.
        per_file = json.loads(KEPT_PER_FILE.read_text()) if KEPT_PER_FILE.exists() else {}
        if not all(path in per_file for path in files):
            sys.exit("no position counts for the selected files: run the fit action first")
        kept = sum(per_file[path] for path in files)
        arguments += ["--positions", str(kept)]
        print(f"selected {len(files)} of {all_files} files, {kept} positions")
    # The shell wrapper records the exit code, which is how `status` knows the
    # run is over and whether it worked.
    command = " ".join(f"'{argument}'" for argument in arguments)
    EXIT_CODE.unlink(missing_ok=True)
    subprocess.Popen(
        ["bash", "-c", f"{command} > '{LOG}' 2>&1; echo $? > '{EXIT_CODE}'"],
        env=tool_environment(), start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    listed = [argument if index != 2 else f"<{len(files)} files>" for index, argument in enumerate(arguments)]
    print("started:", " ".join(listed))


def status():
    if LOG.exists():
        # bullet redraws its progress line with carriage returns.
        lines = LOG.read_text(errors="replace").replace("\r", "\n").splitlines()
        plain = [re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line) for line in lines if line.strip()]
        print("\n".join(plain[-6:]))
    name = setting("THRAWN_NAME", "net")
    saved = [path for path in CHECKPOINTS.glob(f"{name}-*") if path.name[len(name) + 1:].isdigit()]
    last = max(saved, key=lambda path: int(path.name[len(name) + 1:])) if saved else None
    if last:
        # A checkpoint is a loadable network. The driver fetches each as it
        # appears, so a session that is taken away leaves more than nothing.
        # One still being written is left for the next poll.
        quantised = last / "quantised.bin"
        if quantised.exists() and time.time() - quantised.stat().st_mtime > 10:
            print(f"CHECKPOINT {quantised}")
    if EXIT_CODE.exists():
        print(f"DONE {EXIT_CODE.read_text().strip()}")
        if last:
            print(f"WEIGHTS {last}/optimiser_state/weights.bin")


def loss():
    files = sorted(str(path) for path in HOLDOUT.glob("[!.]*.vf"))
    if not files:
        sys.exit(f"no .vf files in {HOLDOUT}")
    network = CHECKPOINTS / f"{setting('THRAWN_NAME', 'net')}.nnue"
    result = run([str(CRATE / "target" / "release" / "inspect"), "loss", str(network), HOLDOUT_WDL, *files],
                 capture_output=True, text=True, check=True)
    print(result.stdout)


ACTIONS = {"setup": setup, "fit": fit, "train": train, "status": status, "loss": loss}
action = setting("THRAWN_ACTION", "")
if action not in ACTIONS:
    sys.exit(f"THRAWN_ACTION must be one of {sorted(ACTIONS)}, got '{action}'")
ACTIONS[action]()
