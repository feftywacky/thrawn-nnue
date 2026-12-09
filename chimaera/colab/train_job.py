"""Chimaera training on a Colab GPU VM. Runs inside the VM's kernel; `train.sh` sends it.

THRAWN_ACTION selects what one invocation does:

  setup   install the Rust toolchain, unpack /content/chimaera-src.tar.gz,
          /content/data-part-*.tar and /content/holdout.tar, and build the trainer
          with bullet's CUDA backend
  fit     print dataset statistics and the fitted eval scale for /content/data/*.vf
          ("SCALE <K>" and "KEPT <positions>")
  train   start `train` detached for the network THRAWN_NAME, with
          THRAWN_TRAIN_ARGS appended; log in /content/train.log
  status  print the tail of the log, and once training ended "DONE <exit code>"
          and "RAW <path>", the float weights of THRAWN_NAME's last checkpoint
  loss    print THRAWN_NAME's loss on /content/holdout/*.vf, data it never saw

Training runs detached so it survives between `colab exec` calls.

For a dry run off Colab, THRAWN_ROOT replaces /content.
"""

import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(os.environ.get("THRAWN_ROOT", "/content"))
CRATE = ROOT / "chimaera"
DATA = ROOT / "data"
HOLDOUT = ROOT / "holdout"
CHECKPOINTS = ROOT / "checkpoints"
LOG = ROOT / "train.log"
EXIT_CODE = ROOT / "train.exit"
CARGO_BIN = pathlib.Path.home() / ".cargo" / "bin"
CUDA = pathlib.Path("/usr/local/cuda")


def setting(name, default):
    return os.environ.get(name, default)


def tool_environment():
    return dict(os.environ, PATH=f"{CARGO_BIN}:{os.environ['PATH']}", CUDA_PATH=str(CUDA))


def data_files():
    files = sorted(str(path) for path in DATA.glob("[!.]*.vf"))
    if not files:
        sys.exit(f"no .vf files in {DATA}")
    return files


def run(command, **kwargs):
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, env=tool_environment(), **kwargs)


def setup():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    if gpu.returncode != 0:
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
    archives = [(path, DATA) for path in sorted(ROOT.glob("data-part-*.tar"))]
    archives.append((ROOT / "holdout.tar", HOLDOUT))
    for archive, directory in archives:
        if archive.exists():
            directory.mkdir(exist_ok=True)
            run(["tar", "-xf", str(archive), "-C", str(directory)], check=True)
            archive.unlink()
    # Cargo reports each crate as it compiles, which keeps this call from
    # looking stalled.
    build = run(["cargo", "build", "--release", "--features", setting("THRAWN_FEATURES", "cuda")], cwd=CRATE)
    if build.returncode != 0:
        sys.exit("trainer build failed")
    print("trainer built")


def fit():
    inspect = str(CRATE / "target" / "release" / "inspect")
    stats = run([inspect, "stats", *data_files()], capture_output=True, text=True, check=True).stdout
    print(stats)
    scale = run([inspect, "fit-scale", *data_files()], capture_output=True, text=True, check=True).stdout
    print(scale)

    kept = re.search(r"kept by filter\s+(\d+)", stats)
    fitted = re.search(r"scale K\s+([0-9.]+)", scale)
    if not kept or not fitted:
        sys.exit("could not read the statistics above")
    print(f"KEPT {kept.group(1)}")
    print(f"SCALE {fitted.group(1)}")


def train():
    if LOG.exists() and not EXIT_CODE.exists():
        sys.exit("a training run is already in progress in this session")
    EXIT_CODE.unlink(missing_ok=True)

    trainer = CRATE / "target" / "release" / "train"
    arguments = [str(trainer), "--data", ",".join(data_files()), "--out", str(CHECKPOINTS),
                 "--name", setting("THRAWN_NAME", "net"), *setting("THRAWN_TRAIN_ARGS", "").split()]
    # The shell wrapper records the exit code, which is how `status` knows the
    # run is over and whether it worked.
    command = " ".join(f"'{argument}'" for argument in arguments)
    subprocess.Popen(
        ["bash", "-c", f"{command} > '{LOG}' 2>&1; echo $? > '{EXIT_CODE}'"],
        env=tool_environment(), start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("started:", " ".join(arguments))


def status():
    if LOG.exists():
        # bullet redraws its progress line with carriage returns.
        lines = LOG.read_text(errors="replace").replace("\r", "\n").splitlines()
        plain = [re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line) for line in lines if line.strip()]
        print("\n".join(plain[-int(setting("THRAWN_LOG_LINES", "6")):]))
    if EXIT_CODE.exists():
        print(f"DONE {EXIT_CODE.read_text().strip()}")
        name = setting("THRAWN_NAME", "net")
        saved = [path for path in CHECKPOINTS.glob(f"{name}-*/raw.bin") if path.parent.name[len(name) + 1:].isdigit()]
        if saved:
            last = max(saved, key=lambda path: int(path.parent.name[len(name) + 1:]))
            print(f"RAW {last}")


def loss():
    files = sorted(str(path) for path in HOLDOUT.glob("[!.]*.vf"))
    if not files:
        sys.exit(f"no .vf files in {HOLDOUT}")
    network = CHECKPOINTS / f"{setting('THRAWN_NAME', 'net')}.nnue"
    result = run([str(CRATE / "target" / "release" / "inspect"), "loss", str(network), setting("THRAWN_WDL", "0.3"), *files],
                 capture_output=True, text=True, check=True)
    print(result.stdout)


ACTIONS = {"setup": setup, "fit": fit, "train": train, "status": status, "loss": loss}
action = setting("THRAWN_ACTION", "")
if action not in ACTIONS:
    sys.exit(f"THRAWN_ACTION must be one of {sorted(ACTIONS)}, got '{action}'")
ACTIONS[action]()
