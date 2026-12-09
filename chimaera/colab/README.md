# Running datagen and training on Colab

Two drivers, each a local shell script that rents a VM with the `colab` CLI,
does the work there, downloads the result and releases the VM:

| script | VM | does |
|---|---|---|
| `datagen.sh` | CPU | builds Thrawn, runs one datagen worker per CPU, downloads finished chunks every ten minutes |
| `train.sh` | GPU | builds the trainer with bullet's CUDA backend, fits the eval scale, trains, downloads the `.nnue` |

`datagen_job.py` and `train_job.py` are the halves that run on the VM.

## Once

```bash
colab sessions        # first run opens the Google sign-in; must list sessions without prompting
```

## A generation

```bash
cd thrawn-nnue/chimaera

# Optional inputs from existing games: a rescoring list and an opening book.
python3 scripts/pgn_to_games.py prep/ ~/games/*.pgn          # writes prep/games.txt, prep/book.epd

# 1. Data. --rev and --net must be a matching pair (see below).
colab/datagen.sh --engine ~/Code/Thrawn --rev 88cde4d --net ~/Code/Thrawn/nn/thrawn-nn-2.nnue \
    --out data/gen0 --tag gen0 --hours 6 --games prep/games.txt --book prep/book.epd

# 2. Network.
colab/train.sh --data data/gen0 --name thrawn-nn-3 --out nets

# 3. Check and embed.
./target/release/inspect compare nets/thrawn-nn-3.raw.bin nets/thrawn-nn-3.nnue data/gen0/<any>.vf
make -C ~/Code/Thrawn NNUE_FILE=$PWD/nets/thrawn-nn-3.nnue
```

Which engine revision generates the data:

- **Generation 0** has no Chimaera network yet, so it uses the last revision
  with the previous evaluation, `88cde4d` on the `selfplay-nnue` branch (datagen
  added, old NNUE untouched), with `thrawn-nn-2.nnue`.
- **Later generations** use the current revision with the network the previous
  generation produced. Give each generation its own `--tag` and `--out`.

`datagen.sh` can be run again at any time to add to a dataset: seeds come from
the clock, so chunks never repeat, and file names carry the tag, worker and
chunk number.

## What to expect on the free tier

These are estimates until the first run prints real numbers (`datagen.sh`
prints each worker's positions per second every ten minutes).

- A free CPU VM has 2 vCPUs. At the default 5000 soft nodes per move that is
  on the order of 100–150 positions per second in total: roughly half a million
  positions per hour, a few million per session.
- A network of this size wants on the order of 10⁸ positions to reach the
  strength of the one it replaces. Free-tier CPU time gets a first working
  network and proves the loop; it does not get there. Options, cheapest first:
  lower `--nodes` (more, shallower positions), several sessions over several
  days, or one large spot instance for a day (datagen is one process per core
  and needs nothing but the binary and a seed, so 64–96 cores scale linearly).
- GPU runtimes are not always granted on the free tier. `train.sh` stops with
  the CLI's error if the VM cannot be created; nothing is lost, run it again
  later.
- Training itself is short at these data sizes: `train.sh` picks about twelve
  passes over the usable positions (`--epochs`), which is minutes on a T4.

## Dry runs without Colab

Both job scripts take `THRAWN_ROOT` in place of `/content`, so their logic can
be exercised on any machine:

```bash
T=$(mktemp -d)
git -C ~/Code/Thrawn archive --format=tar.gz --prefix=thrawn/ -o $T/thrawn-src.tar.gz HEAD
cp nets/thrawn-nn-3.nnue $T/net.nnue
export THRAWN_ROOT=$T THRAWN_ARCH=native THRAWN_WORKERS=2 THRAWN_CHUNK_SECONDS=10
THRAWN_ACTION=setup  python3 colab/datagen_job.py
THRAWN_ACTION=status python3 colab/datagen_job.py
THRAWN_ACTION=stop   python3 colab/datagen_job.py
```
