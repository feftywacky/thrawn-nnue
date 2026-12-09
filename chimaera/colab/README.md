# Running datagen and training on Colab

Three drivers, each a local shell script that rents a VM with the `colab` CLI,
does the work there, downloads the result and releases the VM:

| script | VM | does |
|---|---|---|
| `datagen.sh` | CPU | builds Thrawn, runs one datagen worker per CPU, downloads finished chunks every ten minutes |
| `train.sh` | GPU | builds the trainer with bullet's CUDA backend, fits the eval scale, trains, downloads the `.nnue` |
| `match.sh` | CPU | builds two engine revisions and fastchess, plays a match, downloads the score and the games |

The `*_job.py` files are the halves that run on the VM. The drivers only sleep
and make short CLI calls, but the machine running them has to stay awake: data
exists on the VM until a poll downloads it. Every CLI call has a deadline and
polls are retried, because the CLI can hang when a connection drops.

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

# 4. A rough strength check against the previous network.
colab/match.sh --engine ~/Code/Thrawn --new selfplay-nnue --new-net nets/thrawn-nn-3.nnue \
    --base main --base-net ~/Code/Thrawn/nn/thrawn-nn-2.nnue \
    --book prep/book.epd --games 200 --out matches/nn3-vs-nn2
```

`train.sh` keeps every 20th data file away from training and prints each
network's loss on those files. To compare settings, train several networks in
one session and read that number:

```bash
colab/train.sh --data data/gen0 --name e12 --out nets/sweep \
    --variant "e6:--superbatches 3" --variant "wdl5:--wdl 0.5"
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

Measured in December 2026:

- **CPU VM**: 2 vCPUs (AMD EPYC 7B12, AVX2, no AVX-512). The engine searches
  about 270 thousand nodes per second per worker there, a sixth of an Apple M3
  core. A position costs roughly twice its soft node limit, so:

  | `--nodes` | positions per second (both workers) | per hour |
  |---|---|---|
  | 5000 | 50 | 180 thousand |
  | 2000 | about 125 | about 450 thousand |

- **Two CPU sessions and one GPU session** could run at the same time.
- **GPU VM**: a T4 trains this network at 830 thousand positions per second, so
  twelve passes over 100 million positions is under half an hour. Building the
  trainer (Rust toolchain, bullet with CUDA) takes about five minutes.
  `train.sh` stops with the CLI's error if no GPU is granted; nothing is lost,
  run it again later.

Data is the constraint, not training. A network of this size wants on the
order of 10⁸ positions; a free session yields a few million a day. Free-tier
time gets a first working network and proves the loop. Beyond that, datagen is
one process per core and needs nothing but the binary and a seed, so a rented
64-core machine does in an hour what a free VM does in a week.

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
