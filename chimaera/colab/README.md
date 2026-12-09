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
colab/datagen.sh --engine ~/Code/Thrawn --rev datagen-gen0 --net ~/Code/Thrawn/nn/thrawn-nn-2.nnue \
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
    --variant "e24:--epochs 24" --variant "wdl5:--wdl 0.5"
```

A variant can also train on part of the files: `--skip-data REGEX` and
`--only-data REGEX` among its options select by file name, and its epochs are
then passes over those files. With `--scale K` given there is nothing to fit,
and `train.sh` counts the positions and checks for repeats on this machine
before it rents the VM (build `inspect` first: `cargo build --release`).

Which engine revision generates the data:

- **Generation 0** has no Chimaera network yet, so it uses the previous
  evaluation: the `datagen-gen0` branch (`88cde4d`, datagen added and the old
  NNUE untouched, plus the seeding fix below), with `thrawn-nn-2.nnue`.
- **Later generations** use the current revision with the network the previous
  generation produced. Give each generation its own `--tag` and `--out`.

`datagen.sh` can be run again at any time to add to a dataset: the base seed
comes from the clock, every chunk gets its own seed, and file names carry the
tag, worker and chunk number.

**Check for repeated games.** The first generation-0 run played the same 1,569
games fourteen times over: the engine's generator turned neighbouring seeds
into the same stream one draw apart, and the workers number their seeds
consecutively (fixed in the engine, `datagen-gen0` and later). Nothing in the
logs showed it. `inspect stats` now prints how many positions repeat earlier
ones, `train.sh` refuses data where more than a tenth of the late positions do,
and `inspect dedup out.vf in.vf...` keeps one copy of each game. A held-out
file that shares games with the training files measures memory, not
generalisation, so look at the `repeated` lines before trusting a loss.

## Positions that cost no search

A search score costs hundreds of nodes; a static evaluation of the network
that labels the data costs one. While a new network is still further from that
network's static evaluation than a shallow search is (see the label table
below), positions matter more than label depth, and `thrawn datagen selfplay`
can write three kinds of extra positions next to each chunk, all labelled with
the static evaluation and all quiet (not in check, nothing to win by a capture
or promotion):

| file | option | what |
|---|---|---|
| `NAME.walk.vf` | `--walks N --walk-length L` | N walks off each game position: one random legal move, then random quiet moves, up to L positions |
| `NAME.tree.vf` | `--tree-rate R` | every R'th position the searches evaluated, with the evaluation the search computed anyway |
| `NAME.pv.vf` | `--pv-every N` | the principal variation of every N'th search, played out |

They are taken from game positions at least 15 plies in and scored within 600
cp of level. None of them changes the games: the games of a seed are
byte-identical with every option on. Each file is ordinary viriformat (a walk
or PV line is a short game starting at the game position, a tree sample a game
of one entry), so `inspect` and the trainer read them as they are, and
`train.sh --skip-data '[.](walk|tree|pv)[.]'` leaves them out.

A **student** goes one step further. `--student-rev` and `--student-net` name
a second engine, usually the newest network of the generation being trained.
Every `--student-every`'th chunk is then played by the student, and what its
searches evaluated and expected comes back as `NAME.dagger.vf`, relabelled by
the first engine (`thrawn datagen relabel`). A network's worst errors are in
positions its own search steers into, and only this puts those positions in
front of it with a trustworthy label.

## What to expect on the free tier

Measured in December 2026:

- **CPU VM**: 2 vCPUs (AMD EPYC 7B12, AVX2, no AVX-512). VMs differ by a
  factor of two: the engine searched 270 thousand nodes per second per worker
  on one and 540 thousand on another. A position costs roughly twice its soft
  node limit, so:

  | `--nodes` | positions per second (both workers) | per hour | draws |
  |---|---|---|---|
  | 5000 | 50 (slower VM) | 180 thousand | |
  | 2000 | 120 to 250 | 0.45 to 0.9 million | 45% |
  | 400 | 1,600 | 5.8 million | 21% |

  The rate grows faster than the node limit shrinks, because the last
  iteration overshoots a small limit by less. Generation 0 switched to 400
  nodes after its first networks: trained on 6,500 games they were five times
  further from the search score than the previous network's *static*
  evaluation, so the depth of the labels was not what held them back and the
  number of games was. Go back to deeper searches once a network matches the
  one that labels its data.

  Do not go below 400. Squared error against a 5000-node score (sigmoid scale
  268, 7,417 positions of 83 rescored games, hash kept between moves as in
  datagen):

  | label | error | mean difference when the 5000-node score is under 300 cp | depth the search reaches |
  |---|---|---|---|
  | static evaluation | 0.0043 | 49 cp | none |
  | 100 nodes | 0.0114 | 78 cp | |
  | 200 nodes | 0.0057 | 52 cp | |
  | 400 nodes | 0.0033 | 39 cp | 6 (5 to 7) |
  | 2000 nodes | 0.0010 | 21 cp | 9 (8 to 10) |
  | 5000 nodes | (the reference) | | 10 (9 to 14) |

  The depths are the median and the 10th to 90th percentile of the last
  completed iteration over 16,316, 1,539 and 817 searches of self-play with
  the workers' options (16 MB hash, kept between the moves of a game). The
  node limit is soft, so a search ends with the iteration that passes it.

  A search of one or two hundred nodes is a worse label than no search at
  all: it picks, among noisy evaluations, the ones that flatter the side to
  move. At 400 nodes a search label is only a little better than the static
  evaluation, which is why the positions of the previous section are worth
  having.

  The two err in different ways, so their mean beats both. Error of
  `w * search + (1 - w) * static` against the same 5000-node score:

  | search label | w = 0 | 0.25 | 0.5 | 0.75 | 1 |
  |---|---|---|---|---|---|
  | 200 nodes | 0.0043 | 0.0035 | 0.0035 | 0.0043 | 0.0057 |
  | 400 nodes | 0.0043 | 0.0032 | 0.0027 | 0.0027 | 0.0033 |
  | 2000 nodes | 0.0043 | 0.0027 | 0.0016 | 0.0010 | 0.0010 |

  `scripts/blend_labels.sh` makes a training directory with the 400-node
  game files mixed half and half (`thrawn datagen relabel ... blend 50`) and
  everything else linked unchanged. Leave deeper searches alone.

  With `--walks 4 --walk-length 4 --tree-rate 48 --pv-every 1` the 400-node
  run slows by 5% and writes, per hour and after the training filter, 3.6
  million game positions and 38 million positions off the games (12 million
  from walks, 13 from the search trees, 13 from principal variations), about
  1 GB of files. Generation 0 ran that way for most of a day.

- **One CPU session and one GPU session** run side by side. A second CPU
  session starts but is reclaimed within twenty minutes, which is enough for a
  short match: `match.sh` built fastchess and both engines and played 24 games
  at 2+0.02 in seven minutes on a second session while datagen kept the first.
- **GPU VM**: a T4 trains this network at 850 thousand positions per second
  with a batch of 16384 and 560 thousand with 2048, which is the batch to use
  until the data runs to hundreds of millions of positions (see the spec).
  Building the trainer (Rust toolchain, bullet with CUDA) takes about five
  minutes, and a session can take four minutes to be granted.
- **GPU time is the tighter quota of the two.** After about three and a half
  hours of T4 in one day the free tier refused the next session: `colab new`
  fails at once with HTTP 503 and, under `--logtostderr`, a body carrying
  `"outcome":2`, and Colab does not say when it will grant one again. A CPU
  session already running is not affected. `train.sh --gpu-wait MINUTES` keeps
  asking every five minutes with the data already packed; without it the
  script stops with the CLI's error and nothing is lost. To spend little of a
  session on anything but training, the data is uploaded compressed and three
  parts at a time (1.7 times the rate of one after another), positions are
  counted before the VM is rented, and every checkpoint is downloaded as it is
  written, so that a session cut short still leaves a network. bullet has no
  CPU backend: without a GPU there is no training.

Data is the constraint, not training. A network of this size wants hundreds
of millions of positions. A free CPU session yields about 5 million searched
positions an hour at 400 nodes and 40 million more that cost no search, which
is enough to bring a new architecture up to the neighbourhood of the network
that labels the data, and not enough to pass it: that takes deeper searches
by the new network itself, at 50 positions a second per VM for 5000 nodes.
Datagen is one process per core and needs nothing but the binary and a seed,
so a rented 64-core machine does in an hour what a free VM does in a day and
a half.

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
