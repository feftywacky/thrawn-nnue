# Data generation, training and matches on Colab

Three drivers, each a local shell script that rents a VM with the `colab` CLI,
does the work there, downloads the result and releases the VM:

| script | VM | does |
|---|---|---|
| `datagen.sh` | CPU | builds Thrawn, runs one datagen worker per CPU, downloads finished chunks every ten minutes |
| `train.sh` | GPU | builds the trainer with bullet's CUDA backend, fits the eval scale, trains, downloads the `.nnue` |
| `match.sh` | CPU | builds two engine revisions and fastchess, plays a match, downloads the score and the games |

The `*_job.py` files are the halves that run on the VM. The machine running a
driver has to stay awake: data exists only on the VM until a poll downloads it.
The VM gets committed code (`git archive`), so commit changes first.

`colab sessions` opens the Google sign-in the first time; it must list the
sessions without prompting before a driver can run.

## A generation

From the root of this repository, with the engine's in `../thrawn`:

```bash
# Optional inputs from existing games: a rescoring list and an opening book.
python3 scripts/pgn_to_games.py prep/ ~/games/*.pgn          # writes prep/games.txt, prep/book.epd

# 1. Data, from the current engine with its own network.
colab/datagen.sh --engine ../thrawn --rev selfplay-nnue --net ../thrawn/nn/chimaera-50b-s214.nnue \
    --out data/gen1 --tag gen1 --nodes 400 --hours 6 --games prep/games.txt --book prep/book.epd

# 2. Network.
colab/train.sh --data data/gen1 --name chimaera-gen1 --out nets -- --batch-size 2048 --wdl 0.1

# 3. Check and embed.
./target/release/inspect compare nets/chimaera-gen1.raw.bin nets/chimaera-gen1.nnue data/gen1/<any>.vf
make -C ../thrawn NNUE_FILE=$PWD/nets/chimaera-gen1.nnue

# 4. A rough strength check against the current network.
colab/match.sh --engine ../thrawn --new selfplay-nnue --new-net nets/chimaera-gen1.nnue \
    --base selfplay-nnue --base-net ../thrawn/nn/chimaera-50b-s214.nnue \
    --book book.epd --games 200 --out matches/gen1-vs-50b
```

**Data.** `--rev` and `--net` must be a matching pair: a revision only loads
networks of its own format. `datagen.sh` can be run again at any time to add to
a dataset, because the seed comes from the clock and is part of every file name
(`TAG-SEED-wNN-NNNN.vf`). Give each generation its own `--tag` and `--out`.

**Repeated games.** `inspect stats` prints how many positions repeat earlier
ones, `train.sh` refuses data where more than a tenth of the late positions do,
and `inspect dedup out.vf in.vf...` keeps one copy of each game. A held-out file
that shares games with the training files measures memory, not generalisation.

**Comparing settings.** `train.sh` keeps every 20th data file away from
training and prints each network's loss on those files. The loss is taken at a
fixed result weight of 0.3 so that variants compare; its `against the score`
line does not depend on the weight.

```bash
colab/train.sh --data data/gen1 --name e12 --out nets/sweep \
    --variant "e24:--epochs 24" --variant "wdl5:--wdl 0.5"
```

Among a variant's options, `--skip-data REGEX` and `--only-data REGEX` select
training files by name; its epochs are then passes over those files. With
`--scale K` given and `inspect` built here, positions are counted and repeats
checked before the VM is rented.

## Positions that cost no search

A search score costs hundreds of nodes, a static evaluation one. Self-play can
write three kinds of extra positions next to each chunk, all labelled with the
static evaluation and all quiet (not in check, nothing to win by a capture or
promotion):

| file | option | what |
|---|---|---|
| `NAME.walk.vf` | `--walks N --walk-length L` | N walks off each game position: one random legal move, then random quiet moves, up to L positions |
| `NAME.tree.vf` | `--tree-rate R` | every R'th position the searches evaluated, with the evaluation the search computed anyway |
| `NAME.pv.vf` | `--pv-every N` | the principal variation of every N'th search, played out |

They start from game positions at least 15 plies in and scored within 600 cp of
level, and do not change the games: the games of a seed are byte-identical with
every option on. Each file is ordinary viriformat, and
`--skip-data '[.](walk|tree|pv)[.]'` leaves them out of a training run. With
`--walks 4 --walk-length 4 --tree-rate 48 --pv-every 1` self-play at 400 nodes
slows by 5% and writes about ten times as many positions off the games as in
them.

A **student** goes one step further. `--student-rev` and `--student-net` name a
second engine, usually the newest network of the generation being trained. Every
`--student-every`'th chunk is then played by the student, and what its searches
evaluated and expected comes back as `NAME.dagger.vf`, relabelled by the first
engine (`thrawn datagen relabel`). A network's worst errors are in positions its
own search steers into, and only this puts those in front of it with a
trustworthy label.

## What to expect on the free tier

- **Yield.** A VM has 2 vCPUs and gives about 5.8 million searched positions an
  hour at `--nodes 400`, 0.45 to 0.9 million at 2000. VMs differ in speed by a
  factor of two.
- **Label depth.** Do not go below 400 nodes: at 200 a search score is a worse
  label than the static evaluation. At 400 the even mix of the two is the best
  label (squared error against a 5000-node score 0.0027, against 0.0033 for the
  search score and 0.0043 for the static evaluation);
  `scripts/blend_labels.sh` makes it. At 2000 nodes mixing no longer helps.
- **Training.** A T4 trains 0.56 million positions a second at a batch of 2048
  and 0.85 at 16384. Building the trainer takes about five minutes.
- **GPU quota.** After about three and a half hours of T4 in a day Colab
  refuses the next GPU session, without saying when it will grant one.
  `train.sh --gpu-wait MINUTES` keeps asking every five minutes. Checkpoints are
  downloaded as they are written, so a session cut short still leaves a network.
- **Sessions.** One CPU and one GPU session run side by side. A second CPU
  session is reclaimed within twenty minutes, enough for a short match.

## Dry runs without Colab

The job scripts take `THRAWN_ROOT` in place of `/content`, so their logic can
be exercised on any machine:

```bash
T=$(mktemp -d)
git -C ../thrawn archive --format=tar.gz --prefix=thrawn/ -o $T/thrawn-src.tar.gz HEAD
cp nets/chimaera-50b-s214.nnue $T/net.nnue
export THRAWN_ROOT=$T THRAWN_WORKERS=2 THRAWN_CHUNK_SECONDS=10
THRAWN_ACTION=setup  python3 colab/datagen_job.py
THRAWN_ACTION=status python3 colab/datagen_job.py
THRAWN_ACTION=stop   python3 colab/datagen_job.py
```
