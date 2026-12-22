# thrawn-nnue

Trainer and data tools for Chimaera, the NNUE of the chess engine
[Thrawn](https://github.com/feftywacky/thrawn). The trainer is built on
[bullet](https://github.com/jw1912/bullet); the engine generates the data.

| path | what |
|---|---|
| `src/` | architecture constants, features and the integer reference network; `bin/train.rs` and `bin/inspect.rs` |
| [`docs/chimaera_spec.md`](docs/chimaera_spec.md) | the contract with the engine: architecture, arithmetic, file format, verification |
| [`nets/`](nets/README.md), `results/` | the networks, how they were trained, and their match results |
| [`colab/`](colab/README.md) | data generation, training and matches on Colab |
| [`runpod/`](runpod/README.md) | training and search tuning on Runpod |
| `scripts/` | `pgn_to_games.py` (PGN to datagen inputs), `blend_labels.sh` (mixes search scores with static evaluations) |
| `book.epd` | opening positions for matches and verification |

## Build

```bash
cargo build --release                    # inspect, on any machine
cargo build --release --features cuda    # train needs a GPU: cuda or metal
cargo test --release
```

## From data to an engine

The commands assume the engine is checked out and built in `../thrawn`, with
`thrawn` standing for its binary.

```bash
# 1. Self-play data. Run one process per core, each with its own seed.
mkdir -p data
thrawn datagen selfplay out data/a.vf nodes 400 seconds 600 seed 1

# 2. Check it: repeated games, and N, the positions the training filter keeps.
./target/release/inspect stats data/*.vf

# 3. K, the sigmoid scale that best maps the scores to the game results.
./target/release/inspect fit-scale data/*.vf

# 4. Train. Writes checkpoints/chimaera-new.nnue.
./target/release/train --data data/a.vf,data/b.vf --name chimaera-new --scale K \
    --epochs 8 --positions N --batch-size 2048 --wdl 0.1

# 5. What quantisation cost, in centipawns (40 is the last superbatch).
./target/release/inspect compare checkpoints/chimaera-new-40/raw.bin checkpoints/chimaera-new.nnue data/a.vf

# 6. Embed it in the engine.
make -C ../thrawn NNUE_FILE=$PWD/checkpoints/chimaera-new.nnue
```

Batches of 2048 suit tens of millions of positions; the default of 16384 is
for datasets where steps are plentiful. Files ending in `.binpack` are read as
well. If the network's centipawns do not fit the engine's search margins, lower
its [output scale](docs/chimaera_spec.md#output-scale). After changing the
features or the arithmetic on either side, run the
[verification](docs/chimaera_spec.md#verification).

`inspect` and `train` without arguments print their options;
`thrawn/src/datagen.h` lists those of `thrawn datagen`.

## Older networks

`thrawn-nn-1` and `thrawn-nn-2` have a different architecture. The networks are
in the [releases](https://github.com/feftywacky/thrawn-nnue/releases), and the
code that trained them is in the history under the tags of the same names.
