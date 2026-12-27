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
| `search.epd` | positions the engine evaluated in its search, for `inspect reorder` |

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

# 5. Put units that are active together side by side: the same evaluations, faster.
./target/release/inspect reorder checkpoints/chimaera-new.nnue chimaera-new.nnue < search.epd

# 6. Embed it in the engine.
make -C ../thrawn NNUE_FILE=$PWD/chimaera-new.nnue
```

Batches of 2048 suit tens of millions of positions; the default of 16384 is
for datasets where steps are plentiful. Files ending in `.binpack` are read as
well. If the network's centipawns do not fit the engine's search margins, lower
its [output scale](docs/chimaera_spec.md#output-scale). After changing the
features or the arithmetic on either side, run the
[verification](docs/chimaera_spec.md#verification).

`inspect` and `train` without arguments print their options;
`thrawn/src/datagen.h` lists those of `thrawn datagen`.

## Training on any GPU machine

This is how the default network was trained, for a Linux machine with an NVIDIA
GPU, the CUDA toolkit and Rust, such as an EC2 GPU instance. The data is 26 GB
of a 44 GB public file from Hugging Face,
`nodes5000pv2_UHO.relabel-BT4-tf13tune.binpack`
([`nets/README.md`](nets/README.md#training) says which parts).

```bash
export CUDA_PATH=/usr/local/cuda LD_LIBRARY_PATH=/usr/local/cuda/lib64
cargo build --release --features cuda
curl -L --fail --retry 8 -C - -o data.binpack "$URL"

# 315 superbatches are 5.3 billion positions, once through 26 GB.
./target/release/train --data data.binpack --name chimaera-new --scale 400 --wdl 0 \
    --superbatches 315 --threads 12 --buffer-mb 16384 --save-rate 100 --doubt 32
```

The float weights are in the last checkpoint. To continue from them instead of
starting afresh, pass its directory: `--resume checkpoints/chimaera-new-315`.

## Older networks

`thrawn-nn-1` and `thrawn-nn-2` have a different architecture. The networks are
in the [releases](https://github.com/feftywacky/thrawn-nnue/releases), and the
code that trained them is in the history under the tags of the same names.
