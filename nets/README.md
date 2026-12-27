# Networks

| file | format | what it is |
|---|---|---|
| `chimaera-v2-5b-s200.nnue` | 2 | the engine's default |
| `chimaera-50b-s214.nnue` | 1 | the strongest network of the first version |
| `chimaera-50b.weights.bin` | 1 | its float weights |
| `chimaera-10b-s214.nnue` | 1 | a shorter run, to measure against |

`5b`, `50b` and `10b` are the billions of positions visited in training, `s200`
is the [output scale](../docs/chimaera_spec.md#output-scale) in the header.

The engine embeds `chimaera-v2-5b-s200.nnue` after `inspect reorder`, which makes
it faster and leaves every evaluation the same. The file here is as exported, with
the units in the order of the float weights.

The engine and the trainer read format 2 only. Networks of format 1 need the
engine up to commit `5bdf178` and this repository up to commit `aba54e1`. The
float weights of `chimaera-v2-5b` (166 MB) are too large for this repository.

## Training

### Version 2

Trained from scratch on positions scored by a much larger network:
`nodes5000pv2_UHO.relabel-BT4-tf13tune.binpack` of the Hugging Face dataset
[`vondele/master-binpacks_relabel`](https://huggingface.co/datasets/vondele/master-binpacks_relabel).
`--scale 400 --wdl 0 --doubt 32`, batch 16384, cosine decay from 1e-3 to 1e-5
over the whole run, rounding in the forward pass.

Each run went through its data once. The 1.0 billion ones read
the output of `scripts/binpack_subset.py URL OUT 5.1`, and the 5.3 billion one
that and four more with `--phase` 0.17, 0.37, 0.57 and 0.77: 26.2 GB. The losses
are on 504,054 positions from other parts of the file, without the error
estimate's term.

| network | position visits | time on an RTX A5000 | held-out loss |
|---|---|---|---|
| version 1's design | 1.0 billion | 7 min | 0.01126 |
| version 2 | 1.0 billion | 18 min | 0.00958 |
| version 2, four experts | 1.0 billion | 22 min | 0.00952 |
| **version 2 (`v2-5b`)** | 5.3 billion | 92 min | 0.00772 |
| 10b, on other labels | 10.1 billion | | 0.01049 |
| 50b, on other labels | 50.3 billion | | 0.01019 |

The last two learned from the original scores of the same file, these positions
included, so their loss says less about their strength than the matches do.

### Version 1

Both were trained from scratch on public binpack data
(`nodes5000pv2_UHO.binpack`), not on Thrawn's self-play, with
[`runpod/train_binpack.sh`](../runpod/README.md#training-from-binpacks):
`--scale 400 --wdl 0`, batch 16384, cosine decay from 1e-3 to 1e-5 over the
whole run.

The file is 40,292,454,358 bytes, SHA-256
`7a80e6d233d4df954e162e0d992b768bf1799154289f08299735ddd1ba2bdc34`.

| network | position visits | time on an RTX PRO 4500 | final running loss |
|---|---|---|---|
| 10b | 10.1 billion | 32 min | 0.00579 |
| 50b | 50.3 billion | 161 min | 0.00554 |

## Matches

8+0.08 s, one thread, 32 MB hash, openings from `book.epd`; the summaries are
in [`results/`](../results). The number in parentheses is the output scale.

### Version 2

A game was adjudicated once both engines had put the advantage at 4 pawns or more
for three moves. Version 1 networks played in the engine at `5bdf178`, whose
search is the same.

| match | games | Elo |
|---|---|---|
| **v2-5b (200) against 50b (214)** | 1200 | **+6.4 +/- 9.2** |
| v2-5b (200) against 10b (214) | 400 | +27.9 +/- 16.7 |
| v2-5b (200) against Thrawn v3.3 with thrawn-nn-2 | 800 | +79.1 +/- 12.3 |
| v2-5b (200) against 50b (214) at 32+0.32 s | 600 | +20.3 +/- 10.1 |
| v2-5b (170) against v2-5b (200) | 800 | -3.5 +/- 9.6 |
| v2-5b (235) against v2-5b (200) | 800 | -12.6 +/- 9.1 |
| v2-1b (200) against version 1's design on the same data (200) | 400 | +45.4 +/- 16.8 |
| v2-1b (200) against 50b (214) | 400 | -57.0 +/- 18.2 |
| v2-1b (150) against 50b (214) | 400 | -71.3 +/- 17.2 |
| v2-1b (200) against 10b (214) | 400 | -59.6 +/- 17.8 |
| v2-1b (200) against Thrawn v3.3 with thrawn-nn-2 | 800 | +23.1 +/- 12.8 |

Experiments on v2-1b, each against v2-1b as it is:

| change | games | Elo |
|---|---|---|
| four experts weighed by the pawn encoder, against v2-1b | 800 | -0.9 +/- 11.2 |
| error estimate narrows reverse futility pruning where it is above 120, margins at 75% | 800 | -16.5 +/- 10.5 |
| the same above 140, margins at 60% | 800 | -18.3 +/- 10.1 |
| the opposite: up to 155 centipawns more pruning where it is above 100 | 720 | -3.4 +/- 9.5 |
| one ply deeper after a reduction where it is 170 or more | 800 | -2.2 +/- 10.4 |
| one ply deeper after a reduction where it is 120 or more | 800 | -12.6 +/- 9.2 |

- **Against v3.3** the difference includes the engine's newer search, not only the network.
- **Speed.** Version 2 searches about 20% fewer nodes per second than version 1.
- **The experts** lowered the held-out loss by 0.6% and train 24% slower.
- **The error estimate** is well calibrated: its correlation with the actual
  error is 0.60, and in each tenth of the positions the mean estimate is close to
  the mean error. No use of it in the search gained strength.
- **Not measured**: more than one thread.

### Version 1

| match | games | Elo |
|---|---|---|
| **50b (214) against Thrawn v3.3 with thrawn-nn-2** | 1000 | **+34.9 +/- 10.4** |
| 50b (214) against 10b (214) | 2000 | +15.5 +/- 7.7 |
| 10b (214) against Thrawn v3.3 with thrawn-nn-2 | 200 | +10 +/- 27 |
| 10b (175) against Thrawn v3.3 with thrawn-nn-2 | 200 | +10 +/- 25 |
| 10b (400) against Thrawn v3.3 with thrawn-nn-2 | 200 | -139 +/- 35 |
| 10b fine-tuned on a second public data set (240) against 10b (214) | 200 | -35 +/- 28 |
| 10b with tuned search constants against the defaults | 2000 | +0.7 +/- 6.6 |

- **Output scale.** Trained at 400, the network scores about 1.85 times what
  thrawn-nn-2 does on quiet positions, so the header's scale was lowered to fit
  the engine's search margins.
- **Fine-tuning** was 5 billion visits at a quarter of the learning rate with
  the same target, and was matched at scale 240 only.
- **Tuning** was 20,000 SPSA games at 5+0.05 over 32 constants and the output
  scale (`results/spsa-10b-s214.json`). None moved by a full final step, so the
  engine keeps its defaults.
- **Not measured**: longer time controls, more than one thread, and 50b at any
  other scale.
