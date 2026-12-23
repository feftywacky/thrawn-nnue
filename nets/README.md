# Networks

| file | what it is |
|---|---|
| `chimaera-50b-s214.nnue` | the strongest network, and the engine's default |
| `chimaera-50b.weights.bin` | its float weights, for further training: place it as `DIR/optimiser_state/weights.bin` and pass `train --resume DIR` |
| `chimaera-10b-s214.nnue` | a shorter run, to measure against |

`50b` and `10b` are the billions of positions visited in training, `s214` is
the [output scale](../docs/chimaera_spec.md#output-scale) in the header.

## Training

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
