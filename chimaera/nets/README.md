# Networks

| file | what it is |
|---|---|
| `chimaera-50b-s214.nnue` | the best network so far, and the engine's default on branch `selfplay-nnue` |
| `chimaera-50b.weights.bin` | its float weights, for further training: place it as `DIR/optimiser_state/weights.bin` and pass `train --resume DIR` |
| `chimaera-10b-s214.nnue` | the network before it, to measure against |

Both were trained at `--scale 400`; `s214` is the output scale in the header
(bytes 36 to 39), lowered so that the search's centipawn margins fit. How they
were trained and what they scored: "Trained on public data" in
`docs/chimaera_spec.md`.
