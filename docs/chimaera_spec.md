# Chimaera: Thrawn's NNUE

This is the contract between the trainer (`chimaera/`, built on
[bullet](https://github.com/jw1912/bullet)) and the engine
(`Thrawn/src/nnue.cpp`). It covers the architecture, the input features, the
integer arithmetic, the `.nnue` file layout, and how the engine keeps the
network up to date during search.

The trainer's `QuantNet` (`chimaera/src/net.rs`) is the executable form of this
document: a plain integer forward pass with no vector code and nothing
incremental. The engine must match it bit for bit on every position, and
[Verification](#verification) describes how that is checked.

## Overview

```
per perspective (side to move, other side):

  piece-square rows ──► accumulator[0..768)  ◄── tension rows (into [0..384) only)
                              │
                 first half   │   second half
               acc[0..384)    │   acc[384..768)  ◄── + gate[0..384)
                    │         │        │                    ▲
                  crelu       │      crelu          pawn encoder (cached)
                    └──── multiply ────┘            101 ─► 64 ─► 384
                              │
                           x[0..384)   uint8

[x(side to move), x(other)] 768 ─► L1 16 ─► [crelu, square] 32 ─► L2 32 ─► crelu ─► L3 1
                                   └──────── one of 8 output buckets ────────────┘
```

Three kinds of input feed each perspective:

| block | inputs | active | row width | answers |
|---|---|---|---|---|
| piece-square (KPS) | 8 king buckets × 12 pieces × 64 squares = 6144 | ≤ 32 | 768 | where is everything, seen from my king |
| tension (TEN) | 3 flags × 10 pieces × 64 squares = 1920 | usually 3–10 | 384 | which pieces are under pressure right now |
| pawn encoder (PK) | 48 + 48 pawns + 2 + 3 king zones = 101 | ≤ 18 | — (64 hidden → 384) | what is the pawn structure, and which wing is each king on |

Each element of `x` is a product of two clipped values. The first factor is
shaped by piece placement and **tension**; the second by piece placement and
**pawn structure**. So the question "is this piece configuration good" is
always asked in the context of the pawn skeleton it sits on, at the cost of one
vector add.

### Why it is built this way

- **Tension instead of raw attack maps.** Full threat inputs (every attacker ×
  victim × square pair) run to tens of thousands of features and change by the
  dozen every move. Search cares mostly about a much smaller question: which
  pieces are attacked by something cheaper, which are attacked and undefended,
  which cannot move because they shield the king. Those three flags are 1920
  inputs, a handful are active, and a typical move changes one or two. They
  are not king-bucketed: a hanging knight is a hanging knight wherever the kings
  are.
- **A deep encoder only where the input is slow.** Pawn structure changes on a
  minority of moves, so an evaluation that depends only on pawns can be cached.
  That makes it affordable to run a real two-layer network over the pawns rather
  than one more table lookup. Kings enter the encoder only as coarse zones (which
  wing), because a cache keyed on exact king squares misses far too often in a
  real search tree (measured: 17–24 % of probes, against 10–15 % with zones).
- **Gating rather than concatenating.** The encoder's output is added to the
  second factor before its clip, so pawn structure modulates every pairwise
  product instead of arriving at L1 as 384 more inputs. L1 stays 768 wide.
- **A small, fully integer tail.** After the pairwise layer everything is 16 and
  32 wide. L1's output is used twice, clipped and squared, which gives the tail a
  second non-linearity for free.

## Orientation

Squares are numbered a1 = 0 … h8 = 63 in this document. Each perspective sees
the board through two flips:

1. **vertical**: so its own back rank is rank 1 (`square ^ 56` for black);
2. **horizontal**: so its own king is on files e–h (`square ^ 7` when the king
   is on files a–d).

`orient(square)` applies both. The king's oriented square then has file 4–7,
and its **king index** is `rank * 4 + (file - 4)`, 0–31.

The engine numbers squares a8 = 0, so its XOR is `(white ? 56 : 0) ^ (mirror ? 7 : 0)`.

## Inputs

### Piece-square block (KPS)

```
bucket = KING_BUCKET[king index]

KING_BUCKET (rank 1 first, files e f g h):
    0 1 2 3
    4 4 5 5
    6 6 6 6
    6 6 6 6
    7 7 7 7   (ranks 5-8)
    ...

index = bucket * 768 + (rel * 6 + type) * 64 + orient(square)
```

`rel` is 0 for the perspective's own pieces and 1 for the opponent's; `type` is
P N B R Q K = 0…5. Both kings are inputs.

The trainer learns these weights as `l0w + l0f`, where `l0f` is a 768-input
factoriser shared by all buckets. Only the sum is exported.

### Tension block (TEN)

Three bitboards over both colours' non-king pieces, computed from the position
alone (no side-to-move dependence):

- **lesser**: attacked by an enemy piece of a cheaper class. Classes are
  pawn < minor < rook < queen: minors, rooks and queens attacked by a pawn; rooks
  and queens attacked by a minor; queens attacked by a rook.
- **hanging**: attacked by any enemy piece (king included), defended by no
  friendly piece (king included), and not `lesser`.
- **pinned**: the only piece between its own king and an enemy slider that is
  aligned with the king along that slider's line of movement.

Attack sets use the full occupancy: sliders stop at the first piece of either
colour and there is no x-ray.

```
index = flag * 640 + (rel * 5 + type) * 64 + orient(square)      flag: lesser 0, hanging 1, pinned 2
```

A tension row is 384 wide and is added to accumulator elements `[0, 384)` only.

### Pawn encoder (PK)

```
own pawn:     0 + orient(square) - 8          (48 inputs, ranks 2-7)
their pawn:  48 + orient(square) - 8
own zone:    96 + (oriented king file - 4) / 2            files e-f → 0, g-h → 1
their zone:  98 + ZONE[oriented file of their king]       ZONE = 0 0 0 1 1 2 2 2
```

Exactly one own-zone and one their-zone input are active.

## Integer inference

All arithmetic is integer. `>>` is an arithmetic shift, `clamp(v, lo, hi)`
saturates, and divisions truncate toward zero. Accumulators and the encoder's
hidden layer are `int16` with wrapping adds; every other sum is `int32`, and
the engine rejects at load time any network whose weights could overflow it.

### Accumulator

```
acc[i] = l0b[i] + Σ l0w[kps index][i]                           i in [0, 768)
       + Σ tenw[ten index][i]                                   i in [0, 384) only
```

### Pawn encoder

```
h[j]    = pk1b[j] + Σ pk1w[pk index][j]                         int16, j in [0, 64)
s[j]    = clamp(h[j], 0, 255)² >> 9                             0..127
gate[i] = clamp((pk2b[i] + Σ_j s[j] * pk2w[j][i] + 16) >> 5, -32768, 32767)
```

### Pairwise activation

```
a    = clamp(acc[i], 0, 255)
g    = clamp(acc[i + 384] + gate[i], 0, 255)
x[i] = (a * g) >> 9                                             0..127, i in [0, 384)
```

The side to move's 384 values come first, then the other side's.

### Tail (bucket `b = min((men - 2) / 4, 7)`, `men` = pieces on the board)

```
l1[o] = l1b[b][o] + Σ_i x[i] * l1w[i][b][o]                     o in [0, 16)

y[o]      = clamp(l1[o], 0, 8128) >> 3                          0..1016
y[16 + o] = min(|l1[o]|, 8128)² >> 16                           0..1008

l2[o] = l2b[b][o] + Σ_i y[i] * l2w[i][b][o]                     o in [0, 32)
z[o]  = clamp(l2[o], 0, 1016 << 12) >> 12                       0..1016

out = l3b[b] + Σ_o z[o] * l3w[o][b]
cp  = out * eval_scale / 4161600
```

The engine additionally clamps `cp` to ±30000 so it can never reach the mate
range.

### Scales

"One" below is the integer that represents 1.0 at that point of the network.

| tensor | type | scale | note |
|---|---|---|---|
| `l0w`, `l0b`, `tenw`, `pk1w`, `pk1b` | i16 | 255 | |
| `pk2w` | i8 | 64.251 = 32 · 255 / (65025 / 512) | hidden "one" is 65025/512, output lands on 255 after `>> 5` |
| `pk2b` | i32 | 255 · 32 | |
| `l1w` | i8 | 64 | input "one" is 65025/512 = 127.002 |
| `l1b` | i32 | 8128.125 | |
| `l2w` | i16 | 4096; columns 16–31 × 1016.016 / 1008.08 | the squared inputs have a different "one" |
| `l2b` | i32 | 1016.016 · 4096 | |
| `l3w` | i16 | 4096 | |
| `l3b` | i32 | 1016.016 · 4096 | `out` "one" is 4161600 |

Factors that are not powers of two are folded into the weights when the
trainer exports (`saved_format` in `chimaera/src/bin/train.rs`), so the engine
only ever shifts. The trainer clips `l0w` and `l0f` to ±0.99 each (their sum is
what is exported), `pk2w` to ±1.97 and everything else to bullet's default
±1.98.

## File format

Little-endian. A 64-byte header, then the tensors in this order, then padding
to a multiple of 64 bytes (bullet fills it with its own name; readers ignore it). Every tensor starts on a 64-byte boundary,
so a 64-byte-aligned copy of the file can be used in place.

```
offset  size  field
     0     8  magic "CHIMAERA"
     8     4  version           = 1
    12     4  accumulator width = 768
    16     4  king buckets      = 8
    20     4  encoder hidden    = 64
    24     4  L1 width          = 16
    28     4  L2 width          = 32
    32     4  output buckets    = 8
    36     4  eval_scale (i32): centipawns per unit of network output
    40    24  network name, NUL padded
```

| tensor | type | shape | index order |
|---|---|---|---|
| `l0w` | i16 | 6144 × 768 | `[input][i]` |
| `l0b` | i16 | 768 | |
| `tenw` | i16 | 1920 × 384 | `[input][i]` |
| `pk1w` | i16 | 101 × 64 | `[input][j]` |
| `pk1b` | i16 | 64 | |
| `pk2w` | i8 | 64 × 384 | `[j][i]` |
| `pk2b` | i32 | 384 | |
| `l1w` | i8 | 768 × 8 × 16 | `[input][bucket][output]` |
| `l1b` | i32 | 8 × 16 | `[bucket][output]` |
| `l2w` | i16 | 32 × 8 × 32 | `[input][bucket][output]` |
| `l2b` | i32 | 8 × 32 | `[bucket][output]` |
| `l3w` | i16 | 32 × 8 | `[input][bucket]` |
| `l3b` | i32 | 8 | |

The file is 11,069,312 bytes. A build that sees any other header value refuses
the file; the header carries the dimensions so that a mismatched engine fails
loudly instead of evaluating garbage.

`eval_scale` is the `--scale` the network was trained with: the sigmoid scale
that maps engine centipawns to win probability. Keeping it in the file means a
new network keeps the engine's centipawn scale, and every search margin tuned
in centipawns stays valid.

## Engine implementation

### Accumulators are diffed, not replayed

`make_move` does no network work. It marks the child ply "not computed" (two
byte stores) and nothing else. When a node is evaluated the engine:

1. computes the position's **features** once: the twelve piece bitboards, the
   three tension bitboards and the mailbox (184 bytes);
2. walks back to the nearest ancestor whose accumulator for this perspective is
   computed and has the same king bucket and mirror;
3. diffs the two feature sets: `moved = OR(pieces_before ^ pieces_after)` gives
   the squares whose occupant changed, and for each tension flag
   `(before ^ after) | ((before | after) & moved)` gives the squares whose
   tension row changed;
4. applies all added and removed rows to the ancestor's accumulator in one
   tiled pass (each tile of the accumulator is loaded into registers once, every
   row is applied to it, and it is stored once).

Because the diff is between two *positions*, not along a move list, it bridges
any number of plies at once, pieces that moved and moved back cancel for free,
and nodes that are never evaluated cost nothing. Tension features, which have
no simple per-move update rule, need no special handling.

When no ancestor qualifies (the king crossed a bucket or the mirror line, or
this is the root), the source is a **refresh cache** entry instead: one
accumulator plus the features it was built from, per perspective and per
(bucket, mirror). The same diff applies. An unused entry is the accumulator of
the empty board, which is just the bias. If the diff would touch more rows than
building from the bias, the accumulator is built from the bias.

A null move changes neither the pieces nor the tension flags, so the child
shares the parent's accumulator buffers outright.

### Pawn encoder cache

4096 entries per search thread, keyed on the exact pawn bitboards, the
perspective, the mirror flag and the two king zones. A hit costs a hash and a
compare. A miss runs the encoder: 18 row adds of 64, then a 64 × 384 int8
layer. Entries are never matched on a hash alone.

The slot comes from a full-avalanche mix of both pawn bitboards and the
context. (A plain multiplicative hash indexed by its low bits ignores half the
board, and missed twice as often.) Both perspectives' entries are prefetched
before the accumulators are updated. Measured in real searches on AVX2, when
every search still began with an empty cache, about 20% of lookups missed, at
roughly 0.7 µs each on a shared 2.25 GHz core: a search visits far more pawn
structures than a tree walk around one position does (2% misses there).

Both caches outlive the search. The search threads' positions are kept in a
pool and assigned to, and assigning to a position keeps its caches. (Each `go`
used to copy the root position once per thread, which began every search with
empty caches and 3.4 MB per thread to allocate and clear.) Replaying self-play
games one search after another on an M3, misses fall from 15.7% to 8.5% of
lookups at depth 6 and from 8.9% to 7.8% at depth 12, and a search takes 8%
less time at depth 6 (0.7 ms each), 2 to 3% less at depth 8 and about 1% less
at depth 12, with the same moves and node counts. What still misses is mostly
structures the search has not met before: a cache four times the size misses
5.3% at depth 12 and one sixteen times the size 4.1%, and neither was
measurably faster.

### Optional blocks, selectable width

The loader notes whether the tension rows and the encoder's output layer are
all zero. A network without a tension block gets no tension computed for it,
and one without an encoder never touches the encoder cache. The trainer
produces such networks with `--ablate tension`, `--ablate gate` or both; the
file layout does not change.

The accumulator width is fixed when the engine is built
(`make NNUE_WIDTH=512`, default 768; the trainer has `--features w512` and
`w1024`). The header carries the width and a mismatched file is refused.

### Vector code

| step | AVX-512 | AVX2 | NEON |
|---|---|---|---|
| row add/sub | 12 × `zmm` tiles | 12 × `ymm` tiles | 24 × `q` tiles |
| pairwise | `mulhi_epi16` after `<< 7`, `packus` | same | `vqdmulh` after `<< 6`, `vqmovun` |
| L1, encoder output | `dpbusd` (VNNI) or `maddubs`+`madd` | `maddubs`+`madd` | `sdot`, or `vmull`+`vpadal` |
| L2 | `madd_epi16` over input pairs | same | `vmlal_n` after `vld2` |

L1 only visits the 4-byte chunks of `x` that are non-zero; the trainer's
`--l1-reg` penalty on the mean of `x` buys that sparsity. Inputs to every int8
dot product are at most 127, which keeps the `maddubs` intermediates from
saturating and lets NEON treat them as signed.

A build with none of `USE_AVX512`, `USE_AVX2`, `USE_NEON` uses plain loops and
gives the same results.

## Verification

Four forward passes exist and are compared in a chain:

| | where | arithmetic |
|---|---|---|
| bullet's model | `train` (GPU) | float |
| `FloatNet` | `chimaera/src/net.rs`, reads `raw.bin` | float |
| `QuantNet` | `chimaera/src/net.rs`, reads `.nnue` | integer, this document |
| engine | `Thrawn/src/nnue.cpp` | integer, incremental, SIMD |

```bash
# 1. The crate's reading of bullet's model: train prints probe evals; these must match.
inspect eval-raw <checkpoint>/raw.bin <scale>

# 2. What quantisation costs, in centipawns.
inspect compare <checkpoint>/raw.bin net.nnue data.vf

# 3. Engine against the integer reference: outputs must be byte-identical.
thrawn nnue trace    < fens.txt | grep -v '^info' > engine.txt
inspect eval net.nnue < fens.txt                  > reference.txt
cmp engine.txt reference.txt

thrawn nnue features < fens.txt | grep -v '^info' > engine_features.txt
inspect features     < fens.txt                   > reference_features.txt
cmp engine_features.txt reference_features.txt

# 4. Incremental path against from-scratch, inside the engine, over search trees.
thrawn nnue verify 3 60 < fens.txt

# 5. Evaluation speed and encoder cache behaviour.
thrawn nnue speed 3 < fens.txt
```

`thrawn nnue trace` prints `eval <cp> | out <raw> | bucket <b> | nnz <n> | l1 <16 values> | <fen>`
through the same incremental SIMD path the search uses. `nnue verify` walks the
tree below each position with the search's own make/unmake (null moves
included) and requires, at every node, identical accumulators and identical
values at every layer against a from-scratch scalar evaluation. `nnuefen <fen>`
and `nnueverify [depth]` do the same from the UCI prompt.

Results so far:

- Step 3 is byte-identical on 110,198 positions (3 to 32 men, sampled from
  4,962 Thrawn games) for NEON with an untrained network, and on a
  22,039-position subset with trained networks for NEON (Clang, Apple M3) and
  natively for AVX2 (GCC 13, AMD EPYC), for full and ablated networks at 768
  and for a 512-wide network. NEON without the dot-product extension and the
  scalar build were checked on the subset with the untrained network.
- AVX-512 without VNNI is byte-identical on the same subset, natively on an
  Intel Xeon (Skylake, GCC 13; `make ARCH=x86-64-avx512` with `-mavx512vnni`
  taken out of `ARCH_FLAGS`). The VNNI variant, which is what the Makefile
  builds, compiles but has not been executed: run steps 3 and 4 on a CPU with
  AVX-512 VNNI before shipping that binary.
- Step 4 reports 0 failures over 275 root positions in every one of those
  configurations.
- Steps 3 and 4 were repeated for AVX2 and AVX-512 without VNNI on the same
  kind of Xeon with a network trained on 4.9 million positions, after the
  build change that assembles the embedded network on every build: identical
  on all 22,039 positions, 0 failures, and the same node count in `bench`.
- On that Xeon, idle, AVX-512 without VNNI is no faster than AVX2: the same
  evaluations per second within the noise, and 4% fewer nodes per second in
  `bench` over three alternating rounds (473 to 496 thousand against 497 to
  520). Skylake-generation CPUs lower their clock for 512-bit code, and the
  accumulator updates are bound by memory, not by register width. Ship the
  AVX2 binary for such CPUs; whether VNNI or a newer core changes the picture
  is not measured.

## Measured cost and value

December 2026, on generation-0 data: Thrawn self-play at 2000 and then 400
nodes, rescored CCRL games, and positions off the games, all labelled by the
previous network.

A warning about the losses. The first self-play run repeated its games (a
seeding bug, since fixed) and its hold-out files were copies of training
games, so everything measured on that hold-out has been thrown away. The
numbers below are from files that share no game with the training data, at
one sigmoid scale (K = 268) for every network: a loss at each network's own
scale cannot be compared across networks.

**Speed in a real search.** `bench`, one thread, AMD EPYC 7B12 (AVX2), every
engine on the same machine; evaluation time measured with one timer around
`nnue_evaluate`. Networks trained on 1.09 million positions.

| engine and network | nodes per second | relative evaluation cost |
|---|---|---|
| previous engine, 1024-wide HalfKAv2_hm | 497k | 1.00 |
| Chimaera 768, piece-square block only | 593k | 0.71 |
| Chimaera 768, no encoder | 512k | 0.91 |
| Chimaera 768, no tension | 487k | 1.00 |
| Chimaera 768, complete | 445k | 1.16 |
| Chimaera 512, complete | 490k | 1.00 |

The tree walk of step 5 flatters the complete network: every node is
evaluated one move after its parent and the encoder cache stays warm. A search
skips nodes, starts each iteration cold, and wanders across pawn structures.

**How good the networks are.** Squared error of `sigmoid(eval / K)` against
the label:

| evaluation | trained on | self-play, 2000 nodes | self-play, 400 nodes | rescored CCRL | tree samples | wrong sign |
|---|---|---|---|---|---|---|
| previous network, static | far more | 0.0042 | 0.0046 | 0.0044 | (its own label) | 4.1% |
| c1 | 0.57 M game positions | 0.0255 | 0.0347 | 0.0135 | 0.0384 | 26.7% |
| c2 | 4.9 M game positions | 0.0112 | 0.0109 | 0.0126 | 0.0102 | 14.4% |
| c3, games only | 11.4 M game positions | 0.0090 | 0.0088 | 0.0113 | 0.0075 | 11.5% |
| c3 | the same and 14.0 M positions off the games | 0.0064 | 0.0064 | 0.0077 | 0.0037 | 8.0% |
| c3, piece-square block only | the same | 0.0067 | 0.0069 | 0.0081 | 0.0040 | 8.7% |

The first three columns are game positions against their search score
(95,648, 318,179 and 37,564 positions). "Tree samples" are 200,000 positions
the previous network's searches evaluated, against its static evaluation.
"Wrong sign" is the share of the 2000-node positions scored between 50 and
400 cp to which the network gives the other sign. "c3" and "c3, games only"
had about the same number of position visits (203 and 227 million).

Positions off the games are what `chimaera/colab/README.md` calls positions
that cost no search: random walks, tree samples and principal variations,
labelled with the previous network's static evaluation. They cost about 4% of
the self-play speed, and with them the error on *game* positions falls by 27
to 32%: more than the step from 4.9 to 11.4 million game positions bought.

**In play.** fastchess, 2+0.02 s, one thread, 32 MB hash, Apple M3, openings
from the book; every binary checked to evaluate like its network first.

| match | games | score | Elo |
|---|---|---|---|
| c2 against the previous engine and network | 40 | +0 =0 -40 | |
| c3 against the previous engine and network | 40 | +0 =9 -31 | -359 +/- 150 |
| c3 against c3, games only | 60 | +33 =25 -2 | +199 +/- 57 |
| c3 against c3, piece-square block only | 60 | +16 =30 -14 | +12 +/- 67 |
| c2 against the previous engine at a tenth of the time | 20 | +3 =6 -11 | |
| c3 against the previous engine at a tenth of the time | 40 | +24 =12 -4 | |

From c2 to c3 the data grew fivefold and the score against the previous
engine went from nothing in 40 games to 4.5 points; the error is still falling
steeply with data. Most of that data carries the previous network's static
evaluation, so the most such a network can do is approach that evaluation.
Passing it is for the generations after, which train on searches of their own.

**What each block buys.** Tension and the pawn gate together lower the error
by 5 to 7% on every hold-out and cost a fifth of the speed (`bench` on the M3:
1.49 million nodes per second with them, 1.93 without, 1.71 for the previous
engine; the AVX2 table above says the same). At 25 million positions the two
cancel: 16 wins to 14 in 60 games. The loss is measured on quiet positions
only (the training filter drops positions whose best move is a capture), which
is where tension has least to say, so games are the measure, and 60 of them
cannot see a difference under about 60 Elo.

**What did not help.** Three more passes over the game positions alone, at a
fifth of the learning rate, after training on everything (worse on every
hold-out). Leaving the game result out of the target (`--wdl 0`): lower error
against scores, higher against results, 17 wins to 12 in 60 games, which is
nothing. A result weight of 0.3 instead of 0.1, and a batch of 16384 instead
of 2048, were both worse at 4.9 million positions.

## Trained on public data

The networks above were small experiments on the engine's own positions.
These were trained from scratch on `nodes5000pv2_UHO.binpack`, the public set
thrawn-nn-2 was trained on, with `chimaera/runpod/train_binpack.sh`:
`--scale 400 --wdl 0`, batch 16384, cosine decay from 1e-3 to 1e-5 over the
whole run.

| network | position visits | training time | final running loss |
|---|---|---|---|
| 10b | 10.1 billion | 32 min | 0.00579 |
| 50b | 50.3 billion | 161 min | 0.00554 |

Times are for one RTX PRO 4500 (5.2 million positions a second). Matches at
8+0.08 s, one thread, 32 MB hash, no time losses; `chimaera/results/` has the
summaries:

| match | games | Elo |
|---|---|---|
| **50b (scale 214) against v3.3 with thrawn-nn-2** | 1000 | **+34.9 +/- 10.4** |
| 50b (214) against 10b (214) | 2000 | +15.5 +/- 7.7 |
| 10b (214) against v3.3 with thrawn-nn-2 | 200 | +10 +/- 27 |
| 10b (175) against v3.3 with thrawn-nn-2 | 200 | +10 +/- 25 |
| 10b (400) against v3.3 with thrawn-nn-2 | 200 | -139 +/- 35 |
| 10b fine-tuned on a second public set (240) against 10b (214) | 200 | -35 +/- 28 |
| 10b with tuned search constants against the defaults | 2000 | +0.7 +/- 6.6 |

- **Output scale.** Trained at 400 the network scores about 1.85 times what
  thrawn-nn-2 does on quiet positions, and the search's margins are in
  centipawns. The header's scale has to come down to match. Strength is flat
  between 175 and 214.
- **A second public set did not help.** 5 billion position visits at a quarter of the learning
  rate, same target. It was matched at scale 240 only.
- **Tuning the search constants did not help.** 20,000 SPSA games at 5+0.05
  over 32 constants and the output scale (`tools/spsa.py` in the engine) moved
  none of them by one final step (`chimaera/results/spsa-10b-s214.json`).
  The constants were left alone.
- **Not measured**: longer time controls, more than one thread, and 50b at
  any other scale.

## Training

```bash
cd chimaera
cargo build --release --features cuda        # or metal

# K: the sigmoid scale that best maps the data's scores to its game results.
./target/release/inspect fit-scale data/*.vf

# N: positions the filter keeps, from `inspect stats`.
./target/release/train --data a.vf,b.vf --name thrawn-nn-3 --scale <K> \
    --epochs 30 --positions <N>
```

`chimaera/colab/train.sh` does all of this on a Colab GPU, holds some files
out, and reports each network's loss on them.

- **Data** is viriformat, written by `thrawn datagen` (self-play and rescoring
  of existing games). The loader keeps positions from ply 16 on that are not in
  check, whose recorded best move is quiet, and whose score is below 8000
  (`chimaera/src/data.rs`).
- **Two kinds of label.** Game positions carry a search score. Self-play can
  also write positions off the games (random walks, positions the searches
  evaluated, principal variations) with the labelling network's *static*
  evaluation, which costs no search, and can have a student network play some
  chunks so that the positions its own searches reach come back with the
  labelling network's evaluation. They are ordinary viriformat files next to
  each chunk; `chimaera/colab/README.md` describes them and what they are
  worth.
- **Order.** bullet's loader reads the files in the order given, over and
  over, and shuffles within a window of `--buffer-mb` (1024 MB is 16.8 million
  positions). A dataset larger than the window should be given in mixed order
  (`train_job.py` shuffles the file list) and a wider window: 4096 MB fits a
  Colab VM.
- **Target**: `wdl * result + (1 - wdl) * sigmoid(score / scale)`.
- **Loss**: squared error on `sigmoid(output)`, plus `l1_reg * mean(x)`.
- **Optimiser**: AdamW, linear warmup then cosine decay.
- The tension block starts at zero, so training begins as a plain piece-square
  network and learns tension as a correction.
- **Schedule.** `--batch-size 2048 --wdl 0.1`, eight passes at 25 million
  positions, fewer as the data grows. The trainer's default batch of 16384 is
  for datasets where steps are plentiful: at 4.9 million positions it left the
  network 13% worse than 2048 for the same number of position visits. A T4
  trains 0.56 million positions per second at 2048 and 0.85 at 16384.
- **Repeated games.** Look at the `repeated` lines of `inspect stats` before
  training, and keep whole games, not positions, out of the hold-out. See
  `chimaera/colab/README.md`.

`train` writes `<out>/<name>.nnue`, ready to embed:

```bash
make NNUE_FILE=/path/to/thrawn-nn-3.nnue
```
