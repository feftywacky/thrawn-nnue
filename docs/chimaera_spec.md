# Chimaera: Thrawn's NNUE

This is the contract between the trainer (this repository, built on
[bullet](https://github.com/jw1912/bullet)) and the engine
(`thrawn/src/nnue.cpp`). It covers the architecture, the input features, the
integer arithmetic, the `.nnue` file layout, and how the engine keeps the
network up to date during search.

The trainer's `QuantNet` (`src/net.rs`) is the executable form of this
document: a plain integer forward pass with no vector code and nothing
incremental. The engine must match it bit for bit on every position, and
[Verification](#verification) describes how that is checked.

## Overview

```
per perspective (side to move, other side):

  piece-square rows ──► accumulator[0..1024)  ◄── threat rows (into [0..512) only)
       (int8)                 │                     (int8)
                 first half   │   second half
               acc[0..512)    │   acc[512..1024)  ◄── + gate[0..512)
                    │         │        │                    ▲
                  crelu       │      crelu          pawn encoder (cached)
                    └──── multiply ────┘            101 ─► 64 ─► 512
                              │
                           x[0..512)   uint8

[x(side to move), x(other)] 1024 ─► L1 16 ─► [crelu, square] 32 ─► L2 32 ─► crelu ─► L3 1
                                    └─── one of 32 output buckets: queens × men ───┘
```

Three kinds of input feed each perspective:

| block | inputs | active | row width | answers |
|---|---|---|---|---|
| piece-square (KPS) | (their queen on or off) × 8 king buckets × 12 pieces × 64 squares = 12,288 | ≤ 32 | 1024 | where is everything, seen from my king |
| threats (THR) | attacker, its square, victim, its square = 53,312 | 10 on average | 512 | which piece attacks or defends which |
| pawn encoder (PK) | 48 + 48 pawns + 2 + 3 king zones = 101 | ≤ 18 | — (64 hidden → 512) | what is the pawn structure, and which wing is each king on |

Each element of `x` is a product of two clipped values. The first factor is
shaped by piece placement and **threats**; the second by piece placement and
**pawn structure**. So the question "is this piece configuration good" is
always asked in the context of the pawn skeleton it sits on, at the cost of one
vector add.

### Why it is built this way

- **All attacks between pieces.** A net that sees only piece placement has to
  rediscover from pairs of squares which piece attacks which. Here every attack
  and every defence is an input of its own. A move changes about seven of them,
  so their rows are half as wide as a piece-square row and one byte per weight.
- **int8 rows.** Both input blocks are stored in one byte per weight, which
  halves the memory an update has to load.
- **Queens.** Positions with and without queens are judged by different
  standards. The piece-square block has one set of weights for each state of the
  opponent's queen, and the tail one bucket for each combination of the two.
- **A deep encoder only where the input is slow.** Pawn structure changes on a
  minority of moves, so an evaluation that depends only on pawns can be cached.
  That makes it affordable to run a real two-layer network over the pawns rather
  than one more table lookup. Kings enter the encoder only as coarse zones (which
  wing), because a cache keyed on exact king squares misses far too often in a
  real search tree.
- **Gating rather than concatenating.** The encoder's output is added to the
  second factor before its clip, so pawn structure modulates every pairwise
  product instead of arriving at L1 as 512 more inputs. L1 stays 1024 wide.
- **A small, fully integer tail.** After the pairwise layer everything is 16 and
  32 wide. L1's output is used twice, clipped and squared, which gives the tail a
  second non-linearity for free.

### Variants

The header records three choices that do not change the version:

| field | values | meaning |
|---|---|---|
| threat width | 512, 1024 | a threat row reaches the first factor only, or both |
| experts | 1 to 8 | tails per output bucket; the pawn encoder [weighs them](#experts) |
| doubt | 0, 32 | hidden width of the [error estimate](#doubt); 0 without one |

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
bucket = (opponent has a queen ? 8 : 0) + KING_BUCKET[king index]

KING_BUCKET (rank 1 first, files e f g h):
    0 1 2 3
    4 4 5 5
    6 6 6 6
    6 6 6 6
    7 7 7 7   (ranks 5-8)

index = bucket * 768 + (rel * 6 + type) * 64 + orient(square)
```

`rel` is 0 for the perspective's own pieces and 1 for the opponent's; `type` is
P N B R Q K = 0…5. Both kings are inputs.

The trainer learns these weights as `l0w + l0f`, where `l0f` is a 768-input
factoriser shared by all buckets. Only the sum is exported.

### Threat block (THR)

An input is one piece on its square attacking one enemy piece, or defending one
of its own, on its square. Sliders stop at the first piece. Kings are neither
attackers nor victims.

An attack that is mutual by geometry is recorded in one direction only:

- a pawn and the bishop or queen diagonally in front of it: the slider's;
- a queen and the bishop or rook on a shared line: the queen's;
- two pieces of one type: for two colours the perspective's own piece is the
  attacker; for one colour the piece on the lower oriented square is.

Pawns attacking pawns are left to the pawn encoder. That leaves these victims:

| attacker | victims |
|---|---|
| pawn | knight, rook |
| knight | pawn, knight, bishop, rook, queen |
| bishop | pawn, knight, bishop, rook |
| rook | pawn, knight, bishop, rook |
| queen | pawn, knight, bishop, rook, queen |

The inputs are numbered in blocks, in the order of the loops

```
for attacker side (own, theirs), for attacker (P N B R Q),
    for victim side (own, theirs), for victim (P N B R Q)
```

skipping what is not recorded. Inside a block,

```
index = base + first[from] + popcount(attacks[from] & ((1 << to) - 1))
```

with oriented squares, where `attacks[from]` is what the attacker reaches from
there on an empty board (for a pawn, its two capture squares, and nothing on the
first and last rank; for two pieces of one type and colour, only the squares
above `from`) and `first[from]` counts the pairs of all lower squares.

A threat row is added to accumulator elements `[0, 512)`. The block is not
king-bucketed; only the mirroring depends on the king.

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
acc[i] = l0b[i] + Σ l0w[kps index][i]                           i in [0, 1024)
       + Σ thrw[threat index][i]                                i in [0, 512) only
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
g    = clamp(acc[i + 512] + gate[i], 0, 255)
x[i] = (a * g + 256) >> 9                                       0..127, i in [0, 512)
```

The side to move's 512 values come first, then the other side's.

### Tail

```
b = (side to move has a queen) * 16 + (the other side has one) * 8 + min((men - 2) / 4, 7)
```

with `men` the number of pieces on the board.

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

### Experts

With more than one tail, `out` is a weighted sum. Tail `e` computes `out[e]` from
the same `y` as above, and its weight comes from the encoder's hidden layer `s`
of both perspectives:

```
w[e] = clamp(mixb[e] + Σ_j s_stm[j] * mixs[j][e] + Σ_j s_other[j] * mixn[j][e], 0, 8128)
out  = Σ_e out[e] * w[e]                                        int64
cp   = out * eval_scale / 33826005000
```

### Doubt

A second tail of the same shape, with its own weights, predicts how far off the
evaluation is: the absolute error of the win probability `sigmoid(cp / scale)`.

```
doubt = clamp(out_doubt * 128 / 4161600, 0, 255)                in 1/1024
```

The engine works it out for traces only: no use of it in the search has gained
strength so far ([matches](../nets/README.md#matches)).

### Scales

"One" below is the integer that represents 1.0 at that point of the network.

| tensor | type | scale | note |
|---|---|---|---|
| `l0w`, `thrw` | i8 | 255 | |
| `l0b`, `pk1w`, `pk1b` | i16 | 255 | |
| `pk2w` | i8 | 64.251 = 32 · 255 / (65025 / 512) | hidden "one" is 65025/512, output lands on 255 after `>> 5` |
| `pk2b` | i32 | 255 · 32 | |
| `l1w` | i8 | 64 | input "one" is 65025/512 = 127.002 |
| `l1b` | i32 | 8128.125 | |
| `l2w` | i16 | 4096; columns 16–31 × 1016.016 / 1008.09 | the squared inputs have a different "one" |
| `l2b` | i32 | 1016.016 · 4096 | |
| `l3w` | i16 | 4096 | |
| `l3b` | i32 | 1016.016 · 4096 | `out` "one" is 4161600 |
| `mixs`, `mixn` | i8 | 64 | |
| `mixb` | i32 | 8128.125 | with several tails, `out` "one" is 4161600 · 8128.125 |

Factors that are not powers of two are folded into the weights when the
trainer exports (`saved_format` in `src/bin/train.rs`), so the engine
only ever shifts. The int8 weights are limited to ±127, during training as well:
the forward pass uses the weights as they will be exported, rounded and limited,
and rounds the activations where the integer arithmetic does, while gradients
pass through as if it had not.

## File format

Little-endian. A 64-byte header, then the tensors in this order, then padding
to a multiple of 64 bytes (bullet fills it with its own name; readers ignore
it). Every tensor up to `mixb` starts on a 64-byte boundary, so the large ones can
be used in place from an aligned copy of the file.

```
offset  size  field
     0     8  magic "CHIMAERA"
     8     4  version           = 2
    12     4  accumulator width = 1024
    16     4  king buckets      = 16 (8 × queen on or off)
    20     4  encoder hidden    = 64
    24     4  L1 width          = 16
    28     4  L2 width          = 32
    32     4  output buckets    = 32
    36     4  eval_scale (i32): centipawns per unit of network output
    40     4  threat width      = 512 or 1024
    44     4  experts           = 1 to 8
    48     4  doubt width       = 0 or 32
    52    12  network name, NUL padded
```

| tensor | type | shape | index order |
|---|---|---|---|
| `l0w` | i8 | 12288 × 1024 | `[input][i]` |
| `l0b` | i16 | 1024 | |
| `thrw` | i8 | 53312 × threat width | `[input][i]` |
| `pk1w` | i16 | 101 × 64 | `[input][j]` |
| `pk1b` | i16 | 64 | |
| `pk2w` | i8 | 64 × 512 | `[j][i]` |
| `pk2b` | i32 | 512 | |
| `l1w` | i8 | 1024 × 32 × 16 | `[input][bucket][output]` |
| `l1b` | i32 | 32 × 16 | `[bucket][output]` |
| for each expert: `l2w` | i16 | 32 × 32 × 32 | `[input][bucket][output]` |
| `l2b` | i32 | 32 × 32 | `[bucket][output]` |
| `l3w` | i16 | 32 × 32 | `[input][bucket]` |
| `l3b` | i32 | 32 | |
| with experts: `mixs`, `mixn` | i8 | 64 × experts | `[j][expert]` |
| `mixb` | i32 | experts | |
| with doubt: `l2w`, `l2b`, `l3w`, `l3b` | | as a tail | |

The file is about 40.6 MB with threat rows of 512. A build that sees any other
header value refuses the file; the header carries the dimensions so that a
mismatched engine fails loudly instead of evaluating garbage.

### Output scale

`eval_scale` is written from the trainer's `--scale`, the sigmoid scale that maps
centipawns to win probability. In the file it only sets the unit of the output
and can be changed afterwards. The engine's search margins are in centipawns, so
lower it until the network's centipawns fit them, and embed the result:

```bash
python3 -c "import struct, sys; f = open(sys.argv[1], 'r+b'); f.seek(36); f.write(struct.pack('<i', int(sys.argv[2])))" net.nnue 200
```

### Order of the units

The 512 units of the pairwise activation and the 64 of the encoder's hidden layer
can be put in any order without changing an evaluation, as long as every table is
reordered with them. The engine skips groups of four neighbouring units that are
all zero, so `inspect reorder` puts units together that are active in the same
positions:

```bash
inspect reorder net.nnue out.nnue < search.epd
```

It takes the positions from the search rather than from games, since those are the
ones the engine evaluates: `search.epd` holds 4,000 of them. For `chimaera-v2-5b`
the groups in use fall from 109 to 78 of 256 in L1, and from 14.7 to 11.6 of 16 in
the encoder.

## Engine implementation

### Accumulators are diffed, not replayed

`make_move` does no network work. It marks the child ply "not computed" (a few
byte stores) and nothing else. When a node is evaluated the engine:

1. computes the position's **features** once: the twelve piece bitboards, the
   mailbox, and for each square the pieces that the one on it attacks or defends;
2. walks back to the nearest ancestor whose accumulator for this perspective is
   computed, and uses it if it has the same king bucket and mirror;
3. diffs the two feature sets: `moved = OR(pieces_before ^ pieces_after)` gives
   the squares whose occupant changed. An attack is gone if it is not there any
   more or either end is in `moved`, and likewise for new ones, so for each
   square the changed victims are a few bit operations. Both perspectives share
   this step when they start from the same ancestor;
4. applies all added and removed rows to the ancestor's accumulator in one
   tiled pass (each tile of the accumulator is loaded into registers once, every
   row is applied to it, and it is stored once).

Because the diff is between two *positions*, not along a move list, it bridges
any number of plies at once, pieces that moved and moved back cancel for free,
and nodes that are never evaluated cost nothing. Attacks discovered or blocked
by a move need no special handling.

When that ancestor does not qualify (the king crossed a bucket or the mirror
line), or there is none (this is the root), the source is a **refresh cache**
entry instead: one accumulator plus the features it was built from, per
perspective and per (bucket, mirror). The same diff applies. An unused entry is
the accumulator of the empty board, which is just the bias. If the diff would
touch more rows than building from the bias, the accumulator is built from the
bias.

A null move changes neither the pieces nor their attacks, so the child
shares the parent's accumulator buffers outright.

### Pawn encoder cache

4096 entries per search thread, keyed on the exact pawn bitboards, the
perspective, the mirror flag and the two king zones. A hit costs a hash and a
compare. A miss runs the encoder: 18 row adds of 64, then a 64 × 512 int8
layer. Entries are never matched on a hash alone.

The slot is a full-avalanche hash of both pawn bitboards and the context, and
both perspectives' entries are prefetched before the accumulators are updated.
This cache and the refresh cache outlive a search; about 8% of lookups miss at
depth 12.

### Memory

The rows are the largest cost: a typical update reads 14 threat rows and 6
piece-square rows of a 40 MB table, at places that differ from node to node.

- The rows of both perspectives are looked up, and their loads started, before
  either accumulator is computed. Threat rows are fetched into the second-level
  cache only, since the first level cannot track that many loads at once.
- The network is copied into memory aligned for huge pages, which saves most of
  the address translations on Linux.

### Vector code

| step | AVX-512 | AVX2 | NEON |
|---|---|---|---|
| row add/sub | 16 × `zmm` tiles, rows in pairs | 8 × `ymm` tiles, rows in pairs | 16 × `q` tiles |
| pairwise | `mulhrs_epi16` after `<< 6`, `packus` | same | `vqrdmulh` after `<< 6`, `vqmovun` |
| L1, encoder output | `dpbusd` (VNNI) or `maddubs`+`madd` | `maddubs`+`madd` | `sdot`, or `vmull`+`vpadal` |
| L2 | `madd_epi16` over input pairs | same | `vmlal_n` after `vld2` |

On x86 two int8 rows are widened and applied in one step: interleaving their bytes
and multiplying them by a pair of signs with `maddubs` leaves the int16 sums, so
an added row can share a step with a removed one. `maddubs` takes one unsigned
factor, so the engine adds 128 to every weight of the rows when it loads the
network; that cancels in a pair of opposite signs, and is subtracted once for the
others. The interleaving works inside 128-bit lanes, so the accumulator's elements
are stored in the order it produces, and the bias and the encoder's gate are put
in that order once.

L1 only visits the 4-byte chunks of `x` that are non-zero. The trainer's
`--l1-reg` penalty on the mean of `x` buys that sparsity, and the
[order of the units](#order-of-the-units) makes the most of it. Inputs to every int8
dot product are at most 127, which keeps the `maddubs` intermediates from
saturating and lets NEON treat them as signed.

A build with none of `USE_AVX512`, `USE_AVX2`, `USE_NEON` uses plain loops and
gives the same results.

## Verification

Three forward passes exist and are compared in a chain:

| | where | arithmetic |
|---|---|---|
| bullet's model | `train` | float, rounding where the integers do |
| `QuantNet` | `src/net.rs`, reads `.nnue` | integer, this document |
| engine | `thrawn/src/nnue.cpp` | integer, incremental, SIMD |

```bash
# 1. bullet's model on the CPU against the network it exports, for every variant.
cargo test --release

# 2. The same on the GPU, for a trained network: `train` ends by printing its own
#    evaluations of a few positions next to those of the exported file.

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

`thrawn nnue trace` prints
`eval <cp> | out <raw> | doubt <d> | bucket <b> | nnz <n> | l1 <16 values> | <fen>`
(`doubt` only for a network that has it)
through the same incremental SIMD path the search uses. `nnue verify` walks the
tree below each position with the search's own make/unmake (null moves
included) and requires, at every node, identical accumulators and identical
values at every layer against a from-scratch scalar evaluation.

Steps 3 and 4 pass on AVX-512, AVX2, NEON with and without the dot-product
instructions, and the scalar build, for threat rows of both widths and with
experts and doubt. Repeat them after any change to `nnue.cpp`, `threats.rs`,
`features.rs` or `net.rs`.

## Training

What defines the model on the trainer's side (`src/bin/train.rs`):

- **Data** is viriformat from `thrawn datagen`, or files ending in `.binpack`
  (all of them, not a mixture). Both filters keep positions from ply 16 on that
  are not in check and whose recorded move is quiet: with |score| < 8000 and at
  least three men for viriformat (`src/data.rs`), with |score| <= 10000 for
  binpack.
- **Target**: `wdl * result + (1 - wdl) * sigmoid(score / scale)`.
- **Loss**: squared error on `sigmoid(output)`, plus `l1_reg * mean(x)`. With
  `--doubt 32`, plus the squared error of the predicted `|error|`; `--doubt-leak`
  is the share of that term's gradient that reaches the layers it shares with the
  evaluation (0 leaves the evaluation as it would be without it).
- **Rounding**: the forward pass computes what the integer arithmetic will, with
  gradients passed straight through, so the network is trained as it will be used
  and exporting it costs nothing.
- **Shared parts**: each queen bucket of the tail is the sum of its own weights
  and weights shared by all four, and each piece-square bucket likewise, so that
  rare combinations start from what the common ones have learned.
- **Optimiser**: AdamW, linear warmup then cosine decay, with the weight
  clipping given under [Scales](#scales).
- **Threat block**: starts at zero, so training begins as a plain piece-square
  network and learns threats as a correction.

The [README](../README.md) has the commands, and
[`nets/README.md`](../nets/README.md) the settings of the trained networks.
