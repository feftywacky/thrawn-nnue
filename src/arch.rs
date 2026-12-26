//! Layer sizes and quantisation constants. `docs/chimaera_spec.md` explains
//! each one; the engine's `nnue.cpp` carries the same numbers.

/// Accumulator width per perspective.
pub const ACC: usize = 1024;
/// Width of one perspective's pairwise output: `ACC / 2`.
pub const HALF: usize = ACC / 2;

/// King buckets for the piece-square block, indexed by the oriented king
/// square (own back rank first, files e..h).
pub const KING_BUCKETS: usize = 8;
#[rustfmt::skip]
pub const KING_BUCKET: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];

/// Piece-square block: (opponent has a queen, king bucket) x (own P N B R Q K,
/// their P N B R Q K) x square.
pub const KPS_PLANE: usize = 12 * 64;
pub const KPS_BUCKETS: usize = 2 * KING_BUCKETS;
pub const KPS_INPUTS: usize = KPS_BUCKETS * KPS_PLANE;
pub const KPS_MAX_ACTIVE: usize = 32;

/// Threat block: one input per (attacker, its square, victim, its square); see
/// `threats.rs` for which pairs are kept and how they are numbered.
pub const THR_INPUTS: usize = 53312;
/// Room for the active threats of one position, of which training positions have
/// 10 on average and rarely more than 45. The trainer drops what does not fit.
pub const THR_MAX_ACTIVE: usize = 64;

/// Pawn encoder inputs: own pawns, their pawns, and the wing each king is on.
/// Kings enter only as coarse zones so that the encoder's input changes rarely
/// in a search tree and its output can be cached per pawn structure.
pub const PK_OWN_PAWN: usize = 0;
pub const PK_THEIR_PAWN: usize = 48;
/// Own king (always on files e..h after mirroring): files e-f, files g-h.
pub const PK_OWN_ZONE: usize = 96;
/// Their king, in the same mirrored frame: files a-c, d-e, f-h.
pub const PK_THEIR_ZONE: usize = 98;
pub const PK_THEIR_ZONE_OF_FILE: [usize; 8] = [0, 0, 0, 1, 1, 2, 2, 2];
pub const PK_INPUTS: usize = 101;
pub const PK_MAX_ACTIVE: usize = 18;
/// Hidden width of the pawn encoder. Its output width is `HALF`.
pub const PK_HIDDEN: usize = 64;

pub const L1: usize = 16;
pub const L2: usize = 32;
/// Output buckets: (side to move has a queen, other side has a queen) x men.
pub const MEN_BUCKETS: usize = 8;
pub const QUEEN_STATES: usize = 4;
pub const OUTPUT_BUCKETS: usize = QUEEN_STATES * MEN_BUCKETS;

/// Quantisation. See the spec's "Integer inference" section for how each
/// scale is derived; `export` applies them.
pub const QA: i32 = 255; // accumulators and encoder first layer
pub const PK_OUT_SHIFT: u32 = 5; // encoder output: (sum + 16) >> 5 lands on the accumulator scale
pub const Q1: i32 = 64; // L1 weights (i8)
pub const Q2: i32 = 4096; // L2 weights (i16)
pub const Q3: i32 = 4096; // L3 weights (i16)

/// Output bucket of a position with `men` pieces on the board.
pub const fn output_bucket(men: u32, own_queen: bool, their_queen: bool) -> usize {
    (own_queen as usize * 2 + their_queen as usize) * MEN_BUCKETS + ((men - 2) / 4) as usize
}
