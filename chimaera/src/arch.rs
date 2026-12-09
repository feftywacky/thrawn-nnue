//! Layer sizes and quantisation constants. `docs/chimaera_spec.md` explains
//! each one; the engine's `nnue.cpp` carries the same numbers.

/// Accumulator width per perspective.
/// 768 unless the crate is built with `--features w512` or `w1024`. The engine
/// is built for one width too (`make NNUE_WIDTH=...`) and refuses a file of
/// another.
pub const ACC: usize = if cfg!(feature = "w512") {
    512
} else if cfg!(feature = "w1024") {
    1024
} else {
    768
};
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

/// Piece-square block: bucket x (own P N B R Q K, their P N B R Q K) x square.
pub const KPS_PLANE: usize = 12 * 64;
pub const KPS_INPUTS: usize = KING_BUCKETS * KPS_PLANE;
pub const KPS_MAX_ACTIVE: usize = 32;

/// Tension block: flag x (own P N B R Q, their P N B R Q) x square.
pub const TEN_LESSER: usize = 0;
pub const TEN_HANGING: usize = 1;
pub const TEN_PINNED: usize = 2;
pub const TEN_FLAGS: usize = 3;
pub const TEN_PLANE: usize = 10 * 64;
pub const TEN_INPUTS: usize = TEN_FLAGS * TEN_PLANE;
/// Tension rows cover accumulator elements `[0, TEN_WIDTH)`: the first factor
/// of every pairwise product. (The pawn encoder shapes the second.)
pub const TEN_WIDTH: usize = HALF;
/// 30 non-king pieces carry at most one of lesser/hanging, and at most eight
/// pieces per side can be pinned (one per ray from the king).
pub const TEN_MAX_ACTIVE: usize = 48;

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
pub const OUTPUT_BUCKETS: usize = 8;

/// Quantisation. See the spec's "Integer inference" section for how each
/// scale is derived; `export` applies them.
pub const QA: i32 = 255; // accumulator, tension and encoder first layer (i16)
pub const PK_OUT_SHIFT: u32 = 5; // encoder output: (sum + 16) >> 5 lands on the accumulator scale
pub const Q1: i32 = 64; // L1 weights (i8)
pub const Q2: i32 = 4096; // L2 weights (i16)
pub const Q3: i32 = 4096; // L3 weights (i16)

/// Output bucket of a position with `pieces` men on the board.
pub const fn output_bucket(pieces: u32) -> usize {
    ((pieces - 2) / 4) as usize
}
