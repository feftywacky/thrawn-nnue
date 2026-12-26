//! Input features, computed from a side-to-move-relative board.
//!
//! Squares are a1 = 0 .. h8 = 63. Colour 0 is the side to move and plays up the
//! board (bulletformat's `ChessBoard` layout); every definition below is
//! colour-symmetric, so the engine's absolute-colour computation yields the
//! same indices.

use bulletformat::ChessBoard;

use crate::{
    arch::*,
    threats::{self, for_each_threat},
};

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

/// Piece placement: `colour[0]` moves up the board.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Board {
    pub colour: [u64; 2],
    pub piece: [u64; 6],
}

impl Board {
    pub fn from_chessboard(pos: &ChessBoard) -> Self {
        let mut board = Self::default();
        for (piece, square) in pos.into_iter() {
            let bit = 1u64 << square;
            board.colour[usize::from(piece >> 3)] |= bit;
            board.piece[usize::from(piece & 7)] |= bit;
        }
        board
    }

    pub fn occupied(&self) -> u64 {
        self.colour[0] | self.colour[1]
    }

    pub fn of(&self, colour: usize, piece: usize) -> u64 {
        self.colour[colour] & self.piece[piece]
    }

    pub fn king_square(&self, colour: usize) -> usize {
        self.of(colour, KING).trailing_zeros() as usize
    }
}

pub fn squares(mut bb: u64, mut f: impl FnMut(usize)) {
    while bb != 0 {
        f(bb.trailing_zeros() as usize);
        bb &= bb - 1;
    }
}

pub fn pawn_attacks(pawns: u64, colour: usize) -> u64 {
    if colour == 0 {
        ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
    } else {
        ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7)
    }
}

/// How one side looks at the board: vertical flip so its own back rank is
/// rank 1, horizontal mirror so its own king stands on files e..h.
#[derive(Clone, Copy)]
pub struct View {
    xor: usize,
    pub bucket: usize,
    /// 0 when the (mirrored) own king is on files e-f, 1 on files g-h.
    own_zone: usize,
}

impl View {
    pub fn new(board: &Board, colour: usize) -> Self {
        let king = board.king_square(colour);
        let flip = if colour == 0 { 0 } else { 56 };
        let mirror = if king & 7 < 4 { 7 } else { 0 };
        let xor = flip ^ mirror;
        let oriented = king ^ xor;
        let king_index = (oriented >> 3) * 4 + (oriented & 7) - 4;
        let facing_queen = usize::from(board.of(colour ^ 1, QUEEN) != 0);
        Self {
            xor,
            bucket: facing_queen * KING_BUCKETS + KING_BUCKET[king_index],
            own_zone: ((oriented & 7) - 4) / 2,
        }
    }

    /// The board as it is.
    #[cfg(test)]
    pub fn identity() -> Self {
        Self { xor: 0, bucket: 0, own_zone: 0 }
    }

    pub fn orient(&self, square: usize) -> usize {
        square ^ self.xor
    }
}

/// Active feature indices of one perspective, unordered.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Features {
    pub kps: Vec<i32>,
    pub thr: Vec<i32>,
    pub pk: Vec<i32>,
}

impl Features {
    pub fn sorted(mut self) -> Self {
        self.kps.sort_unstable();
        self.thr.sort_unstable();
        self.pk.sort_unstable();
        self
    }
}

/// Calls `kps` and `pk` once per active feature of `colour`'s perspective.
pub fn map_placement(
    board: &Board,
    view: &View,
    colour: usize,
    mut kps: impl FnMut(usize),
    mut pk: impl FnMut(usize),
) {
    for side in 0..2 {
        let rel = usize::from(side != colour);
        for piece in PAWN..=KING {
            let plane = view.bucket * KPS_PLANE + (rel * 6 + piece) * 64;
            squares(board.of(side, piece), |sq| kps(plane + view.orient(sq)));
        }
    }

    squares(board.of(colour, PAWN), |sq| pk(PK_OWN_PAWN + view.orient(sq) - 8));
    squares(board.of(colour ^ 1, PAWN), |sq| pk(PK_THEIR_PAWN + view.orient(sq) - 8));
    pk(PK_OWN_ZONE + view.own_zone);
    pk(PK_THEIR_ZONE + PK_THEIR_ZONE_OF_FILE[view.orient(board.king_square(colour ^ 1)) & 7]);
}

/// Both perspectives' features: `[side to move, other side]`.
pub fn extract(board: &Board) -> [Features; 2] {
    let mut out = [Features::default(), Features::default()];
    let views = [View::new(board, 0), View::new(board, 1)];
    for (colour, features) in out.iter_mut().enumerate() {
        map_placement(
            board,
            &views[colour],
            colour,
            |i| features.kps.push(i as i32),
            |i| features.pk.push(i as i32),
        );
    }
    for_each_threat(board, |threat| {
        for (colour, features) in out.iter_mut().enumerate() {
            features.thr.push(threats::input(&threat, &views[colour], colour) as i32);
        }
    });
    out
}

/// The output bucket of a side-to-move-relative board.
pub fn bucket(board: &Board) -> usize {
    output_bucket(board.occupied().count_ones(), board.of(0, QUEEN) != 0, board.of(1, QUEEN) != 0)
}

/// Parses a FEN into the side-to-move-relative board used everywhere here.
pub fn board_from_fen(fen: &str) -> Result<Board, String> {
    let pos: ChessBoard = format!("{fen} | 0 | 0.5").parse()?;
    Ok(Board::from_chessboard(&pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    #[test]
    fn startpos_is_symmetric_and_quiet() {
        let board = board_from_fen(START).unwrap();
        let [stm, ntm] = extract(&board).map(Features::sorted);
        assert_eq!(stm, ntm);
        assert_eq!(stm.kps.len(), 32);
        assert_eq!(stm.pk.len(), 18);
        // King on e1 is already on files e..h: king bucket 0, no mirror, and
        // the opponent has a queen.
        let plane = KING_BUCKETS * KPS_PLANE;
        assert!(stm.kps.contains(&((plane + KING * 64 + 4) as i32)));
        assert!(stm.kps.contains(&((plane + (6 + KING) * 64 + 60) as i32)));
        // Each side: the rooks defend a knight and a pawn each, the knights a
        // pawn, the bishops two pawns, the queen a bishop and three pawns.
        assert_eq!(stm.thr.len(), 2 * (4 + 2 + 4 + 4));
    }

    #[test]
    fn colour_flip_swaps_perspectives() {
        // The same position with colours reversed and the other side to move.
        let white = board_from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
        let black = board_from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3").unwrap();
        assert_eq!(extract(&white).map(Features::sorted), extract(&black).map(Features::sorted));
    }

    #[test]
    fn queens_choose_the_buckets() {
        // Only the side to move has a queen: its opponent faces one.
        let board = board_from_fen("3rk3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        assert_eq!(bucket(&board), 2 * MEN_BUCKETS);
        assert_eq!([0, 1].map(|colour| View::new(&board, colour).bucket), [0, KING_BUCKETS]);
    }
}
