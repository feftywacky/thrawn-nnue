//! Input features, computed from a side-to-move-relative board.
//!
//! Squares are a1 = 0 .. h8 = 63. Colour 0 is the side to move and plays up the
//! board (bulletformat's `ChessBoard` layout); every definition below is
//! colour-symmetric, so the engine's absolute-colour computation yields the
//! same indices.

use bulletformat::ChessBoard;
use montyformat::chess::Attacks;

use crate::arch::*;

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

fn squares(mut bb: u64, mut f: impl FnMut(usize)) {
    while bb != 0 {
        f(bb.trailing_zeros() as usize);
        bb &= bb - 1;
    }
}

fn pawn_attacks(pawns: u64, colour: usize) -> u64 {
    if colour == 0 {
        ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
    } else {
        ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7)
    }
}

/// Squares attacked by one colour, split by attacker class. Sliders stop at the
/// first piece of either colour; there is no x-ray.
#[derive(Clone, Copy, Default)]
struct AttackSet {
    pawn: u64,
    minor: u64,
    rook: u64,
    all: u64,
}

fn attack_set(board: &Board, colour: usize) -> AttackSet {
    let occ = board.occupied();
    let mut set = AttackSet { pawn: pawn_attacks(board.of(colour, PAWN), colour), ..Default::default() };

    squares(board.of(colour, KNIGHT), |sq| set.minor |= Attacks::knight(sq));
    squares(board.of(colour, BISHOP), |sq| set.minor |= Attacks::bishop(sq, occ));
    squares(board.of(colour, ROOK), |sq| set.rook |= Attacks::rook(sq, occ));

    let mut rest = Attacks::king(board.king_square(colour));
    squares(board.of(colour, QUEEN), |sq| rest |= Attacks::queen(sq, occ));

    set.all = set.pawn | set.minor | set.rook | rest;
    set
}

/// Pieces of `colour` that are the only piece between their own king and an
/// enemy slider aimed at it.
fn pinned(board: &Board, colour: usize) -> u64 {
    let them = colour ^ 1;
    let occ = board.occupied();
    let king = board.king_square(colour);

    let rook_like = board.of(them, ROOK) | board.of(them, QUEEN);
    let bishop_like = board.of(them, BISHOP) | board.of(them, QUEEN);

    let mut result = 0;
    squares(Attacks::rook(king, 0) & rook_like, |sniper| {
        let between = Attacks::rook(king, 1 << sniper) & Attacks::rook(sniper, 1 << king) & occ;
        if between.count_ones() == 1 {
            result |= between & board.colour[colour];
        }
    });
    squares(Attacks::bishop(king, 0) & bishop_like, |sniper| {
        let between = Attacks::bishop(king, 1 << sniper) & Attacks::bishop(sniper, 1 << king) & occ;
        if between.count_ones() == 1 {
            result |= between & board.colour[colour];
        }
    });
    result
}

/// The three tension planes, each over both colours' non-king pieces.
///
/// - lesser:  attacked by an enemy piece of a cheaper class (pawn < minor < rook < queen)
/// - hanging: attacked by any enemy piece, defended by none, and not `lesser`
/// - pinned:  absolutely pinned to its own king
pub fn tension(board: &Board) -> [u64; TEN_FLAGS] {
    let attacks = [attack_set(board, 0), attack_set(board, 1)];
    let mut planes = [0u64; TEN_FLAGS];

    for colour in 0..2 {
        let enemy = attacks[colour ^ 1];
        let minors = board.of(colour, KNIGHT) | board.of(colour, BISHOP);
        let rooks = board.of(colour, ROOK);
        let queens = board.of(colour, QUEEN);

        let lesser =
            ((minors | rooks | queens) & enemy.pawn) | ((rooks | queens) & enemy.minor) | (queens & enemy.rook);
        let non_king = board.colour[colour] & !board.piece[KING];
        let hanging = non_king & enemy.all & !attacks[colour].all & !lesser;

        planes[TEN_LESSER] |= lesser;
        planes[TEN_HANGING] |= hanging;
        planes[TEN_PINNED] |= pinned(board, colour);
    }

    planes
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
        Self { xor, bucket: KING_BUCKET[king_index], own_zone: ((oriented & 7) - 4) / 2 }
    }

    pub fn orient(&self, square: usize) -> usize {
        square ^ self.xor
    }
}

/// Active feature indices of one perspective, unordered.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Features {
    pub kps: Vec<i32>,
    pub ten: Vec<i32>,
    pub pk: Vec<i32>,
}

impl Features {
    pub fn sorted(mut self) -> Self {
        self.kps.sort_unstable();
        self.ten.sort_unstable();
        self.pk.sort_unstable();
        self
    }
}

/// Calls `kps`, `ten` and `pk` once per active feature of `colour`'s perspective.
pub fn map_features(
    board: &Board,
    planes: &[u64; TEN_FLAGS],
    colour: usize,
    mut kps: impl FnMut(usize),
    mut ten: impl FnMut(usize),
    mut pk: impl FnMut(usize),
) {
    let view = View::new(board, colour);

    for side in 0..2 {
        let rel = usize::from(side != colour);
        for piece in PAWN..=KING {
            let plane = view.bucket * KPS_PLANE + (rel * 6 + piece) * 64;
            squares(board.of(side, piece), |sq| kps(plane + view.orient(sq)));
        }
        for piece in PAWN..=QUEEN {
            let pieces = board.of(side, piece);
            for (flag, tension) in planes.iter().enumerate() {
                let plane = flag * TEN_PLANE + (rel * 5 + piece) * 64;
                squares(pieces & tension, |sq| ten(plane + view.orient(sq)));
            }
        }
    }

    squares(board.of(colour, PAWN), |sq| pk(PK_OWN_PAWN + view.orient(sq) - 8));
    squares(board.of(colour ^ 1, PAWN), |sq| pk(PK_THEIR_PAWN + view.orient(sq) - 8));
    pk(PK_OWN_ZONE + view.own_zone);
    pk(PK_THEIR_ZONE + PK_THEIR_ZONE_OF_FILE[view.orient(board.king_square(colour ^ 1)) & 7]);
}

/// Both perspectives' features: `[side to move, other side]`.
pub fn extract(board: &Board) -> [Features; 2] {
    let planes = tension(board);
    let mut out = [Features::default(), Features::default()];
    for (colour, features) in out.iter_mut().enumerate() {
        map_features(
            board,
            &planes,
            colour,
            |i| features.kps.push(i as i32),
            |i| features.ten.push(i as i32),
            |i| features.pk.push(i as i32),
        );
    }
    out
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
        assert!(stm.ten.is_empty());
        // King on e1 is already on files e..h: bucket 0, no mirror.
        assert!(stm.kps.contains(&((KING * 64 + 4) as i32)));
        assert!(stm.kps.contains(&(((6 + KING) * 64 + 60) as i32)));
    }

    #[test]
    fn colour_flip_swaps_perspectives() {
        // The same position with colours reversed and the other side to move.
        let white = board_from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
        let black = board_from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3").unwrap();
        assert_eq!(extract(&white).map(Features::sorted), extract(&black).map(Features::sorted));
    }

    #[test]
    fn tension_flags() {
        // The c5 pawn attacks the d4 queen and the b4 pawn attacks the a5
        // knight: both are attacked by something cheaper.
        let board = board_from_fen("4k3/1b6/8/n1p3B1/1P1Q4/8/8/1R2K3 w - - 0 1").unwrap();
        let planes = tension(&board);
        let bit = |s: &str| {
            let b = s.as_bytes();
            1u64 << ((b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize)
        };
        assert_eq!(planes[TEN_LESSER], bit("d4") | bit("a5"));
        // b4 is attacked by c5 but defended by the rook and queen. c5 is
        // attacked by b4 and d4 and defended by nothing. b7 is not attacked:
        // b4 blocks the rook.
        assert_eq!(planes[TEN_HANGING], bit("c5"));
        assert_eq!(planes[TEN_PINNED], 0);

        // Knight e4 is pinned to the e1 king by the e8 rook.
        let board = board_from_fen("4r1k1/8/8/8/4N3/8/8/4K3 w - - 0 1").unwrap();
        let planes = tension(&board);
        assert_eq!(planes[TEN_PINNED], bit("e4"));
        assert_eq!(planes[TEN_HANGING], bit("e4"));
    }
}
