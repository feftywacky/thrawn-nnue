//! Threat inputs: which piece attacks which, and from where to where.
//!
//! An input is one attacker on its square attacking (or defending) one victim
//! on its square; sliders stop at the first piece. Kings are neither: their
//! own block knows where they are, and a net is not asked about checks.
//!
//! A pair is stored once. When the attack is mutual by geometry, only one
//! direction exists:
//! - a pawn and the bishop or queen diagonally in front of it: seen from the
//!   slider;
//! - a queen and the bishop or rook on a shared line: seen from the queen;
//! - two pieces of the same type: once per pair. For two colours the first
//!   square is the perspective's own piece; for one colour it is the lower one.
//!
//! Pawns attacking pawns are left to the pawn encoder.

use std::sync::LazyLock;

use montyformat::chess::Attacks;

use crate::{
    arch::THR_INPUTS,
    features::{BISHOP, Board, KNIGHT, PAWN, QUEEN, ROOK, View, pawn_attacks, squares},
};

/// Attackers, and victims: P N B R Q.
const TYPES: usize = 5;

/// Whether `victim` is recorded when attacked by `attacker`.
const fn recorded(attacker: usize, victim: usize) -> bool {
    match attacker {
        PAWN => victim == KNIGHT || victim == ROOK,
        BISHOP | ROOK => victim != QUEEN,
        _ => true,
    }
}

/// One attack, in the squares of a side-to-move-relative board.
#[derive(Clone, Copy, Debug)]
pub struct Threat {
    /// Colour, type and square of the attacker and of the victim.
    pub attacker: (usize, usize, usize),
    pub victim: (usize, usize, usize),
}

/// Numbers the squares one kind of piece attacks on an empty board:
/// `first[from] + (attacked squares below to)`.
#[derive(Clone)]
struct Pairs {
    attacks: [u64; 64],
    first: [usize; 64],
    count: usize,
}

impl Pairs {
    fn new(attacks: impl Fn(usize) -> u64) -> Self {
        let mut pairs = Self { attacks: [0; 64], first: [0; 64], count: 0 };
        for from in 0..64 {
            pairs.attacks[from] = attacks(from);
            pairs.first[from] = pairs.count;
            pairs.count += pairs.attacks[from].count_ones() as usize;
        }
        pairs
    }

    fn index(&self, from: usize, to: usize) -> usize {
        debug_assert!(self.attacks[from] >> to & 1 == 1);
        self.first[from] + (self.attacks[from] & ((1 << to) - 1)).count_ones() as usize
    }
}

struct Tables {
    /// Own and their pawns, whose attacks point in opposite directions.
    pawns: [Pairs; 2],
    /// By type; the pawn entry is unused.
    pieces: Vec<Pairs>,
    /// The same, keeping only the pairs with `from < to`.
    ascending: Vec<Pairs>,
    /// First input of each [attacker is theirs][type][victim is theirs][type].
    base: [[[[usize; TYPES]; 2]; TYPES]; 2],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let ranks_2_to_7 = 0x00FF_FFFF_FFFF_FF00u64;
    let empty_board = |piece: usize, from: usize| match piece {
        KNIGHT => Attacks::knight(from),
        BISHOP => Attacks::bishop(from, 0),
        ROOK => Attacks::rook(from, 0),
        QUEEN => Attacks::queen(from, 0),
        _ => 0,
    };
    let pawns = [0, 1].map(|colour| Pairs::new(|from| pawn_attacks((1u64 << from) & ranks_2_to_7, colour)));
    let pieces: Vec<_> = (0..TYPES).map(|piece| Pairs::new(|from| empty_board(piece, from))).collect();
    let ascending: Vec<_> =
        (0..TYPES).map(|piece| Pairs::new(|from| empty_board(piece, from) & (!1u64 << from))).collect();

    let mut base = [[[[usize::MAX; TYPES]; 2]; TYPES]; 2];
    let mut next = 0;
    for attacker_side in 0..2 {
        for attacker in 0..TYPES {
            for victim_side in 0..2 {
                for victim in 0..TYPES {
                    if !recorded(attacker, victim) {
                        continue;
                    }
                    let count = if attacker == PAWN {
                        pawns[attacker_side].count
                    } else if attacker != victim {
                        pieces[attacker].count
                    } else if attacker_side == victim_side {
                        ascending[attacker].count
                    } else if attacker_side == 0 {
                        pieces[attacker].count
                    } else {
                        continue; // the same pair, already counted from the own side
                    };
                    base[attacker_side][attacker][victim_side][victim] = next;
                    next += count;
                }
            }
        }
    }
    assert_eq!(next, THR_INPUTS);
    Tables { pawns, pieces, ascending, base }
});

/// Calls `f` once per recorded attack on the board.
pub fn for_each_threat(board: &Board, mut f: impl FnMut(Threat)) {
    let occupied = board.occupied();
    for side in 0..2 {
        for piece in PAWN..=QUEEN {
            squares(board.of(side, piece), |from| {
                let attacks = match piece {
                    PAWN => pawn_attacks(1 << from, side),
                    KNIGHT => Attacks::knight(from),
                    BISHOP => Attacks::bishop(from, occupied),
                    ROOK => Attacks::rook(from, occupied),
                    _ => Attacks::queen(from, occupied),
                };
                for victim_side in 0..2 {
                    for victim in (PAWN..=QUEEN).filter(|&victim| recorded(piece, victim)) {
                        let mut victims = attacks & board.of(victim_side, victim);
                        if piece == victim {
                            // A mutual attack: keep one of its two directions.
                            victims &= match (side == victim_side, side) {
                                (true, _) => !1u64 << from,
                                (false, 0) => !0,
                                (false, _) => 0,
                            };
                        }
                        squares(victims, |to| {
                            f(Threat { attacker: (side, piece, from), victim: (victim_side, victim, to) })
                        });
                    }
                }
            });
        }
    }
}

/// The input of a threat as `colour`, whose view of the board is `view`, sees it.
pub fn input(threat: &Threat, view: &View, colour: usize) -> usize {
    let tables = &*TABLES;
    let (mut from, mut to) = (threat.attacker, threat.victim);
    // Two pieces of one type attacking each other: the own piece comes first.
    if from.1 == to.1 && from.0 != to.0 && from.0 != colour {
        std::mem::swap(&mut from, &mut to);
    }
    let (own_from, own_to) = (view.orient(from.2), view.orient(to.2));
    let (from_side, to_side) = (usize::from(from.0 != colour), usize::from(to.0 != colour));
    let pair = if from.1 == PAWN {
        tables.pawns[from_side].index(own_from, own_to)
    } else if from.1 == to.1 && from.0 == to.0 {
        tables.ascending[from.1].index(own_from.min(own_to), own_from.max(own_to))
    } else {
        tables.pieces[from.1].index(own_from, own_to)
    };
    tables.base[from_side][from.1][to_side][to.1] + pair
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::board_from_fen;

    fn square(name: &str) -> usize {
        let b = name.as_bytes();
        (b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize
    }

    fn threats(fen: &str) -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        for_each_threat(&board_from_fen(fen).unwrap(), |t| found.push((t.attacker.2, t.victim.2)));
        found.sort_unstable();
        found
    }

    fn pairs(expected: &[(&str, &str)]) -> Vec<(usize, usize)> {
        let mut pairs: Vec<_> = expected.iter().map(|(a, b)| (square(a), square(b))).collect();
        pairs.sort_unstable();
        pairs
    }

    #[test]
    fn every_input_is_reached_once() {
        // Every attacker, victim and pair of squares, on boards that hold
        // nothing else.
        let mut hits = vec![0u32; THR_INPUTS];
        let view = View::identity();
        for attacker in PAWN..=QUEEN {
            for victim in PAWN..=QUEEN {
                for (side, victim_side) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    for from in 0..64usize {
                        for to in (0..64usize).filter(|&to| to != from) {
                            if (attacker == PAWN && !(8..56).contains(&from)) || (victim == PAWN && !(8..56).contains(&to)) {
                                continue;
                            }
                            let mut board = Board::default();
                            board.colour[side] |= 1 << from;
                            board.piece[attacker] |= 1 << from;
                            board.colour[victim_side] |= 1 << to;
                            board.piece[victim] |= 1 << to;
                            for_each_threat(&board, |t| {
                                if t.attacker == (side, attacker, from) {
                                    hits[input(&t, &view, 0)] += 1;
                                }
                            });
                        }
                    }
                }
            }
        }
        // Inputs with a pawn victim on the first or last rank cannot occur.
        assert!(hits.iter().all(|&n| n <= 1));
        assert!(hits.iter().filter(|&&n| n == 1).count() > THR_INPUTS * 9 / 10);
    }

    #[test]
    fn one_direction_per_mutual_attack() {
        // The queen on d4 attacks c5, g7 and, seen from the queen only, the
        // bishop on g7 attacks back. The c5 pawn attacks the queen: not recorded.
        assert_eq!(threats("4k3/6b1/8/2p5/3Q4/8/8/4K3 w - - 0 1"), pairs(&[("d4", "c5"), ("d4", "g7")]));
        // Rooks facing each other, one of each colour: from the side to move.
        assert_eq!(threats("4k3/r7/8/8/8/8/R7/4K3 w - - 0 1"), pairs(&[("a2", "a7")]));
        // A pawn hitting a knight and a rook; the rook sees the pawn's defender only.
        assert_eq!(threats("4k3/8/8/2n1r3/3P4/8/8/4K3 w - - 0 1"), pairs(&[("d4", "c5"), ("d4", "e5"), ("e5", "c5")]));
    }
}
