//! Position filter shared by the trainer and the dataset tools.

use viriformat::chess::{board::Board, chessmove::Move};

/// Scores at or beyond this are mate scores or adjudication-level wins: the
/// result label already says everything they could.
pub const MAX_ABS_SCORE: i32 = 8000;
/// Earlier plies are still inside the randomised opening.
pub const MIN_PLY: usize = 16;

/// Whether a recorded position is used for training. `score` is white-relative
/// engine centipawns, `mv` the move played from the position.
///
/// A static evaluation is only ever asked for in quiet positions, so positions
/// in check and positions whose best move is a capture or promotion are
/// dropped: their search score describes the position after the tactic.
pub fn should_keep(board: &Board, mv: Move, score: i16, _wdl: f32) -> bool {
    board.ply() >= MIN_PLY
        && i32::from(score).abs() < MAX_ABS_SCORE
        && board.pieces.occupied().count() >= 3
        && !board.in_check()
        && !board.is_tactical(mv)
}
