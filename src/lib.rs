//! Chimaera: Thrawn's NNUE architecture.
//!
//! This crate is the training side of the contract in `docs/chimaera_spec.md`.
//! Everything the engine must reproduce bit-for-bit lives here: the layer
//! sizes, the quantisation constants, the input feature indexing and a plain
//! integer reference of the forward pass.

pub mod arch;
pub mod data;
pub mod features;
pub mod net;
pub mod threats;

/// Positions printed by `train` (float model) and `inspect eval` (references)
/// so the three forward passes can be compared by eye and by script.
pub const PROBE_FENS: [&str; 12] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "4k3/1b6/8/n1p3B1/1P1Q4/8/8/1R2K3 w - - 0 1",
    "4r1k1/8/8/8/4N3/8/8/4K3 b - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/pp3k2/2p2p2/3p4/3P4/2P2P2/PP3K2/8 b - - 0 1",
    "8/3k4/8/8/8/8/4P3/4K3 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
];
