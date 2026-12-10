//! Dataset tooling for viriformat files.
//!
//!   inspect stats <file.vf>...       games, positions, results, score spread,
//!                                    repeated positions; replays every move and
//!                                    checks it is legal
//!   inspect dedup <out.vf> <file.vf>...   copies every distinct game once (a
//!                                    game repeats another if it has the same
//!                                    start position and the same moves)
//!   inspect fit-scale <file.vf>...   sigmoid scale K that best maps score to result
//!   inspect dump <file.vf> <n>       first n kept positions as "FEN | score | result"
//!   inspect features                 FENs on stdin -> feature indices, for
//!                                    comparing against the engine's `nnue features`
//!   inspect eval <net.nnue>          FENs on stdin (or the built-in probe set)
//!                                    -> integer reference evaluation
//!   inspect eval-raw <raw.bin> <scale>   the same through the float weights
//!   inspect compare <raw.bin> <net.nnue> <file.vf>   quantisation error of the
//!                                    integer network over a dataset's positions
//!   inspect loss <net.nnue> <wdl> <file.vf>...   the training loss of the
//!                                    integer network on data it was not trained on

use std::{
    fs::File,
    io::{BufRead, BufReader},
};

use std::io::IsTerminal;

use chimaera::{
    data::should_keep,
    features::{Features, board_from_fen, extract},
    net::{FloatNet, QuantNet},
};
use viriformat::dataformat::Game;

fn for_each_game(paths: &[String], mut f: impl FnMut(&Game)) {
    for path in paths {
        let file = File::open(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut buffer = Vec::new();
        while !reader.fill_buf().unwrap().is_empty() {
            match Game::deserialise_from(&mut reader, std::mem::take(&mut buffer)) {
                Ok(game) => {
                    f(&game);
                    buffer = game.into_move_buffer();
                }
                Err(e) => {
                    eprintln!("{path}: stopped at a truncated or malformed game ({e})");
                    break;
                }
            }
        }
    }
}

fn wdl_value(game: &Game) -> f32 {
    f32::from(game.initial_position.unpack().2) / 2.0
}

fn stats(paths: &[String]) {
    let mut games = 0u64;
    let mut positions = 0u64;
    let mut kept = 0u64;
    let mut illegal = 0u64;
    let mut results = [0u64; 3];
    let mut piece_hist = [0u64; 33];
    let mut bucket_hist = [0u64; 8];
    // |score| of kept positions, in 100cp bins, last bin open-ended.
    let mut score_hist = [0u64; 11];
    let mut sum_abs = 0f64;
    let mut longest = 0usize;
    // Repeated positions, counted on the one in eight whose key ends in three
    // zero bits: a position is either always in that sample or never, so the
    // repeated fraction of the sample is the repeated fraction of the data.
    // [0] is every kept position, [1] those with at most LATE_PIECES pieces,
    // which distinct games should hardly ever share.
    const LATE_PIECES: usize = 24;
    let mut sampled = [0u64; 2];
    let mut seen = [std::collections::HashSet::<u64>::new(), std::collections::HashSet::new()];
    let mut kept_per_file = Vec::with_capacity(paths.len());

    for path in paths {
        let kept_before = kept;
        for_each_game(std::slice::from_ref(path), |game| {
            games += 1;
            positions += game.len() as u64;
            longest = longest.max(game.len());
            let wdl = wdl_value(game);
            results[(wdl * 2.0) as usize] += 1;

            let (mut board, _, _, _) = game.initial_position.unpack();
            for (mv, score) in &game.moves {
                let score = score.get();
                if !board.legal_moves().contains(mv) {
                    illegal += 1;
                    break;
                }
                if should_keep(&board, *mv, score, wdl) {
                    kept += 1;
                    let pieces = board.pieces.occupied().count() as usize;
                    piece_hist[pieces] += 1;
                    bucket_hist[chimaera::arch::output_bucket(pieces as u32)] += 1;
                    let abs = f64::from(score).abs();
                    sum_abs += abs;
                    score_hist[((abs / 100.0) as usize).min(10)] += 1;

                    let key = board.zobrist_key();
                    if key & 7 == 0 {
                        for class in 0..(if pieces <= LATE_PIECES { 2 } else { 1 }) {
                            sampled[class] += 1;
                            seen[class].insert(key);
                        }
                    }
                }
                board.make_move_simple(*mv);
            }
        });
        kept_per_file.push(kept - kept_before);
    }

    println!("games            {games}");
    println!("positions        {positions}");
    println!("kept by filter   {kept} ({:.1}%)", 100.0 * kept as f64 / positions.max(1) as f64);
    println!("illegal moves    {illegal}");
    println!("longest game     {longest} plies");
    let total = games.max(1) as f64;
    println!(
        "results          white {:.1}%  draw {:.1}%  black {:.1}%",
        100.0 * results[2] as f64 / total,
        100.0 * results[1] as f64 / total,
        100.0 * results[0] as f64 / total
    );
    println!("mean |score|     {:.0} cp (kept positions)", sum_abs / kept.max(1) as f64);
    let repeated =
        |class: usize| 100.0 * (sampled[class] - seen[class].len() as u64) as f64 / sampled[class].max(1) as f64;
    println!("repeated         {:.1}% of kept positions occur earlier in the data", repeated(0));
    println!(
        "repeated late    {:.1}% of those with at most {LATE_PIECES} pieces (games played twice show up here)",
        repeated(1)
    );
    println!("|score| bins of 100cp, last is 1000+:");
    println!("  {:?}", score_hist);
    println!("kept positions per output bucket:");
    println!("  {:?}", bucket_hist);
    println!("kept positions by piece count (2..=32):");
    println!("  {:?}", &piece_hist[2..]);
    // One line per file, for scripts that train on a subset of the files.
    if paths.len() > 1 {
        for (path, kept) in paths.iter().zip(&kept_per_file) {
            println!("FILE {kept} {path}");
        }
    }
}

/// Positions the filter keeps, per file and in total, and nothing else: the
/// pass a training run needs to know how long an epoch is. Several times
/// faster than `stats`, which also checks every move for legality.
fn count(paths: &[String]) {
    let mut total = 0u64;
    for path in paths {
        let mut kept = 0u64;
        for_each_game(std::slice::from_ref(path), |game| {
            let wdl = wdl_value(game);
            let (mut board, _, _, _) = game.initial_position.unpack();
            for (mv, score) in &game.moves {
                if should_keep(&board, *mv, score.get(), wdl) {
                    kept += 1;
                }
                board.make_move_simple(*mv);
            }
        });
        println!("FILE {kept} {path}");
        total += kept;
    }
    println!("KEPT {total}");
}

fn fit_scale(paths: &[String]) {
    // (white-relative score, white-relative result) of every kept position.
    let mut samples: Vec<(f32, f32)> = Vec::new();
    for_each_game(paths, |game| {
        let wdl = wdl_value(game);
        let (mut board, _, _, _) = game.initial_position.unpack();
        for (mv, score) in &game.moves {
            let score = score.get();
            if should_keep(&board, *mv, score, wdl) {
                samples.push((f32::from(score), wdl));
            }
            board.make_move_simple(*mv);
        }
    });
    assert!(!samples.is_empty(), "no positions passed the filter");

    let mse = |k: f64| -> f64 {
        samples
            .iter()
            .map(|&(score, result)| {
                let p = 1.0 / (1.0 + (-f64::from(score) / k).exp());
                (p - f64::from(result)).powi(2)
            })
            .sum::<f64>()
            / samples.len() as f64
    };

    // Golden-section search: the error is unimodal in K.
    let (mut lo, mut hi) = (50.0f64, 3000.0f64);
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..60 {
        let a = hi - ratio * (hi - lo);
        let b = lo + ratio * (hi - lo);
        if mse(a) < mse(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let k = (lo + hi) / 2.0;

    println!("positions  {}", samples.len());
    println!("scale K    {k:.1}   (mse {:.5})", mse(k));
    for probe in [200.0, 300.0, 400.0, 500.0, 600.0, 800.0] {
        println!("  K = {probe:<6} mse {:.5}", mse(probe));
    }
}

fn dedup(out: &str, paths: &[String]) {
    use std::hash::{Hash, Hasher};

    let file = File::create(out).unwrap_or_else(|e| panic!("cannot create {out}: {e}"));
    let mut writer = std::io::BufWriter::with_capacity(1 << 20, file);
    let mut seen = std::collections::HashSet::<u64>::new();
    let (mut games, mut written, mut positions) = (0u64, 0u64, 0u64);

    for_each_game(paths, |game| {
        games += 1;
        let (board, _, _, _) = game.initial_position.unpack();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        board.zobrist_key().hash(&mut hasher);
        for (mv, _) in &game.moves {
            mv.inner().hash(&mut hasher);
        }
        if seen.insert(hasher.finish()) {
            game.serialise_into(&mut writer).expect("write");
            written += 1;
            positions += game.len() as u64;
        }
    });

    println!(
        "games {games}, distinct {written} ({:.1}%), positions written {positions}",
        100.0 * written as f64 / games.max(1) as f64
    );
}

fn dump(path: &str, count: usize) {
    let mut left = count;
    for_each_game(&[path.to_string()], |game| {
        if left == 0 {
            return;
        }
        let wdl = wdl_value(game);
        let (mut board, _, _, _) = game.initial_position.unpack();
        for (mv, score) in &game.moves {
            let score = score.get();
            if left > 0 && should_keep(&board, *mv, score, wdl) {
                println!("{board} | {score} | {wdl:.1}");
                left -= 1;
            }
            board.make_move_simple(*mv);
        }
    });
}

fn join(values: &[i32]) -> String {
    values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}

// One line per perspective, white first, so the output does not depend on the
// side to move: "<fen> ; w kps=.. ten=.. pk=.. ; b kps=.. ten=.. pk=.."
fn features() {
    for line in std::io::stdin().lock().lines() {
        let fen = line.unwrap();
        let fen = fen.trim();
        if fen.is_empty() {
            continue;
        }
        let board = board_from_fen(fen).unwrap_or_else(|e| panic!("bad FEN '{fen}': {e}"));
        let [stm, ntm] = extract(&board).map(Features::sorted);
        let black_to_move = fen.split_whitespace().nth(1) == Some("b");
        let (white, black) = if black_to_move { (ntm, stm) } else { (stm, ntm) };
        println!(
            "{fen} ; w kps={} ten={} pk={} ; b kps={} ten={} pk={}",
            join(&white.kps),
            join(&white.ten),
            join(&white.pk),
            join(&black.kps),
            join(&black.ten),
            join(&black.pk)
        );
    }
}

fn fens() -> Vec<String> {
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        return chimaera::PROBE_FENS.iter().map(|s| s.to_string()).collect();
    }
    let lines: Vec<String> =
        stdin.lock().lines().map(|l| l.unwrap().trim().to_string()).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() { chimaera::PROBE_FENS.iter().map(|s| s.to_string()).collect() } else { lines }
}

// "eval <cp> | out <raw> | bucket <b> | l1 <..> | <fen>": the same line the
// engine prints for `nnue trace`, so the two outputs can be diffed directly.
fn eval(path: &str) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let net = QuantNet::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    eprintln!("{path}: '{}', eval scale {}", net.name, net.eval_scale);
    for fen in fens() {
        let board = board_from_fen(&fen).unwrap_or_else(|e| panic!("bad FEN '{fen}': {e}"));
        let t = net.trace(&board);
        let nonzero = t.x.iter().filter(|&&v| v != 0).count();
        println!("eval {} | out {} | bucket {} | nnz {} | l1 {} | {fen}", t.cp, t.out, t.bucket, nonzero, join(&t.l1));
    }
}

fn eval_raw(path: &str, scale: f32) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let net = FloatNet::from_raw(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    for fen in fens() {
        let board = board_from_fen(&fen).unwrap_or_else(|e| panic!("bad FEN '{fen}': {e}"));
        println!("probe {:9.2} cp | {fen}", net.evaluate(&board) * scale);
    }
}

// Float versus integer evaluation over real positions. A slope away from 1 or
// a non-zero mean error means a scale was folded wrongly on export; the spread
// is the genuine cost of the integer weights.
fn compare(raw: &str, nnue: &str, data: &str) {
    let float = FloatNet::from_raw(&std::fs::read(raw).unwrap()).unwrap_or_else(|e| panic!("{raw}: {e}"));
    let quant = QuantNet::from_bytes(&std::fs::read(nnue).unwrap()).unwrap_or_else(|e| panic!("{nnue}: {e}"));
    let scale = quant.eval_scale as f32;

    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for_each_game(&[data.to_string()], |game| {
        if pairs.len() >= 20_000 {
            return;
        }
        let wdl = wdl_value(game);
        let (mut board, _, _, _) = game.initial_position.unpack();
        for (mv, score) in &game.moves {
            if should_keep(&board, *mv, score.get(), wdl) {
                let features = board_from_fen(&board.to_string()).unwrap();
                pairs.push((f64::from(float.evaluate(&features) * scale), f64::from(quant.evaluate(&features))));
            }
            board.make_move_simple(*mv);
        }
    });

    let n = pairs.len() as f64;
    let (mx, my) = (pairs.iter().map(|p| p.0).sum::<f64>() / n, pairs.iter().map(|p| p.1).sum::<f64>() / n);
    let sxx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    let sxy = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
    let mut errors: Vec<f64> = pairs.iter().map(|p| p.1 - p.0).collect();
    errors.sort_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap());
    let rms = (errors.iter().map(|e| e * e).sum::<f64>() / n).sqrt();

    println!("positions      {}", pairs.len());
    println!("float spread   {:.1} cp (std dev)", (sxx / n).sqrt());
    println!("slope          {:.4}   (integer = slope * float + offset)", sxy / sxx);
    println!("mean error     {:+.2} cp", my - mx);
    println!("rms error      {rms:.2} cp");
    println!(
        "|error| p50 / p95 / max   {:.1} / {:.1} / {:.1} cp",
        errors[errors.len() / 2].abs(),
        errors[errors.len() * 95 / 100].abs(),
        errors[errors.len() - 1].abs()
    );
}

/// The trainer's loss, computed with the integer network on held-out files: the
/// number to compare between two networks trained on the same data, and the
/// one that shows a network memorising its training set.
fn loss(nnue: &str, wdl_weight: f64, paths: &[String]) {
    const MAX_POSITIONS: usize = 200_000;
    let quant = QuantNet::from_bytes(&std::fs::read(nnue).unwrap()).unwrap_or_else(|e| panic!("{nnue}: {e}"));
    let scale = f64::from(quant.eval_scale);
    let sigmoid = |cp: f64| 1.0 / (1.0 + (-cp / scale).exp());

    // Squared error against the blended target, the search score alone and the
    // game result alone; then the same for a predictor that always says 0.5.
    let (mut network, mut even) = ([0.0f64; 3], [0.0f64; 3]);
    let (mut count, mut abs_error) = (0usize, 0.0f64);
    for_each_game(paths, |game| {
        if count >= MAX_POSITIONS {
            return;
        }
        let wdl = wdl_value(game);
        let (mut board, _, _, _) = game.initial_position.unpack();
        for (mv, score) in &game.moves {
            if should_keep(&board, *mv, score.get(), wdl) {
                let fen = board.to_string();
                let white = fen.split(' ').nth(1) == Some("w");
                let score = if white { f64::from(score.get()) } else { -f64::from(score.get()) };
                let result = if white { f64::from(wdl) } else { 1.0 - f64::from(wdl) };
                let eval = f64::from(quant.evaluate(&board_from_fen(&fen).unwrap()));

                let targets = [wdl_weight * result + (1.0 - wdl_weight) * sigmoid(score), sigmoid(score), result];
                for (i, target) in targets.into_iter().enumerate() {
                    network[i] += (sigmoid(eval) - target).powi(2);
                    even[i] += (0.5 - target).powi(2);
                }
                abs_error += (eval.clamp(-2000.0, 2000.0) - score.clamp(-2000.0, 2000.0)).abs();
                count += 1;
            }
            board.make_move_simple(*mv);
        }
    });
    assert!(count > 0, "no positions passed the filter");

    let n = count as f64;
    println!("positions            {count}");
    println!("loss (wdl {wdl_weight})       {:.5}   (always-0.5 predictor: {:.5})", network[0] / n, even[0] / n);
    println!("  against the score  {:.5}   ({:.5})", network[1] / n, even[1] / n);
    println!("  against the result {:.5}   ({:.5})", network[2] / n, even[2] / n);
    println!("mean |eval - score|  {:.1} cp (both clamped to 2000)", abs_error / n);
}

/// Writes `<dir>/optimiser_state/weights.bin`, the file `train --resume <dir>`
/// loads, from an exported network: labelled float arrays in bullet's format
/// (name, newline, count as a little-endian u64, the floats).
fn unquantise(net_path: &str, dir: &str) {
    let net = QuantNet::from_bytes(&std::fs::read(net_path).expect("network file")).expect("network");
    let mut bytes = Vec::new();
    let weights = net.to_float_weights();
    // raw.bin as the trainer writes it (the factoriser last), which `compare`
    // and `eval-raw` read: a check of the conversion that needs no GPU.
    let raw: Vec<u8> = weights
        .iter()
        .filter(|(name, _)| *name != "l0f")
        .chain(weights.iter().filter(|(name, _)| *name == "l0f"))
        .flat_map(|(_, values)| values.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    std::fs::create_dir_all(dir).expect("output directory");
    std::fs::write(std::path::Path::new(dir).join("raw.bin"), raw).expect("raw file");
    for (name, values) in weights {
        let largest = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!("{name:5} {:9} values, largest magnitude {largest:.4}", values.len());
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(b'\n');
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let state = std::path::Path::new(dir).join("optimiser_state");
    std::fs::create_dir_all(&state).expect("output directory");
    std::fs::write(state.join("weights.bin"), bytes).expect("weights file");
    println!("wrote {}", state.join("weights.bin").display());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("stats") if args.len() > 1 => stats(&args[1..]),
        Some("count") if args.len() > 1 => count(&args[1..]),
        Some("dedup") if args.len() > 2 => dedup(&args[1], &args[2..]),
        Some("fit-scale") if args.len() > 1 => fit_scale(&args[1..]),
        Some("dump") if args.len() == 3 => dump(&args[1], args[2].parse().expect("count")),
        Some("features") => features(),
        Some("eval") if args.len() == 2 => eval(&args[1]),
        Some("eval-raw") if args.len() == 3 => eval_raw(&args[1], args[2].parse().expect("scale")),
        Some("compare") if args.len() == 4 => compare(&args[1], &args[2], &args[3]),
        Some("unquantise") if args.len() == 3 => unquantise(&args[1], &args[2]),
        Some("loss") if args.len() > 3 => loss(&args[1], args[2].parse().expect("wdl"), &args[3..]),
        _ => {
            eprintln!(
                "usage: inspect stats <file.vf>... | count <file.vf>... | dedup <out.vf> <file.vf>... \
                 | fit-scale <file.vf>... \
                 | dump <file.vf> <n> | features < fens \
                 | eval <net.nnue> [< fens] | eval-raw <raw.bin> <scale> [< fens] \
                 | compare <raw.bin> <net.nnue> <file.vf> | loss <net.nnue> <wdl> <file.vf>... \
                 | unquantise <net.nnue> <dir>"
            );
            std::process::exit(2);
        }
    }
}
