//! Dataset tooling for viriformat files.
//!
//!   inspect stats <file.vf>...       games, positions, results, score spread,
//!                                    repeated positions; replays every move and
//!                                    checks it is legal
//!   inspect count <file.vf>...       kept positions per file and in total, only
//!   inspect dedup <out.vf> <file.vf>...   copies every distinct game once (a
//!                                    game repeats another if it has the same
//!                                    start position and the same moves)
//!   inspect fit-scale <file.vf>...   sigmoid scale K that best maps score to result
//!   inspect features                 FENs on stdin -> feature indices, for
//!                                    comparing against the engine's `nnue features`
//!   inspect eval <net.nnue>          FENs on stdin (or the built-in probe set)
//!                                    -> integer reference evaluation
//!   inspect loss <net.nnue> <wdl> <file.vf>...   the training loss of the
//!                                    integer network on data it was not trained on
//!   inspect reorder <net.nnue> <out.nnue>   FENs on stdin -> the same network
//!                                    with units that are active together side by
//!                                    side, which the engine evaluates faster

use std::{
    fs::File,
    io::{BufRead, BufReader, IsTerminal},
};

use chimaera::{
    arch::{HALF, OUTPUT_BUCKETS, PK_HIDDEN},
    data::should_keep,
    features::{Features, board_from_fen, bucket, extract},
    net::{QuantNet, Trace, reorder},
};
use viriformat::{
    chess::{board::Board, piece::Colour},
    dataformat::Game,
};

/// Calls `f` for every game until it returns false.
fn for_each_game(paths: &[String], mut f: impl FnMut(&Game) -> bool) {
    for path in paths {
        let file = File::open(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut buffer = Vec::new();
        while !reader.fill_buf().unwrap().is_empty() {
            match Game::deserialise_from(&mut reader, std::mem::take(&mut buffer)) {
                Ok(game) => {
                    if !f(&game) {
                        return;
                    }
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

/// Calls `f` with the first `limit` positions the training filter keeps, their
/// scores and their results, both from white's side.
fn for_each_kept(paths: &[String], limit: usize, mut f: impl FnMut(&Board, i16, f32)) {
    let mut left = limit;
    for_each_game(paths, |game| {
        let (mut board, _, result, _) = game.initial_position.unpack();
        let result = f32::from(result) / 2.0;
        for (mv, score) in &game.moves {
            if left > 0 && should_keep(&board, *mv, score.get(), result) {
                f(&board, score.get(), result);
                left -= 1;
            }
            board.make_move_simple(*mv);
        }
        left > 0
    });
}

fn load_quant(path: &str) -> QuantNet {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    QuantNet::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn stats(paths: &[String]) {
    let mut games = 0u64;
    let mut positions = 0u64;
    let mut kept = 0u64;
    let mut illegal = 0u64;
    let mut results = [0u64; 3];
    let mut piece_hist = [0u64; 33];
    let mut bucket_hist = [0u64; OUTPUT_BUCKETS];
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
            let (mut board, _, result, _) = game.initial_position.unpack();
            results[usize::from(result)] += 1;
            let wdl = f32::from(result) / 2.0;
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
                    bucket_hist[bucket(&board_from_fen(&board.to_string()).unwrap())] += 1;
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
            true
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
        for_each_kept(std::slice::from_ref(path), usize::MAX, |_, _, _| kept += 1);
        println!("FILE {kept} {path}");
        total += kept;
    }
    println!("KEPT {total}");
}

fn fit_scale(paths: &[String]) {
    // (white-relative score, white-relative result) of every kept position.
    let mut samples: Vec<(f32, f32)> = Vec::new();
    for_each_kept(paths, usize::MAX, |_, score, result| samples.push((f32::from(score), result)));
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
        true
    });

    println!(
        "games {games}, distinct {written} ({:.1}%), positions written {positions}",
        100.0 * written as f64 / games.max(1) as f64
    );
}

fn join(values: &[i32]) -> String {
    values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}

// One line per perspective, white first, so the output does not depend on the
// side to move: "<fen> ; w kps=.. thr=.. pk=.. ; b kps=.. thr=.. pk=.."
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
            "{fen} ; w kps={} thr={} pk={} ; b kps={} thr={} pk={}",
            join(&white.kps),
            join(&white.thr),
            join(&white.pk),
            join(&black.kps),
            join(&black.thr),
            join(&black.pk)
        );
    }
}

fn fens() -> Vec<String> {
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        return chimaera::PROBE_FENS.map(String::from).to_vec();
    }
    let lines: Vec<String> =
        stdin.lock().lines().map(|l| l.unwrap().trim().to_string()).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() { chimaera::PROBE_FENS.map(String::from).to_vec() } else { lines }
}

// "eval <cp> | out <raw> | bucket <b> | nnz <n> | l1 <..> | <fen>", with
// "doubt <n>" after `out` when the network estimates it: the same line the engine
// prints for `nnue trace`, so the two outputs can be diffed directly.
fn eval(path: &str) {
    let net = load_quant(path);
    eprintln!("{path}: '{}', eval scale {}", net.name, net.eval_scale);
    for fen in fens() {
        let board = board_from_fen(&fen).unwrap_or_else(|e| panic!("bad FEN '{fen}': {e}"));
        let t = net.trace(&board);
        let nonzero = t.x.iter().filter(|&&v| v != 0).count();
        let doubt = t.doubt.map(|v| format!("doubt {v} | ")).unwrap_or_default();
        println!(
            "eval {} | out {} | {doubt}bucket {} | nnz {nonzero} | l1 {} | {fen}",
            t.cp,
            t.out,
            t.bucket,
            join(&t.l1)
        );
    }
}

/// The trainer's loss, computed with the integer network on held-out files: the
/// number to compare between two networks trained on the same data, and the
/// one that shows a network memorising its training set.
fn loss(nnue: &str, wdl_weight: f64, paths: &[String]) {
    const MAX_POSITIONS: usize = 200_000;
    let quant = load_quant(nnue);
    let scale = f64::from(quant.eval_scale);
    let sigmoid = |cp: f64| 1.0 / (1.0 + (-cp / scale).exp());

    // Squared error against the blended target, the search score alone and the
    // game result alone; then the same for a predictor that always says 0.5.
    let (mut network, mut even) = ([0.0f64; 3], [0.0f64; 3]);
    let (mut count, mut abs_error) = (0usize, 0.0f64);
    for_each_kept(paths, MAX_POSITIONS, |board, score, result| {
        let (score, result) = (f64::from(score), f64::from(result));
        let (score, result) = if board.turn() == Colour::White { (score, result) } else { (-score, 1.0 - result) };
        let eval = f64::from(quant.evaluate(&board_from_fen(&board.to_string()).unwrap()));

        let targets = [wdl_weight * result + (1.0 - wdl_weight) * sigmoid(score), sigmoid(score), result];
        for (i, target) in targets.into_iter().enumerate() {
            network[i] += (sigmoid(eval) - target).powi(2);
            even[i] += (0.5 - target).powi(2);
        }
        abs_error += (eval.clamp(-2000.0, 2000.0) - score.clamp(-2000.0, 2000.0)).abs();
        count += 1;
    });
    assert!(count > 0, "no positions passed the filter");

    let n = count as f64;
    println!("positions            {count}");
    println!("loss (wdl {wdl_weight})       {:.5}   (always-0.5 predictor: {:.5})", network[0] / n, even[0] / n);
    println!("  against the score  {:.5}   ({:.5})", network[1] / n, even[1] / n);
    println!("  against the result {:.5}   ({:.5})", network[2] / n, even[2] / n);
    println!("mean |eval - score|  {:.1} cp (both clamped to 2000)", abs_error / n);
}

/// For every unit of a layer, a bit for each sample in which it is active.
type Activity = Vec<Vec<u64>>;

/// Neighbouring units the engine skips together when all of them are zero.
const GROUP: usize = 4;

/// Samples in which any unit of the group is active.
fn samples_in_use(activity: &Activity, group: &[usize]) -> u64 {
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| activity[group[i]].as_slice());
    let any = a.iter().zip(b).zip(c).zip(d).map(|(((a, b), c), d)| a | b | c | d);
    any.map(|word| u64::from(word.count_ones())).sum()
}

/// An order of the units in which those active in the same samples share groups,
/// so that few groups are in use at a time.
fn group_units(activity: &Activity) -> Vec<usize> {
    // Every group starts from the most active unit left, and takes the units
    // that are most often active together with it, less what they add to it.
    let alone: Vec<u64> = (0..activity.len()).map(|u| samples_in_use(activity, &[u; GROUP])).collect();
    let mut left: Vec<usize> = (0..activity.len()).collect();
    left.sort_by_key(|&u| std::cmp::Reverse(alone[u]));
    let mut order = Vec::with_capacity(activity.len());
    while !left.is_empty() {
        let mut group = [left.remove(0); GROUP];
        for i in 1..GROUP {
            let growth = |u: usize| {
                group[i] = u;
                samples_in_use(activity, &group) as i64 - alone[u] as i64
            };
            let best = left.iter().copied().map(growth).enumerate().min_by_key(|&(_, growth)| growth).unwrap().0;
            group[i] = left.remove(best);
        }
        order.extend(group);
    }

    // Then units change places for as long as that lowers the total.
    let mut in_use: Vec<u64> = order.chunks(GROUP).map(|group| samples_in_use(activity, group)).collect();
    let mut improved = true;
    while improved {
        improved = false;
        for i in 0..order.len() {
            for j in (i / GROUP + 1) * GROUP..order.len() {
                let (a, b) = (i / GROUP, j / GROUP);
                order.swap(i, j);
                let new = [a, b].map(|group| samples_in_use(activity, &order[group * GROUP..][..GROUP]));
                if new[0] + new[1] < in_use[a] + in_use[b] {
                    [in_use[a], in_use[b]] = new;
                    improved = true;
                } else {
                    order.swap(i, j);
                }
            }
        }
    }
    order
}

/// Writes the same network with units that are active together side by side.
fn reorder_units(path: &str, out: &str) {
    let net = load_quant(path);
    let traces: Vec<_> = fens()
        .iter()
        .map(|fen| net.trace(&board_from_fen(fen).unwrap_or_else(|e| panic!("bad FEN '{fen}': {e}"))))
        .collect();

    // Each perspective of each position is a sample.
    let order = |name: &str, width: usize, layer: fn(&Trace) -> &[u8]| {
        let samples: Vec<&[u8]> = traces.iter().flat_map(|t| layer(t).chunks(width)).collect();
        let word = |unit: usize, samples: &[&[u8]]| {
            samples.iter().enumerate().fold(0, |word, (i, s)| word | u64::from(s[unit] != 0) << i)
        };
        let activity: Activity = (0..width).map(|unit| samples.chunks(64).map(|s| word(unit, s)).collect()).collect();
        let mean_in_use = |order: &[usize]| {
            let total: u64 = order.chunks(GROUP).map(|group| samples_in_use(&activity, group)).sum();
            total as f64 / samples.len() as f64
        };
        let old: Vec<usize> = (0..width).collect();
        let new = group_units(&activity);
        println!(
            "{name}: {:.1} of {} groups in use instead of {:.1}",
            mean_in_use(&new),
            width / GROUP,
            mean_in_use(&old)
        );
        new
    };
    let units = order("accumulator", HALF, |t| &t.x);
    let hidden = order("pawn encoder", PK_HIDDEN, |t| &t.hidden);

    let bytes = std::fs::read(path).unwrap();
    let bytes = reorder(&bytes, &units, &hidden).unwrap();
    std::fs::write(out, bytes).unwrap_or_else(|e| panic!("cannot write {out}: {e}"));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("stats") if args.len() > 1 => stats(&args[1..]),
        Some("count") if args.len() > 1 => count(&args[1..]),
        Some("dedup") if args.len() > 2 => dedup(&args[1], &args[2..]),
        Some("fit-scale") if args.len() > 1 => fit_scale(&args[1..]),
        Some("features") => features(),
        Some("eval") if args.len() == 2 => eval(&args[1]),
        Some("loss") if args.len() > 3 => loss(&args[1], args[2].parse().expect("wdl"), &args[3..]),
        Some("reorder") if args.len() == 3 => reorder_units(&args[1], &args[2]),
        _ => {
            eprintln!(
                "usage: inspect stats <file.vf>... | count <file.vf>... | dedup <out.vf> <file.vf>... \
                 | fit-scale <file.vf>... \
                 | features < fens \
                 | eval <net.nnue> [< fens] | loss <net.nnue> <wdl> <file.vf>... \
                 | reorder <net.nnue> <out.nnue> < fens"
            );
            std::process::exit(2);
        }
    }
}
