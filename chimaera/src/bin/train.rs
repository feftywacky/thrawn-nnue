//! Trains a Chimaera network with bullet.
//!
//!   cargo run --release --features cuda --bin train -- \
//!       --data selfplay.vf,ccrl.vf --name thrawn-nn-3 --scale 400 --superbatches 40
//!
//! Writes checkpoints under `--out` and, at the end, `<out>/<name>.nnue`.
//!
//! The length of a run is `--superbatches` x `--batches` batches. With
//! `--epochs E --positions N` (N: positions the filter keeps, from
//! `inspect stats`) the batches per superbatch are derived instead, so the run
//! makes E passes over the data whatever its size and the batch size.

use std::{collections::HashMap, fs, process::exit};

use bullet_lib::{
    game::formats::bulletformat::ChessBoard,
    value::{
        loader::{
            SfBinpackLoader, ViriBinpackLoader,
            sfbinpack::{MoveType, PieceType, TrainingDataEntry},
            viribinpack::ViriFilter,
        },
        save::save_to_checkpoint,
    },
};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelWeights, SavedFormat},
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    reader::ReadMapLoader,
    run::{DefaultDevice, HostPool, Step, TrainingSchedule, TrainingSteps, train},
};
use chimaera::{
    arch::*,
    data::should_keep,
    features::{Board, map_features, tension},
    net::{self, L1_CRELU_ONE, L1_ONE, L1_SQR_ONE, PK2_SCALE},
};

struct Config {
    data: Vec<String>,
    out: String,
    name: String,
    resume: Option<String>,
    /// Sigmoid scale: a network output of 1.0 is this many engine centipawns.
    scale: f32,
    /// Weight of the game result in the target; the rest is the search score.
    wdl: f32,
    superbatches: usize,
    batches: usize,
    batch_size: usize,
    lr: f32,
    final_lr: f32,
    warmup_batches: usize,
    /// Penalty on the mean pairwise activation, which buys L1 input sparsity.
    l1_reg: f32,
    threads: usize,
    buffer_mb: usize,
    save_rate: usize,
    seed: u64,
    /// Blocks to train without, comma separated: "tension", "gate".
    ablate: String,
}

impl Config {
    fn parse() -> Self {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut map = HashMap::new();
        let mut i = 0;
        while i < args.len() {
            let Some(key) = args[i].strip_prefix("--") else { usage(&format!("unexpected argument '{}'", args[i])) };
            let Some(value) = args.get(i + 1) else { usage(&format!("--{key} needs a value")) };
            map.insert(key.to_string(), value.clone());
            i += 2;
        }

        fn take<T: std::str::FromStr>(map: &mut HashMap<String, String>, key: &str, default: T) -> T {
            match map.remove(key) {
                Some(v) => v.parse().unwrap_or_else(|_| usage(&format!("bad value for --{key}: '{v}'"))),
                None => default,
            }
        }

        let data: Vec<String> =
            map.remove("data").unwrap_or_else(|| usage("--data is required")).split(',').map(str::to_string).collect();
        let config = Self {
            data,
            out: take(&mut map, "out", "checkpoints".to_string()),
            name: take(&mut map, "name", "thrawn-nn-3".to_string()),
            resume: map.remove("resume"),
            scale: take(&mut map, "scale", 400.0),
            wdl: take(&mut map, "wdl", 0.3),
            superbatches: take(&mut map, "superbatches", 40),
            batches: take(&mut map, "batches", 1024),
            batch_size: take(&mut map, "batch-size", 16384),
            lr: take(&mut map, "lr", 1e-3),
            final_lr: take(&mut map, "final-lr", 1e-5),
            warmup_batches: take(&mut map, "warmup-batches", 200),
            l1_reg: take(&mut map, "l1-reg", 0.003),
            threads: take(&mut map, "threads", 2),
            buffer_mb: take(&mut map, "buffer-mb", 1024),
            save_rate: take(&mut map, "save-rate", 10),
            seed: take(&mut map, "seed", 20261208),
            ablate: take(&mut map, "ablate", String::new()),
        };
        let epochs: Option<f64> = map.remove("epochs").map(|v| v.parse().unwrap_or_else(|_| usage("bad --epochs")));
        let positions: Option<f64> =
            map.remove("positions").map(|v| v.parse().unwrap_or_else(|_| usage("bad --positions")));
        if let Some(key) = map.keys().next() {
            usage(&format!("unknown option --{key}"));
        }
        let mut config = config;
        match (epochs, positions) {
            (Some(epochs), Some(positions)) => {
                let total = (epochs * positions / config.batch_size as f64).ceil().max(1.0) as usize;
                config.batches = total.div_ceil(config.superbatches).max(1);
                // A short run cannot spend most of its length warming up.
                config.warmup_batches = config.warmup_batches.min(total / 20);
            }
            (None, None) => {}
            _ => usage("--epochs and --positions go together"),
        }
        if !(0.0..=1.0).contains(&config.wdl) {
            usage("--wdl must be in [0, 1]");
        }
        if config.ablate.split(',').any(|block| !["", "tension", "gate"].contains(&block)) {
            usage("--ablate takes 'tension', 'gate' or both, comma separated");
        }
        config
    }
}

fn usage(error: &str) -> ! {
    eprintln!("train: {error}");
    eprintln!(
        "usage: train --data a.vf[,b.vf...] [--out DIR] [--name NAME] [--resume CHECKPOINT] [--scale CP] [--wdl L] \
         [--superbatches N] [--batches N | --epochs E --positions N] [--batch-size N] [--lr X] [--final-lr X] \
         [--warmup-batches N] \
         [--l1-reg X] [--threads N] [--buffer-mb N] [--save-rate N] [--seed N] [--ablate tension,gate]"
    );
    exit(2)
}

// The model below adds the tension block to the whole first half.
const _: () = assert!(TEN_WIDTH == HALF);

type Sparse = bullet_trainer::model::SparseInput;
type Dense = bullet_trainer::model::DenseInput<f32>;
type Inputs = (((((((Sparse, Sparse), Sparse), Sparse), Sparse), Sparse), Sparse), Dense);

fn fill(slice: &mut [i32], count: usize) {
    slice[count..].fill(-1);
}

fn make_mapper(inputs: &ModelInputs<Inputs>, scale: f32, wdl: f32) -> ModelInputsMapper<ChessBoard> {
    ModelInputsMapper::build(
        inputs,
        move |pos: &ChessBoard,
              _step: Step,
              (((((((stm_kps, ntm_kps), stm_ten), ntm_ten), stm_pk), ntm_pk), bucket), target)| {
            let board = Board::from_chessboard(pos);
            let planes = tension(&board);

            let slices = [(stm_kps, stm_ten, stm_pk), (ntm_kps, ntm_ten, ntm_pk)];
            for (colour, (kps, ten, pk)) in slices.into_iter().enumerate() {
                let (mut nk, mut nt, mut np) = (0, 0, 0);
                map_features(
                    &board,
                    &planes,
                    colour,
                    |i| {
                        kps[nk] = i as i32;
                        nk += 1;
                    },
                    |i| {
                        ten[nt] = i as i32;
                        nt += 1;
                    },
                    |i| {
                        pk[np] = i as i32;
                        np += 1;
                    },
                );
                fill(kps, nk);
                fill(ten, nt);
                fill(pk, np);
            }

            bucket[0] = output_bucket(pos.occ().count_ones()) as i32;

            let result = f32::from(pos.result) / 2.0;
            let score = 1.0 / (1.0 + (-f32::from(pos.score) / scale).exp());
            target[0] = wdl * result + (1.0 - wdl) * score;
        },
    )
}

/// Scales the columns `[from, to)` of a column-major `rows x cols` matrix.
fn scale_columns(mut values: Vec<f32>, rows: usize, from: usize, to: usize, factor: f64) -> Vec<f32> {
    for value in &mut values[from * rows..to * rows] {
        *value = (f64::from(*value) * factor) as f32;
    }
    values
}

fn scale_all(values: Vec<f32>, factor: f64) -> Vec<f32> {
    values.into_iter().map(|v| (f64::from(v) * factor) as f32).collect()
}

/// The `.nnue` layout: header, then every tensor column-major (so each sparse
/// input's weights are contiguous), quantised as the spec's integer inference
/// expects. Scale factors that are not powers of two are folded into the
/// weights here so the engine only ever shifts.
fn saved_format(config: &Config) -> Vec<SavedFormat> {
    let l2_rows = OUTPUT_BUCKETS * L2;
    vec![
        SavedFormat::custom(net::header(config.scale.round() as i32, &config.name)),
        SavedFormat::id("l0w")
            .transform(|weights, values| {
                let factoriser = weights.get("l0f").values.f32().repeat(KING_BUCKETS);
                assert_eq!(values.len(), factoriser.len());
                values.iter().zip(factoriser).map(|(a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(QA as i16),
        SavedFormat::id("l0b").round().quantise::<i16>(QA as i16),
        SavedFormat::id("tenw").round().quantise::<i16>(QA as i16),
        SavedFormat::id("pk1w").round().quantise::<i16>(QA as i16),
        SavedFormat::id("pk1b").round().quantise::<i16>(QA as i16),
        // Encoder output must land on the accumulator scale QA after
        // `>> PK_OUT_SHIFT`, while its input "one" is PK_SQR_ONE rather than QA.
        SavedFormat::id("pk2w").transform(|_, values| scale_all(values, PK2_SCALE / 64.0)).round().quantise::<i8>(64),
        SavedFormat::id("pk2b").round().quantise::<i32>(QA << PK_OUT_SHIFT),
        SavedFormat::id("l1w").round().quantise::<i8>(Q1 as i16),
        SavedFormat::id("l1b").transform(|_, values| scale_all(values, L1_ONE / 8128.0)).round().quantise::<i32>(8128),
        // Inputs [0, L1) are crelu(l1) and [L1, 2 L1) are l1^2; their integer
        // "ones" differ, so the squared columns are rescaled to match.
        SavedFormat::id("l2w")
            .transform(move |_, values| scale_columns(values, l2_rows, L1, 2 * L1, L1_CRELU_ONE / L1_SQR_ONE))
            .round()
            .quantise::<i16>(Q2 as i16),
        SavedFormat::id("l2b")
            .transform(|_, values| scale_all(values, L1_CRELU_ONE / 1016.0))
            .round()
            .quantise::<i32>(1016 * Q2),
        SavedFormat::id("l3w").round().quantise::<i16>(Q3 as i16),
        SavedFormat::id("l3b")
            .transform(|_, values| scale_all(values, L1_CRELU_ONE / 1016.0))
            .round()
            .quantise::<i32>(1016 * Q3),
        // Raw-only: gives raw.bin the factoriser (see net::FloatNet) and adds
        // nothing to the quantised file.
        SavedFormat::id("l0f").transform(|_, _| Vec::new()),
    ]
}

/// The filter bullet's own example applies to binpacks: past the
/// opening, not in check, a sane score, and a quiet move played.
fn keep_binpack_entry(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn main() {
    let config = Config::parse();

    let inputs: ModelInputs<Inputs> = ModelInputs::default()
        .add_sparse("stm/kps", (KPS_INPUTS, 1), KPS_MAX_ACTIVE)
        .add_sparse("ntm/kps", (KPS_INPUTS, 1), KPS_MAX_ACTIVE)
        .add_sparse("stm/ten", (TEN_INPUTS, 1), TEN_MAX_ACTIVE)
        .add_sparse("ntm/ten", (TEN_INPUTS, 1), TEN_MAX_ACTIVE)
        .add_sparse("stm/pk", (PK_INPUTS, 1), PK_MAX_ACTIVE)
        .add_sparse("ntm/pk", (PK_INPUTS, 1), PK_MAX_ACTIVE)
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1));

    let l1_reg = config.l1_reg;
    let defn = ModelDefinition::build(
        &inputs,
        |builder, (((((((stm_kps, ntm_kps), stm_ten), ntm_ten), stm_pk), ntm_pk), buckets), target)| {
            // Piece-square block, with a bucket-independent factoriser that is
            // merged into the bucketed weights on export.
            let l0f = builder.new_weights("l0f", (ACC, KPS_PLANE), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", KPS_INPUTS, ACC);
            l0.init_with_effective_input_size(KPS_MAX_ACTIVE);
            l0.weights = l0.weights + l0f.repeat(KING_BUCKETS);

            // Tension block: starts at zero, as a correction on top of the
            // piece-square block, and reaches only the first factor of each pair.
            let ten = builder.new_weights("tenw", (TEN_WIDTH, TEN_INPUTS), InitSettings::Zeroed);

            // Pawn encoder.
            let pk1 = builder.new_affine("pk1", PK_INPUTS, PK_HIDDEN);
            pk1.init_with_effective_input_size(PK_MAX_ACTIVE);
            let pk2 = builder.new_affine("pk2", PK_HIDDEN, HALF);

            let l1 = builder.new_affine("l1", ACC, OUTPUT_BUCKETS * L1);
            let l2 = builder.new_affine("l2", 2 * L1, OUTPUT_BUCKETS * L2);
            let l3 = builder.new_affine("l3", L2, OUTPUT_BUCKETS);

            let perspective = |kps, tension, pawns| {
                let first = l0.slice(0, HALF).forward(kps) + ten.matmul(tension);
                let second = l0.slice(HALF, ACC).forward(kps) + pk2.forward(pk1.forward(pawns).screlu());
                first.crelu() * second.crelu()
            };
            let x = perspective(stm_kps, stm_ten, stm_pk).concat(perspective(ntm_kps, ntm_ten, ntm_pk));

            let l1_out = l1.forward(x).select(buckets);
            let y = l1_out.concat(l1_out.abs_pow(2.0)).crelu();
            let l2_out = l2.forward(y).select(buckets);
            let out = l3.forward(l2_out.crelu()).select(buckets);

            let mut loss = out.sigmoid().squared_error(target);
            if l1_reg > 0.0 {
                loss = loss + l1_reg * (x.reduce_sum_rows() / ACC as f32);
            }

            (Some(loss.reduce_sum_batch()), vec![("output".to_string(), out)])
        },
    );

    let weights = ModelWeights::new(&defn, config.seed);
    let device = DefaultDevice::new(0).unwrap();
    let mut evaluator = ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device.clone(), AdamWParams::default()).unwrap();

    // The exported piece-square weight is l0w + l0f, so each half gets half the range.
    let half_range = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0w", half_range);
    optimiser.set_params_for_weight("l0f", half_range);
    // The encoder's output weights are exported as int8 at PK2_SCALE.
    let pk2_range = (127.0 / PK2_SCALE) as f32 - 0.005;
    optimiser.set_params_for_weight(
        "pk2w",
        AdamWParams { max_weight: pk2_range, min_weight: -pk2_range, ..Default::default() },
    );

    // An ablated block has its output weights pinned at zero: it contributes
    // nothing, and the saved network keeps the usual layout.
    let pinned = AdamWParams { max_weight: 0.0, min_weight: 0.0, ..Default::default() };
    for block in config.ablate.split(',') {
        match block {
            "tension" => optimiser.set_params_for_weight("tenw", pinned),
            "gate" => {
                optimiser.set_params_for_weight("pk2w", pinned);
                optimiser.set_params_for_weight("pk2b", pinned);
            }
            _ => {}
        }
    }

    if let Some(path) = &config.resume {
        optimiser.load_weights_from_file(&format!("{path}/optimiser_state/weights.bin")).unwrap();
        println!("Loaded weights from {path}");
    }

    let format = saved_format(&config);
    let paths: Vec<&str> = config.data.iter().map(String::as_str).collect();
    let mapper = make_mapper(&inputs, config.scale, config.wdl);

    fs::create_dir_all(&config.out).unwrap();
    let (lr, final_lr, warmup) = (config.lr, config.final_lr, config.warmup_batches);
    let total_batches = (config.superbatches * config.batches) as f32;
    let (out, name, save_rate) = (config.out.clone(), config.name.clone(), config.save_rate);
    let save_format = format.clone();

    println!(
        "Chimaera {ACC}x2 pairwise -> {L1} -> {L2} -> 1 x{OUTPUT_BUCKETS}; scale {} wdl {} l1-reg {} data {:?}",
        config.scale, config.wdl, config.l1_reg, config.data
    );
    println!(
        "schedule: {} superbatches x {} batches x {} positions, warmup {} batches",
        config.superbatches, config.batches, config.batch_size, config.warmup_batches
    );

    macro_rules! run {
        ($reader:expr) => {
        train(
            &mut optimiser,
            TrainingSchedule {
                steps: TrainingSteps {
                    batch_size: config.batch_size,
                    batches_per_superbatch: config.batches,
                    start_superbatch: 1,
                    end_superbatch: config.superbatches,
                },
                // Linear warmup, then cosine decay over the whole run.
                lr_schedule: Box::new(move |step: Step| {
                    let batch = step.total_batches() as f32;
                    let t = (batch / total_batches).clamp(0.0, 1.0);
                    let cosine = final_lr + 0.5 * (lr - final_lr) * (1.0 + (std::f32::consts::PI * t).cos());
                    if warmup > 0 && batch < warmup as f32 { cosine * (batch + 1.0) / warmup as f32 } else { cosine }
                }),
                log_rate: 64,
                track_grad_norms: false,
            },
            ReadMapLoader::new($reader, mapper.clone(), config.threads as u8),
            |_, _, _| {},
            |optimiser, step| {
                let superbatch = step.superbatch();
                if superbatch.is_multiple_of(save_rate) || superbatch == step.final_superbatch() {
                    let path = format!("{out}/{name}-{superbatch}");
                    save_to_checkpoint(optimiser, &save_format, &path);
                    println!("Saved [{path}]");
                }
            },
        )
        .unwrap();
        };
    }
    // Files named *.binpack are the public training sets
    // (binpack format); everything else is viriformat from Thrawn's datagen.
    if paths.iter().all(|path| path.ends_with(".binpack")) {
        run!(SfBinpackLoader::new_concat_multiple(&paths, config.buffer_mb, config.threads, keep_binpack_entry));
    } else {
        run!(ViriBinpackLoader::new_concat_multiple(
            &paths,
            config.buffer_mb,
            config.threads,
            ViriFilter::Custom(should_keep),
        ));
    }

    let last = format!("{}/{}-{}", config.out, config.name, config.superbatches);
    let nnue = format!("{}/{}.nnue", config.out, config.name);
    match fs::copy(format!("{last}/quantised.bin"), &nnue) {
        Ok(bytes) => println!("Wrote {nnue} ({bytes} bytes)"),
        Err(e) => println!("No quantised network to copy ({e}): a weight overflowed its integer type"),
    }

    // Float outputs for a few positions, to compare with `inspect eval`.
    evaluator.load_device_weights(optimiser.weights()).unwrap();
    let eval_mapper = make_mapper(&inputs, config.scale, 0.0);
    let pool = HostPool::new(device.clone());
    for fen in chimaera::PROBE_FENS {
        let pos: ChessBoard = format!("{fen} | 0 | 0.0").parse().unwrap();
        let batch = eval_mapper.map(&pool, &[pos], Default::default(), 1).unwrap().to_device(&device).unwrap();
        let output = evaluator.evaluate(&batch).unwrap().get("output").unwrap();
        let [value] = output.to_host().unwrap().f32()[..] else { panic!() };
        println!("probe {:9.2} cp | {fen}", value * config.scale);
    }
}
