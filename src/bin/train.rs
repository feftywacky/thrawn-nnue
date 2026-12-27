//! Trains a Chimaera network with bullet.
//!
//!   cargo run --release --features cuda --bin train -- \
//!       --data selfplay.vf,ccrl.vf --name chimaera-new --scale 400 --superbatches 40
//!
//! Writes checkpoints under `--out` and, at the end, `<out>/<name>.nnue`.
//!
//! The length of a run is `--superbatches` x `--batches` batches. With
//! `--epochs E --positions N` (N: positions the filter keeps, from
//! `inspect stats`) the batches per superbatch are derived instead, so the run
//! makes E passes over the data whatever its size and the batch size.

use std::{collections::HashMap, fs, process::exit};

use bullet_lib::{
    nn::ExecutionContext,
    game::formats::bulletformat::ChessBoard,
    value::{
        loader::{
            SfBinpackLoader, ViriBinpackLoader,
            sfbinpack::{MoveType, PieceType, TrainingDataEntry},
            viribinpack::ViriFilter,
        },
        save::save_quantised,
    },
};
use bullet_trainer::{
    model::{InitSettings, ModelBuilder, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelWeights, SavedFormat},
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
    features::{self, Board, View, map_placement},
    net::{self, L1_CRELU_ONE, L1_ONE, L1_SQR_ONE, PAIR_ONE, PK_SQR_ONE, PK2_SCALE, DOUBT_RANGE, Variant},
    threats::{self, for_each_threat},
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
    variant: Variant,
    /// Part of the error estimate's gradient that reaches the shared layers.
    doubt_leak: f32,
}

impl Config {
    fn parse() -> Self {
        Self::from_args(std::env::args().skip(1).collect())
    }

    fn from_args(args: Vec<String>) -> Self {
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
        let mut config = Self {
            data,
            out: take(&mut map, "out", "checkpoints".to_string()),
            name: take(&mut map, "name", "chimaera-new".to_string()),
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
            variant: Variant {
                threat_width: take(&mut map, "threat-width", Variant::default().threat_width),
                experts: take(&mut map, "experts", Variant::default().experts),
                doubt: take(&mut map, "doubt", Variant::default().doubt),
            },
            doubt_leak: take(&mut map, "doubt-leak", 0.2),
        };
        let epochs: Option<f64> = map.remove("epochs").map(|v| v.parse().unwrap_or_else(|_| usage("bad --epochs")));
        let positions: Option<f64> =
            map.remove("positions").map(|v| v.parse().unwrap_or_else(|_| usage("bad --positions")));
        if let Some(key) = map.keys().next() {
            usage(&format!("unknown option --{key}"));
        }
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
        config
    }
}

fn usage(error: &str) -> ! {
    eprintln!("train: {error}");
    eprintln!(
        "usage: train --data a.vf[,b.vf...] [--out DIR] [--name NAME] [--resume CHECKPOINT] [--scale CP] [--wdl L] \
         [--superbatches N] [--batches N | --epochs E --positions N] [--batch-size N] [--lr X] [--final-lr X] \
         [--warmup-batches N] \
         [--l1-reg X] [--threads N] [--buffer-mb N] [--save-rate N] [--seed N] \
         [--threat-width 512|1024] [--experts N] [--doubt WIDTH] [--doubt-leak X]"
    );
    exit(2)
}

type Sparse = bullet_trainer::model::SparseInput;
type Dense = bullet_trainer::model::DenseInput<f32>;
type Inputs = (((((((Sparse, Sparse), Sparse), Sparse), Sparse), Sparse), Sparse), Dense);
type Node<'a> = bullet_trainer::model::ModelNode<'a>;

/// Appends feature indices to one position's slot of a sparse input, whose
/// unused end is marked with -1. What does not fit is dropped.
struct Slot<'a> {
    indices: &'a mut [i32],
    used: usize,
}

impl<'a> Slot<'a> {
    fn new(indices: &'a mut [i32]) -> Self {
        Self { indices, used: 0 }
    }

    fn push(&mut self, index: usize) {
        if let Some(entry) = self.indices.get_mut(self.used) {
            *entry = index as i32;
            self.used += 1;
        }
    }

    fn finish(self) {
        self.indices[self.used..].fill(-1);
    }
}

fn make_mapper(inputs: &ModelInputs<Inputs>, scale: f32, wdl: f32) -> ModelInputsMapper<ChessBoard> {
    ModelInputsMapper::build(
        inputs,
        move |pos: &ChessBoard,
              _step: Step,
              (((((((stm_kps, ntm_kps), stm_thr), ntm_thr), stm_pk), ntm_pk), bucket), target)| {
            let board = Board::from_chessboard(pos);
            let views = [View::new(&board, 0), View::new(&board, 1)];

            for (colour, (kps, pk)) in [(stm_kps, stm_pk), (ntm_kps, ntm_pk)].into_iter().enumerate() {
                let (mut kps, mut pk) = (Slot::new(kps), Slot::new(pk));
                map_placement(&board, &views[colour], colour, |i| kps.push(i), |i| pk.push(i));
                kps.finish();
                pk.finish();
            }

            let mut thr = [Slot::new(stm_thr), Slot::new(ntm_thr)];
            for_each_threat(&board, |threat| {
                for (colour, slot) in thr.iter_mut().enumerate() {
                    slot.push(threats::input(&threat, &views[colour], colour));
                }
            });
            thr.into_iter().for_each(Slot::finish);

            bucket[0] = features::bucket(&board) as i32;

            let result = f32::from(pos.result) / 2.0;
            let score = 1.0 / (1.0 + (-f32::from(pos.score) / scale).exp());
            target[0] = wdl * result + (1.0 - wdl) * score;
        },
    )
}

/// The weight the engine will use for `weight`: rounded to a multiple of
/// `1 / scale` and at most `limit / scale` in size. The gradient passes through
/// as if nothing had been done.
fn as_exported(weight: Node, scale: f64, limit: f64) -> Node {
    let range = (limit / scale) as f32;
    weight.clip_pass_through_grad(-range, range).faux_quantise(scale as f32, true)
}

/// The largest int8 magnitude used.
const I8_MAX: f64 = 127.0;

/// The model's per-bucket layers are sums of one part per bucket and one that
/// all queen states of a men bucket share, so that rare combinations start from
/// what the common ones have learned. This adds up the exported values.
fn with_shared(name: &'static str) -> SavedFormat {
    SavedFormat::id(name).transform(move |weights, values| {
        let shape = weights.get(name).shape;
        let shared = weights.get(&format!("{name}s")).values.f32().to_vec();
        let (rows, shared_rows) = (shape.rows(), shape.rows() / QUEEN_STATES);
        assert_eq!(shared.len() * QUEEN_STATES, values.len());
        values.iter().enumerate().map(|(i, v)| v + shared[i / rows * shared_rows + i % rows % shared_rows]).collect()
    })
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

fn clamp_all(values: Vec<f32>, range: f64) -> Vec<f32> {
    values.into_iter().map(|v| v.clamp(-range as f32, range as f32)).collect()
}

/// The `[crelu, square] -> hidden -> 1` layers, in the order `net::Tail` reads.
fn tail_format(formats: &mut Vec<SavedFormat>, names: [&'static str; 4], hidden: usize) {
    let [l2w, l2b, l3w, l3b] = names;
    let l2_rows = OUTPUT_BUCKETS * hidden;
    formats.extend([
        // Inputs [0, L1) are crelu(l1) and [L1, 2 L1) are l1^2; their integer
        // "ones" differ, so the squared columns are rescaled to match.
        with_shared(l2w)
            .transform(move |_, values| scale_columns(values, l2_rows, L1, 2 * L1, L1_CRELU_ONE / L1_SQR_ONE))
            .round()
            .quantise::<i16>(Q2 as i16),
        with_shared(l2b)
            .transform(|_, values| scale_all(values, L1_CRELU_ONE / 1016.0))
            .round()
            .quantise::<i32>(1016 * Q2),
        with_shared(l3w).round().quantise::<i16>(Q3 as i16),
        with_shared(l3b)
            .transform(|_, values| scale_all(values, L1_CRELU_ONE / 1016.0))
            .round()
            .quantise::<i32>(1016 * Q3),
    ]);
}

/// The names of tail `index`'s tensors.
fn tail_names(prefix: &str, index: usize) -> [&'static str; 4] {
    ["l2w", "l2b", "l3w", "l3b"].map(|layer| &*format!("{prefix}{index}{layer}").leak())
}

/// The `.nnue` layout: header, then every tensor column-major (so each sparse
/// input's weights are contiguous), quantised as the spec's integer inference
/// expects. Scale factors that are not powers of two are folded into the
/// weights here so the engine only ever shifts.
fn saved_format(config: &Config) -> Vec<SavedFormat> {
    let qa = f64::from(QA);
    let mut formats = vec![
        SavedFormat::custom(net::header(config.scale.round() as i32, &config.name, config.variant)),
        SavedFormat::id("l0w")
            .transform(move |weights, values| {
                let shared = weights.get("l0f").values.f32().repeat(KPS_BUCKETS);
                assert_eq!(values.len(), shared.len());
                clamp_all(values.iter().zip(shared).map(|(a, b)| a + b).collect(), I8_MAX / qa)
            })
            .round()
            .quantise::<i8>(QA as i16),
        SavedFormat::id("l0b").round().quantise::<i16>(QA as i16),
        SavedFormat::id("thrw")
            .transform(move |_, values| clamp_all(values, I8_MAX / qa))
            .round()
            .quantise::<i8>(QA as i16),
        SavedFormat::id("pk1w").round().quantise::<i16>(QA as i16),
        SavedFormat::id("pk1b").round().quantise::<i16>(QA as i16),
        // Encoder output must land on the accumulator scale QA after
        // `>> PK_OUT_SHIFT`, while its input "one" is PK_SQR_ONE rather than QA.
        SavedFormat::id("pk2w")
            .transform(|_, values| scale_all(clamp_all(values, I8_MAX / PK2_SCALE), PK2_SCALE / 64.0))
            .round()
            .quantise::<i8>(64),
        SavedFormat::id("pk2b").round().quantise::<i32>(QA << PK_OUT_SHIFT),
        with_shared("l1w")
            .transform(|_, values| clamp_all(values, I8_MAX / f64::from(Q1)))
            .round()
            .quantise::<i8>(Q1 as i16),
        with_shared("l1b").transform(|_, values| scale_all(values, L1_ONE / 8128.0)).round().quantise::<i32>(8128),
    ];
    for index in 0..config.variant.experts {
        tail_format(&mut formats, tail_names("t", index), L2);
    }
    if config.variant.experts > 1 {
        for name in ["mixsw", "mixnw"] {
            formats.push(
                SavedFormat::id(name)
                    .transform(|_, values| clamp_all(values, I8_MAX / f64::from(Q1)))
                    .round()
                    .quantise::<i8>(Q1 as i16),
            );
        }
        formats.push(
            SavedFormat::id("mixb")
                .transform(|_, values| values.iter().map(|v| ((v + MIX_START) as f64 * L1_ONE / 8128.0) as f32).collect())
                .round()
                .quantise::<i32>(8128),
        );
    }
    if config.variant.doubt > 0 {
        tail_format(&mut formats, tail_names("u", 0), config.variant.doubt);
    }
    formats
}

/// Every tail's gate starts here, whatever the pawns.
const MIX_START: f32 = 0.5;

/// The filter for *.binpack data: past the opening, not in check, a sane score,
/// and a quiet move played.
fn keep_binpack_entry(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

/// One layer per output bucket: `weights` and `bias` as the engine will use
/// them, rounded to `1 / scale` if a scale is given.
struct Bucketed<'a> {
    weights: Node<'a>,
    bias: Node<'a>,
}

impl<'a> Bucketed<'a> {
    fn new(
        builder: &'a ModelBuilder,
        names: [&str; 2],
        inputs: usize,
        outputs: usize,
        rounding: Option<(f64, f64)>,
    ) -> Self {
        let [weight, bias] = names;
        let rows = OUTPUT_BUCKETS * outputs;
        let shared_rows = MEN_BUCKETS * outputs;
        // The shared part starts at random, the part of each bucket at zero.
        let init = InitSettings::Normal { mean: 0.0, stdev: (2.0 / inputs as f32).sqrt() };
        let combined = |name: &str, columns, init| {
            let shared = builder.new_weights(format!("{name}s"), (shared_rows, columns), init);
            let own = builder.new_weights(name, (rows, columns), InitSettings::Zeroed);
            own + shared.broadcast_across_rows(QUEEN_STATES)
        };
        let weights = combined(weight, inputs, init);
        let weights = match rounding {
            Some((scale, limit)) => as_exported(weights, scale, limit),
            None => weights,
        };
        Self { weights, bias: combined(bias, 1, InitSettings::Zeroed) }
    }

    fn forward(&self, input: Node<'a>, buckets: Node<'a>) -> Node<'a> {
        (self.weights.matmul(input) + self.bias).select(buckets)
    }
}

/// The `[crelu, square] -> hidden -> 1` layers after L1.
fn tail<'a>(
    builder: &'a ModelBuilder,
    names: [&str; 4],
    hidden: usize,
    input: Node<'a>,
    buckets: Node<'a>,
) -> Node<'a> {
    let [l2w, l2b, l3w, l3b] = names;
    let l2 = Bucketed::new(builder, [l2w, l2b], 2 * L1, hidden, None);
    let l3 = Bucketed::new(builder, [l3w, l3b], hidden, 1, None);
    l3.forward(l2.forward(input, buckets).crelu(), buckets)
}

type InputNodes<'a> = (((((((Node<'a>, Node<'a>), Node<'a>), Node<'a>), Node<'a>), Node<'a>), Node<'a>), Node<'a>);

/// The network, with the rounding of the engine's integer arithmetic in the
/// forward pass, and its loss.
#[allow(clippy::type_complexity)]
fn model<'a>(
    config: &Config,
    builder: &'a ModelBuilder,
    (((((((stm_kps, ntm_kps), stm_thr), ntm_thr), stm_pk), ntm_pk), buckets), target): InputNodes<'a>,
) -> (Option<Node<'a>>, Vec<(String, Node<'a>)>) {
    let Variant { threat_width, experts, doubt } = config.variant;
    let qa = f64::from(QA);

    // Piece-square block: a part shared by all buckets, which starts at random,
    // and one per bucket, which starts at zero. The file holds their sum.
    let init = InitSettings::Normal { mean: 0.0, stdev: (2.0 / KPS_MAX_ACTIVE as f32).sqrt() };
    let l0f = builder.new_weights("l0f", (ACC, KPS_PLANE), init);
    let l0w = builder.new_weights("l0w", (ACC, KPS_INPUTS), InitSettings::Zeroed);
    let l0b = builder.new_weights("l0b", (ACC, 1), InitSettings::Zeroed).faux_quantise(QA as f32, true);
    let l0w = as_exported(l0w + l0f.repeat(KPS_BUCKETS), qa, I8_MAX);

    // Threat block: starts at zero, as a correction on top of the piece-square
    // block.
    let thrw = builder.new_weights("thrw", (threat_width, THR_INPUTS), InitSettings::Zeroed);
    let thrw = as_exported(thrw, qa, I8_MAX);

    // Pawn encoder.
    let pk1 = builder.new_affine("pk1", PK_INPUTS, PK_HIDDEN);
    pk1.init_with_effective_input_size(PK_MAX_ACTIVE);
    let pk1w = pk1.weights.faux_quantise(QA as f32, true);
    let pk1b = pk1.bias.faux_quantise(QA as f32, true);
    let pk2 = builder.new_affine("pk2", PK_HIDDEN, HALF);
    let pk2w = as_exported(pk2.weights, PK2_SCALE, I8_MAX);
    let encode = |pawns| (pk1w.matmul(pawns) + pk1b).screlu().faux_quantise(PK_SQR_ONE as f32, false);
    let encoded = [encode(stm_pk), encode(ntm_pk)];

    let half = |kps: Node<'a>, threats: Node<'a>, encoded: Node<'a>| {
        let placement = |from, to| l0w.slice_rows(from, to).matmul(kps) + l0b.slice_rows(from, to);
        let gate = (pk2w.matmul(encoded) + pk2.bias).faux_quantise(QA as f32, true);
        let (first, second) = if threat_width == HALF {
            (placement(0, HALF) + thrw.matmul(threats), placement(HALF, ACC) + gate)
        } else {
            (
                placement(0, HALF) + thrw.slice_rows(0, HALF).matmul(threats),
                placement(HALF, ACC) + thrw.slice_rows(HALF, ACC).matmul(threats) + gate,
            )
        };
        (first.crelu() * second.crelu()).faux_quantise(PAIR_ONE as f32, true)
    };
    let x = half(stm_kps, stm_thr, encoded[0]).concat(half(ntm_kps, ntm_thr, encoded[1]));

    let l1 = Bucketed::new(builder, ["l1w", "l1b"], ACC, L1, Some((f64::from(Q1), I8_MAX)));
    let l1_out = l1.forward(x, buckets);
    let y = l1_out
        .crelu()
        .faux_quantise(L1_CRELU_ONE as f32, false)
        .concat(l1_out.abs_pow(2.0).crelu().faux_quantise(L1_SQR_ONE as f32, false));

    let tails: Vec<_> = (0..experts).map(|index| tail(builder, tail_names("t", index), L2, y, buckets)).collect();
    let out = if experts == 1 {
        tails[0]
    } else {
        // The pawns of both sides decide how much each tail counts.
        let contribution = |name: &str, encoded: Node<'a>| {
            let init = InitSettings::Normal { mean: 0.0, stdev: 0.1 };
            let weights = builder.new_weights(name, (experts, PK_HIDDEN), init);
            as_exported(weights, f64::from(Q1), I8_MAX).matmul(encoded)
        };
        let bias = builder.new_weights("mixb", (experts, 1), InitSettings::Zeroed);
        let gates = contribution("mixsw", encoded[0]) + contribution("mixnw", encoded[1]) + bias + MIX_START;
        let outputs = tails[1..].iter().fold(tails[0], |all, &tail| all.concat(tail));
        (gates.crelu() * outputs).reduce_sum_rows()
    };

    let error = out.sigmoid() - target;
    let mut loss = error * error;
    if config.l1_reg > 0.0 {
        loss = loss + config.l1_reg * (x.reduce_sum_rows() / ACC as f32);
    }
    let mut outputs = vec![("output".to_string(), out)];

    if doubt > 0 {
        // The size of the error, from the same L1 activations. Only a part of
        // the gradient reaches the layers shared with the evaluation.
        let leak = config.doubt_leak;
        let y = y.detach() * (1.0 - leak) + y * leak;
        let estimate = tail(builder, tail_names("u", 0), doubt, y, buckets);
        let miss = estimate * DOUBT_RANGE - error.detach().abs();
        loss = loss + miss * miss;
        outputs.push(("doubt".to_string(), estimate));
    }

    (Some(loss.reduce_sum_batch()), outputs)
}

/// Keeps what a later run or the engine needs: the float weights and the
/// exported network.
fn save_checkpoint(optimiser: &Optimiser<ExecutionContext, AdamW<ExecutionContext>>, format: &[SavedFormat], path: &str) {
    let state = format!("{path}/optimiser_state");
    fs::create_dir_all(&state).unwrap();
    let mut file = std::io::BufWriter::new(fs::File::create(format!("{state}/weights.bin")).unwrap());
    optimiser.cpu_weights().unwrap().write_into(&mut file).unwrap();
    if let Err(e) = save_quantised(optimiser, format, &format!("{path}/quantised.bin")) {
        println!("no quantised network: {e}");
    }
}

fn model_inputs() -> ModelInputs<Inputs> {
    ModelInputs::default()
        .add_sparse("stm/kps", (KPS_INPUTS, 1), KPS_MAX_ACTIVE)
        .add_sparse("ntm/kps", (KPS_INPUTS, 1), KPS_MAX_ACTIVE)
        .add_sparse("stm/thr", (THR_INPUTS, 1), THR_MAX_ACTIVE)
        .add_sparse("ntm/thr", (THR_INPUTS, 1), THR_MAX_ACTIVE)
        .add_sparse("stm/pk", (PK_INPUTS, 1), PK_MAX_ACTIVE)
        .add_sparse("ntm/pk", (PK_INPUTS, 1), PK_MAX_ACTIVE)
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1))
}

fn main() {
    let config = Config::parse();
    let inputs = model_inputs();
    let defn = ModelDefinition::build(&inputs, |builder, nodes| model(&config, builder, nodes));

    let weights = ModelWeights::new(&defn, config.seed);
    let device = DefaultDevice::new(0).unwrap();
    let mut evaluator = ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device.clone(), AdamWParams::default()).unwrap();

    // Weights stay inside what their integer type can hold. The last layer has
    // int16 to spare, and wants more than the default range.
    let limit = |optimiser: &mut Optimiser<_, AdamW<_>>, name: &str, range: f64| {
        let range = range as f32;
        optimiser
            .set_params_for_weight(name, AdamWParams { max_weight: range, min_weight: -range, ..Default::default() });
    };
    for name in ["l0w", "l0f", "thrw"] {
        limit(&mut optimiser, name, I8_MAX / f64::from(QA));
    }
    limit(&mut optimiser, "pk2w", I8_MAX / PK2_SCALE);
    for index in 0..config.variant.experts {
        let [_, _, l3w, _] = tail_names("t", index);
        limit(&mut optimiser, l3w, 3.9);
        limit(&mut optimiser, &format!("{l3w}s"), 3.9);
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

    println!(
        "Chimaera {ACC}x2 pairwise -> {L1} -> {L2} -> 1 x{OUTPUT_BUCKETS}; {:?}; scale {} wdl {} l1-reg {} data {:?}",
        config.variant, config.scale, config.wdl, config.l1_reg, config.data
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
                        if warmup > 0 && batch < warmup as f32 {
                            cosine * (batch + 1.0) / warmup as f32
                        } else {
                            cosine
                        }
                    }),
                    log_rate: 64,
                    track_grad_norms: false,
                },
                ReadMapLoader::new($reader, mapper.clone(), config.threads as u8),
                |_, _, _| {},
                |optimiser, step| {
                    let superbatch = step.superbatch();
                    if superbatch.is_multiple_of(config.save_rate) || superbatch == step.final_superbatch() {
                        let path = format!("{}/{}-{superbatch}", config.out, config.name);
                        save_checkpoint(optimiser, &format, &path);
                        println!("Saved [{path}]");
                    }
                },
            )
            .unwrap();
        };
    }
    // Public sets come as *.binpack; everything else is viriformat from
    // Thrawn's datagen.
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

#[cfg(test)]
mod tests {
    use super::*;
    use bullet_compiler::tensor::TValue;
    use chimaera::net::{QuantNet, reorder};

    /// The forward pass the trainer differentiates, run on the CPU, against the
    /// integer evaluation of the network it exports.
    fn check(options: &str) {
        let args = format!("--data unused --name test {options}");
        let config = Config::from_args(args.split_whitespace().map(str::to_string).collect());
        let inputs = model_inputs();
        let defn = ModelDefinition::build(&inputs, |builder, nodes| model(&config, builder, nodes));

        // Weights of about the size training gives them.
        let mut weights = ModelWeights::new(&defn, 1);
        let noise = ModelWeights::new(&defn, 2);
        let names: Vec<(String, usize)> = noise.iter().map(|(n, t)| (n.clone(), t.values.size())).collect();
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        for (name, size) in names {
            let (range, offset) = match name.trim_end_matches('s') {
                "l0f" => (0.15, 0.0),
                "l0w" => (0.1, 0.0),
                "l0b" => (0.1, 0.3),
                "thrw" => (0.06, 0.0),
                "pk1w" | "pk1b" | "pk2w" | "pk2b" => (0.2, 0.05),
                "l1w" | "l1b" => (0.2, 0.0),
                _ => (0.4, 0.05),
            };
            assert!(weights.set(&name, TValue::F32((0..size).map(|_| uniform() * range + offset).collect())));
        }

        let bytes = weights.to_quantised_buffer(&saved_format(&config), true).unwrap();
        let net = QuantNet::from_bytes(&bytes).unwrap();
        assert_eq!((net.name.as_str(), net.variant), ("test", config.variant));

        let reversed = |width: usize| (0..width).rev().collect::<Vec<_>>();
        let reordered = reorder(&bytes, &reversed(HALF), &reversed(PK_HIDDEN)).unwrap();
        let reordered = QuantNet::from_bytes(&reordered).unwrap();

        let device = DefaultDevice::new(0).unwrap();
        let pool = HostPool::new(device.clone());
        let mapper = make_mapper(&inputs, config.scale, 0.0);
        let positions = chimaera::PROBE_FENS.map(|fen| format!("{fen} | 0 | 0.0").parse::<ChessBoard>().unwrap());
        let batch = mapper.map(&pool, &positions, Default::default(), 1).unwrap().to_device(&device).unwrap();
        let forward = defn.lower_forward(positions.len()).unwrap();
        let node = |id| *forward.map().get(id).unwrap();
        let mut seeds = std::collections::BTreeMap::new();
        seeds.extend(defn.ir().inputs().iter().map(|(id, name)| (node(id), batch[name].to_host().unwrap())));
        seeds.extend(defn.ir().weights().iter().map(|(id, (name, _))| (node(id), weights.get(name).values.clone())));
        seeds.retain(|&id, _| forward.ir().get_node(id).is_ok());
        let results = forward.ir().evaluate(seeds).unwrap().expect("an operation cannot run on the CPU");
        let output = |wanted: &str| {
            let (id, _) = defn.outputs().iter().find(|(_, name)| name == wanted)?;
            Some(results[&node(id)].f32())
        };

        let (evals, estimates) = (output("output").unwrap(), output("doubt"));
        let mut spread = 0.0f32;
        for (i, fen) in chimaera::PROBE_FENS.iter().enumerate() {
            let board = Board::from_chessboard(&positions[i]);
            let trace = net.trace(&board);
            let same = reordered.trace(&board);
            assert_eq!((same.out, same.doubt), (trace.out, trace.doubt), "the order of the units matters in {fen}");
            let float = evals[i] * config.scale;
            println!("{float:9.2} {:6} | {:?} | {fen}", trace.cp, trace.doubt);
            assert!((float - trace.cp as f32).abs() < 2.5, "{float} against {} in {fen}", trace.cp);
            if let (Some(estimates), Some(quant)) = (estimates, trace.doubt) {
                let float = estimates[i].max(0.0) * 1024.0 * DOUBT_RANGE;
                assert!((float - quant as f32).abs() < 1.5, "{float} against {quant} in {fen}");
            }
            spread = spread.max(float.abs());
        }
        assert!(spread > 5.0, "the test weights leave nothing to compare");
    }

    #[test]
    fn forward_matches_export() {
        check("");
    }

    #[test]
    fn forward_matches_export_with_full_width_threats() {
        check("--threat-width 1024");
    }

    #[test]
    fn forward_matches_export_with_experts_and_doubt() {
        check("--experts 4 --doubt 8");
    }
}
