//! The `.nnue` file and the integer reference.
//!
//! `QuantNet` evaluates an exported network with plain integer arithmetic: it
//! is the definition the engine's SIMD code must match bit for bit. The trainer
//! rounds in its forward pass the way this code does, so the two agree up to
//! float error (`train` prints probe evaluations to compare).

use crate::{
    arch::*,
    features::{Board, bucket, extract},
};

pub const MAGIC: &[u8; 8] = b"CHIMAERA";
pub const VERSION: u32 = 2;
pub const HEADER_SIZE: usize = 64;
pub const NAME_SIZE: usize = 12;

/// Integer "one" of each activation, as produced by the shifts below.
pub const PAIR_ONE: f64 = 65025.0 / 512.0; // pairwise output: (a * b + 256) >> 9, at most 127
pub const L1_ONE: f64 = PAIR_ONE * Q1 as f64; // 8128.125
pub const L1_CLAMP: i32 = 8128;
pub const L1_CRELU_ONE: f64 = L1_ONE / 8.0; // crelu(l1) >> 3
pub const L1_SQR_ONE: f64 = L1_ONE * L1_ONE / 65536.0; // l1^2 >> 16
pub const PK_SQR_ONE: f64 = 65025.0 / 512.0; // encoder screlu: h^2 >> 9, at most 127
/// Scale of the encoder's int8 output weights: after `>> PK_OUT_SHIFT` the sum
/// is on the accumulator scale QA.
pub const PK2_SCALE: f64 = (1u32 << PK_OUT_SHIFT) as f64 * QA as f64 / PK_SQR_ONE; // 64.251
pub const L2_CLAMP: i32 = 1016 * Q2;
/// Scale of one tail's integer output.
pub const OUT_ONE: i64 = 4_161_600; // L1_CRELU_ONE * Q3
/// Scale of the gated sum of several tails: a gate's "one" is that of L1.
pub const MIX_ONE: i64 = 33_826_005_000; // OUT_ONE * 8128.125

/// What may differ between two networks of this version. The header records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// Accumulator elements a threat row reaches: `HALF` (the first factor of
    /// every pairwise product) or `ACC`.
    pub threat_width: usize,
    /// Tails per output bucket. With more than one, the pawn encoder weighs them.
    pub experts: usize,
    /// Hidden width of the error estimate; 0 without one.
    pub doubt: usize,
}

impl Default for Variant {
    fn default() -> Self {
        Self { threat_width: HALF, experts: 1, doubt: 0 }
    }
}

pub fn header(eval_scale: i32, name: &str, variant: Variant) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_SIZE);
    bytes.extend_from_slice(MAGIC);
    for value in [VERSION as usize, ACC, KPS_BUCKETS, PK_HIDDEN, L1, L2, OUTPUT_BUCKETS] {
        bytes.extend_from_slice(&(value as u32).to_le_bytes());
    }
    bytes.extend_from_slice(&eval_scale.to_le_bytes());
    for value in [variant.threat_width, variant.experts, variant.doubt] {
        bytes.extend_from_slice(&(value as u32).to_le_bytes());
    }
    let mut tag = [0u8; NAME_SIZE];
    let len = name.len().min(NAME_SIZE - 1);
    tag[..len].copy_from_slice(&name.as_bytes()[..len]);
    bytes.extend_from_slice(&tag);
    assert_eq!(bytes.len(), HEADER_SIZE);
    bytes
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at + n;
        let slice = self.bytes.get(self.at..end).ok_or_else(|| format!("file too short: need {end} bytes"))?;
        self.at = end;
        Ok(slice)
    }

    fn i8s(&mut self, n: usize) -> Result<Vec<i8>, String> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }

    fn i16s(&mut self, n: usize) -> Result<Vec<i16>, String> {
        Ok(self.take(2 * n)?.chunks_exact(2).map(|c| i16::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn i32s(&mut self, n: usize) -> Result<Vec<i32>, String> {
        Ok(self.take(4 * n)?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// The network in `bytes` with its interchangeable units in another order: new
/// unit `i` of each half of the accumulator is old unit `units[i]`, and new unit
/// `i` of the encoder's hidden layer is old unit `hidden[i]`. Every sum has the
/// same terms as before, so the evaluations are identical.
pub fn reorder(bytes: &[u8], units: &[usize], hidden: &[usize]) -> Result<Vec<u8>, String> {
    let variant = QuantNet::from_bytes(bytes)?.variant;
    let both: Vec<usize> = units.iter().copied().chain(units.iter().map(|&i| i + HALF)).collect();
    let threat = &both[..variant.threat_width];

    let mut out = bytes.to_vec();
    let mut at = HEADER_SIZE;
    // Reorders the items of `size` bytes in each of `rows` rows from `at` on.
    let mut permute = |at: usize, rows: usize, order: &[usize], size: usize| {
        let end = at + rows * order.len() * size;
        for row in out[at..end].chunks_exact_mut(order.len() * size) {
            let old = row.to_vec();
            for (item, &from) in row.chunks_exact_mut(size).zip(order) {
                item.copy_from_slice(&old[from * size..][..size]);
            }
        }
        end
    };
    at = permute(at, KPS_INPUTS, &both, 1);
    at = permute(at, 1, &both, 2);
    at = permute(at, THR_INPUTS, threat, 1);
    at = permute(at, PK_INPUTS, hidden, 2);
    at = permute(at, 1, hidden, 2);
    permute(at, 1, hidden, HALF);
    at = permute(at, PK_HIDDEN, units, 1);
    at = permute(at, 1, units, 4);
    at = permute(at, 1, &both, OUTPUT_BUCKETS * L1);
    if variant.experts > 1 {
        at += 4 * OUTPUT_BUCKETS * L1 + variant.experts * Tail::size(L2);
        permute(at, 2, hidden, variant.experts);
    }
    Ok(out)
}

/// L1 activations to one output: `[crelu, square] (32) -> hidden -> 1`, per
/// output bucket.
struct Tail {
    hidden: usize,
    l2w: Vec<i16>,
    l2b: Vec<i32>,
    l3w: Vec<i16>,
    l3b: Vec<i32>,
}

impl Tail {
    /// Bytes in the file.
    const fn size(hidden: usize) -> usize {
        OUTPUT_BUCKETS * (2 * L1 * hidden * 2 + hidden * 4 + hidden * 2 + 4)
    }

    fn read(r: &mut Reader, hidden: usize) -> Result<Self, String> {
        Ok(Self {
            hidden,
            l2w: r.i16s(2 * L1 * OUTPUT_BUCKETS * hidden)?,
            l2b: r.i32s(OUTPUT_BUCKETS * hidden)?,
            l3w: r.i16s(hidden * OUTPUT_BUCKETS)?,
            l3b: r.i32s(OUTPUT_BUCKETS)?,
        })
    }

    fn forward(&self, bucket: usize, y: &[i32; 2 * L1]) -> i32 {
        let mut out = self.l3b[bucket];
        for j in 0..self.hidden {
            let mut sum = self.l2b[bucket * self.hidden + j];
            for (i, &yi) in y.iter().enumerate() {
                sum += yi * i32::from(self.l2w[(i * OUTPUT_BUCKETS + bucket) * self.hidden + j]);
            }
            out += (sum.clamp(0, L2_CLAMP) >> 12) * i32::from(self.l3w[j * OUTPUT_BUCKETS + bucket]);
        }
        out
    }
}

/// The gate of each tail: one contribution per perspective, from the encoder's
/// hidden layer.
struct Mixer {
    /// `[side to move, other side]`, each `[hidden][tail]`.
    weights: [Vec<i8>; 2],
    bias: Vec<i32>,
}

pub struct QuantNet {
    pub eval_scale: i32,
    pub name: String,
    pub variant: Variant,
    l0w: Vec<i8>,
    l0b: Vec<i16>,
    thrw: Vec<i8>,
    pk1w: Vec<i16>,
    pk1b: Vec<i16>,
    pk2w: Vec<i8>,
    pk2b: Vec<i32>,
    l1w: Vec<i8>,
    l1b: Vec<i32>,
    tails: Vec<Tail>,
    mixer: Option<Mixer>,
    doubt: Option<Tail>,
}

/// What `inspect eval` prints of one evaluation, for diffing against the engine.
pub struct Trace {
    pub bucket: usize,
    /// Pairwise outputs, side to move first.
    pub x: Vec<u8>,
    /// Activations of the pawn encoder's hidden layer, side to move first.
    pub hidden: Vec<u8>,
    pub l1: Vec<i32>,
    /// On the scale `OUT_ONE`, or `MIX_ONE` with several tails.
    pub out: i64,
    pub cp: i32,
    /// The error estimate, in 1/1024 of the win probability, at most 255.
    pub doubt: Option<i32>,
}

/// The error estimate's network output of 1.0 stands for this much error of
/// the win probability.
pub const DOUBT_RANGE: f32 = 0.125;

impl QuantNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != MAGIC {
            return Err("not a Chimaera network (bad magic)".into());
        }
        let dims = r.i32s(11)?;
        let expected = [VERSION as usize, ACC, KPS_BUCKETS, PK_HIDDEN, L1, L2, OUTPUT_BUCKETS].map(|v| v as i32);
        if dims[..7] != expected {
            return Err(format!("header {:?} does not match this build {:?}", &dims[..7], expected));
        }
        let eval_scale = dims[7];
        let variant =
            Variant { threat_width: dims[8] as usize, experts: dims[9] as usize, doubt: dims[10] as usize };
        if ![HALF, ACC].contains(&variant.threat_width) || !(1..=16).contains(&variant.experts) || variant.doubt > 256
        {
            return Err(format!("unknown variant {variant:?}"));
        }
        let tag = r.take(NAME_SIZE)?;
        let name = String::from_utf8_lossy(&tag[..tag.iter().position(|&b| b == 0).unwrap_or(NAME_SIZE)]).into_owned();

        Ok(Self {
            eval_scale,
            name,
            variant,
            l0w: r.i8s(KPS_INPUTS * ACC)?,
            l0b: r.i16s(ACC)?,
            thrw: r.i8s(THR_INPUTS * variant.threat_width)?,
            pk1w: r.i16s(PK_INPUTS * PK_HIDDEN)?,
            pk1b: r.i16s(PK_HIDDEN)?,
            pk2w: r.i8s(PK_HIDDEN * HALF)?,
            pk2b: r.i32s(HALF)?,
            l1w: r.i8s(ACC * OUTPUT_BUCKETS * L1)?,
            l1b: r.i32s(OUTPUT_BUCKETS * L1)?,
            tails: (0..variant.experts).map(|_| Tail::read(&mut r, L2)).collect::<Result<_, _>>()?,
            mixer: if variant.experts > 1 {
                Some(Mixer {
                    weights: [r.i8s(PK_HIDDEN * variant.experts)?, r.i8s(PK_HIDDEN * variant.experts)?],
                    bias: r.i32s(variant.experts)?,
                })
            } else {
                None
            },
            doubt: if variant.doubt > 0 { Some(Tail::read(&mut r, variant.doubt)?) } else { None },
        })
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        self.trace(board).cp
    }

    pub fn trace(&self, board: &Board) -> Trace {
        fn add(acc: &mut [i32], weights: &[i8], index: i32) {
            let row = &weights[index as usize * acc.len()..][..acc.len()];
            acc.iter_mut().zip(row).for_each(|(a, &w)| *a += i32::from(w));
        }

        let features = extract(board);
        let mut x = vec![0u8; ACC];
        let mut activations = Vec::with_capacity(2 * PK_HIDDEN);
        let mut gates = self.mixer.as_ref().map(|mixer| mixer.bias.clone()).unwrap_or_default();

        for (p, f) in features.iter().enumerate() {
            let mut acc: Vec<i32> = self.l0b.iter().map(|&b| i32::from(b)).collect();
            for &i in &f.kps {
                add(&mut acc, &self.l0w, i);
            }
            for &i in &f.thr {
                add(&mut acc[..self.variant.threat_width], &self.thrw, i);
            }

            let mut hidden: Vec<i32> = self.pk1b.iter().map(|&b| i32::from(b)).collect();
            for &i in &f.pk {
                let row = &self.pk1w[i as usize * PK_HIDDEN..][..PK_HIDDEN];
                hidden.iter_mut().zip(row).for_each(|(a, &w)| *a += i32::from(w));
            }
            let mut gate = self.pk2b.clone();
            for (j, &h) in hidden.iter().enumerate() {
                let h = h.clamp(0, 255);
                let s = (h * h) >> 9;
                activations.push(s as u8);
                let col = &self.pk2w[j * HALF..][..HALF];
                gate.iter_mut().zip(col).for_each(|(g, &w)| *g += s * i32::from(w));
                if let Some(mixer) = &self.mixer {
                    let row = &mixer.weights[p][j * gates.len()..][..gates.len()];
                    gates.iter_mut().zip(row).for_each(|(g, &w)| *g += s * i32::from(w));
                }
            }

            for i in 0..HALF {
                let pk = (gate[i] + (1 << (PK_OUT_SHIFT - 1))) >> PK_OUT_SHIFT;
                let a = acc[i].clamp(0, 255);
                let g = (acc[i + HALF] + pk).clamp(0, 255);
                x[p * HALF + i] = ((a * g + 256) >> 9) as u8;
            }
        }

        let b = bucket(board);

        let mut l1 = self.l1b[b * L1..][..L1].to_vec();
        for (i, &xi) in x.iter().enumerate() {
            let col = &self.l1w[(i * OUTPUT_BUCKETS + b) * L1..][..L1];
            l1.iter_mut().zip(col).for_each(|(v, &w)| *v += i32::from(xi) * i32::from(w));
        }

        let mut y = [0i32; 2 * L1];
        for j in 0..L1 {
            y[j] = l1[j].clamp(0, L1_CLAMP) >> 3;
            let m = l1[j].abs().min(L1_CLAMP);
            y[L1 + j] = (m * m) >> 16;
        }

        let (out, one) = if self.mixer.is_none() {
            (i64::from(self.tails[0].forward(b, &y)), OUT_ONE)
        } else {
            let mixed = self.tails.iter().zip(&gates);
            let sum = mixed.map(|(tail, &g)| i64::from(tail.forward(b, &y)) * i64::from(g.clamp(0, L1_CLAMP))).sum();
            (sum, MIX_ONE)
        };
        let cp = (out * i64::from(self.eval_scale) / one) as i32;
        let doubt = self.doubt.as_ref().map(|tail| {
            let estimate = i64::from(tail.forward(b, &y)) * i64::from((1024.0 * DOUBT_RANGE) as i32) / OUT_ONE;
            estimate.clamp(0, 255) as i32
        });
        Trace { bucket: b, x, hidden: activations, l1, out, cp, doubt }
    }
}
