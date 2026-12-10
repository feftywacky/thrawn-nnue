//! Reference forward passes.
//!
//! `FloatNet` evaluates the trainer's raw float weights and exists to check
//! this crate's reading of bullet's model. `QuantNet` evaluates an exported
//! `.nnue` file with plain integer arithmetic: it is the definition the
//! engine's SIMD code must match bit for bit.

use crate::{
    arch::*,
    features::{Board, extract},
};

pub const MAGIC: &[u8; 8] = b"CHIMAERA";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const NAME_SIZE: usize = 24;

/// Integer "one" of each activation, as produced by the shifts below.
pub const L1_ONE: f64 = 65025.0 / 512.0 * Q1 as f64; // 8128.125: pairwise output (a*b >> 9) times Q1
pub const L1_CLAMP: i32 = 8128;
pub const L1_CRELU_ONE: f64 = L1_ONE / 8.0; // crelu(l1) >> 3
pub const L1_SQR_ONE: f64 = L1_ONE * L1_ONE / 65536.0; // l1^2 >> 16
pub const PK_SQR_ONE: f64 = 65025.0 / 512.0; // encoder screlu: h^2 >> 9, at most 127
/// Scale of the encoder's int8 output weights: after `>> PK_OUT_SHIFT` the sum
/// is on the accumulator scale QA.
pub const PK2_SCALE: f64 = (1u32 << PK_OUT_SHIFT) as f64 * QA as f64 / PK_SQR_ONE; // 64.251
pub const L2_CLAMP: i32 = 1016 * Q2;
/// Scale of the final integer output: `cp = out * eval_scale / OUT_ONE`.
pub const OUT_ONE: i64 = 4_161_600; // L1_CRELU_ONE * Q3, rounded

/// Sizes, in elements, of each tensor in file order.
pub const N_L0W: usize = KPS_INPUTS * ACC;
pub const N_TENW: usize = TEN_INPUTS * TEN_WIDTH;
pub const N_PK1W: usize = PK_INPUTS * PK_HIDDEN;
pub const N_PK2W: usize = PK_HIDDEN * HALF;
pub const N_L1W: usize = ACC * OUTPUT_BUCKETS * L1;
pub const N_L2W: usize = 2 * L1 * OUTPUT_BUCKETS * L2;
pub const N_L3W: usize = L2 * OUTPUT_BUCKETS;

pub fn header(eval_scale: i32, name: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_SIZE);
    bytes.extend_from_slice(MAGIC);
    for value in
        [VERSION, ACC as u32, KING_BUCKETS as u32, PK_HIDDEN as u32, L1 as u32, L2 as u32, OUTPUT_BUCKETS as u32]
    {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&eval_scale.to_le_bytes());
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

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        Ok(self.take(4 * n)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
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

fn bucket_of(board: &Board) -> usize {
    output_bucket(board.occupied().count_ones())
}

// ---------------------------------------------------------------------------
// Float reference
// ---------------------------------------------------------------------------

/// The trainer's `raw.bin`: every saved weight as f32, column-major, in save
/// order, with the piece-square factoriser as the last tensor.
pub struct FloatNet {
    l0w: Vec<f32>,
    l0b: Vec<f32>,
    tenw: Vec<f32>,
    pk1w: Vec<f32>,
    pk1b: Vec<f32>,
    pk2w: Vec<f32>,
    pk2b: Vec<f32>,
    l1w: Vec<f32>,
    l1b: Vec<f32>,
    l2w: Vec<f32>,
    l2b: Vec<f32>,
    l3w: Vec<f32>,
    l3b: Vec<f32>,
}

impl FloatNet {
    pub fn from_raw(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, at: 0 };
        let mut net = Self {
            l0w: r.f32s(N_L0W)?,
            l0b: r.f32s(ACC)?,
            tenw: r.f32s(N_TENW)?,
            pk1w: r.f32s(N_PK1W)?,
            pk1b: r.f32s(PK_HIDDEN)?,
            pk2w: r.f32s(N_PK2W)?,
            pk2b: r.f32s(HALF)?,
            l1w: r.f32s(N_L1W)?,
            l1b: r.f32s(OUTPUT_BUCKETS * L1)?,
            l2w: r.f32s(N_L2W)?,
            l2b: r.f32s(OUTPUT_BUCKETS * L2)?,
            l3w: r.f32s(N_L3W)?,
            l3b: r.f32s(OUTPUT_BUCKETS)?,
        };
        let factoriser = r.f32s(KPS_PLANE * ACC)?;
        if r.at != bytes.len() {
            return Err(format!("raw.bin has {} trailing bytes", bytes.len() - r.at));
        }
        for (i, w) in net.l0w.iter_mut().enumerate() {
            *w += factoriser[i % (KPS_PLANE * ACC)];
        }
        Ok(net)
    }

    /// Network output for the side to move; multiply by the eval scale for centipawns.
    pub fn evaluate(&self, board: &Board) -> f32 {
        let features = extract(board);
        let mut x = vec![0f32; ACC];

        for (p, f) in features.iter().enumerate() {
            let mut acc = self.l0b.clone();
            for &i in &f.kps {
                let row = &self.l0w[i as usize * ACC..][..ACC];
                acc.iter_mut().zip(row).for_each(|(a, w)| *a += w);
            }
            for &i in &f.ten {
                let row = &self.tenw[i as usize * TEN_WIDTH..][..TEN_WIDTH];
                acc.iter_mut().zip(row).for_each(|(a, w)| *a += w);
            }

            let mut hidden = self.pk1b.clone();
            for &i in &f.pk {
                let row = &self.pk1w[i as usize * PK_HIDDEN..][..PK_HIDDEN];
                hidden.iter_mut().zip(row).for_each(|(a, w)| *a += w);
            }
            let mut gate = self.pk2b.clone();
            for (j, h) in hidden.iter().enumerate() {
                let h = h.clamp(0.0, 1.0);
                let h = h * h;
                let col = &self.pk2w[j * HALF..][..HALF];
                gate.iter_mut().zip(col).for_each(|(g, w)| *g += h * w);
            }

            for i in 0..HALF {
                x[p * HALF + i] = acc[i].clamp(0.0, 1.0) * (acc[i + HALF] + gate[i]).clamp(0.0, 1.0);
            }
        }

        let b = bucket_of(board);

        let mut l1 = [0f32; L1];
        for (j, v) in l1.iter_mut().enumerate() {
            *v = self.l1b[b * L1 + j];
        }
        for (i, &xi) in x.iter().enumerate() {
            if xi != 0.0 {
                let col = &self.l1w[i * OUTPUT_BUCKETS * L1 + b * L1..][..L1];
                l1.iter_mut().zip(col).for_each(|(v, w)| *v += xi * w);
            }
        }

        let mut y = [0f32; 2 * L1];
        for j in 0..L1 {
            y[j] = l1[j].clamp(0.0, 1.0);
            y[L1 + j] = (l1[j] * l1[j]).clamp(0.0, 1.0);
        }

        let mut out = self.l3b[b];
        for j in 0..L2 {
            let mut l2 = self.l2b[b * L2 + j];
            for (i, &yi) in y.iter().enumerate() {
                l2 += yi * self.l2w[i * OUTPUT_BUCKETS * L2 + b * L2 + j];
            }
            out += l2.clamp(0.0, 1.0) * self.l3w[j * OUTPUT_BUCKETS + b];
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Integer reference
// ---------------------------------------------------------------------------

pub struct QuantNet {
    pub eval_scale: i32,
    pub name: String,
    l0w: Vec<i16>,
    l0b: Vec<i16>,
    tenw: Vec<i16>,
    pk1w: Vec<i16>,
    pk1b: Vec<i16>,
    pk2w: Vec<i8>,
    pk2b: Vec<i32>,
    l1w: Vec<i8>,
    l1b: Vec<i32>,
    l2w: Vec<i16>,
    l2b: Vec<i32>,
    l3w: Vec<i16>,
    l3b: Vec<i32>,
}

/// Every intermediate of one evaluation, for diffing against the engine.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Trace {
    pub bucket: usize,
    /// Pairwise outputs, side to move first.
    pub x: Vec<u8>,
    pub l1: Vec<i32>,
    pub l2: Vec<i32>,
    pub out: i32,
    pub cp: i32,
}

impl QuantNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(8)? != MAGIC {
            return Err("not a Chimaera network (bad magic)".into());
        }
        let dims = r.i32s(8)?;
        let expected = [
            VERSION as i32,
            ACC as i32,
            KING_BUCKETS as i32,
            PK_HIDDEN as i32,
            L1 as i32,
            L2 as i32,
            OUTPUT_BUCKETS as i32,
        ];
        if dims[..7] != expected {
            return Err(format!("header {:?} does not match this build {:?}", &dims[..7], expected));
        }
        let eval_scale = dims[7];
        let tag = r.take(NAME_SIZE)?;
        let name = String::from_utf8_lossy(&tag[..tag.iter().position(|&b| b == 0).unwrap_or(NAME_SIZE)]).into_owned();

        Ok(Self {
            eval_scale,
            name,
            l0w: r.i16s(N_L0W)?,
            l0b: r.i16s(ACC)?,
            tenw: r.i16s(N_TENW)?,
            pk1w: r.i16s(N_PK1W)?,
            pk1b: r.i16s(PK_HIDDEN)?,
            pk2w: r.i8s(N_PK2W)?,
            pk2b: r.i32s(HALF)?,
            l1w: r.i8s(N_L1W)?,
            l1b: r.i32s(OUTPUT_BUCKETS * L1)?,
            l2w: r.i16s(N_L2W)?,
            l2b: r.i32s(OUTPUT_BUCKETS * L2)?,
            l3w: r.i16s(N_L3W)?,
            l3b: r.i32s(OUTPUT_BUCKETS)?,
        })
    }

    /// Float weights, by the trainer's names, that export to this network: the
    /// inverse of `saved_format` in train.rs up to rounding, for `train --resume`
    /// when only the `.nnue` file of a network is left.
    ///
    /// The exported piece-square weight is the sum of a per-bucket weight and a
    /// factoriser shared by the king buckets, each kept within +-0.99 by the
    /// trainer. The factoriser returned is the mean over the buckets, moved
    /// where that is needed for both parts to stay in range.
    pub fn to_float_weights(&self) -> Vec<(&'static str, Vec<f32>)> {
        fn floats<T: Copy + Into<f64>>(values: &[T], one: f64) -> Vec<f32> {
            values.iter().map(|&v| (v.into() / one) as f32).collect()
        }
        const RANGE: f64 = 0.99;
        let plane = KPS_PLANE * ACC;
        let merged: Vec<f64> = self.l0w.iter().map(|&v| f64::from(v) / f64::from(QA)).collect();
        let mut l0f = vec![0.0f32; plane];
        let mut l0w = vec![0.0f32; N_L0W];
        for j in 0..plane {
            let column = (0..KING_BUCKETS).map(|bucket| merged[bucket * plane + j]);
            let (min, max) = column.clone().fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
            let mean = column.sum::<f64>() / KING_BUCKETS as f64;
            let (lo, hi) = ((max - RANGE).max(-RANGE), (min + RANGE).min(RANGE));
            let shared = if lo <= hi { mean.clamp(lo, hi) } else { ((min + max) / 2.0).clamp(-RANGE, RANGE) };
            l0f[j] = shared as f32;
            for bucket in 0..KING_BUCKETS {
                l0w[bucket * plane + j] = (merged[bucket * plane + j] - shared) as f32;
            }
        }
        let l2_rows = OUTPUT_BUCKETS * L2;
        let mut l2w = floats(&self.l2w, f64::from(Q2));
        for value in &mut l2w[L1 * l2_rows..2 * L1 * l2_rows] {
            *value = (f64::from(*value) / (L1_CRELU_ONE / L1_SQR_ONE)) as f32;
        }
        vec![
            ("l0w", l0w),
            ("l0f", l0f),
            ("l0b", floats(&self.l0b, f64::from(QA))),
            ("tenw", floats(&self.tenw, f64::from(QA))),
            ("pk1w", floats(&self.pk1w, f64::from(QA))),
            ("pk1b", floats(&self.pk1b, f64::from(QA))),
            ("pk2w", floats(&self.pk2w, PK2_SCALE)),
            ("pk2b", floats(&self.pk2b, f64::from(QA << PK_OUT_SHIFT))),
            ("l1w", floats(&self.l1w, f64::from(Q1))),
            ("l1b", floats(&self.l1b, L1_ONE)),
            ("l2w", l2w),
            ("l2b", floats(&self.l2b, f64::from(Q2) * L1_CRELU_ONE)),
            ("l3w", floats(&self.l3w, f64::from(Q3))),
            ("l3b", floats(&self.l3b, f64::from(Q3) * L1_CRELU_ONE)),
        ]
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        self.trace(board).cp
    }

    pub fn trace(&self, board: &Board) -> Trace {
        let features = extract(board);
        let mut x = vec![0u8; ACC];

        for (p, f) in features.iter().enumerate() {
            // The engine's accumulator is i16 with wrapping adds.
            let mut acc = self.l0b.clone();
            for &i in &f.kps {
                let row = &self.l0w[i as usize * ACC..][..ACC];
                acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
            }
            for &i in &f.ten {
                let row = &self.tenw[i as usize * TEN_WIDTH..][..TEN_WIDTH];
                acc.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
            }

            let mut hidden = self.pk1b.clone();
            for &i in &f.pk {
                let row = &self.pk1w[i as usize * PK_HIDDEN..][..PK_HIDDEN];
                hidden.iter_mut().zip(row).for_each(|(a, w)| *a = a.wrapping_add(*w));
            }
            let mut gate = self.pk2b.clone();
            for (j, &h) in hidden.iter().enumerate() {
                let h = i32::from(h).clamp(0, 255);
                let s = (h * h) >> 9;
                let col = &self.pk2w[j * HALF..][..HALF];
                gate.iter_mut().zip(col).for_each(|(g, &w)| *g += s * i32::from(w));
            }

            for i in 0..HALF {
                let pk = ((gate[i] + (1 << (PK_OUT_SHIFT - 1))) >> PK_OUT_SHIFT)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX));
                let a = i32::from(acc[i]).clamp(0, 255);
                let g = (i32::from(acc[i + HALF]) + pk).clamp(0, 255);
                x[p * HALF + i] = ((a * g) >> 9) as u8;
            }
        }

        let b = bucket_of(board);

        let mut l1 = vec![0i32; L1];
        for (j, v) in l1.iter_mut().enumerate() {
            *v = self.l1b[b * L1 + j];
        }
        for (i, &xi) in x.iter().enumerate() {
            let col = &self.l1w[i * OUTPUT_BUCKETS * L1 + b * L1..][..L1];
            l1.iter_mut().zip(col).for_each(|(v, &w)| *v += i32::from(xi) * i32::from(w));
        }

        let mut y = [0i32; 2 * L1];
        for j in 0..L1 {
            y[j] = l1[j].clamp(0, L1_CLAMP) >> 3;
            let m = l1[j].abs().min(L1_CLAMP);
            y[L1 + j] = (m * m) >> 16;
        }

        let mut l2 = vec![0i32; L2];
        let mut out = self.l3b[b];
        for j in 0..L2 {
            let mut sum = self.l2b[b * L2 + j];
            for (i, &yi) in y.iter().enumerate() {
                sum += yi * i32::from(self.l2w[i * OUTPUT_BUCKETS * L2 + b * L2 + j]);
            }
            l2[j] = sum;
            out += (sum.clamp(0, L2_CLAMP) >> 12) * i32::from(self.l3w[j * OUTPUT_BUCKETS + b]);
        }

        let cp = (i64::from(out) * i64::from(self.eval_scale) / OUT_ONE) as i32;
        Trace { bucket: b, x, l1, l2, out, cp }
    }
}
