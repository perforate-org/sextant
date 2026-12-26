//! Four-bit codes of vectors: an eighth of the `f32`s they stand for.
//!
//! ```text
//! row: factor f32 | codes, two components a byte, the low nibble first
//! ```
//!
//! A nibble `u` stands for `u − 7.5` steps, and the factor turns a dot product of those into one
//! of the vector's: `x · q ≈ factor × (c · q)`, with `factor = x · x / (c · x)`. That choice of
//! factor makes the estimate exact for `q = x`, and unbiased over the directions of what
//! rounding lost, as `RaBitQ` shows (arXiv 2405.12497). The step is the one, of several that clip
//! the largest components more or less, whose codes point closest to the vector.
//!
//! The scan is integer arithmetic over a query rounded to eight bits, so an estimate is bitwise
//! the same on every target. It ranks candidates: score those again by the whole vectors.

#![expect(
    clippy::float_arithmetic,
    reason = "quantization is floating-point by definition"
)]

use alloc::vec::Vec;

#[cfg(target_arch = "x86_64")]
mod avx2;

/// The bytes before a row's codes.
const FACTOR: usize = 4;

/// The magnitude the outermost codes stand for, as shares of the vector's largest.
const CLIPS: [f32; 7] = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

/// The bytes of codes in a block, summed lane by lane.
const LANES: usize = 32;

/// How many blocks sum up in 16 bits: each adds at most 2 · 15 · 127 to a lane.
const RUN: usize = 8;

const _: () = assert!(RUN * 2 * 15 * 127 <= 0x7fff, "a lane holds a run");

/// A row of four-bit codes, made by [`U4Row::encode`].
///
/// ```
/// use sextant_index::{U4Query, U4Row};
///
/// fn dots(rows: &[Vec<u8>], query: &U4Query) -> Vec<f32> {
///     #[cfg(target_arch = "x86_64")]
///     if std::arch::is_x86_feature_detected!("avx2") {
///         // SAFETY: the processor has AVX2.
///         return unsafe { dots_avx2(rows, query) };
///     }
///     rows.iter().map(|row| U4Row::new(row).dot(query)).collect()
/// }
///
/// #[cfg(target_arch = "x86_64")]
/// #[target_feature(enable = "avx2")]
/// fn dots_avx2(rows: &[Vec<u8>], query: &U4Query) -> Vec<f32> {
///     let mut dots = Vec::new();
///     for row in rows {
///         dots.push(U4Row::new(row).dot_avx2(query));
///     }
///     dots
/// }
///
/// let rows = [U4Row::encode(&[0.5, -0.5]), U4Row::encode(&[-0.5, -0.5])];
/// assert_eq!(dots(&rows, &U4Query::new(&[1.0, 0.0])), [0.5, -0.5]);
/// # // This is also the test of `dot_avx2`, as the crate's own tests forbid `unsafe`: every
/// # // length up to several blocks and into a second run, at the largest products too.
/// # for dims in (0..300_u16).chain(500..530) {
/// #     let ramp: Vec<f32> = (0..dims).map(|at| f32::from(at * 37 % 101) - 50.0).collect();
/// #     let vectors = [ramp, vec![1.0; dims.into()], vec![-1.0; dims.into()]];
/// #     let rows = vectors.each_ref().map(|vector| U4Row::encode(vector));
/// #     for query in vectors.each_ref().map(|vector| U4Query::new(vector)) {
/// #         let expected = rows.each_ref().map(|row| U4Row::new(row).dot(&query));
/// #         assert_eq!(dots(&rows, &query), expected);
/// #     }
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct U4Row<'a> {
    factor: f32,
    codes: &'a [u8],
}

impl<'a> U4Row<'a> {
    /// The bytes of a row of `dims` components.
    #[must_use]
    pub const fn stride(dims: usize) -> usize {
        dims.div_ceil(2).saturating_add(FACTOR)
    }

    /// The row that stands for `vector`: [`U4Row::stride`] bytes.
    #[must_use]
    pub fn encode(vector: &[f32]) -> Vec<u8> {
        let largest = vector.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
        let best = CLIPS
            .map(|clip| Coded::new(vector, largest * clip / 7.5))
            .into_iter()
            .max_by(|a, b| a.closeness().total_cmp(&b.closeness()))
            .unwrap_or_default();
        let mut row = Vec::with_capacity(Self::stride(vector.len()));
        row.extend_from_slice(&best.factor(vector).to_le_bytes());
        row.extend(vector.chunks(2).map(|pair| {
            let nibble = |at: usize| pair.get(at).map_or(0, |&v| code(v, best.step));
            nibble(1).wrapping_mul(16).wrapping_add(nibble(0))
        }));
        row
    }

    /// The row stored in `bytes`; one without a factor is the zero vector.
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        let (factor, codes) = bytes.split_first_chunk().unwrap_or((&[0; FACTOR], &[]));
        Self {
            factor: f32::from_le_bytes(*factor),
            codes,
        }
    }

    /// About the dot product of the vector the row stands for and the query's, which must have
    /// as many components.
    #[inline]
    #[must_use]
    pub fn dot(self, query: &U4Query) -> f32 {
        let runs = self.codes.chunks(RUN * LANES).zip(query.runs());
        let sum = runs.fold(0_i32, |sum, (codes, (low, high))| {
            sum.wrapping_add(run(codes, low, high))
        });
        self.scaled(sum, query)
    }

    /// [`U4Row::dot`], bit for bit, two to three times as fast.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2. A function compiled for it calls this without `unsafe`, and
    /// has it inlined, so put the loop over the rows in one, as in the example of [`U4Row`].
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[must_use]
    #[target_feature(enable = "avx2")]
    pub fn dot_avx2(self, query: &U4Query) -> f32 {
        self.scaled(avx2::sum(self.codes, &query.low, &query.high), query)
    }

    /// The dot product of the vectors, from the `sum` of the products of codes and components.
    #[inline]
    fn scaled(self, sum: i32, query: &U4Query) -> f32 {
        // `u − 7.5` steps for each `u`, twice over to stay whole.
        let twice = sum.wrapping_mul(2).wrapping_sub(query.offset);
        self.factor * query.step * float(twice)
    }
}

/// The dot product of at most [`RUN`] blocks of codes with the query's components.
///
/// 16-bit lanes, plain loops over arrays: compilers turn them into the widest vectors a target
/// has, twice as fast as widening every product to 32 bits.
#[inline]
fn run(codes: &[u8], low: &[i8], high: &[i8]) -> i32 {
    let (blocks, rest) = codes.as_chunks::<LANES>();
    let ((lows, low), (highs, high)) = (low.as_chunks::<LANES>(), high.as_chunks::<LANES>());
    let mut lanes = [0_i16; LANES];
    for ((codes, low), high) in blocks.iter().zip(lows).zip(highs) {
        for (((lane, code), low), high) in lanes.iter_mut().zip(codes).zip(low).zip(high) {
            *lane = lane.wrapping_add(products(*code, *low, *high));
        }
    }
    lanes.into_iter().fold(tail(rest, low, high), |sum, lane| {
        sum.wrapping_add(i32::from(lane))
    })
}

/// The dot product of the codes after the last whole block.
#[inline]
fn tail(codes: &[u8], low: &[i8], high: &[i8]) -> i32 {
    let bytes = codes.iter().zip(low).zip(high);
    bytes.fold(0_i32, |sum, ((&codes, &low), &high)| {
        sum.wrapping_add(i32::from(products(codes, low, high)))
    })
}

/// What the two components of a byte of codes add to a dot product.
#[inline]
fn products(codes: u8, low: i8, high: i8) -> i16 {
    let first = i16::from(codes & 15).wrapping_mul(i16::from(low));
    first.wrapping_add(i16::from(codes >> 4).wrapping_mul(i16::from(high)))
}

/// A query rounded to eight bits, for the dot products of [`U4Row`]s with it.
#[derive(Clone, Debug)]
pub struct U4Query {
    /// The components the low nibbles stand for: the first, the third and so on.
    low: Vec<i8>,
    high: Vec<i8>,
    /// 15 times the sum of all of them.
    offset: i32,
    /// Half of what one of their units stands for.
    step: f32,
}

impl U4Query {
    /// What each [`RUN`] of blocks of a row's codes is multiplied by.
    fn runs(&self) -> impl Iterator<Item = (&[i8], &[i8])> {
        let runs = |lanes| <[i8]>::chunks(lanes, RUN * LANES);
        runs(&self.low).zip(runs(&self.high))
    }

    /// The query `vector`.
    #[must_use]
    pub fn new(vector: &[f32]) -> Self {
        let largest = vector.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
        let step = largest / 127.0;
        let (mut low, mut high) = (Vec::new(), Vec::new());
        for pair in vector.chunks(2) {
            let rounded = |at: usize| pair.get(at).map_or(0, |&v| rounded(v, step));
            low.push(rounded(0));
            high.push(rounded(1));
        }
        let sum = low
            .iter()
            .chain(&high)
            .fold(0_i32, |sum, &v| sum.wrapping_add(i32::from(v)));
        Self {
            low,
            high,
            offset: sum.wrapping_mul(15),
            step: step / 2.0,
        }
    }
}

/// What a vector's codes come to at a step.
#[derive(Clone, Copy, Debug, Default)]
struct Coded {
    step: f32,
    /// `c · x`.
    dot: f32,
    /// `c · c`.
    norm2: f32,
}

impl Coded {
    fn new(vector: &[f32], step: f32) -> Self {
        let (dot, norm2) = vector.iter().fold((0.0, 0.0), |(dot, norm2), &v| {
            let c = f32::from(code(v, step)) - 7.5;
            (dot + c * v, norm2 + c * c)
        });
        Self { step, dot, norm2 }
    }

    /// The squared cosine between the codes and the vector, up to the vector's norm.
    fn closeness(self) -> f32 {
        self.dot * self.dot / self.norm2
    }

    /// `x · x / (c · x)`, or 0 for the zero vector.
    fn factor(self, vector: &[f32]) -> f32 {
        if self.dot > 0.0 {
            vector.iter().fold(0.0, |sum, v| sum + v * v) / self.dot
        } else {
            0.0
        }
    }
}

/// The code of the component `v` at `step`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 0..=15 first, where truncating rounds down"
)]
fn code(v: f32, step: f32) -> u8 {
    (v / step + 8.0).clamp(0.0, 15.0) as u8
}

/// `v` in units of `step`, to the nearest: −127 to 127.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 1..=255 first, where truncating rounds down"
)]
fn rounded(v: f32, step: f32) -> i8 {
    ((v / step + 128.5).clamp(1.0, 255.0) as u8)
        .wrapping_sub(128)
        .cast_signed()
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "an estimate: what it loses is far below what the codes lost"
)]
const fn float(whole: i32) -> f32 {
    whole as f32
}
