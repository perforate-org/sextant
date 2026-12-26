//! The sums of products by AVX2's multiplication of bytes, which the compiler does not find.

use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_extract_epi32,
    _mm256_hadd_epi32, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_setr_epi64x, _mm256_setzero_si256, _mm256_srli_epi16,
};

use super::{LANES, tail};

/// The dot product of `codes` with the query's components.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn sum(codes: &[u8], low: &[i8], high: &[i8]) -> i32 {
    let (blocks, codes) = codes.as_chunks::<LANES>();
    let ((lows, low), (highs, high)) = (low.as_chunks::<LANES>(), high.as_chunks::<LANES>());
    let ones = _mm256_set1_epi16(1);
    let mut sums = _mm256_setzero_si256();
    for ((codes, low), high) in blocks.iter().zip(lows).zip(highs) {
        // At most 4 · 15 · 127, so 16 bits hold it.
        let fours = products(loaded(*codes), signed(low), signed(high));
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(fours, ones));
    }
    summed(sums).wrapping_add(tail(codes, low, high))
}

/// What the components of a block of codes add, two bytes to a lane of 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn products(codes: __m256i, low: __m256i, high: __m256i) -> __m256i {
    let nibble = _mm256_set1_epi8(15);
    let first = _mm256_and_si256(codes, nibble);
    let second = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), nibble);
    _mm256_add_epi16(
        _mm256_maddubs_epi16(first, low),
        _mm256_maddubs_epi16(second, high),
    )
}

/// The sum of eight lanes of 32 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn summed(lanes: __m256i) -> i32 {
    let pairs = _mm256_hadd_epi32(lanes, lanes);
    let fours = _mm256_hadd_epi32(pairs, pairs);
    _mm256_extract_epi32::<0>(fours).wrapping_add(_mm256_extract_epi32::<4>(fours))
}

#[inline]
#[target_feature(enable = "avx2")]
fn signed(block: &[i8; LANES]) -> __m256i {
    loaded(block.map(i8::cast_unsigned))
}

/// A block as a vector: a single load, once compiled.
#[inline]
#[target_feature(enable = "avx2")]
fn loaded(block: [u8; LANES]) -> __m256i {
    let mut words = [0_i64; 4];
    for (word, bytes) in words.iter_mut().zip(block.as_chunks().0) {
        *word = i64::from_le_bytes(*bytes);
    }
    let [a, b, c, d] = words;
    _mm256_setr_epi64x(a, b, c, d)
}
