//! Four-bit codes against the vectors they stand for.

#![expect(
    clippy::float_arithmetic,
    reason = "reference sums over small generated inputs; exact values by hand"
)]

use proptest::prelude::*;
use sextant_index::{U4Query, U4Row};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn estimate(row: &[f32], query: &[f32]) -> f32 {
    U4Row::new(&U4Row::encode(row)).dot(&U4Query::new(query))
}

#[test]
fn a_row_by_hand() {
    // The step 0.1 is the closest: every component is a whole and a half of it.
    let row = U4Row::encode(&[0.75, -0.75, 0.05, -0.35, 0.45]);
    assert_eq!(row.len(), U4Row::stride(5));
    assert_eq!(row[4..], [0x0f, 0x48, 0x0c]);
    let factor = f32::from_le_bytes([row[0], row[1], row[2], row[3]]);
    assert!((factor - 0.1).abs() < 1e-6, "{factor}");
    // Whole units of 1/127 of the largest: nothing is rounded.
    let query = [127.0, 1.0, -2.0, 3.0, -127.0];
    let found = U4Row::new(&row).dot(&U4Query::new(&query));
    // 95.25 − 0.75 − 0.1 − 1.05 − 57.15
    let exact = 36.2;
    assert!((found - exact).abs() < 1e-4, "{found}, not {exact}");
}

#[test]
fn a_query_rounds_to_the_nearest_unit() {
    // One component at a time, with no other to take the rounding up.
    let row = U4Row::encode(&[1.0, 1.0]);
    let row = U4Row::new(&row);
    let units = |v: f32| row.dot(&U4Query::new(&[127.0, v])) - 127.0;
    for (v, unit) in [
        (0.4, 0.0),
        (0.6, 1.0),
        (-0.4, 0.0),
        (-0.6, -1.0),
        (-127.0, -127.0),
    ] {
        assert!((units(v) - unit).abs() < 1e-3, "{v}: {}", units(v));
    }
}

#[test]
fn the_step_is_the_one_that_loses_least() {
    // One component far above the rest: clipping it keeps the others apart.
    let mut row = vec![0.3_f32; 1023];
    for (at, v) in row.iter_mut().enumerate() {
        *v *= if at % 2 == 0 { 1.0 } else { 0.5 };
    }
    row.push(1.0);
    let codes = U4Row::encode(&row);
    assert_eq!(codes.last().map(|codes| codes >> 4), Some(15));
    let (one, half) = (codes[4] & 15, codes[4] >> 4);
    assert!(
        one > half && one > 10,
        "{one} and {half}: 10 with no clipping"
    );
    let (found, exact) = (estimate(&row, &row), dot(&row, &row));
    assert!((found / exact - 1.0).abs() < 0.01, "{found}, not {exact}");
}

#[test]
fn nothing_to_score_scores_nothing() {
    assert_eq!(estimate(&[0.0; 4], &[1.0; 4]), 0.0);
    assert_eq!(estimate(&[], &[]), 0.0);
    assert_eq!(U4Row::new(&[1, 2, 3]).dot(&U4Query::new(&[1.0; 4])), 0.0);
    let zero = estimate(&[1.0; 4], &[0.0; 4]);
    assert!(zero == 0.0, "{zero}");
}

#[test]
fn the_largest_products_all_count() {
    for dims in [1_u16, 63, 64, 65, 511, 512, 513, 1100] {
        for sign in [1.0, -1.0] {
            let n = usize::from(dims);
            let found = estimate(&vec![1.0; n], &vec![sign; n]);
            let exact = sign * f32::from(dims);
            assert!((found - exact).abs() < 1e-2, "{found}, not {exact}");
        }
    }
}

proptest! {
    /// The estimate errs by what rounding lost, which is far less than the
    /// product of the norms.
    #[test]
    fn an_estimate_is_close(
        pairs in prop::collection::vec((-1.0f32..1.0, -1.0f32..1.0), 64..1200),
    ) {
        let (row, query): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        let norms = (dot(&row, &row) * dot(&query, &query)).sqrt();
        let (found, exact) = (estimate(&row, &query), dot(&row, &query));
        prop_assert!((found - exact).abs() <= 0.04 * norms, "{found}, not {exact}, of {norms}");
    }

    #[test]
    fn any_bytes_and_numbers_score(
        bytes in prop::collection::vec(any::<u8>(), 0..40),
        query in prop::collection::vec(any::<f32>(), 0..80),
    ) {
        let _score = U4Row::new(&bytes).dot(&U4Query::new(&query));
        prop_assert_eq!(U4Row::encode(&query).len(), U4Row::stride(query.len()));
    }
}
