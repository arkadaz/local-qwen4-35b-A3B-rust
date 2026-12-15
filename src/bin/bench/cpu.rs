use crate::timing::{Measurement, median_ms};
use rayon::prelude::*;

pub const OUT: usize = 8192;
pub const IN: usize = 2048;
const BLOCK_ROWS: usize = 32;

pub struct Problem {
    pub w: Vec<f32>,
    pub x: Vec<f32>,
    pub n: usize,
}

impl Problem {
    pub fn new(tokens: usize) -> Problem {
        Problem {
            w: pattern(OUT * IN, 7),
            x: pattern(tokens * IN, 13),
            n: tokens,
        }
    }
}

fn pattern(count: usize, step: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(count);
    for i in 0..count {
        values.push(((i * step) % 101) as f32 / 101.0 - 0.5);
    }
    values
}

pub fn try1_one_core(p: &Problem) -> Vec<f32> {
    let mut y = Vec::with_capacity(p.n * OUT);
    for token in p.x.chunks(IN) {
        for row in p.w.chunks(IN) {
            y.push(dot(row, token));
        }
    }
    y
}

pub fn try2_all_cores(p: &Problem) -> Vec<f32> {
    let mut y = Vec::with_capacity(p.n * OUT);
    for token in p.x.chunks(IN) {
        let answers: Vec<f32> = p.w.par_chunks(IN).map(|row| dot(row, token)).collect();
        y.extend(answers);
    }
    y
}

pub fn try2_blocks(p: &Problem) -> Vec<f32> {
    blocked(p, dot)
}

pub fn try2_sums16(p: &Problem) -> Vec<f32> {
    blocked(p, dot16)
}

pub fn try2_sums16_avx512(p: &Problem) -> Vec<f32> {
    blocked(p, dot16_avx512)
}

fn blocked(p: &Problem, row_dot: fn(&[f32], &[f32]) -> f32) -> Vec<f32> {
    let w_blocks = p.w.par_chunks(BLOCK_ROWS * IN);
    let blocks: Vec<Vec<f32>> = w_blocks
        .map(|rows| block_answers(rows, &p.x, row_dot))
        .collect();
    let mut y = Vec::with_capacity(p.n * OUT);
    for k in 0..p.n {
        for block in &blocks {
            y.extend_from_slice(&block[k * BLOCK_ROWS..(k + 1) * BLOCK_ROWS]);
        }
    }
    y
}

fn block_answers(rows: &[f32], x: &[f32], row_dot: fn(&[f32], &[f32]) -> f32) -> Vec<f32> {
    let mut answers = Vec::new();
    for token in x.chunks(IN) {
        for row in rows.chunks(IN) {
            answers.push(row_dot(row, token));
        }
    }
    answers
}

fn dot(row: &[f32], token: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (weight, input) in row.iter().zip(token) {
        sum += weight * input;
    }
    sum
}

#[inline(always)]
fn dot16(row: &[f32], token: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    let (weight_groups, _) = row.as_chunks::<16>();
    let (input_groups, _) = token.as_chunks::<16>();
    for (weights, inputs) in weight_groups.iter().zip(input_groups) {
        for i in 0..16 {
            sums[i] += weights[i] * inputs[i];
        }
    }
    let mut total = 0.0;
    for sum in sums {
        total += sum;
    }
    total
}

fn dot16_avx512(row: &[f32], token: &[f32]) -> f32 {
    let has_avx512 = is_x86_feature_detected!("avx512f");
    assert!(has_avx512, "this CPU has no AVX-512");
    unsafe { dot16_compiled_for_avx512(row, token) }
}

#[target_feature(enable = "avx512f")]
fn dot16_compiled_for_avx512(row: &[f32], token: &[f32]) -> f32 {
    dot16(row, token)
}

const ALLOWED_ERROR: f32 = 0.001;

pub fn check(name: &str, want: &[f32], got: &[f32]) -> Result<f32, String> {
    let mut largest_want: f32 = 0.0;
    for value in want {
        largest_want = largest_want.max(value.abs());
    }
    let mut largest_error: f32 = 0.0;
    for i in 0..want.len() {
        let error = (want[i] - got[i]).abs() / largest_want;
        if error > ALLOWED_ERROR || error.is_nan() {
            return Err(format!("{}: y[{}] = {}, want {}", name, i, got[i], want[i]));
        }
        largest_error = largest_error.max(error);
    }
    Ok(largest_error)
}

pub fn measure(
    name: &str,
    p: &Problem,
    solve: fn(&Problem) -> Vec<f32>,
    want: &[f32],
) -> Measurement {
    let mut got = Vec::new();
    let cpu_ms = median_ms(|| got = solve(p));
    verify(name, p, want, &got);
    row(name, p, cpu_ms, OUT * IN * size_of::<f32>())
}

pub fn verify(name: &str, p: &Problem, want: &[f32], got: &[f32]) {
    let error = check(name, want, got).expect("every try must match its answer key");
    println!("{} n={}: largest error {:.5}%", name, p.n, error * 100.0);
}

pub fn row(name: &str, p: &Problem, run_ms: f64, weight_bytes: usize) -> Measurement {
    Measurement {
        name: format!("{} n={}", name, p.n),
        ms: run_ms,
        bytes: weight_bytes,
        flops: 2 * p.n * OUT * IN,
    }
}

pub fn ceiling(name: &str, p: &Problem, gb_per_s: f64, peak_gflop_per_s: f64) -> Measurement {
    let weight_bytes = OUT * IN * size_of::<f32>();
    let flops = 2 * p.n * OUT * IN;
    let read_ms = weight_bytes as f64 / gb_per_s / 1e6;
    let compute_ms = flops as f64 / peak_gflop_per_s / 1e6;
    row(name, p, read_ms.max(compute_ms), weight_bytes)
}

pub fn largest_difference(want: &[f32], got: &[f32]) -> f32 {
    let mut largest_want: f32 = 0.0;
    let mut largest_gap: f32 = 0.0;
    for (wanted, gotten) in want.iter().zip(got) {
        largest_want = largest_want.max(wanted.abs());
        largest_gap = largest_gap.max((wanted - gotten).abs());
    }
    largest_gap / largest_want
}

#[cfg(test)]
mod tests {
    use super::check;

    #[test]
    fn check_refuses_more_than_a_thousandth_off() {
        let want = [1000.0, 500.0, 250.0];
        let rows = [
            ([1000.0, 500.5, 250.0], Ok(0.0005)),
            ([1000.0, 501.0, 250.0], Ok(0.001)),
            (
                [1000.0, 502.0, 247.0],
                Err("demo: y[1] = 502, want 500".to_string()),
            ),
            (
                [1000.0, f32::NAN, 250.0],
                Err("demo: y[1] = NaN, want 500".to_string()),
            ),
        ];
        for (got, expected) in rows {
            assert_eq!(check("demo", &want, &got), expected);
        }
    }
}
