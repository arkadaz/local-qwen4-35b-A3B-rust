use crate::weights::WeightFile;

pub const TINY_KEY_DIR: &str = "/home/user/golden/tiny";
pub const REAL_KEY_DIR: &str = "/home/user/golden/real";
pub const CHAT_KEY_DIR: &str = "/home/user/golden/chat";

const ALLOWED_ERROR: f32 = 0.001;
const F32_BYTES: usize = 4;
const I64_BYTES: usize = 8;
pub const SCORE_BLOCK: usize = 64;
const SCORE_LANES: usize = 16;

pub fn check(name: &str, want: &[f32], got: &[f32]) -> Result<(), String> {
    if want.len() != got.len() {
        return Err(format!(
            "{name}: got {} values, want {}",
            got.len(),
            want.len()
        ));
    }
    let mut largest_want: f32 = 0.0;
    for value in want {
        largest_want = largest_want.max(value.abs());
    }
    let allowed = ALLOWED_ERROR * largest_want;
    for (index, (want_value, got_value)) in want.iter().zip(got).enumerate() {
        let error = (want_value - got_value).abs();
        if error.is_nan() || error > allowed {
            return Err(format!(
                "{name}: y[{index}] = {got_value}, want {want_value}"
            ));
        }
    }
    Ok(())
}

pub fn golden(file: &WeightFile, name: &str) -> Vec<f32> {
    let bytes = match file.bytes(name) {
        Ok(bytes) => bytes,
        Err(reason) => panic!("{reason}"),
    };
    let (chunks, _) = bytes.as_chunks::<F32_BYTES>();
    let mut values = Vec::new();
    for chunk in chunks {
        values.push(f32::from_le_bytes(*chunk));
    }
    values
}

pub fn token_ids(steps: &WeightFile) -> Vec<u32> {
    let bytes = steps
        .bytes("input_ids")
        .expect("the key holds the input ids");
    let (chunks, _) = bytes.as_chunks::<I64_BYTES>();
    chunks
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk) as u32)
        .collect()
}

pub fn top_match_and_mean_kl(want: &[Vec<f32>], got: &[Vec<f32>]) -> (f64, f64) {
    assert_eq!(want.len(), got.len(), "one row of scores for each position");
    let mut matches = 0;
    let mut kl_total = 0.0;
    for (want_scores, got_scores) in want.iter().zip(got) {
        if top_index(want_scores) == top_index(got_scores) {
            matches += 1;
        }
        kl_total += kl_divergence(want_scores, got_scores);
    }
    let positions = want.len() as f64;
    (matches as f64 / positions, kl_total / positions)
}

pub fn top_index(scores: &[f32]) -> usize {
    let mut best = 0;
    for (number, block) in scores.chunks(SCORE_BLOCK).enumerate() {
        if largest(block) <= scores[best] {
            continue;
        }
        for (offset, score) in block.iter().enumerate() {
            if *score > scores[best] {
                best = number * SCORE_BLOCK + offset;
            }
        }
    }
    best
}

pub fn largest(scores: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; SCORE_LANES];
    let (chunks, rest) = scores.as_chunks::<SCORE_LANES>();
    for chunk in chunks {
        for (lane, score) in lanes.iter_mut().zip(chunk) {
            *lane = if *score > *lane { *score } else { *lane };
        }
    }
    lanes
        .iter()
        .chain(rest)
        .fold(f32::NEG_INFINITY, |most, score| most.max(*score))
}

fn kl_divergence(want: &[f32], got: &[f32]) -> f64 {
    let want_log = log_softmax(want);
    let got_log = log_softmax(got);
    let mut total = 0.0;
    for (log_p, log_q) in want_log.iter().zip(&got_log) {
        total += log_p.exp() * (log_p - log_q);
    }
    total
}

fn log_softmax(scores: &[f32]) -> Vec<f64> {
    let mut largest = f64::NEG_INFINITY;
    for score in scores {
        largest = largest.max(f64::from(*score));
    }
    let mut sum = 0.0;
    for score in scores {
        sum += (f64::from(*score) - largest).exp();
    }
    let log_sum = sum.ln() + largest;
    let mut logs = Vec::with_capacity(scores.len());
    for score in scores {
        logs.push(f64::from(*score) - log_sum);
    }
    logs
}

#[cfg(test)]
mod tests {
    use super::{check, top_match_and_mean_kl};

    #[test]
    fn top_match_and_mean_kl_counts_agreeing_tops_and_averages_the_divergence() {
        let same = top_match_and_mean_kl(&[vec![1.0, 0.0]], &[vec![1.0, 0.0]]);
        assert_eq!(same, (1.0, 0.0));
        let apart = top_match_and_mean_kl(&[vec![0.0, 0.0, 2.0]], &[vec![0.0, 0.0, 0.0]]);
        assert_eq!(apart.0, 0.0);
        assert_eq!(format!("{:.4}", apart.1), "0.4330");
        let both = top_match_and_mean_kl(
            &[vec![1.0, 0.0], vec![1.0, 0.0]],
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
        );
        assert_eq!(both.0, 0.5);
        assert_eq!(format!("{:.4}", both.1), "0.2311");
    }

    #[test]
    fn check_names_the_first_value_more_than_a_thousandth_off() {
        let rows = [
            (
                vec![1000.0, 500.0, 250.0],
                vec![1000.0, 500.5, 250.0],
                Ok(()),
            ),
            (vec![1024.0], vec![1025.0], Ok(())),
            (
                vec![1024.0],
                vec![1026.0],
                Err("demo: y[0] = 1026, want 1024".to_string()),
            ),
            (
                vec![1000.0, 500.0, 250.0],
                vec![1000.0, 502.0, 247.0],
                Err("demo: y[1] = 502, want 500".to_string()),
            ),
            (
                vec![1000.0, 500.0, 250.0],
                vec![1000.0, f32::NAN, 250.0],
                Err("demo: y[1] = NaN, want 500".to_string()),
            ),
            (vec![0.0], vec![0.0], Ok(())),
            (
                vec![1.0, 2.0],
                vec![1.0],
                Err("demo: got 1 values, want 2".to_string()),
            ),
        ];
        for (want, got, expected) in rows {
            assert_eq!(check("demo", &want, &got), expected);
        }
    }
}
