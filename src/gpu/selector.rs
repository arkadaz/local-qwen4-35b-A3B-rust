use super::BF16_BYTES;
use crate::cpu::check::{SCORE_BLOCK, largest};
use crate::formats::bf16_bytes_to_f32;
use std::cmp::Ordering;

const STEP_CONFIDENCE_FLOOR: f32 = 0.20;
const CUM_CONFIDENCE_FLOOR: f32 = 0.10;

pub fn select(
    anchor: u32,
    logits: &[&[f32]],
    projected: &[&[f32]],
    top_k: usize,
    predecessor: &[u8],
    successor: &[u8],
) -> Vec<u32> {
    select_with_confidence(
        anchor,
        logits,
        projected,
        top_k,
        predecessor,
        successor,
        false,
    )
}

pub fn select_adaptive(
    anchor: u32,
    logits: &[&[f32]],
    projected: &[&[f32]],
    top_k: usize,
    predecessor: &[u8],
    successor: &[u8],
) -> Vec<u32> {
    select_with_confidence(
        anchor,
        logits,
        projected,
        top_k,
        predecessor,
        successor,
        true,
    )
}

fn select_with_confidence(
    anchor: u32,
    logits: &[&[f32]],
    projected: &[&[f32]],
    top_k: usize,
    predecessor: &[u8],
    successor: &[u8],
    adaptive: bool,
) -> Vec<u32> {
    let candidates: Vec<Vec<(u32, f32)>> = logits
        .iter()
        .map(|row| top_candidates(row, top_k))
        .collect();
    let mut previous = anchor;
    let mut chosen = Vec::with_capacity(logits.len());
    let mut cum_prob = 1.0f32;
    let mut confident_len = logits.len();
    for (col, (options, rank)) in candidates.iter().zip(projected).enumerate() {
        let before = codebook_row(predecessor, previous, rank.len());
        let (best, _) = best_candidate(options, &before, rank, successor);
        if adaptive && confident_len == logits.len() {
            let p_step = candidate_prob(options, best);
            cum_prob *= p_step;
            if col >= 1 && (p_step < STEP_CONFIDENCE_FLOOR || cum_prob < CUM_CONFIDENCE_FLOOR) {
                confident_len = col;
            }
        }
        chosen.push(best);
        previous = best;
    }
    if adaptive && confident_len < chosen.len() {
        // Bucket check widths to 1, 3, or 7 drafts so check CUDA graphs stay bounded.
        let keep = if confident_len <= 1 {
            1
        } else if confident_len <= 3 {
            3
        } else {
            7
        };
        chosen.truncate(keep.min(chosen.len()));
    }
    chosen
}

fn candidate_prob(options: &[(u32, f32)], target: u32) -> f32 {
    if options.is_empty() {
        return 0.0;
    }
    let max_logit = options[0].1;
    let mut sum = 0.0f32;
    let mut target_w = 0.0f32;
    for &(id, logit) in options {
        let w = (logit - max_logit).exp();
        sum += w;
        if id == target {
            target_w = w;
        }
    }
    if sum > 0.0 { target_w / sum } else { 0.0 }
}

pub fn top_candidates(row: &[f32], top_k: usize) -> Vec<(u32, f32)> {
    let count = top_k.min(row.len());
    let (first, rest) = row.split_at(count);
    let mut best: Vec<(u32, f32)> = (0..).zip(first.iter().copied()).collect();
    best.sort_by(ranking);
    for (number, block) in rest.chunks(SCORE_BLOCK).enumerate() {
        if largest(block) <= best[count - 1].1 {
            continue;
        }
        for (offset, score) in block.iter().enumerate() {
            if *score > best[count - 1].1 {
                let id = (count + number * SCORE_BLOCK + offset) as u32;
                best.pop();
                let place = best.partition_point(|(_, kept)| kept >= score);
                best.insert(place, (id, *score));
            }
        }
    }
    best
}

fn ranking(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

fn best_candidate(
    options: &[(u32, f32)],
    before: &[f32],
    projected: &[f32],
    successor: &[u8],
) -> (u32, f32) {
    options
        .iter()
        .map(|(id, logit)| {
            let after = codebook_row(successor, *id, projected.len());
            (*id, logit + path_score(before, projected, &after))
        })
        .reduce(|best, candidate| {
            if ranking(&candidate, &best) == Ordering::Less {
                candidate
            } else {
                best
            }
        })
        .expect("the selector has a candidate for every column")
}

fn path_score(before: &[f32], projected: &[f32], after: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (index, value) in projected.iter().enumerate() {
        sum += before[index] * value * after[index];
    }
    sum
}

fn codebook_row(codebook: &[u8], id: u32, rank: usize) -> Vec<f32> {
    let width = rank * BF16_BYTES;
    let first = id as usize * width;
    bf16_bytes_to_f32(&codebook[first..first + width])
}

#[cfg(test)]
mod tests {
    use super::{select, select_adaptive, top_candidates};
    use crate::formats::to_bf16;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| to_bf16(*value).to_le_bytes())
            .collect()
    }

    #[test]
    fn top_candidates_keep_the_largest_and_a_tie_goes_to_the_lower_id() {
        assert_eq!(
            top_candidates(&[3.0, 3.0, 3.0, 0.0], 2),
            vec![(0, 3.0), (1, 3.0)]
        );
        assert_eq!(
            top_candidates(&[3.0, 3.0, 3.0, 0.0], 9),
            vec![(0, 3.0), (1, 3.0), (2, 3.0), (3, 0.0)]
        );
    }

    #[test]
    fn select_follows_the_path() {
        let predecessor = bf16_bytes(&[1.0, 2.0, -1.0, 0.5]);
        let successor = bf16_bytes(&[0.0, 1.0, 3.0, -2.0]);
        let logits: [&[f32]; 2] = [&[0.0, 5.0, 4.0, 1.0], &[3.0, 1.0, 3.0, 2.0]];
        let projected: [&[f32]; 2] = [&[1.0], &[1.0]];
        assert_eq!(
            select(0, &logits, &projected, 2, &predecessor, &successor),
            vec![2, 0]
        );
        assert_eq!(
            select(3, &logits, &projected, 2, &predecessor, &successor),
            vec![1, 2]
        );
    }

    #[test]
    fn select_adaptive_prunes_low_confidence_tails_into_graph_buckets() {
        let predecessor = bf16_bytes(&[0.0; 8]);
        let successor = bf16_bytes(&[0.0; 8]);
        let high = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let flat = [0.0; 8];
        let logits_all_high: Vec<&[f32]> = vec![&high; 7];
        let projected: Vec<&[f32]> = vec![&[0.0]; 7];
        assert_eq!(
            select_adaptive(0, &logits_all_high, &projected, 8, &predecessor, &successor).len(),
            7
        );

        let logits_collapse_at_1: Vec<&[f32]> =
            vec![&high, &flat, &flat, &flat, &flat, &flat, &flat];
        assert_eq!(
            select_adaptive(
                0,
                &logits_collapse_at_1,
                &projected,
                8,
                &predecessor,
                &successor
            )
            .len(),
            1
        );

        let logits_collapse_at_3: Vec<&[f32]> =
            vec![&high, &high, &high, &flat, &flat, &flat, &flat];
        assert_eq!(
            select_adaptive(
                0,
                &logits_collapse_at_3,
                &projected,
                8,
                &predecessor,
                &successor
            )
            .len(),
            3
        );
    }
}
