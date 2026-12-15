use super::BF16_BYTES;
use crate::formats::bf16_bytes_to_f32;
use rayon::prelude::*;
use std::cmp::Ordering;

pub fn select(
    anchor: u32,
    logits: &[&[f32]],
    projected: &[&[f32]],
    top_k: usize,
    predecessor: &[u8],
    successor: &[u8],
) -> Vec<u32> {
    let candidates: Vec<Vec<(u32, f32)>> = logits
        .par_iter()
        .map(|row| top_candidates(row, top_k))
        .collect();
    let mut previous = anchor;
    let mut chosen = Vec::with_capacity(logits.len());
    for (options, rank) in candidates.iter().zip(projected) {
        let before = codebook_row(predecessor, previous, rank.len());
        let (best, _) = best_candidate(options, &before, rank, successor);
        chosen.push(best);
        previous = best;
    }
    chosen
}

pub fn top_candidates(row: &[f32], top_k: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .map(|(id, score)| (id as u32, *score))
        .collect();
    let count = top_k.min(all.len());
    if count < all.len() {
        all.select_nth_unstable_by(count, ranking);
        all.truncate(count);
    }
    all.sort_by(ranking);
    all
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
    use super::{select, top_candidates};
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
}
