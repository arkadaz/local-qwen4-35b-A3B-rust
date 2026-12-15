use crate::cpu::config::Config;
use crate::cpu::math::{add_scaled, rms_norm, sigmoid, weight_matvec, weight_vector};
use crate::weights::WeightSet;

#[derive(Default)]
pub struct AttentionState {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

pub fn attention(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    state: &mut AttentionState,
    x: &[f32],
) -> Vec<f32> {
    let position = state.keys.len();
    let query_and_gate = weight_matvec(weights, &tensor_name(layer, "q_proj.weight"), x);
    let (raw_query, gate) = split_query_gate(config, &query_and_gate);
    let query_norm_weight = weight_vector(weights, &tensor_name(layer, "q_norm.weight"));
    let query_normed = norm_heads(config, &query_norm_weight, &raw_query);
    let query = rotary(config, position, &query_normed);
    let raw_key = weight_matvec(weights, &tensor_name(layer, "k_proj.weight"), x);
    let key_norm_weight = weight_vector(weights, &tensor_name(layer, "k_norm.weight"));
    let key_normed = norm_heads(config, &key_norm_weight, &raw_key);
    let key = rotary(config, position, &key_normed);
    let value = weight_matvec(weights, &tensor_name(layer, "v_proj.weight"), x);
    state.keys.push(key);
    state.values.push(value);
    let core = attend(config, state, &query);
    let gated: Vec<f32> = core
        .iter()
        .zip(&gate)
        .map(|(value, gate)| value * sigmoid(*gate))
        .collect();
    weight_matvec(weights, &tensor_name(layer, "o_proj.weight"), &gated)
}

fn tensor_name(layer: usize, part: &str) -> String {
    format!("model.language_model.layers.{layer}.self_attn.{part}")
}

fn split_query_gate(config: &Config, values: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let head_dim = config.head_dim;
    let mut query = Vec::new();
    let mut gate = Vec::new();
    for head in values.chunks(2 * head_dim) {
        query.extend_from_slice(&head[..head_dim]);
        gate.extend_from_slice(&head[head_dim..]);
    }
    (query, gate)
}

fn norm_heads(config: &Config, weight: &[f32], values: &[f32]) -> Vec<f32> {
    let heads = values.len() / config.head_dim;
    let weight = weight.repeat(heads);
    rms_norm(values, &weight, config.head_dim, config.rms_norm_eps)
}

fn rotary(config: &Config, position: usize, values: &[f32]) -> Vec<f32> {
    let half = config.rotary_dims / 2;
    let mut sines_and_cosines = Vec::with_capacity(half);
    for pair in 0..half {
        let exponent = -2.0 * pair as f32 / config.rotary_dims as f32;
        let angle = position as f32 * config.rope_theta.powf(exponent);
        sines_and_cosines.push(angle.sin_cos());
    }
    let mut out = Vec::with_capacity(values.len());
    for head in values.chunks(config.head_dim) {
        out.extend(rotate_head(head, &sines_and_cosines));
    }
    out
}

fn rotate_head(head: &[f32], sines_and_cosines: &[(f32, f32)]) -> Vec<f32> {
    let half = sines_and_cosines.len();
    let mut out = head.to_vec();
    for (pair, (sin, cos)) in sines_and_cosines.iter().enumerate() {
        let low = head[pair];
        let high = head[pair + half];
        out[pair] = low * cos - high * sin;
        out[pair + half] = high * cos + low * sin;
    }
    out
}

fn attend(config: &Config, state: &AttentionState, query: &[f32]) -> Vec<f32> {
    let head_dim = config.head_dim;
    let heads_per_kv_head = config.num_attention_heads / config.num_key_value_heads;
    let mut out = Vec::with_capacity(query.len());
    for (head, query_head) in query.chunks(head_dim).enumerate() {
        let kv_start = head / heads_per_kv_head * head_dim;
        let scores = attention_scores(query_head, &state.keys, kv_start);
        let probabilities = softmax(&scores);
        out.extend(mix_values(
            &probabilities,
            &state.values,
            kv_start,
            head_dim,
        ));
    }
    out
}

fn attention_scores(query_head: &[f32], keys: &[Vec<f32>], kv_start: usize) -> Vec<f32> {
    let head_dim = query_head.len();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = Vec::with_capacity(keys.len());
    for key in keys {
        let dot: f32 = query_head
            .iter()
            .zip(&key[kv_start..kv_start + head_dim])
            .map(|(q, k)| q * k)
            .sum();
        scores.push(dot * scale);
    }
    scores
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|score| (score - largest).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.iter().map(|value| value / total).collect()
}

fn mix_values(
    probabilities: &[f32],
    values: &[Vec<f32>],
    kv_start: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; head_dim];
    for (probability, value) in probabilities.iter().zip(values) {
        add_scaled(
            &mut out,
            &value[kv_start..kv_start + head_dim],
            *probability,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{AttentionState, attention};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden};
    use crate::cpu::config::Config;
    use crate::weights::{WeightFile, WeightSet};

    #[test]
    fn attention_matches_the_answer_key() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        let input = golden(&steps, "L1.attn_hc.mixed");
        let want = golden(&steps, "L1.block");
        let mut state = AttentionState::default();
        for (position, (x, want)) in input
            .chunks(config.hidden_size)
            .zip(want.chunks(config.hidden_size))
            .enumerate()
        {
            let got = attention(&config, &weights, 1, &mut state, x);
            check(&format!("attention position {position}"), want, &got)
                .expect("the attention block matches the key");
        }
    }
}
