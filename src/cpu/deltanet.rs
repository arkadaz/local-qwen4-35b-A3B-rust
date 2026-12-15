use crate::cpu::config::Config;
use crate::cpu::math::{add_scaled, sigmoid, silu, weight_matvec, weight_vector};
use crate::weights::WeightSet;

const L2_NORM_EPS: f32 = 1e-6;
const SOFTPLUS_THRESHOLD: f32 = 20.0;

pub struct DeltaNetState {
    memory: Vec<Vec<f32>>,
    conv_history: Vec<Vec<f32>>,
}

impl DeltaNetState {
    pub fn new(config: &Config) -> DeltaNetState {
        let memory_size = config.linear_key_head_dim * config.linear_value_head_dim;
        let key_size = config.linear_num_key_heads * config.linear_key_head_dim;
        let value_size = config.linear_num_value_heads * config.linear_value_head_dim;
        let channels = key_size + key_size + value_size;
        DeltaNetState {
            memory: vec![vec![0.0; memory_size]; config.linear_num_value_heads],
            conv_history: vec![vec![0.0; config.linear_conv_kernel_dim - 1]; channels],
        }
    }
}

struct HeadStep {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    beta: f32,
    decay: f32,
}

pub fn delta_net(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    state: &mut DeltaNetState,
    x: &[f32],
) -> Vec<f32> {
    let qkv = weight_matvec(weights, &tensor_name(layer, "in_proj_qkv.weight"), x);
    let kernel = weight_vector(weights, &tensor_name(layer, "conv1d.weight"));
    let mixed = causal_conv_silu(
        &kernel,
        config.linear_conv_kernel_dim,
        &mut state.conv_history,
        &qkv,
    );
    let beta_logits = weight_matvec(weights, &tensor_name(layer, "in_proj_b.weight"), x);
    let beta: Vec<f32> = beta_logits.into_iter().map(sigmoid).collect();
    let a = weight_matvec(weights, &tensor_name(layer, "in_proj_a.weight"), x);
    let decay = decay_factors(weights, layer, &a);
    let steps = head_steps(config, &mixed, &beta, &decay);
    let mut core = Vec::new();
    for (memory, step) in state.memory.iter_mut().zip(&steps) {
        core.extend(step_head(memory, step));
    }
    let gate = weight_matvec(weights, &tensor_name(layer, "in_proj_z.weight"), x);
    let norm_weight = weight_vector(weights, &tensor_name(layer, "norm.weight"));
    let normed = gated_norm(&core, &gate, &norm_weight, config.rms_norm_eps);
    weight_matvec(weights, &tensor_name(layer, "out_proj.weight"), &normed)
}

fn tensor_name(layer: usize, part: &str) -> String {
    format!("model.language_model.layers.{layer}.linear_attn.{part}")
}

fn causal_conv_silu(
    kernel: &[f32],
    kernel_size: usize,
    history: &mut [Vec<f32>],
    x: &[f32],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (channel, past) in history.iter_mut().enumerate() {
        let now = x[channel];
        let taps = &kernel[channel * kernel_size..(channel + 1) * kernel_size];
        let past_sum: f32 = taps
            .iter()
            .zip(past.iter())
            .map(|(tap, old)| tap * old)
            .sum();
        out.push(silu(past_sum + taps[kernel_size - 1] * now));
        past.remove(0);
        past.push(now);
    }
    out
}

fn decay_factors(weights: &WeightSet, layer: usize, a: &[f32]) -> Vec<f32> {
    let a_log = weight_vector(weights, &tensor_name(layer, "A_log"));
    let dt_bias = weight_vector(weights, &tensor_name(layer, "dt_bias"));
    let mut factors = Vec::with_capacity(a.len());
    for ((a_value, bias), log) in a.iter().zip(&dt_bias).zip(&a_log) {
        let log_decay = -log.exp() * softplus(a_value + bias);
        factors.push(log_decay.exp());
    }
    factors
}

fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_THRESHOLD {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn head_steps(config: &Config, mixed: &[f32], beta: &[f32], decay: &[f32]) -> Vec<HeadStep> {
    let key_dim = config.linear_key_head_dim;
    let value_dim = config.linear_value_head_dim;
    let key_size = config.linear_num_key_heads * key_dim;
    let (query_all, rest) = mixed.split_at(key_size);
    let (key_all, value_all) = rest.split_at(key_size);
    let queries: Vec<Vec<f32>> = query_all.chunks(key_dim).map(normalized_query).collect();
    let keys: Vec<Vec<f32>> = key_all.chunks(key_dim).map(l2_normalize).collect();
    let heads_per_key_head = config.linear_num_value_heads / config.linear_num_key_heads;
    let mut steps = Vec::with_capacity(config.linear_num_value_heads);
    for (head, ((value, beta), decay)) in
        value_all.chunks(value_dim).zip(beta).zip(decay).enumerate()
    {
        let key_head = head / heads_per_key_head;
        steps.push(HeadStep {
            query: queries[key_head].clone(),
            key: keys[key_head].clone(),
            value: value.to_vec(),
            beta: *beta,
            decay: *decay,
        });
    }
    steps
}

fn l2_normalize(values: &[f32]) -> Vec<f32> {
    let square_sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (square_sum + L2_NORM_EPS).sqrt();
    values.iter().map(|value| value * scale).collect()
}

fn normalized_query(values: &[f32]) -> Vec<f32> {
    let scale = (values.len() as f32).sqrt();
    l2_normalize(values)
        .iter()
        .map(|value| value / scale)
        .collect()
}

fn step_head(memory: &mut [f32], step: &HeadStep) -> Vec<f32> {
    let value_dim = step.value.len();
    for cell in memory.iter_mut() {
        *cell *= step.decay;
    }
    let mut remembered = vec![0.0; value_dim];
    for (row, key) in memory.chunks(value_dim).zip(&step.key) {
        add_scaled(&mut remembered, row, *key);
    }
    let delta: Vec<f32> = step
        .value
        .iter()
        .zip(&remembered)
        .map(|(value, old)| (value - old) * step.beta)
        .collect();
    for (row, key) in memory.chunks_mut(value_dim).zip(&step.key) {
        add_scaled(row, &delta, *key);
    }
    let mut out = vec![0.0; value_dim];
    for (row, query) in memory.chunks(value_dim).zip(&step.query) {
        add_scaled(&mut out, row, *query);
    }
    out
}

fn gated_norm(core: &[f32], gate: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let head_size = weight.len();
    let mut out = Vec::with_capacity(core.len());
    for (values, gates) in core.chunks(head_size).zip(gate.chunks(head_size)) {
        out.extend(gate_head(values, gates, weight, eps));
    }
    out
}

fn gate_head(values: &[f32], gates: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let square_sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (square_sum / values.len() as f32 + eps).sqrt();
    values
        .iter()
        .zip(weight)
        .zip(gates)
        .map(|((value, weight), gate)| weight * value * scale * sigmoid(*gate))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{DeltaNetState, delta_net};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden};
    use crate::cpu::config::Config;
    use crate::weights::{WeightFile, WeightSet};

    #[test]
    fn delta_net_matches_the_answer_key() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        let input = golden(&steps, "L0.attn_hc.mixed");
        let want = golden(&steps, "L0.block");
        let mut state = DeltaNetState::new(&config);
        for (position, (x, want)) in input
            .chunks(config.hidden_size)
            .zip(want.chunks(config.hidden_size))
            .enumerate()
        {
            let got = delta_net(&config, &weights, 0, &mut state, x);
            check(&format!("delta_net position {position}"), want, &got)
                .expect("the DeltaNet block matches the key");
        }
    }
}
