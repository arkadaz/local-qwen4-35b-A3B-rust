use crate::cpu::config::Config;
use crate::cpu::math::{rms_norm, sigmoid, silu, weight_matvec, weight_vector};
use crate::weights::WeightSet;

pub const FINAL_MIXER: &str = "model.language_model.hyper_connection_mixer";
const INJECT_MAX: f32 = 2.0;

pub struct HyperMix {
    pub mixed: Vec<f32>,
    pub inject: Vec<f32>,
}

pub fn hyper_mix(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    name: &str,
    x: &[f32],
) -> HyperMix {
    let prefix = format!("model.language_model.layers.{layer}.{name}");
    let normed = normed_streams(config, weights, &prefix, x);
    let mixed = mixed_input(config, weights, &prefix, &normed);
    let logits = weight_matvec(
        weights,
        &format!("{prefix}.block_inject_weight.weight"),
        &normed,
    );
    let hc_count = config.hc_count as f32;
    let inject: Vec<f32> = logits
        .iter()
        .map(|logit| INJECT_MAX * sigmoid(logit / hc_count))
        .collect();
    HyperMix { mixed, inject }
}

pub fn hyper_inject(config: &Config, x: &[f32], block_out: &[f32], inject: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, weight) in x.chunks(config.hidden_size).zip(inject) {
        for (value, block) in stream.iter().zip(block_out) {
            out.push(value + weight * block);
        }
    }
    out
}

pub fn final_mix(config: &Config, weights: &WeightSet, x: &[f32]) -> Vec<f32> {
    let normed = normed_streams(config, weights, FINAL_MIXER, x);
    mixed_input(config, weights, FINAL_MIXER, &normed)
}

fn normed_streams(config: &Config, weights: &WeightSet, prefix: &str, x: &[f32]) -> Vec<f32> {
    let weight = weight_vector(weights, &format!("{prefix}.hc_norm.weight"));
    rms_norm(x, &weight, config.hidden_size, config.rms_norm_eps)
}

fn mixed_input(config: &Config, weights: &WeightSet, prefix: &str, normed: &[f32]) -> Vec<f32> {
    let hc_count = config.hc_count as f32;
    let down = weight_matvec(
        weights,
        &format!("{prefix}.input_mix_weight_down.weight"),
        normed,
    );
    let low_rank: Vec<f32> = down.iter().map(|value| silu(value / hc_count)).collect();
    let up = weight_matvec(
        weights,
        &format!("{prefix}.input_mix_weight_up.weight"),
        &low_rank,
    );
    let gates: Vec<f32> = up.into_iter().map(sigmoid).collect();
    let mut mixed = vec![0.0; config.hidden_size];
    for (stream_gates, stream) in gates
        .chunks(config.hidden_size)
        .zip(normed.chunks(config.hidden_size))
    {
        for (total, (gate, value)) in mixed.iter_mut().zip(stream_gates.iter().zip(stream)) {
            *total += gate * value / hc_count;
        }
    }
    mixed
}

#[cfg(test)]
mod tests {
    use super::{final_mix, hyper_inject, hyper_mix};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden};
    use crate::cpu::config::Config;
    use crate::weights::{WeightFile, WeightSet};

    #[test]
    fn hyper_connections_match_the_answer_key() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        let streams = config.hc_count * config.hidden_size;
        for layer in 0..config.layer_kinds.len() {
            for (name, part) in [
                ("attn_hyper_connection", "attn_hc"),
                ("mlp_hyper_connection", "mlp_hc"),
            ] {
                let input = golden(&steps, &format!("L{layer}.{part}.in"));
                let want_mixed = golden(&steps, &format!("L{layer}.{part}.mixed"));
                let want_inject = golden(&steps, &format!("L{layer}.{part}.inject"));
                let positions = input
                    .chunks(streams)
                    .zip(want_mixed.chunks(config.hidden_size))
                    .zip(want_inject.chunks(config.hc_count));
                for (position, ((x, want_mixed), want_inject)) in positions.enumerate() {
                    let got = hyper_mix(&config, &weights, layer, name, x);
                    check(
                        &format!("{part} mixed layer {layer} position {position}"),
                        want_mixed,
                        &got.mixed,
                    )
                    .expect("the mixed input matches the key");
                    check(
                        &format!("{part} inject layer {layer} position {position}"),
                        want_inject,
                        &got.inject,
                    )
                    .expect("the injection weights match the key");
                }
            }
            let attn_in = golden(&steps, &format!("L{layer}.attn_hc.in"));
            let block = golden(&steps, &format!("L{layer}.block"));
            let attn_inject = golden(&steps, &format!("L{layer}.attn_hc.inject"));
            let mlp_in = golden(&steps, &format!("L{layer}.mlp_hc.in"));
            let positions = attn_in
                .chunks(streams)
                .zip(block.chunks(config.hidden_size))
                .zip(attn_inject.chunks(config.hc_count))
                .zip(mlp_in.chunks(streams));
            for (position, (((x, block), inject), want)) in positions.enumerate() {
                let got = hyper_inject(&config, x, block, inject);
                check(
                    &format!("hyper_inject layer {layer} position {position}"),
                    want,
                    &got,
                )
                .expect("the injected streams match the key");
            }
        }
        let out = golden(&steps, "L1.out");
        let want = golden(&steps, "final_mix");
        let positions = out.chunks(streams).zip(want.chunks(config.hidden_size));
        for (position, (x, want)) in positions.enumerate() {
            let got = final_mix(&config, &weights, x);
            check(&format!("final_mix position {position}"), want, &got)
                .expect("the final mixer matches the key");
        }
    }
}
