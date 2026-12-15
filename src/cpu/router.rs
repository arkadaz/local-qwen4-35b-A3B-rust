use crate::cpu::config::Config;
use crate::cpu::math::weight_matvec;
use crate::weights::WeightSet;

pub fn route(config: &Config, weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<(usize, f32)> {
    let name = format!("model.language_model.layers.{layer}.mlp.gate.weight");
    let logits = weight_matvec(weights, &name, x);
    pick_experts(config, logits)
}

pub fn pick_experts(config: &Config, logits: Vec<f32>) -> Vec<(usize, f32)> {
    let mut ranked: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(config.num_experts_per_tok);
    let mut largest = f32::NEG_INFINITY;
    for (_, logit) in &ranked {
        largest = largest.max(*logit);
    }
    let mut total: f32 = 0.0;
    let mut chosen = Vec::with_capacity(ranked.len());
    for (expert, logit) in ranked {
        let weight = (logit - largest).exp();
        total += weight;
        chosen.push((expert, weight));
    }
    for entry in &mut chosen {
        entry.1 /= total;
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::{pick_experts, route};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden};
    use crate::cpu::config::Config;
    use crate::weights::{WeightFile, WeightSet};

    #[test]
    fn route_matches_the_answer_key() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        for layer in 0..config.layer_kinds.len() {
            let input = golden(&steps, &format!("L{layer}.mlp_hc.mixed"));
            let want_weight = golden(&steps, &format!("L{layer}.router.weight"));
            let index_bytes = steps
                .bytes(&format!("L{layer}.router.index"))
                .expect("the key holds the router index");
            let (index_chunks, _) = index_bytes.as_chunks::<8>();
            let want_index: Vec<usize> = index_chunks
                .iter()
                .map(|chunk| i64::from_le_bytes(*chunk) as usize)
                .collect();
            let positions = input
                .chunks(config.hidden_size)
                .zip(want_weight.chunks(config.num_experts_per_tok))
                .zip(want_index.chunks(config.num_experts_per_tok));
            for (position, ((x, want_weight), want_index)) in positions.enumerate() {
                let got = route(&config, &weights, layer, x);
                let got_index: Vec<usize> = got.iter().map(|(expert, _)| *expert).collect();
                let got_weight: Vec<f32> = got.iter().map(|(_, weight)| *weight).collect();
                assert_eq!(got_index, want_index, "layer {layer} position {position}");
                check(
                    &format!("route layer {layer} position {position}"),
                    want_weight,
                    &got_weight,
                )
                .expect("the router weights match the key");
            }
        }
    }

    #[test]
    fn pick_experts_takes_the_largest_per_token_and_softmaxes_them() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let logits = vec![0.5, 1.0, 1.0, -2.0, 0.0, 1.0, -1.0, 0.25];
        assert_eq!(pick_experts(&config, logits), vec![(1, 0.5), (2, 0.5)]);
    }
}
