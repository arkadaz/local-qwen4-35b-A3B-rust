use crate::cpu::attention::{AttentionState, attention};
use crate::cpu::config::{Config, LayerKind};
use crate::cpu::deltanet::{DeltaNetState, delta_net};
use crate::cpu::expert::moe;
use crate::cpu::hyper::{final_mix, hyper_inject, hyper_mix};
use crate::cpu::math::{bf16_weight, weight_matvec};
use crate::cpu::ngram::{PleState, ple};
use crate::formats::bf16_bytes_to_f32;
use crate::weights::WeightSet;

pub const CONTEXT_LIMIT: usize = 1_048_576;
pub const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
pub const LM_HEAD: &str = "lm_head.weight";
const BF16_BYTES: usize = 2;

pub struct Model {
    config: Config,
    weights: WeightSet,
}

pub struct State {
    position: usize,
    layers: Vec<LayerState>,
}

struct LayerState {
    index: usize,
    memory: Memory,
    ple: Option<PleState>,
}

enum Memory {
    DeltaNet(DeltaNetState),
    Attention(AttentionState),
}

impl Model {
    pub fn open(dir: &str) -> Result<Model, String> {
        let weights = match WeightSet::open_dir(dir) {
            Ok(weights) => weights,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        let config = match Config::from_json(&weights.config_json) {
            Ok(config) => config,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        Ok(Model { config, weights })
    }

    pub fn forget(&self) -> Result<(), String> {
        self.weights.forget()
    }
}

impl State {
    pub fn new(model: &Model) -> State {
        let config = &model.config;
        let mut layers = Vec::new();
        for (index, kind) in config.layer_kinds.iter().enumerate() {
            let memory = match kind {
                LayerKind::DeltaNet => Memory::DeltaNet(DeltaNetState::new(config)),
                LayerKind::Attention => Memory::Attention(AttentionState::default()),
            };
            let ple = if config.ple_layers.contains(&index) {
                Some(PleState::new(config))
            } else {
                None
            };
            layers.push(LayerState { index, memory, ple });
        }
        State {
            position: 0,
            layers,
        }
    }
}

pub fn run_layers(model: &Model, state: &mut State, token: u32) -> Vec<Vec<f32>> {
    check_context_limit(state);
    let mut streams = embedding_streams(&model.config, &model.weights, token);
    let mut after_each_layer = Vec::new();
    for layer in &mut state.layers {
        streams = run_layer(model, layer, &streams, token);
        after_each_layer.push(streams.clone());
    }
    state.position += 1;
    after_each_layer
}

pub fn run_layers_fed(
    model: &Model,
    state: &mut State,
    token: u32,
    key_layers: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    check_context_limit(state);
    let embedding = embedding_streams(&model.config, &model.weights, token);
    let mut after_each_layer = Vec::new();
    for (index, layer) in state.layers.iter_mut().enumerate() {
        let input = match index {
            0 => &embedding,
            _ => &key_layers[index - 1],
        };
        after_each_layer.push(run_layer(model, layer, input, token));
    }
    state.position += 1;
    after_each_layer
}

fn check_context_limit(state: &State) {
    assert!(
        state.position < CONTEXT_LIMIT,
        "the context holds {CONTEXT_LIMIT} tokens"
    );
}

pub fn logits(model: &Model, streams: &[f32]) -> Vec<f32> {
    let mixed = final_mix(&model.config, &model.weights, streams);
    weight_matvec(&model.weights, LM_HEAD, &mixed)
}

pub fn embedding_streams(config: &Config, weights: &WeightSet, token: u32) -> Vec<f32> {
    let (_, bytes) = bf16_weight(weights, EMBEDDING);
    let row_bytes = config.hidden_size * BF16_BYTES;
    let start = token as usize * row_bytes;
    let row = bf16_bytes_to_f32(&bytes[start..start + row_bytes]);
    row.repeat(config.hc_count)
}

fn run_layer(model: &Model, layer: &mut LayerState, streams: &[f32], token: u32) -> Vec<f32> {
    let config = &model.config;
    let weights = &model.weights;
    let index = layer.index;
    let input = with_ple(model, layer, streams, token);
    let attn_hc = hyper_mix(config, weights, index, "attn_hyper_connection", &input);
    let block = match &mut layer.memory {
        Memory::DeltaNet(memory) => delta_net(config, weights, index, memory, &attn_hc.mixed),
        Memory::Attention(cache) => attention(config, weights, index, cache, &attn_hc.mixed),
    };
    let after_attention = hyper_inject(config, &input, &block, &attn_hc.inject);
    let mlp_hc = hyper_mix(
        config,
        weights,
        index,
        "mlp_hyper_connection",
        &after_attention,
    );
    let moe_out = moe(config, weights, index, &mlp_hc.mixed);
    hyper_inject(config, &after_attention, &moe_out, &mlp_hc.inject)
}

fn with_ple(model: &Model, layer: &mut LayerState, streams: &[f32], token: u32) -> Vec<f32> {
    let ple_state = match &mut layer.ple {
        Some(ple_state) => ple_state,
        None => return streams.to_vec(),
    };
    let added = ple(
        &model.config,
        &model.weights,
        layer.index,
        ple_state,
        streams,
        token,
    );
    streams
        .iter()
        .zip(&added)
        .map(|(stream, value)| stream + value)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{CONTEXT_LIMIT, Model, State, logits, run_layers, run_layers_fed};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden, token_ids};
    use crate::weights::WeightFile;

    #[test]
    fn tiny_model_matches_the_answer_key_layer_by_layer() {
        let model = Model::open(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        let config = &model.config;
        let streams = config.hc_count * config.hidden_size;
        let want_outs: Vec<Vec<f32>> = (0..config.layer_kinds.len())
            .map(|layer| golden(&steps, &format!("L{layer}.out")))
            .collect();
        let want_logits = golden(&steps, "logits");
        let mut state = State::new(&model);
        for (position, token) in token_ids(&steps).into_iter().enumerate() {
            let got = run_layers(&model, &mut state, token);
            for (layer, want_out) in want_outs.iter().enumerate() {
                let want = &want_out[position * streams..(position + 1) * streams];
                check(
                    &format!("L{layer}.out position {position}"),
                    want,
                    &got[layer],
                )
                .expect("the layer matches the key");
            }
            let last = got.last().expect("the model has layers");
            let scores = logits(&model, last);
            let want =
                &want_logits[position * config.vocab_size..(position + 1) * config.vocab_size];
            check(&format!("logits position {position}"), want, &scores)
                .expect("the scores match the key");
        }
    }

    #[test]
    fn a_layer_runs_on_the_input_it_is_fed() {
        let model = Model::open(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        let streams = model.config.hc_count * model.config.hidden_size;
        let mut own = State::new(&model);
        let mut fed = State::new(&model);
        let mut zeros = State::new(&model);
        for token in token_ids(&steps) {
            let own_outs = run_layers(&model, &mut own, token);
            let fed_outs = run_layers_fed(&model, &mut fed, token, &own_outs);
            assert_eq!(fed_outs, own_outs);
            let zero_inputs = vec![vec![0.0; streams]; own_outs.len()];
            let zero_outs = run_layers_fed(&model, &mut zeros, token, &zero_inputs);
            assert_eq!(zero_outs[0], own_outs[0]);
            assert_ne!(zero_outs[1], own_outs[1]);
        }
    }

    #[test]
    #[should_panic(expected = "the context holds 1048576 tokens")]
    fn the_2049th_token_stops_the_model() {
        let model = Model::open(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let mut state = State::new(&model);
        state.position = CONTEXT_LIMIT - 1;
        run_layers(&model, &mut state, 0);
        run_layers(&model, &mut state, 0);
    }
}
