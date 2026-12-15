use crate::weights::whole_number;
use serde_json::{Map, Value};

const FIRST_PLE_LAYER_ID: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerKind {
    DeltaNet,
    Attention,
}

#[derive(Debug)]
pub struct Config {
    pub hidden_size: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub hc_count: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_layers: Vec<usize>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dims: usize,
    pub rope_theta: f32,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
}

impl Config {
    pub fn from_json(text: &str) -> Result<Config, String> {
        let root: Value = match serde_json::from_str(text) {
            Ok(root) => root,
            Err(error) => return Err(format!("config.json is not JSON: {error}")),
        };
        let fields = match root.get("text_config") {
            Some(Value::Object(fields)) => fields,
            _ => return Err("config.json has no text_config object".to_string()),
        };
        let rope = match fields.get("rope_parameters") {
            Some(Value::Object(rope)) => rope,
            _ => return Err(missing("rope_parameters")),
        };
        let hidden_size = match whole(fields, "hidden_size") {
            Some(value) => value,
            None => return Err(missing("hidden_size")),
        };
        let layer_kinds = match layer_kinds_of(fields) {
            Some(kinds) => kinds,
            None => return Err(missing("layer_types")),
        };
        let rms_norm_eps = match decimal(fields, "rms_norm_eps") {
            Some(value) => value,
            None => return Err(missing("rms_norm_eps")),
        };
        let vocab_size = match whole(fields, "vocab_size") {
            Some(value) => value,
            None => return Err(missing("vocab_size")),
        };
        let eos_token_id = match token_id(fields, "eos_token_id") {
            Some(value) => value,
            None => return Err(missing("eos_token_id")),
        };
        let hc_count = match whole(fields, "hc_count") {
            Some(value) => value,
            None => return Err(missing("hc_count")),
        };
        let ngram_size = match whole(fields, "ngram_size") {
            Some(value) => value,
            None => return Err(missing("ngram_size")),
        };
        let heads_per_ngram = match whole(fields, "heads_per_ngram") {
            Some(value) => value,
            None => return Err(missing("heads_per_ngram")),
        };
        let ple_conv_kernel_size = match whole(fields, "ple_conv_kernel_size") {
            Some(value) => value,
            None => return Err(missing("ple_conv_kernel_size")),
        };
        let ple_layers = match ple_layers_of(fields) {
            Some(layers) => layers,
            None => return Err(missing("ple_layer_ids")),
        };
        let linear_num_key_heads = match whole(fields, "linear_num_key_heads") {
            Some(value) => value,
            None => return Err(missing("linear_num_key_heads")),
        };
        let linear_num_value_heads = match whole(fields, "linear_num_value_heads") {
            Some(value) => value,
            None => return Err(missing("linear_num_value_heads")),
        };
        let linear_key_head_dim = match whole(fields, "linear_key_head_dim") {
            Some(value) => value,
            None => return Err(missing("linear_key_head_dim")),
        };
        let linear_value_head_dim = match whole(fields, "linear_value_head_dim") {
            Some(value) => value,
            None => return Err(missing("linear_value_head_dim")),
        };
        let linear_conv_kernel_dim = match whole(fields, "linear_conv_kernel_dim") {
            Some(value) => value,
            None => return Err(missing("linear_conv_kernel_dim")),
        };
        let num_attention_heads = match whole(fields, "num_attention_heads") {
            Some(value) => value,
            None => return Err(missing("num_attention_heads")),
        };
        let num_key_value_heads = match whole(fields, "num_key_value_heads") {
            Some(value) => value,
            None => return Err(missing("num_key_value_heads")),
        };
        let head_dim = match whole(fields, "head_dim") {
            Some(value) => value,
            None => return Err(missing("head_dim")),
        };
        let rotary_dims = match decimal(rope, "partial_rotary_factor") {
            Some(factor) => (head_dim as f32 * factor) as usize,
            None => return Err(missing("rope_parameters.partial_rotary_factor")),
        };
        let rope_theta = match decimal(rope, "rope_theta") {
            Some(value) => value,
            None => return Err(missing("rope_parameters.rope_theta")),
        };
        let num_experts_per_tok = match whole(fields, "num_experts_per_tok") {
            Some(value) => value,
            None => return Err(missing("num_experts_per_tok")),
        };
        let moe_intermediate_size = match whole(fields, "moe_intermediate_size") {
            Some(value) => value,
            None => return Err(missing("moe_intermediate_size")),
        };
        Ok(Config {
            hidden_size,
            layer_kinds,
            rms_norm_eps,
            vocab_size,
            eos_token_id,
            hc_count,
            ngram_size,
            heads_per_ngram,
            ple_conv_kernel_size,
            ple_layers,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dims,
            rope_theta,
            num_experts_per_tok,
            moe_intermediate_size,
        })
    }
}

fn missing(key: &str) -> String {
    format!("config.json: text_config.{key} is missing or has a wrong value")
}

fn whole(object: &Map<String, Value>, key: &str) -> Option<usize> {
    match object.get(key) {
        Some(value) => whole_number(value),
        _ => None,
    }
}

fn token_id(object: &Map<String, Value>, key: &str) -> Option<u32> {
    let number = match whole(object, key) {
        Some(number) => number,
        _ => return None,
    };
    let id = match u32::try_from(number) {
        Ok(id) => id,
        _ => return None,
    };
    Some(id)
}

fn decimal(object: &Map<String, Value>, key: &str) -> Option<f32> {
    let value = match object.get(key) {
        Some(value) => value,
        _ => return None,
    };
    let number = match value.as_f64() {
        Some(number) => number,
        _ => return None,
    };
    Some(number as f32)
}

fn layer_kinds_of(fields: &Map<String, Value>) -> Option<Vec<LayerKind>> {
    let types = match fields.get("layer_types") {
        Some(Value::Array(types)) => types,
        _ => return None,
    };
    let mut kinds = Vec::new();
    for value in types {
        let kind = match value.as_str() {
            Some("linear_attention") => LayerKind::DeltaNet,
            Some("full_attention" | "indexed_attention") => LayerKind::Attention,
            _ => return None,
        };
        kinds.push(kind);
    }
    Some(kinds)
}

fn ple_layers_of(fields: &Map<String, Value>) -> Option<Vec<usize>> {
    let ids = match fields.get("ple_layer_ids") {
        Some(Value::Array(ids)) => ids,
        _ => return None,
    };
    let mut layers = Vec::new();
    for value in ids {
        let id = match whole_number(value) {
            Some(id) => id,
            _ => return None,
        };
        let layer = match id.checked_sub(FIRST_PLE_LAYER_ID) {
            Some(layer) => layer,
            _ => return None,
        };
        layers.push(layer);
    }
    Some(layers)
}

#[cfg(test)]
mod tests {
    use super::{Config, LayerKind};
    use crate::cpu::check::TINY_KEY_DIR;

    const REAL_CONFIG: &str = "/home/user/models/qwen4-original/config.json";

    #[test]
    fn config_reads_the_real_and_the_tiny_numbers() {
        let real_text = std::fs::read_to_string(REAL_CONFIG).expect("read the real config.json");
        let real = Config::from_json(&real_text).expect("the real config reads");
        assert_eq!(real.hidden_size, 2048);
        assert_eq!(real.layer_kinds.len(), 40);
        assert_eq!(real.layer_kinds[3], LayerKind::Attention);
        let deltanet = real
            .layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::DeltaNet)
            .count();
        assert_eq!(deltanet, 30);
        assert_eq!(real.rotary_dims, 64);
        assert_eq!(real.rope_theta, 10_000_000.0);
        assert_eq!(real.ple_layers, vec![1]);

        let tiny_text = std::fs::read_to_string(format!("{TINY_KEY_DIR}/model/config.json"))
            .expect("read the tiny config.json");
        let tiny = Config::from_json(&tiny_text).expect("the tiny config reads");
        assert_eq!(tiny.hidden_size, 64);
        assert_eq!(
            tiny.layer_kinds,
            vec![LayerKind::DeltaNet, LayerKind::Attention]
        );
        assert_eq!(tiny.ple_layers, vec![0]);
    }
}
