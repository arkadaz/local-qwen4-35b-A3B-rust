use super::model::{inverse_frequencies, is_small_weight};
use super::{DFLASH_PREFIX, ROUND_WIDTH};
use crate::cpu::config::Config;
use crate::formats::bf16_bytes_to_f32;
use crate::weights::{WeightSet, whole_number};
use cuda_core::{DeviceBuffer, Stream};
use serde_json::Value;
use std::collections::HashMap;

pub const PREDECESSOR: &str = "candidate_selector.predecessor_codebook";
pub const SUCCESSOR: &str = "candidate_selector.successor_codebook";

pub struct DflashConfig {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub rank: usize,
    pub conv_kernel: usize,
    pub group_size: usize,
    pub top_k: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub tap_layers: Vec<usize>,
    pub rope_theta: f32,
}

pub struct DflashFiles {
    pub config: DflashConfig,
    pub weights: WeightSet,
}

pub struct Dflash {
    pub config: DflashConfig,
    pub weights: WeightSet,
    pub small: HashMap<String, DeviceBuffer<f32>>,
    pub inv_freq: DeviceBuffer<f32>,
}

fn missing(name: &str) -> String {
    format!("the DFlash folder has no {name}")
}

fn shape_of<const N: usize>(weights: &WeightSet, name: &str) -> Option<[usize; N]> {
    weights
        .tensor(name)
        .ok()
        .and_then(|tensor| tensor.shape.clone().try_into().ok())
}

fn tap_layers_of(drafter: &Value) -> Option<Vec<usize>> {
    let ids = match drafter["target_layer_ids"].as_array() {
        Some(ids) => ids,
        _ => return None,
    };
    let mut taps = Vec::new();
    for id in ids {
        let layer = match whole_number(id) {
            Some(layer) => layer,
            _ => return None,
        };
        taps.push(layer.saturating_add(1));
    }
    Some(taps)
}

fn token_of(drafter: &Value, name: &str) -> Option<u32> {
    drafter[name].as_u64().and_then(|id| u32::try_from(id).ok())
}

impl DflashConfig {
    pub fn from_json(json: &str, weights: &WeightSet) -> Result<DflashConfig, String> {
        let root: Value = match serde_json::from_str(json) {
            Ok(root) => root,
            Err(error) => return Err(format!("config.json is not JSON: {error}")),
        };
        let drafter = &root["dflash_config"];
        let rope_theta = match root["rope_theta"].as_f64() {
            Some(theta) => theta as f32,
            _ => return Err(missing("rope_theta")),
        };
        let tap_layers = match tap_layers_of(drafter) {
            Some(taps) => taps,
            _ => return Err(missing("dflash_config.target_layer_ids")),
        };
        let mask_token_id = match token_of(drafter, "mask_token_id") {
            Some(id) => id,
            _ => return Err(missing("dflash_config.mask_token_id")),
        };
        let block_size = match whole_number(&drafter["block_size"]) {
            Some(size) => size,
            _ => return Err(missing("dflash_config.block_size")),
        };
        if block_size != ROUND_WIDTH {
            return Err(format!(
                "dflash_config.block_size is {block_size}, the round is {ROUND_WIDTH} tokens"
            ));
        }
        let group_size = match whole_number(&drafter["conv_group_size"]) {
            Some(size) => size,
            _ => return Err(missing("dflash_config.conv_group_size")),
        };
        let top_k = match whole_number(&drafter["selector_top_k"]) {
            Some(k) => k,
            _ => return Err(missing("dflash_config.selector_top_k")),
        };
        let [hidden, fc_columns] = match shape_of::<2>(weights, "fc.weight") {
            Some(shape) => shape,
            _ => return Err(missing("fc.weight")),
        };
        if fc_columns != tap_layers.len() * hidden {
            return Err(format!(
                "fc.weight has {fc_columns} columns, not {} taps of {hidden}",
                tap_layers.len()
            ));
        }
        let head_dim = match shape_of::<1>(weights, "layers.0.self_attn.q_norm.weight") {
            Some([dim]) if dim > 0 => dim,
            _ => return Err(missing("layers.0.self_attn.q_norm.weight")),
        };
        let [q_rows, _] = match shape_of::<2>(weights, "layers.0.self_attn.q_proj.weight") {
            Some(shape) => shape,
            _ => return Err(missing("layers.0.self_attn.q_proj.weight")),
        };
        let [kv_rows, _] = match shape_of::<2>(weights, "layers.0.self_attn.k_proj.weight") {
            Some(shape) => shape,
            _ => return Err(missing("layers.0.self_attn.k_proj.weight")),
        };
        let [intermediate, _] = match shape_of::<2>(weights, "layers.0.mlp.gate_proj.weight") {
            Some(shape) => shape,
            _ => return Err(missing("layers.0.mlp.gate_proj.weight")),
        };
        let [rank, _] = match shape_of::<2>(weights, "candidate_selector.hidden_projection.weight")
        {
            Some(shape) => shape,
            _ => return Err(missing("candidate_selector.hidden_projection.weight")),
        };
        let [_, conv_kernel, _] =
            match shape_of::<3>(weights, "layers.0.attention_conv.base_kernel") {
                Some(shape) => shape,
                _ => return Err(missing("layers.0.attention_conv.base_kernel")),
            };
        let layers = weights
            .tensors()
            .iter()
            .filter(|tensor| tensor.name.ends_with(".input_layernorm.weight"))
            .count();
        Ok(DflashConfig {
            layers,
            hidden,
            heads: q_rows / head_dim,
            kv_heads: kv_rows / head_dim,
            head_dim,
            intermediate,
            rank,
            conv_kernel,
            group_size,
            top_k,
            block_size,
            mask_token_id,
            tap_layers,
            rope_theta,
        })
    }
}

fn check_fits(config: &DflashConfig, weights: &WeightSet, main: &Config) -> Result<(), String> {
    if config.hidden != main.hidden_size {
        return Err(format!(
            "hidden {} is not the model's hidden size {}",
            config.hidden, main.hidden_size
        ));
    }
    let layers = main.layer_kinds.len();
    for tap in &config.tap_layers {
        if *tap >= layers {
            return Err(format!(
                "tap layer {tap} is not one of the model's {layers} layers"
            ));
        }
    }
    let vocab = main.vocab_size;
    if config.mask_token_id as usize >= vocab {
        return Err(format!(
            "mask_token_id {} is not in the vocabulary of {vocab}",
            config.mask_token_id
        ));
    }
    if config.top_k > vocab {
        return Err(format!(
            "selector_top_k {} is over the vocabulary of {vocab}",
            config.top_k
        ));
    }
    for name in [PREDECESSOR, SUCCESSOR] {
        let rows = match shape_of::<2>(weights, name) {
            Some([rows, _]) => rows,
            _ => return Err(missing(name)),
        };
        if rows != vocab {
            return Err(format!(
                "codebook {name} has {rows} rows, not the vocabulary's {vocab}"
            ));
        }
    }
    Ok(())
}

fn advise_codebooks(weights: &WeightSet) -> Result<(), String> {
    match weights.advise_random(PREDECESSOR) {
        Ok(()) => weights.advise_random(SUCCESSOR),
        Err(reason) => Err(reason),
    }
}

impl DflashFiles {
    pub fn open(dir: &str, main: &Config) -> Result<DflashFiles, String> {
        match WeightSet::open_dir(dir) {
            Ok(weights) => DflashFiles::read_config(weights, main),
            Err(reason) => Err(reason),
        }
    }

    fn read_config(weights: WeightSet, main: &Config) -> Result<DflashFiles, String> {
        match DflashConfig::from_json(&weights.config_json, &weights) {
            Ok(config) => DflashFiles::check_and_keep(config, weights, main),
            Err(reason) => Err(reason),
        }
    }

    fn check_and_keep(
        config: DflashConfig,
        weights: WeightSet,
        main: &Config,
    ) -> Result<DflashFiles, String> {
        match check_fits(&config, &weights, main) {
            Ok(()) => match advise_codebooks(&weights) {
                Ok(()) => Ok(DflashFiles { config, weights }),
                Err(reason) => Err(reason),
            },
            Err(reason) => Err(reason),
        }
    }
}

fn dflash_small(
    stream: &Stream,
    weights: &WeightSet,
) -> Result<HashMap<String, DeviceBuffer<f32>>, String> {
    let mut small = HashMap::new();
    for tensor in weights.tensors() {
        if !is_small_weight(tensor) {
            continue;
        }
        let bytes = weights
            .bytes(&tensor.name)
            .expect("the set holds the bytes of each of its tensors");
        let mut values = bf16_bytes_to_f32(bytes);
        if tensor.shape.len() == 1 {
            for value in values.iter_mut() {
                *value -= 1.0;
            }
        }
        let buffer = match DeviceBuffer::from_host(stream, &values) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("upload {}: {error:?}", tensor.name)),
        };
        small.insert(format!("{DFLASH_PREFIX}{}", tensor.name), buffer);
    }
    Ok(small)
}

impl Dflash {
    pub fn upload(files: DflashFiles, stream: &Stream) -> Result<Dflash, String> {
        match dflash_small(stream, &files.weights) {
            Ok(small) => Dflash::place(files, small, stream),
            Err(reason) => Err(reason),
        }
    }

    fn place(
        files: DflashFiles,
        small: HashMap<String, DeviceBuffer<f32>>,
        stream: &Stream,
    ) -> Result<Dflash, String> {
        let frequencies = inverse_frequencies(files.config.head_dim, files.config.rope_theta);
        match DeviceBuffer::from_host(stream, &frequencies) {
            Ok(inv_freq) => Ok(Dflash {
                config: files.config,
                weights: files.weights,
                small,
                inv_freq,
            }),
            Err(error) => Err(format!("upload the DFlash rotary table: {error:?}")),
        }
    }
}
