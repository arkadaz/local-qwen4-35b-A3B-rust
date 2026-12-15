use crate::cpu::config::Config;
use crate::cpu::math::{add_scaled, matvec_bf16, sigmoid, silu, weight_matvec};
use crate::cpu::router::route;
use crate::formats::{from_fp4, from_fp8};
use crate::weights::{Dtype, Tensor, WeightSet};
use rayon::prelude::*;

const NVFP4_BLOCK: usize = 16;
const F32_BYTES: usize = 4;
const CODE_BITS: u32 = 4;
const CODE_MASK: u8 = (1 << CODE_BITS) - 1;
const CODES_PER_BYTE: usize = 2;

pub fn moe(config: &Config, weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; config.hidden_size];
    for (number, weight) in route(config, weights, layer, x) {
        let routed = expert(config, weights, layer, number, x);
        add_scaled(&mut out, &routed, weight);
    }
    let shared = shared_expert(weights, layer, x);
    let gate_logit = weight_matvec(weights, &mlp_name(layer, "shared_expert_gate.weight"), x);
    add_scaled(&mut out, &shared, sigmoid(gate_logit[0]));
    out
}

pub fn expert(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    number: usize,
    x: &[f32],
) -> Vec<f32> {
    let inner = config.moe_intermediate_size;
    let gate_up = expert_matvec(weights, &mlp_name(layer, "experts.gate_up_proj"), number, x);
    let act = swiglu(&gate_up[..inner], &gate_up[inner..]);
    expert_matvec(weights, &mlp_name(layer, "experts.down_proj"), number, &act)
}

fn shared_expert(weights: &WeightSet, layer: usize, x: &[f32]) -> Vec<f32> {
    let gate = weight_matvec(
        weights,
        &mlp_name(layer, "shared_expert.gate_proj.weight"),
        x,
    );
    let up = weight_matvec(weights, &mlp_name(layer, "shared_expert.up_proj.weight"), x);
    let act = swiglu(&gate, &up);
    weight_matvec(
        weights,
        &mlp_name(layer, "shared_expert.down_proj.weight"),
        &act,
    )
}

fn mlp_name(layer: usize, part: &str) -> String {
    format!("model.language_model.layers.{layer}.mlp.{part}")
}

fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(gate.len());
    for (gate_value, up_value) in gate.iter().zip(up) {
        out.push(silu(*gate_value) * up_value);
    }
    out
}

fn expert_matvec(weights: &WeightSet, name: &str, number: usize, x: &[f32]) -> Vec<f32> {
    match tensor_info(weights, name).dtype {
        Dtype::Bf16 => bf16_expert_matvec(weights, name, number, x),
        Dtype::U8 => nvfp4_expert_matvec(weights, name, number, x),
        other => panic!("{name} is {}, want BF16 or U8", other.name()),
    }
}

fn bf16_expert_matvec(weights: &WeightSet, name: &str, number: usize, x: &[f32]) -> Vec<f32> {
    let shape = &tensor_info(weights, name).shape;
    let rows = shape[1];
    let cols = shape[2];
    let bytes = tensor_bytes(weights, name);
    let expert_len = rows * cols * Dtype::Bf16.size();
    let from = number * expert_len;
    matvec_bf16(&bytes[from..from + expert_len], rows, cols, x)
}

fn nvfp4_expert_matvec(weights: &WeightSet, name: &str, number: usize, x: &[f32]) -> Vec<f32> {
    let shape = &tensor_info(weights, name).shape;
    let rows = shape[1];
    let cols = shape[2] * CODES_PER_BYTE;
    let codes = tensor_bytes(weights, name);
    let block_scales = tensor_bytes(weights, &format!("{name}.block_scales"));
    let tensor_scale_bytes = tensor_bytes(weights, &format!("{name}.tensor_scales"));
    let (tensor_scales, _) = tensor_scale_bytes.as_chunks::<F32_BYTES>();
    let tensor_scale = f32::from_le_bytes(tensor_scales[number]);
    let blocks_per_row = cols / NVFP4_BLOCK;
    (0..rows)
        .into_par_iter()
        .map(|row| {
            let tensor_row = number * rows + row;
            let mut sum: f32 = 0.0;
            for (block, x_block) in x.chunks(NVFP4_BLOCK).enumerate() {
                let block_scale = from_fp8(block_scales[tensor_row * blocks_per_row + block]);
                for (offset, x_value) in x_block.iter().enumerate() {
                    let at = tensor_row * cols + block * NVFP4_BLOCK + offset;
                    let value = from_fp4(code_at(codes, at)) * block_scale * tensor_scale;
                    sum += value * x_value;
                }
            }
            sum
        })
        .collect()
}

fn code_at(packed: &[u8], at: usize) -> u8 {
    let byte = packed[at / CODES_PER_BYTE];
    if at.is_multiple_of(CODES_PER_BYTE) {
        byte & CODE_MASK
    } else {
        byte >> CODE_BITS
    }
}

fn tensor_info<'a>(weights: &'a WeightSet, name: &str) -> &'a Tensor {
    match weights.tensor(name) {
        Ok(tensor) => tensor,
        Err(reason) => panic!("{reason}"),
    }
}

fn tensor_bytes<'a>(weights: &'a WeightSet, name: &str) -> &'a [u8] {
    match weights.bytes(name) {
        Ok(bytes) => bytes,
        Err(reason) => panic!("{reason}"),
    }
}

#[cfg(test)]
pub(crate) fn nvfp4_experts(
    dir_name: &str,
) -> (WeightSet, std::path::PathBuf, Vec<f32>, Vec<Vec<f32>>) {
    use crate::formats::{dequantize_nvfp4, nvfp4_tensor_scale, quantize_nvfp4};
    use crate::weights::{NewTensor, header_bytes};
    const EXPERTS: usize = 2;
    const ROWS: usize = 2;
    const COLS: usize = 48;
    const BLOCK: usize = 16;
    let mut values = Vec::new();
    for (scale, centre) in [(1.0, 12.0), (100.0, 40.0)] {
        values.extend((0..ROWS * COLS).map(|index| (index as f32 - centre) * scale));
    }
    let x: Vec<f32> = (0..COLS).map(|index| index as f32 * 0.25 - 1.0).collect();
    let mut codes = Vec::new();
    let mut block_scales = Vec::new();
    let mut tensor_scales = Vec::new();
    let mut want: Vec<Vec<f32>> = Vec::new();
    for expert in values.chunks(ROWS * COLS) {
        let tensor_scale = nvfp4_tensor_scale(expert);
        let packed =
            quantize_nvfp4(expert, BLOCK, tensor_scale).expect("the numbers make whole blocks");
        let dequantized = dequantize_nvfp4(&packed);
        let mut rows = Vec::new();
        for row in dequantized.chunks(COLS) {
            let mut dot: f32 = 0.0;
            for (value, x_value) in row.iter().zip(&x) {
                dot += value * x_value;
            }
            rows.push(dot);
        }
        want.push(rows);
        codes.extend(packed.codes);
        block_scales.extend(packed.scales);
        tensor_scales.extend(tensor_scale.to_le_bytes());
    }
    let named = [
        NewTensor::new("experts.w", Dtype::U8, vec![EXPERTS, ROWS, COLS / 2]),
        NewTensor::new(
            "experts.w.block_scales",
            Dtype::F8E4M3,
            vec![EXPERTS, ROWS, COLS / BLOCK],
        ),
        NewTensor::new("experts.w.tensor_scales", Dtype::F32, vec![EXPERTS]),
    ];
    let header = header_bytes(&named).expect("a header for three tensors");
    let data = [codes, block_scales, tensor_scales].concat();
    let dir = std::env::temp_dir().join(dir_name);
    std::fs::create_dir_all(&dir).expect("make the test folder");
    std::fs::write(dir.join("experts.safetensors"), [header, data].concat())
        .expect("write the test file");
    std::fs::write(dir.join("config.json"), "{}").expect("write the config");
    let weights =
        WeightSet::open_dir(dir.to_str().expect("a UTF-8 path")).expect("open the folder");
    (weights, dir, x, want)
}

#[cfg(test)]
mod tests {
    use super::{expert_matvec, moe, nvfp4_experts};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden};
    use crate::cpu::config::Config;
    use crate::weights::{WeightFile, WeightSet};

    #[test]
    fn moe_matches_the_answer_key() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        for layer in 0..config.layer_kinds.len() {
            let input = golden(&steps, &format!("L{layer}.mlp_hc.mixed"));
            let want = golden(&steps, &format!("L{layer}.moe"));
            let positions = input
                .chunks(config.hidden_size)
                .zip(want.chunks(config.hidden_size));
            for (position, (x, want)) in positions.enumerate() {
                let got = moe(&config, &weights, layer, x);
                check(
                    &format!("moe layer {layer} position {position}"),
                    want,
                    &got,
                )
                .expect("the MoE block matches the key");
            }
        }
    }

    #[test]
    fn nvfp4_matvec_equals_the_dequantized_dot_product() {
        let (weights, dir, x, want) = nvfp4_experts("local-llm-expert-nvfp4");
        for (number, want) in want.iter().enumerate() {
            let got = expert_matvec(&weights, "experts.w", number, &x);
            check(&format!("expert {number}"), want, &got)
                .expect("the 4-bit matvec matches the dequantized one");
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }
}
