use crate::cpu::config::Config;
use crate::cpu::math::{rms_norm, sigmoid, silu, weight_matvec, weight_vector};
use crate::formats::{bf16_bytes_to_f32, from_fp8};
use crate::weights::{Dtype, Span, WeightSet};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::ops::Range;
use std::sync::OnceLock;

const I64_BYTES: usize = 8;
const IO_THREADS: usize = 256;
const MOST_ROUND_TOKENS: usize = 8;
pub const GATE_FLOOR: f32 = 1e-6;
pub const ROW_SCALES: &str = ".row_scales";
static IO_POOL: OnceLock<ThreadPool> = OnceLock::new();

pub struct PleState {
    recent_ids: Vec<u32>,
    conv_history: Vec<Vec<f32>>,
}

impl PleState {
    pub fn new(config: &Config) -> PleState {
        let channels = config.hc_count * config.hidden_size;
        let history_len = (config.ple_conv_kernel_size - 1) * config.ngram_size;
        PleState {
            recent_ids: new_recent_ids(config),
            conv_history: vec![vec![0.0; history_len]; channels],
        }
    }
}

pub fn new_recent_ids(config: &Config) -> Vec<u32> {
    vec![config.eos_token_id; config.ngram_size - 1]
}

pub fn ple_embeddings(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    recent_ids: &mut Vec<u32>,
    token: u32,
) -> Vec<f32> {
    recent_ids.push(token);
    let embeddings = ngram_embeddings(config, weights, layer, recent_ids);
    recent_ids.remove(0);
    embeddings
}

pub struct NgramTable {
    layer: usize,
    rows_per_shard: usize,
    width: usize,
    value_of_byte: Vec<f32>,
    shards: Vec<Shard>,
}

enum Shard {
    Bf16(Span),
    Fp8 { codes: Span, row_scales: Span },
}

impl NgramTable {
    pub fn open(weights: &WeightSet, layer: usize) -> NgramTable {
        let first = weights
            .tensor(&shard_name(layer, 0))
            .expect("the key holds the first n-gram shard");
        let shards = (0..)
            .map_while(|shard| open_shard(weights, &shard_name(layer, shard)))
            .collect();
        NgramTable {
            layer,
            rows_per_shard: first.shape[0],
            width: first.shape[1],
            value_of_byte: (0..=u8::MAX).map(from_fp8).collect(),
            shards,
        }
    }

    fn row_bytes(&self, row: usize) -> (&Span, Range<usize>) {
        let (codes, width) = match &self.shards[row / self.rows_per_shard] {
            Shard::Bf16(codes) => (codes, self.width * Dtype::Bf16.size()),
            Shard::Fp8 { codes, .. } => (codes, self.width),
        };
        let first = row % self.rows_per_shard * width;
        (codes, first..first + width)
    }

    fn row(&self, weights: &WeightSet, row: usize) -> Vec<f32> {
        let (codes, part) = self.row_bytes(row);
        let bytes = &weights.span_bytes(codes)[part];
        match &self.shards[row / self.rows_per_shard] {
            Shard::Bf16(_) => bf16_bytes_to_f32(bytes),
            Shard::Fp8 { row_scales, .. } => {
                let scale = f32_at(weights.span_bytes(row_scales), row % self.rows_per_shard);
                bytes
                    .iter()
                    .map(|byte| self.value_of_byte[usize::from(*byte)] * scale)
                    .collect()
            }
        }
    }

    fn read_ahead(&self, weights: &WeightSet, row: usize) {
        let (codes, part) = self.row_bytes(row);
        weights
            .read_ahead(codes, part)
            .expect("the n-gram rows can be read ahead");
    }
}

fn open_shard(weights: &WeightSet, name: &str) -> Option<Shard> {
    let tensor = match weights.tensor(name) {
        Ok(tensor) => tensor,
        Err(_) => return None,
    };
    let codes = weights
        .span(name)
        .expect("the key holds every n-gram shard");
    match tensor.dtype {
        Dtype::Bf16 => Some(Shard::Bf16(codes)),
        Dtype::F8E4M3 => {
            let row_scales = weights
                .span(&format!("{name}{ROW_SCALES}"))
                .expect("an FP8 n-gram shard has its row scales");
            Some(Shard::Fp8 { codes, row_scales })
        }
        other => panic!("{name} is {}, want BF16 or F8_E4M3", other.name()),
    }
}

struct NgramHashing {
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
}

pub fn ple(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    state: &mut PleState,
    x: &[f32],
    token: u32,
) -> Vec<f32> {
    let embeddings = ple_embeddings(config, weights, layer, &mut state.recent_ids, token);
    let key = weight_matvec(weights, &ple_name(layer, "key_proj.weight"), &embeddings);
    let key_normed = ple_norm(config, weights, &ple_name(layer, "norm_key.weight"), &key);
    let value = weight_matvec(weights, &ple_name(layer, "value_proj.weight"), &embeddings);
    let query_normed = ple_norm(config, weights, &ple_name(layer, "norm_query.weight"), x);
    let gated = gated_value(config, &key_normed, &query_normed, &value);
    let conv_input = ple_norm(
        config,
        weights,
        &ple_name(layer, "norm_conv.weight"),
        &gated,
    );
    let kernel = weight_vector(weights, &ple_name(layer, "conv1d.weight"));
    let conv = dilated_conv_silu(config, &kernel, &mut state.conv_history, &conv_input);
    gated.iter().zip(&conv).map(|(a, b)| a + b).collect()
}

pub fn ple_name(layer: usize, part: &str) -> String {
    format!("model.language_model.layers.{layer}.ple.{part}")
}

fn shard_name(layer: usize, shard: usize) -> String {
    ple_name(
        layer,
        &format!("ple_embedding.ngram_embedding.shard_{shard}.weight"),
    )
}

fn ple_norm(config: &Config, weights: &WeightSet, name: &str, x: &[f32]) -> Vec<f32> {
    let weight = weight_vector(weights, name);
    rms_norm(x, &weight, config.hidden_size, config.rms_norm_eps)
}

pub fn ple_rows_of_round(
    config: &Config,
    weights: &WeightSet,
    table: &NgramTable,
    recent_ids: &mut Vec<u32>,
    tokens: &[u32],
) -> Vec<f32> {
    let hashing = read_hashing(weights, table.layer);
    let mut rows = Vec::new();
    for token in tokens {
        recent_ids.push(*token);
        let ids = row_ids(config, &hashing, &shifted_ids(config, recent_ids));
        rows.extend(ids.into_iter().map(row_index));
        recent_ids.remove(0);
    }
    if tokens.len() > MOST_ROUND_TOKENS {
        return io_pool().install(|| {
            rows.par_iter()
                .flat_map_iter(|row| table.row(weights, *row))
                .collect()
        });
    }
    for row in &rows {
        table.read_ahead(weights, *row);
    }
    rows.iter()
        .flat_map(|row| table.row(weights, *row))
        .collect()
}

fn io_pool() -> &'static ThreadPool {
    IO_POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .num_threads(IO_THREADS)
            .build()
            .expect("the n-gram I/O pool starts")
    })
}

fn ngram_embeddings(
    config: &Config,
    weights: &WeightSet,
    layer: usize,
    history: &[u32],
) -> Vec<f32> {
    let table = NgramTable::open(weights, layer);
    let hashing = read_hashing(weights, layer);
    let ids = row_ids(config, &hashing, &shifted_ids(config, history));
    ids.par_iter()
        .flat_map_iter(|id| table.row(weights, row_index(*id)))
        .collect()
}

fn shifted_ids(config: &Config, history: &[u32]) -> Vec<i64> {
    (0..config.ngram_size)
        .map(|shift| i64::from(shifted_token(history, shift, config.eos_token_id)))
        .collect()
}

fn row_index(id: i64) -> usize {
    usize::try_from(id).expect("an n-gram row id is never negative")
}

fn shifted_token(history: &[u32], shift: usize, eos: u32) -> u32 {
    let now = history.len() - 1;
    if shift == 0 {
        return history[now];
    }
    let source = now - shift;
    if history[source..now].contains(&eos) {
        return eos;
    }
    history[source]
}

fn read_hashing(weights: &WeightSet, layer: usize) -> NgramHashing {
    NgramHashing {
        multipliers: i64_values(weights, &ple_name(layer, "ple_embedding.layer_multipliers")),
        head_vocab_sizes: i64_values(
            weights,
            &ple_name(layer, "ple_embedding.ngram_heads_vocab_sizes"),
        ),
        head_offsets: i64_values(
            weights,
            &ple_name(layer, "ple_embedding.ngram_heads_offsets"),
        ),
    }
}

fn i64_values(weights: &WeightSet, name: &str) -> Vec<i64> {
    let bytes = weights
        .bytes(name)
        .expect("the key holds the PLE id tables");
    let (chunks, _) = bytes.as_chunks::<I64_BYTES>();
    chunks
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

fn row_ids(config: &Config, hashing: &NgramHashing, shifted: &[i64]) -> Vec<i64> {
    let mut ids = Vec::new();
    for ngram in 2..=config.ngram_size {
        let mixed = mixed_hash(&hashing.multipliers, shifted, ngram);
        let first = (ngram - 2) * config.heads_per_ngram;
        for head in first..first + config.heads_per_ngram {
            let row = mixed.rem_euclid(hashing.head_vocab_sizes[head]);
            ids.push(row + hashing.head_offsets[head]);
        }
    }
    ids
}

fn mixed_hash(multipliers: &[i64], shifted: &[i64], ngram: usize) -> i64 {
    let mut mixed = shifted[0].wrapping_mul(multipliers[0]);
    for position in 1..ngram {
        mixed ^= shifted[position].wrapping_mul(multipliers[position]);
    }
    mixed
}

fn f32_at(bytes: &[u8], index: usize) -> f32 {
    let size = Dtype::F32.size();
    let from = index * size;
    f32::from_le_bytes(
        bytes[from..from + size]
            .try_into()
            .expect("an F32 is four bytes"),
    )
}

fn gated_value(
    config: &Config,
    key_normed: &[f32],
    query_normed: &[f32],
    value: &[f32],
) -> Vec<f32> {
    let hidden = config.hidden_size;
    let scale = (hidden as f32).sqrt();
    let mut out = Vec::with_capacity(config.hc_count * hidden);
    for (key, query) in key_normed.chunks(hidden).zip(query_normed.chunks(hidden)) {
        let dot: f32 = key.iter().zip(query).map(|(k, q)| k * q).sum();
        let weight = sigmoid(signed_root(dot / scale));
        for number in value {
            out.push(weight * number);
        }
    }
    out
}

fn signed_root(gate: f32) -> f32 {
    let root = gate.abs().max(GATE_FLOOR).sqrt();
    sign(gate) * root
}

fn sign(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn dilated_conv_silu(
    config: &Config,
    kernel: &[f32],
    history: &mut [Vec<f32>],
    x: &[f32],
) -> Vec<f32> {
    let size = config.ple_conv_kernel_size;
    let dilation = config.ngram_size;
    let mut out = Vec::with_capacity(x.len());
    for (channel, past) in history.iter_mut().enumerate() {
        let now = x[channel];
        let taps = &kernel[channel * size..(channel + 1) * size];
        let past_sum: f32 = (0..size - 1)
            .map(|tap| taps[tap] * past[tap * dilation])
            .sum();
        out.push(silu(past_sum + taps[size - 1] * now));
        past.remove(0);
        past.push(now);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        NgramTable, PleState, ROW_SCALES, new_recent_ids, ple, ple_embeddings, ple_name,
        ple_rows_of_round, shard_name,
    };
    use crate::cpu::check::{TINY_KEY_DIR, check, golden, token_ids};
    use crate::cpu::config::Config;
    use crate::formats::{bf16_bytes_to_f32, to_fp8};
    use crate::weights::{Dtype, NewTensor, WeightFile, WeightSet, header_bytes};
    use std::path::Path;

    #[test]
    fn ple_matches_the_answer_key() {
        let weights =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&weights.config_json).expect("the tiny config reads");
        let steps = WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors"))
            .expect("the tiny steps open");
        let input = golden(&steps, "L0.in");
        let want = golden(&steps, "L0.ple");
        let tokens = token_ids(&steps);
        let streams = config.hc_count * config.hidden_size;
        let mut state = PleState::new(&config);
        let positions = input.chunks(streams).zip(want.chunks(streams)).zip(tokens);
        for (position, ((x, want), token)) in positions.enumerate() {
            let got = ple(&config, &weights, 0, &mut state, x, token);
            check(&format!("ple position {position}"), want, &got)
                .expect("the PLE block matches the key");
        }
    }

    #[test]
    fn fp8_ngram_rows_are_the_byte_times_the_row_scale() {
        const ROWS: usize = 2;
        const WIDTH: usize = 3;
        let shard_0: Vec<u8> = [1.0, 1.5, 2.0, 2.0, 1.0, 1.5]
            .iter()
            .map(|value| to_fp8(*value))
            .collect();
        let shard_1: Vec<u8> = [2.0, 1.0, 1.5, 1.0, 1.5, 2.0]
            .iter()
            .map(|value| to_fp8(*value))
            .collect();
        let scales_0 = [4.0f32, 0.5];
        let scales_1 = [1.0f32, 2.0];
        let shard_0_name = shard_name(0, 0);
        let shard_0_scales = format!("{shard_0_name}.row_scales");
        let shard_1_name = shard_name(0, 1);
        let shard_1_scales = format!("{shard_1_name}.row_scales");
        let named = [
            NewTensor::new(&shard_0_name, Dtype::F8E4M3, vec![ROWS, WIDTH]),
            NewTensor::new(&shard_0_scales, Dtype::F32, vec![ROWS]),
            NewTensor::new(&shard_1_name, Dtype::F8E4M3, vec![ROWS, WIDTH]),
            NewTensor::new(&shard_1_scales, Dtype::F32, vec![ROWS]),
        ];
        let header = header_bytes(&named).expect("a header for four tensors");
        let scale_bytes = |scales: &[f32]| -> Vec<u8> {
            scales
                .iter()
                .flat_map(|scale| scale.to_le_bytes())
                .collect()
        };
        let data = [
            shard_0,
            scale_bytes(&scales_0),
            shard_1,
            scale_bytes(&scales_1),
        ]
        .concat();
        let dir = std::env::temp_dir().join("local-llm-ngram-fp8");
        std::fs::create_dir_all(&dir).expect("make the test folder");
        std::fs::write(dir.join("table.safetensors"), [header, data].concat())
            .expect("write the test file");
        std::fs::write(dir.join("config.json"), "{}").expect("write the config");
        let weights =
            WeightSet::open_dir(dir.to_str().expect("a UTF-8 path")).expect("open the folder");
        let table = NgramTable::open(&weights, 0);
        assert_eq!(table.row(&weights, 0), vec![4.0, 6.0, 8.0]);
        assert_eq!(table.row(&weights, 2), vec![2.0, 1.0, 1.5]);
        assert_eq!(table.row(&weights, 3), vec![2.0, 3.0, 4.0]);
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn ple_rows_of_a_round_equal_one_token_at_a_time() {
        let tiny =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let config = Config::from_json(&tiny.config_json).expect("the tiny config reads");
        let tokens = [5, 9, 5, 17, 2, config.eos_token_id, 9];
        let dir = std::env::temp_dir().join("local-llm-ngram-tiny-fp8");
        write_fp8_tiny_tables(&tiny, &dir);
        let fp8 =
            WeightSet::open_dir(dir.to_str().expect("a UTF-8 path")).expect("open the FP8 folder");
        let rounds: [&[u32]; 3] = [&tokens, &tokens[..1], &[]];
        for weights in [&tiny, &fp8] {
            for round in rounds {
                assert_round_matches_one_by_one(&config, weights, round);
            }
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    fn write_fp8_tiny_tables(tiny: &WeightSet, dir: &Path) {
        let prefix = ple_name(0, "ple_embedding.");
        let mut named = Vec::new();
        let mut data = Vec::new();
        for tensor in tiny.tensors() {
            if !tensor.name.starts_with(&prefix) {
                continue;
            }
            let bytes = tiny
                .bytes(&tensor.name)
                .expect("the tiny key holds the tensor");
            match tensor.dtype {
                Dtype::Bf16 => {
                    let rows = tensor.shape[0];
                    let fp8: Vec<u8> = bf16_bytes_to_f32(bytes)
                        .iter()
                        .map(|value| to_fp8(*value))
                        .collect();
                    named.push(NewTensor::new(
                        &tensor.name,
                        Dtype::F8E4M3,
                        tensor.shape.clone(),
                    ));
                    named.push(NewTensor::new(
                        &format!("{}{ROW_SCALES}", tensor.name),
                        Dtype::F32,
                        vec![rows],
                    ));
                    data.extend(fp8);
                    data.extend((0..rows).flat_map(|_| 1.0f32.to_le_bytes()));
                }
                _ => {
                    named.push(NewTensor::new(
                        &tensor.name,
                        tensor.dtype,
                        tensor.shape.clone(),
                    ));
                    data.extend_from_slice(bytes);
                }
            }
        }
        let header = header_bytes(&named).expect("a header for the tiny tables");
        std::fs::create_dir_all(dir).expect("make the test folder");
        std::fs::write(dir.join("table.safetensors"), [header, data].concat())
            .expect("write the test file");
        std::fs::write(dir.join("config.json"), &tiny.config_json).expect("write the config");
    }

    fn assert_round_matches_one_by_one(config: &Config, weights: &WeightSet, tokens: &[u32]) {
        let mut round_history = new_recent_ids(config);
        let mut one_history = new_recent_ids(config);
        let table = NgramTable::open(weights, 0);
        let round = ple_rows_of_round(config, weights, &table, &mut round_history, tokens);
        let one: Vec<f32> = tokens
            .iter()
            .flat_map(|token| ple_embeddings(config, weights, 0, &mut one_history, *token))
            .collect();
        let bits =
            |rows: &[f32]| -> Vec<u32> { rows.iter().map(|value| value.to_bits()).collect() };
        assert_eq!(bits(&round), bits(&one), "the rows of {tokens:?}");
        assert_eq!(round_history, one_history, "the history after {tokens:?}");
    }
}
