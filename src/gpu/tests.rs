use super::expert_use::ExpertUse;
use super::timer::Part;
use super::{
    BLOCK_THREADS, Bf16Kernel, CHOSEN_EXPERTS, CHUNK_COLUMNS, CODES_PER_BYTE, CONV_STAGES,
    COUNT_TABLES, DELTA_COMMIT, DELTA_LOG_COLUMNS, DELTA_SLICES, DELTA_STEP, DELTA_WINDOW,
    DFLASH_RESERVE_BYTES, ExpertWork, FACTOR_DOWN, FACTOR_WEIGHT, FACTORS, FLOATS_PER_QUAD, Gpu,
    Int8Kernel, LayerPlacement, MOST_DISTINCT, NO_RANK, NVFP4_BLOCK, PICK_THREADS, PINNED_HOME,
    PLAN_COLUMNS, PLAN_COUNT, PLAN_HOMES, PLAN_LEN, PLAN_RANKS, QUANT_BLOCK, ROUND_WIDTH,
    UNIT_HEAD_THREADS, VRAM_RESERVE_BYTES, int8_kernel_for, is_matrix_in_vram, launch_blocks,
    reserve_bytes,
};
use crate::cpu::check::{TINY_KEY_DIR, check};
use crate::cpu::config::Config;
use crate::cpu::math::{matvec_bf16, rms_norm, sigmoid, silu};
use crate::cpu::router::pick_experts;
use crate::formats::{
    bf16_bytes_to_f32, dequantize_nvfp4, from_fp4, from_fp8, nvfp4_tensor_scale,
    quantize_int8_rows, quantize_nvfp4, to_bf16,
};
use crate::weights::{Dtype, NewTensor, Tensor, WeightSet, header_bytes};
use cuda_core::{DeviceBuffer, LaunchConfig};
use std::path::PathBuf;

pub(super) const EXPERTS: usize = 2;
pub(super) const ALL_EXPERTS: usize = 16;
pub(super) const INNER: usize = 32;
pub(super) const HIDDEN: usize = 64;
const GROUP_BYTES: usize = EXPERTS * INNER * HIDDEN * 27 / 16;
pub(super) const RECORD_BYTES: usize = GROUP_BYTES / EXPERTS;
pub(super) const CHOSEN_NUMBERS: [usize; CHOSEN_EXPERTS] = [15, 3, 7, 0, 9, 12, 1, 5];
pub(super) const REAL_INNER: usize = 512;
pub(super) const REAL_HIDDEN: usize = 2048;
const SECOND_ROUND_INNER: usize = 576;
const REAL_ORDERS: [[usize; CHOSEN_EXPERTS]; 3] = [
    [7, 6, 5, 4, 3, 2, 1, 0],
    [3, 1, 5, 7, 0, 2, 4, 6],
    [4, 0, 6, 2, 5, 1, 7, 3],
];

pub(super) fn fraction(index: usize) -> f32 {
    ((index * 7919 % 2001) as f32 - 1000.0) / 1000.0
}

pub(super) fn layer_group(layer: usize) -> String {
    format!("model.language_model.layers.{layer}.mlp.experts")
}

pub(super) fn write_folder(
    dir_name: &str,
    config: &str,
    named: &[NewTensor],
    data: Vec<u8>,
) -> (WeightSet, PathBuf) {
    let header = header_bytes(named).expect("a header for the tensors");
    let dir = std::env::temp_dir().join(dir_name);
    std::fs::create_dir_all(&dir).expect("make the test folder");
    std::fs::write(dir.join("tensors.safetensors"), [header, data].concat())
        .expect("write the test file");
    std::fs::write(dir.join("config.json"), config).expect("write the config");
    let weights =
        WeightSet::open_dir(dir.to_str().expect("a UTF-8 path")).expect("open the folder");
    (weights, dir)
}

pub(super) fn expert_values(tensor: usize, experts: usize, rows: usize, cols: usize) -> Vec<f32> {
    let per_expert = rows * cols;
    let scale = (tensor * 2 + 1) as f32 * 0.05;
    (0..experts * per_expert)
        .map(|index| (index / per_expert + 1) as f32 * scale * fraction(index + tensor * 7919))
        .collect()
}

pub(super) struct Quantized {
    pub(super) codes: Vec<u8>,
    pub(super) block_scales: Vec<u8>,
    pub(super) tensor_scales: Vec<u8>,
    pub(super) dequantized: Vec<f32>,
}

pub(super) fn quantize_experts(values: &[f32], experts: usize) -> Quantized {
    let mut quantized = Quantized {
        codes: Vec::new(),
        block_scales: Vec::new(),
        tensor_scales: Vec::new(),
        dequantized: Vec::new(),
    };
    for expert in values.chunks(values.len() / experts) {
        let tensor_scale = nvfp4_tensor_scale(expert);
        let packed = quantize_nvfp4(expert, NVFP4_BLOCK, tensor_scale)
            .expect("the numbers make whole blocks");
        quantized.dequantized.extend(dequantize_nvfp4(&packed));
        quantized.codes.extend(packed.codes);
        quantized.block_scales.extend(packed.scales);
        quantized.tensor_scales.extend(tensor_scale.to_le_bytes());
    }
    quantized
}

pub(super) fn group_tensors(
    group: &str,
    inner: usize,
    hidden: usize,
) -> [(String, usize, usize); 2] {
    [
        (format!("{group}.gate_up_proj"), 2 * inner, hidden),
        (format!("{group}.down_proj"), hidden, inner),
    ]
}

pub(super) fn expert_folder(
    dir_name: &str,
    experts: usize,
    tensors: &[(String, usize, usize)],
) -> (WeightSet, PathBuf) {
    let mut named = Vec::new();
    let mut data = Vec::new();
    for (tensor, (name, rows, cols)) in tensors.iter().enumerate() {
        let quantized = quantize_experts(&expert_values(tensor, experts, *rows, *cols), experts);
        named.push(NewTensor::new(
            name,
            Dtype::U8,
            vec![experts, *rows, *cols / CODES_PER_BYTE],
        ));
        named.push(NewTensor::new(
            &format!("{name}.block_scales"),
            Dtype::F8E4M3,
            vec![experts, *rows, *cols / NVFP4_BLOCK],
        ));
        named.push(NewTensor::new(
            &format!("{name}.tensor_scales"),
            Dtype::F32,
            vec![experts],
        ));
        data.extend(quantized.codes);
        data.extend(quantized.block_scales);
        data.extend(quantized.tensor_scales);
    }
    write_folder(dir_name, "{}", &named, data)
}

pub(super) fn matrix_times(matrix: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    matrix
        .chunks(cols)
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(value, x_value)| value * x_value)
                .sum::<f32>()
        })
        .collect()
}

pub(super) fn wanted_experts(
    gate_up: &[f32],
    down: &[f32],
    number: usize,
    x: &[f32],
    inner: usize,
    hidden: usize,
) -> (Vec<f32>, Vec<f32>) {
    let gate_up_rows = &gate_up[number * 2 * inner * hidden..(number + 1) * 2 * inner * hidden];
    let both = matrix_times(gate_up_rows, hidden, x);
    let act: Vec<f32> = (0..inner)
        .map(|row| silu(both[row]) * both[inner + row])
        .collect();
    let down_rows = &down[number * hidden * inner..(number + 1) * hidden * inner];
    let out = matrix_times(down_rows, inner, &act);
    (act, out)
}

pub(super) fn run_experts(
    gpu: &Gpu,
    work: &mut ExpertWork,
    group: &str,
    router: &[f32],
    x: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hidden = work.out.len() / MOST_DISTINCT;
    let columns = x.len() / hidden;
    let x_dev = DeviceBuffer::from_host(&gpu.stream, x).expect("upload x to the GPU");
    let router_dev =
        DeviceBuffer::from_host(&gpu.stream, router).expect("upload the router's scores");
    gpu.choose_experts(group, &router_dev, false, work);
    gpu.multiply_experts(group, &x_dev, work);
    let act = work.act.to_host_vec(&gpu.stream).expect("copy act back");
    let out = work.out.to_host_vec(&gpu.stream).expect("copy out back");
    let shared =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, columns * hidden).expect("allocate the shared");
    let gate_logit =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, columns).expect("allocate the gate logits");
    let mut block =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, columns * hidden).expect("allocate the block");
    gpu.combine_experts(work, &shared, &gate_logit, &mut block);
    let block = block.to_host_vec(&gpu.stream).expect("copy the block back");
    (act, out, block)
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| to_bf16(*value).to_le_bytes())
        .collect()
}

fn bf16_folder(dir_name: &str, matrices: &[(String, [usize; 2], Vec<u8>)]) -> (WeightSet, PathBuf) {
    let mut named = Vec::new();
    let mut data = Vec::new();
    for (name, shape, bytes) in matrices {
        named.push(NewTensor::new(name, Dtype::Bf16, shape.to_vec()));
        data.extend_from_slice(bytes);
    }
    write_folder(dir_name, "{}", &named, data)
}

pub(super) fn placed(layer: usize, in_vram: usize, in_pinned: usize) -> LayerPlacement {
    LayerPlacement {
        group: layer_group(layer),
        in_vram,
        in_pinned,
    }
}

#[test]
fn experts_go_to_vram_in_order_while_the_budget_lasts() {
    let tensors = [
        group_tensors(&layer_group(10), INNER, HIDDEN),
        group_tensors(&layer_group(2), INNER, HIDDEN),
    ]
    .concat();
    let (weights, dir) = expert_folder("local-llm-gpu-budget", EXPERTS, &tensors);
    let skewed = ExpertUse {
        layers: vec![vec![0, 0], vec![3, 9]],
    };
    let rows = [
        (Some(0), None, vec![placed(2, 0, 2), placed(10, 0, 2)]),
        (
            Some(GROUP_BYTES),
            None,
            vec![placed(2, 2, 0), placed(10, 0, 2)],
        ),
        (
            Some(2 * GROUP_BYTES),
            None,
            vec![placed(2, 2, 0), placed(10, 2, 0)],
        ),
        (
            Some(GROUP_BYTES + RECORD_BYTES),
            None,
            vec![placed(2, 2, 0), placed(10, 1, 1)],
        ),
        (
            Some(RECORD_BYTES),
            Some(&skewed),
            vec![placed(2, 0, 2), placed(10, 1, 1)],
        ),
    ];
    for (budget, uses, want) in rows {
        let gpu = Gpu::open_with_use(&weights, budget, uses).expect("open the GPU");
        assert_eq!(gpu.placement().layers, want, "budget {budget:?}");
        assert_eq!(
            gpu.placement().vram_bytes,
            gpu.placement().vram_experts() * RECORD_BYTES
        );
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_group_after_one_that_does_not_fit_goes_to_pinned_ram() {
    const SMALL_GROUP_BYTES: usize = EXPERTS * (INNER / 2) * (HIDDEN / 2) * 27 / 16;
    let tensors = [
        group_tensors(&layer_group(2), INNER, HIDDEN),
        group_tensors(&layer_group(10), INNER / 2, HIDDEN / 2),
    ]
    .concat();
    let (weights, dir) = expert_folder("local-llm-gpu-greedy", EXPERTS, &tensors);
    let gpu = Gpu::open_with_use(&weights, Some(SMALL_GROUP_BYTES), None).expect("open the GPU");
    assert_eq!(
        gpu.placement().layers,
        vec![placed(2, 0, 2), placed(10, 0, 2)]
    );
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_group_without_its_down_tensor_is_refused() {
    let tensors = [(
        format!("{}.gate_up_proj", layer_group(2)),
        2 * INNER,
        HIDDEN,
    )];
    let (weights, dir) = expert_folder("local-llm-gpu-refused", EXPERTS, &tensors);
    let reason = Gpu::open(&weights)
        .err()
        .expect("a group with no down_proj is refused");
    assert!(reason.contains(&layer_group(2)), "{reason}");
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
#[should_panic(expected = "no experts named")]
fn an_unknown_expert_name_panics() {
    let gpu = Gpu::start().expect("start the GPU");
    let mut work = gpu
        .expert_work(INNER, HIDDEN)
        .expect("allocate the expert buffers");
    run_experts(
        &gpu,
        &mut work,
        "nothing",
        &[1.0; ALL_EXPERTS],
        &[1.0; HIDDEN],
    );
}

#[test]
fn bf16_matvec_on_the_gpu_matches_the_cpu() {
    let rows = 1000;
    let cols = 300;
    let values: Vec<f32> = (0..rows * cols).map(fraction).collect();
    let bytes = bf16_bytes(&values);
    let x: Vec<f32> = (0..cols).map(fraction).collect();
    let want = matvec_bf16(&bytes, rows, cols, &x);
    let gpu = Gpu::start().expect("start the GPU");
    let got = gpu.matvec_bf16(&bytes, rows, cols, &x);
    check("bf16_matvec", &want, &got).expect("the GPU matches the CPU");
}

#[test]
fn a_matrix_in_vram_is_added_by_lane_and_then_by_warp() {
    let weight = 1.0 + 2f32.powi(-7);
    let input = 1.0 + 2f32.powi(-23);
    let matrices = [(
        "warp.weight".to_string(),
        [1, 2],
        bf16_bytes(&[weight, -weight]),
    )];
    let (weights, dir) = bf16_folder("local-llm-gpu-warp-sum", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    assert_eq!(gpu.matvec("warp.weight", &[input, input]), vec![0.0]);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_matrix_in_vram_matches_the_cpu_for_every_shape() {
    let shapes = [(1, 16), (4, 2048), (9, 32), (1000, 300)];
    let mut matrices = Vec::new();
    for (rows, cols) in shapes {
        let values: Vec<f32> = (0..rows * cols).map(fraction).collect();
        matrices.push((
            format!("shape.{rows}x{cols}"),
            [rows, cols],
            bf16_bytes(&values),
        ));
    }
    let (weights, dir) = bf16_folder("local-llm-gpu-shapes", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    for (name, [rows, cols], bytes) in &matrices {
        let x: Vec<f32> = (0..*cols).map(fraction).collect();
        let want = matvec_bf16(bytes, *rows, *cols, &x);
        let got = gpu.matvec(name, &x);
        check(name, &want, &got).expect("the GPU matches the CPU");
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn the_wide_bf16_kernels_match_the_cpu_for_the_model_shapes() {
    let shapes = [
        (4, 8192, Bf16Kernel::Block),
        (1, 2048, Bf16Kernel::Block),
        (32, 2048, Bf16Kernel::Block),
        (256, 2048, Bf16Kernel::Block),
        (3, 2056, Bf16Kernel::Block),
        (600, 256, Bf16Kernel::Wide),
        (700, 2048, Bf16Kernel::Wide),
    ];
    let mut matrices = Vec::new();
    for (rows, cols, _) in shapes {
        let values: Vec<f32> = (0..rows * cols).map(fraction).collect();
        matrices.push((
            format!("shape.{rows}x{cols}"),
            [rows, cols],
            bf16_bytes(&values),
        ));
    }
    let (weights, dir) = bf16_folder("local-llm-gpu-model-shapes", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    for ((rows, cols, kernel), (name, _, bytes)) in shapes.into_iter().zip(&matrices) {
        let x: Vec<f32> = (0..cols).map(fraction).collect();
        let want = matvec_bf16(bytes, rows, cols, &x);
        let got = gpu.matvec_with(name, &x, kernel);
        check(name, &want, &got).expect("the GPU matches the CPU");
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn the_block_kernel_gives_the_same_bits_twice() {
    let (rows, cols) = (256, 8192);
    let values: Vec<f32> = (0..rows * cols).map(fraction).collect();
    let matrices = [("same.bits".to_string(), [rows, cols], bf16_bytes(&values))];
    let (weights, dir) = bf16_folder("local-llm-gpu-same-bits", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    let x: Vec<f32> = (0..cols).map(fraction).collect();
    let first: Vec<u32> = gpu
        .matvec_with("same.bits", &x, Bf16Kernel::Block)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let second: Vec<u32> = gpu
        .matvec_with("same.bits", &x, Bf16Kernel::Block)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(first, second);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn the_block_kernel_adds_the_warp_sums_in_warp_order() {
    let mut values = vec![0.0f32; 2048];
    values[0] = 1e8;
    values[256] = -1e8;
    values[512] = 1.0;
    let matrices = [("warp.order".to_string(), [1, 2048], bf16_bytes(&values))];
    let (weights, dir) = bf16_folder("local-llm-gpu-warp-order", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    let x = vec![1.0f32; 2048];
    assert_eq!(
        gpu.matvec_with("warp.order", &x, Bf16Kernel::Block),
        vec![1.0]
    );
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

fn int8_matrix_times(bytes: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
    let quantized = quantize_int8_rows(&bf16_bytes_to_f32(bytes), cols);
    quantized
        .codes
        .chunks(cols)
        .zip(&quantized.row_scales)
        .map(|(codes, scale)| {
            codes
                .iter()
                .zip(x)
                .map(|(code, x_value)| f32::from(*code) * scale * x_value)
                .sum::<f32>()
        })
        .collect()
}

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

const INT8_SHAPES: [(usize, usize); 18] = [
    (4, 8192),
    (1, 2048),
    (32, 2048),
    (256, 2048),
    (256, 8192),
    (512, 2048),
    (513, 2048),
    (2048, 512),
    (8192, 256),
    (600, 256),
    (601, 256),
    (700, 2048),
    (3, 48),
    (5, 16),
    (2048, 2048),
    (6144, 2048),
    (2048, 6144),
    (2048, 10240),
];

fn int8_shape_matrices() -> Vec<(String, [usize; 2], Vec<u8>)> {
    let mut matrices = Vec::new();
    for (rows, cols) in INT8_SHAPES {
        let values: Vec<f32> = (0..rows * cols)
            .map(|index| fraction(index) * (1 + index / cols % 7) as f32)
            .collect();
        matrices.push((
            format!("int8.shape.{rows}x{cols}"),
            [rows, cols],
            bf16_bytes(&values),
        ));
    }
    matrices
}

#[test]
fn the_int8_kernels_match_the_cpu_for_the_model_shapes() {
    let matrices = int8_shape_matrices();
    let (weights, dir) = bf16_folder("local-llm-gpu-int8-shapes", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    gpu.upload_matrices(&weights, true, true)
        .expect("upload the matrices in 8 bits");
    for (name, [_, cols], bytes) in &matrices {
        let x: Vec<f32> = (0..*cols).map(fraction).collect();
        let want = int8_matrix_times(bytes, *cols, &x);
        let picked = gpu.matvec(name, &x);
        check(name, &want, &picked).expect("the GPU matches the CPU");
        let wide = gpu.matvec_int8_with(name, &x, Int8Kernel::Wide);
        check(name, &want, &wide).expect("the wide kernel matches the CPU");
        let block = gpu.matvec_int8_with(name, &x, Int8Kernel::Block);
        check(name, &want, &block).expect("the block kernel matches the CPU");
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn the_int8_kernels_give_the_same_bits_twice() {
    let (rows, cols) = (256, 8192);
    let values: Vec<f32> = (0..rows * cols).map(fraction).collect();
    let name = "int8.same.bits";
    let matrices = [(name.to_string(), [rows, cols], bf16_bytes(&values))];
    let (weights, dir) = bf16_folder("local-llm-gpu-int8-same-bits", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    gpu.upload_matrices(&weights, true, true)
        .expect("upload the matrices in 8 bits");
    let x: Vec<f32> = (0..cols).map(fraction).collect();
    let wide_first = bits_of(&gpu.matvec_int8_with(name, &x, Int8Kernel::Wide));
    let wide_second = bits_of(&gpu.matvec_int8_with(name, &x, Int8Kernel::Wide));
    assert_eq!(wide_first, wide_second);
    let block_first = bits_of(&gpu.matvec_int8_with(name, &x, Int8Kernel::Block));
    let block_second = bits_of(&gpu.matvec_int8_with(name, &x, Int8Kernel::Block));
    assert_eq!(block_first, block_second);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn the_int8_matmul_gives_the_bits_of_the_matvec() {
    let matrices = int8_shape_matrices();
    let (weights, dir) = bf16_folder("local-llm-gpu-int8-matmul", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    gpu.upload_matrices(&weights, true, true)
        .expect("upload the matrices in 8 bits");
    for (name, shape, _) in &matrices {
        let [rows, cols] = *shape;
        for columns in [2, 3, 8] {
            let x: Vec<f32> = (0..columns * cols)
                .map(|index| fraction(index % cols + 11 * (index / cols)))
                .collect();
            let picked = gpu.matvec(name, &x);
            let kernel = int8_kernel_for(gpu.matrix(name));
            let matmul = gpu.matmul_int8_with(name, &x, kernel);
            assert_eq!(
                bits_of(&picked),
                bits_of(&matmul),
                "{name}, {columns} columns"
            );
            for kernel in [Int8Kernel::Wide, Int8Kernel::Block] {
                let matmul = gpu.matmul_int8_with(name, &x, kernel);
                for column in 0..columns {
                    let x_column = &x[column * cols..(column + 1) * cols];
                    let want = gpu.matvec_int8_with(name, x_column, kernel);
                    assert_eq!(
                        bits_of(&matmul[column * rows..(column + 1) * rows]),
                        bits_of(&want),
                        "{name}, column {column} of {columns}"
                    );
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn the_int8_matmul_writes_only_its_output() {
    let mut matrices = Vec::new();
    for (rows, cols) in [(5, 16), (3, 48)] {
        let values: Vec<f32> = (0..rows * cols).map(fraction).collect();
        matrices.push((
            format!("int8.guard.{rows}x{cols}"),
            [rows, cols],
            bf16_bytes(&values),
        ));
    }
    let (weights, dir) = bf16_folder("local-llm-gpu-int8-guard", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    gpu.upload_matrices(&weights, true, true)
        .expect("upload the matrices in 8 bits");
    for (name, shape, _) in &matrices {
        let [rows, cols] = *shape;
        let x: Vec<f32> = (0..3 * cols).map(fraction).collect();
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x to the GPU");
        for kernel in [Int8Kernel::Wide, Int8Kernel::Block] {
            let buffer = DeviceBuffer::from_host(&gpu.stream, &vec![7.0f32; 3 * rows + 64])
                .expect("upload the buffer");
            let mut y = gpu.view_of(&buffer, 0, 3 * rows);
            gpu.launch_int8_matmul(kernel, gpu.matrix(name), &x_dev, &mut y);
            drop(y);
            let after = buffer
                .to_host_vec(&gpu.stream)
                .expect("copy the buffer back");
            assert!(
                after[3 * rows..].iter().all(|value| *value == 7.0),
                "{name}: a write passed the output"
            );
            assert!(
                after[..3 * rows].iter().any(|value| *value != 7.0),
                "{name}: nothing was written"
            );
        }
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

fn refusal_of(gpu: &Gpu, name: &str, x_len: usize, y_len: usize) -> String {
    let x = DeviceBuffer::<f32>::zeroed(&gpu.stream, x_len).expect("allocate x");
    let mut y = DeviceBuffer::<f32>::zeroed(&gpu.stream, y_len).expect("allocate y");
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.multiply(name, &x, &mut y)
    }))
    .expect_err("the multiply is refused");
    match panic.downcast_ref::<String>() {
        Some(message) => message.clone(),
        None => panic!("the refusal is not a message"),
    }
}

#[test]
fn a_multiply_of_the_wrong_shape_is_refused() {
    let matrices = [("int8.refused".to_string(), [3, 16], bf16_bytes(&[0.5; 48]))];
    let (weights, dir) = bf16_folder("local-llm-gpu-refused-shape", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    gpu.upload_matrices(&weights, true, true)
        .expect("upload the matrices in 8 bits");
    for (x_len, y_len) in [
        (32, 3),
        ((CHUNK_COLUMNS + 1) * 16, (CHUNK_COLUMNS + 1) * 3),
        (20, 3),
    ] {
        let message = refusal_of(&gpu, "int8.refused", x_len, y_len);
        assert!(message.contains("int8.refused (3 x 16)"), "{message}");
        assert!(
            message.contains(&format!("x has {x_len} values")),
            "{message}"
        );
        assert!(message.contains(&format!("y {y_len}")), "{message}");
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn int8_matmul_block_pair_gives_the_bits_of_two_multiplies() {
    const COLS: usize = 2048;
    let a_values: Vec<f32> = (0..256 * COLS).map(fraction).collect();
    let b_values: Vec<f32> = (0..4 * COLS).map(|index| fraction(index + 5)).collect();
    let matrices = [
        (
            "int8.pair.a".to_string(),
            [256, COLS],
            bf16_bytes(&a_values),
        ),
        ("int8.pair.b".to_string(), [4, COLS], bf16_bytes(&b_values)),
    ];
    let (weights, dir) = bf16_folder("local-llm-gpu-int8-pair", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    gpu.upload_matrices(&weights, true, true)
        .expect("upload the matrices in 8 bits");
    for columns in 1..=ROUND_WIDTH {
        let x: Vec<f32> = (0..columns * COLS)
            .map(|index| fraction(index % COLS + 11 * (index / COLS)))
            .collect();
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
        let mut a_one =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, 256 * columns).expect("allocate a");
        let mut b_one = DeviceBuffer::<f32>::zeroed(&gpu.stream, 4 * columns).expect("allocate b");
        gpu.multiply("int8.pair.a", &x_dev, &mut a_one);
        gpu.multiply("int8.pair.b", &x_dev, &mut b_one);
        let mut a_pair =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, 256 * columns).expect("allocate a");
        let mut b_pair = DeviceBuffer::<f32>::zeroed(&gpu.stream, 4 * columns).expect("allocate b");
        gpu.multiply_pair(
            "int8.pair.a",
            "int8.pair.b",
            &x_dev,
            &mut a_pair,
            &mut b_pair,
        );
        let a_want = a_one.to_host_vec(&gpu.stream).expect("copy a back");
        let a_got = a_pair.to_host_vec(&gpu.stream).expect("copy a back");
        assert_eq!(
            bits_of(&a_got),
            bits_of(&a_want),
            "matrix a, {columns} columns"
        );
        let b_want = b_one.to_host_vec(&gpu.stream).expect("copy b back");
        let b_got = b_pair.to_host_vec(&gpu.stream).expect("copy b back");
        assert_eq!(
            bits_of(&b_got),
            bits_of(&b_want),
            "matrix b, {columns} columns"
        );
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_bf16_matrix_takes_one_column() {
    let matrices = [("bf16.refused".to_string(), [3, 16], bf16_bytes(&[0.5; 48]))];
    let (weights, dir) = bf16_folder("local-llm-gpu-refused-bf16", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    let message = refusal_of(&gpu, "bf16.refused", 32, 6);
    assert!(message.contains("bf16.refused (3 x 16)"), "{message}");
    assert!(message.contains("x has 32 values and y 6"), "{message}");
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_matrix_whose_cols_are_not_a_multiple_of_16_is_refused_in_8_bits() {
    let matrices = [("int8.odd".to_string(), [2, 100], bf16_bytes(&[0.5; 200]))];
    let (weights, dir) = bf16_folder("local-llm-gpu-int8-refused", &matrices);
    let mut gpu = Gpu::start().expect("start the GPU");
    let reason = gpu
        .upload_matrices(&weights, true, true)
        .expect_err("cols 100 are refused in 8 bits");
    assert!(reason.contains("int8.odd"), "{reason}");
    assert!(reason.contains("2 x 100"), "{reason}");
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn an_indexer_matrix_is_not_uploaded() {
    let indexer = "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight";
    let query = "model.language_model.layers.3.self_attn.q_proj.weight";
    let matrices = [
        (
            indexer.to_string(),
            [640, 2048],
            bf16_bytes(&vec![0.5; 640 * 2048]),
        ),
        (query.to_string(), [1, 2048], bf16_bytes(&[0.5; 2048])),
    ];
    let (weights, dir) = bf16_folder("local-llm-gpu-indexer", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    assert!(!gpu.matrices.contains_key(indexer));
    assert!(gpu.matrices.contains_key(query));
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_drafter_matrix_is_in_vram_and_an_embedding_or_indexer_is_not() {
    let matrix = |name: &str| Tensor {
        name: name.to_string(),
        dtype: Dtype::Bf16,
        shape: vec![64, 64],
        start: 0,
        end: 0,
    };
    for name in [
        "mtp.fc_embedding.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
    ] {
        assert!(is_matrix_in_vram(&matrix(name)), "{name} is not in VRAM");
    }
    for name in [
        "model.language_model.embed_tokens.weight",
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
    ] {
        assert!(!is_matrix_in_vram(&matrix(name)), "{name} is in VRAM");
    }
}

#[test]
fn a_bf16_expert_on_the_gpu_is_multiplied_by_the_gpu() {
    let expert = bf16_bytes(&[1.0078125, -1.0078125]);
    let x = [1.0 + f32::EPSILON, 1.0 + f32::EPSILON];
    let gpu = Gpu::start().expect("start the GPU");
    assert_eq!(matvec_bf16(&expert, 1, 2, &x), vec![0.0]);
    assert_eq!(
        gpu.matvec_bf16(&expert, 1, 2, &x),
        vec![-1.0 / 1_073_741_824.0]
    );
}

pub(super) fn eight_per_token() -> Config {
    let json = std::fs::read_to_string(format!("{TINY_KEY_DIR}/model/config.json"))
        .expect("the tiny config is there");
    let mut config = Config::from_json(&json).expect("the tiny config reads");
    config.num_experts_per_tok = CHOSEN_EXPERTS;
    config
}

fn pick_on_the_card(
    gpu: &Gpu,
    logits: &[f32],
    gate_up: &[f32],
    down: &[f32],
    homes: &[u32],
    counts: &mut DeviceBuffer<u32>,
) -> (Vec<u32>, Vec<f32>) {
    let logits_dev = DeviceBuffer::from_host(&gpu.stream, logits).expect("upload the scores");
    let gate_up_dev =
        DeviceBuffer::from_host(&gpu.stream, gate_up).expect("upload the gate_up scales");
    let down_dev = DeviceBuffer::from_host(&gpu.stream, down).expect("upload the down scales");
    let mut homes_dev = DeviceBuffer::from_host(&gpu.stream, homes).expect("upload the homes");
    let mut live = DeviceBuffer::<u32>::zeroed(&gpu.stream, 1).expect("allocate the live table");
    let mut plan = DeviceBuffer::<u32>::zeroed(&gpu.stream, PLAN_LEN).expect("allocate the plan");
    let mut factors =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, FACTORS).expect("allocate the factors");
    unsafe {
        gpu.module.pick_experts(
            &gpu.stream,
            launch_blocks(1, PICK_THREADS),
            &logits_dev,
            &gate_up_dev,
            &down_dev,
            0,
            &mut homes_dev,
            &mut live,
            &mut plan,
            &mut factors,
            counts,
        )
    }
    .expect("launch pick_experts");
    let plan = plan.to_host_vec(&gpu.stream).expect("copy the plan back");
    let factors = factors
        .to_host_vec(&gpu.stream)
        .expect("copy the factors back");
    (plan, factors)
}

fn pick_scales() -> (Vec<f32>, Vec<f32>) {
    let gate_up: Vec<f32> = (0..BLOCK_THREADS)
        .map(|number| 1.0 + number as f32)
        .collect();
    let down: Vec<f32> = (0..BLOCK_THREADS)
        .map(|number| 1000.0 + number as f32)
        .collect();
    (gate_up, down)
}

fn pick_rows() -> [(&'static str, Vec<f32>); 6] {
    let fractions: Vec<f32> = (0..BLOCK_THREADS).map(fraction).collect();
    let eight_only = fractions[..CHOSEN_EXPERTS].to_vec();
    let negative: Vec<f32> = fractions.iter().map(|score| score - 2.0).collect();
    let large: Vec<f32> = fractions.iter().map(|score| 90.0 + score).collect();
    let mut tie_at_the_cut = vec![-1.0f32; BLOCK_THREADS];
    for (rank, number) in [100, 101, 102, 103, 104, 105, 106].into_iter().enumerate() {
        tie_at_the_cut[number] = 0.9 - 0.1 * rank as f32;
    }
    tie_at_the_cut[5] = 0.2;
    tie_at_the_cut[200] = 0.2;
    let mut tie_at_the_top = vec![-1.0f32; BLOCK_THREADS];
    tie_at_the_top[77] = 0.5;
    tie_at_the_top[12] = 0.5;
    [
        ("made-up scores", fractions),
        ("a tie at the cut", tie_at_the_cut),
        ("a tie at the top", tie_at_the_top),
        ("all scores negative", negative),
        ("scores near 90", large),
        ("8 experts only", eight_only),
    ]
}

fn identity_homes() -> Vec<u32> {
    (0..BLOCK_THREADS as u32).collect()
}

fn split_homes() -> Vec<u32> {
    (0..BLOCK_THREADS as u32)
        .map(|number| {
            if number % 2 == 1 {
                PINNED_HOME | (number / 2)
            } else {
                number / 2
            }
        })
        .collect()
}

fn assert_plan(
    label: &str,
    plan: &[u32],
    factors: &[f32],
    rows: &[Vec<f32>],
    homes: &[u32],
    gate_up: &[f32],
    down: &[f32],
) {
    let picks: Vec<Vec<(usize, f32)>> = rows
        .iter()
        .map(|row| pick_experts(&eight_per_token(), row.clone()))
        .collect();
    let mut union: Vec<usize> = picks.iter().flatten().map(|(number, _)| *number).collect();
    union.sort_unstable();
    union.dedup();
    assert_eq!(
        plan[PLAN_COUNT] as usize,
        union.len(),
        "{label}: the distinct count"
    );
    assert_eq!(
        plan[PLAN_COLUMNS] as usize,
        rows.len(),
        "{label}: the columns"
    );
    for (distinct, number) in union.iter().enumerate() {
        assert_eq!(
            plan[PLAN_HOMES + distinct],
            homes[*number],
            "{label}: the home of expert {number}"
        );
        assert_eq!(
            factors[distinct], gate_up[*number],
            "{label}: the gate_up scale of expert {number}"
        );
        assert_eq!(
            factors[FACTOR_DOWN + distinct],
            down[*number],
            "{label}: the down scale of expert {number}"
        );
        for (column, pick) in picks.iter().enumerate() {
            let rank = match pick.iter().position(|(other, _)| other == number) {
                Some(rank) => rank as u32,
                None => NO_RANK,
            };
            assert_eq!(
                plan[PLAN_RANKS + distinct * ROUND_WIDTH + column],
                rank,
                "{label}: the rank of expert {number} in column {column}"
            );
        }
    }
    for (column, pick) in picks.iter().enumerate() {
        let want: Vec<f32> = pick.iter().map(|(_, weight)| *weight).collect();
        let at = FACTOR_WEIGHT + column * CHOSEN_EXPERTS;
        check(label, &want, &factors[at..at + CHOSEN_EXPERTS])
            .expect("the weights match the CPU's within 0.1%");
    }
}

#[test]
fn the_card_picks_the_experts_the_cpu_picks() {
    let gpu = Gpu::start().expect("start the GPU");
    let (gate_up, down) = pick_scales();
    let layouts = [
        ("every expert in VRAM", identity_homes()),
        ("the odd experts pinned", split_homes()),
    ];
    for (layout, homes) in layouts {
        for (label, logits) in pick_rows() {
            let experts = logits.len();
            let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, COUNT_TABLES * experts)
                .expect("allocate the counts");
            let (plan, factors) = pick_on_the_card(
                &gpu,
                &logits,
                &gate_up[..experts],
                &down[..experts],
                &homes[..experts],
                &mut counts,
            );
            let rows = [logits];
            assert_plan(
                &format!("{layout}, {label}"),
                &plan,
                &factors,
                &rows,
                &homes,
                &gate_up,
                &down,
            );
        }
        let rows: Vec<Vec<f32>> = pick_rows()
            .into_iter()
            .take(5)
            .map(|(_, row)| row)
            .collect();
        let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, COUNT_TABLES * BLOCK_THREADS)
            .expect("allocate the counts");
        let (plan, factors) =
            pick_on_the_card(&gpu, &rows.concat(), &gate_up, &down, &homes, &mut counts);
        assert_plan(
            &format!("{layout}, five rows as one round"),
            &plan,
            &factors,
            &rows,
            &homes,
            &gate_up,
            &down,
        );
    }
}

#[test]
fn the_card_counts_picks_and_reads() {
    let gpu = Gpu::start().expect("start the GPU");
    let config = eight_per_token();
    let (gate_up, down) = pick_scales();
    for (label, logits) in pick_rows() {
        let experts = logits.len();
        let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, COUNT_TABLES * experts)
            .expect("allocate the counts");
        pick_on_the_card(
            &gpu,
            &logits,
            &gate_up[..experts],
            &down[..experts],
            &identity_homes()[..experts],
            &mut counts,
        );
        let mut picked = vec![0u32; experts];
        for (number, _) in pick_experts(&config, logits) {
            picked[number] = 1;
        }
        let want = [picked.clone(), picked, vec![0; 2 * experts]].concat();
        let got = counts
            .to_host_vec(&gpu.stream)
            .expect("copy the counts back");
        assert_eq!(got, want, "{label}: one column, its picks then its reads");
    }
    let rows: Vec<Vec<f32>> = pick_rows()
        .into_iter()
        .take(5)
        .map(|(_, row)| row)
        .collect();
    let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, COUNT_TABLES * BLOCK_THREADS)
        .expect("allocate the counts");
    pick_on_the_card(
        &gpu,
        &rows.concat(),
        &gate_up,
        &down,
        &identity_homes(),
        &mut counts,
    );
    let mut picks = vec![0u32; BLOCK_THREADS];
    let mut reads = vec![0u32; BLOCK_THREADS];
    for row in rows {
        for (number, _) in pick_experts(&config, row) {
            picks[number] += 1;
            reads[number] = 1;
        }
    }
    let got = counts
        .to_host_vec(&gpu.stream)
        .expect("copy the counts back");
    assert_eq!(
        got,
        [picks, reads, vec![0; 2 * BLOCK_THREADS]].concat(),
        "five columns as one round: a pick for each column, one read for each expert"
    );
}

fn several_router(column: usize) -> Vec<f32> {
    let mut router = vec![-10.0f32; ALL_EXPERTS];
    for (rank, number) in SEVERAL_ORDERS[column].into_iter().enumerate() {
        router[number] = (8.0 - rank as f32) * (column + 1) as f32;
    }
    router
}

fn several_x(column: usize) -> Vec<f32> {
    (0..HIDDEN)
        .map(|index| 0.3 * fraction(column * 4099 + index))
        .collect()
}

const SEVERAL_ORDERS: [[usize; CHOSEN_EXPERTS]; 3] = [
    [7, 6, 5, 4, 3, 2, 1, 0],
    [8, 5, 10, 4, 11, 7, 9, 6],
    [13, 6, 12, 9, 7, 11, 8, 10],
];

#[test]
fn experts_picked_by_several_columns_give_each_column_its_own_bits() {
    const ROUND: usize = 3;
    let group = layer_group(2);
    let tensors = group_tensors(&group, INNER, HIDDEN);
    let (weights, dir) = expert_folder("local-llm-gpu-several-columns", ALL_EXPERTS, &tensors);
    let mut split_counts = vec![0; ALL_EXPERTS];
    split_counts[..CHOSEN_EXPERTS].fill(5);
    let split_uses = ExpertUse {
        layers: vec![split_counts],
    };
    let placements = [
        (Some(usize::MAX), None),
        (Some(0), None),
        (Some(8 * RECORD_BYTES), Some(&split_uses)),
    ];
    let routers: Vec<Vec<f32>> = (0..ROUND).map(several_router).collect();
    let xs: Vec<Vec<f32>> = (0..ROUND).map(several_x).collect();
    let router = routers.concat();
    let x = xs.concat();
    for (budget, uses) in placements {
        let gpu = Gpu::open_with_use(&weights, budget, uses).expect("open the GPU");
        let mut work = gpu
            .expert_work(INNER, HIDDEN)
            .expect("allocate the expert buffers");
        let (act, out, block) = run_experts(&gpu, &mut work, &group, &router, &x);
        for column in 0..ROUND {
            let (alone_act, alone_out, alone_block) =
                run_experts(&gpu, &mut work, &group, &routers[column], &xs[column]);
            let act_slots = column * CHOSEN_EXPERTS * INNER..(column + 1) * CHOSEN_EXPERTS * INNER;
            let out_slots =
                column * CHOSEN_EXPERTS * HIDDEN..(column + 1) * CHOSEN_EXPERTS * HIDDEN;
            let block_at = column * HIDDEN..(column + 1) * HIDDEN;
            assert_eq!(
                bits_of(&act[act_slots]),
                bits_of(&alone_act[..CHOSEN_EXPERTS * INNER]),
                "column {column}: act"
            );
            assert_eq!(
                bits_of(&out[out_slots]),
                bits_of(&alone_out[..CHOSEN_EXPERTS * HIDDEN]),
                "column {column}: out"
            );
            assert_eq!(
                bits_of(&block[block_at]),
                bits_of(&alone_block),
                "column {column}: block"
            );
        }
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn a_layer_split_between_vram_and_pinned_ram_gives_the_bits_of_a_layer_in_vram() {
    let group = layer_group(2);
    let tensors = group_tensors(&group, INNER, HIDDEN);
    let (weights, dir) = expert_folder("local-llm-gpu-eight", ALL_EXPERTS, &tensors);
    let gate_up = quantize_experts(
        &expert_values(0, ALL_EXPERTS, 2 * INNER, HIDDEN),
        ALL_EXPERTS,
    )
    .dequantized;
    let down =
        quantize_experts(&expert_values(1, ALL_EXPERTS, HIDDEN, INNER), ALL_EXPERTS).dequantized;
    let x: Vec<f32> = (0..HIDDEN).map(|index| 0.3 * fraction(index)).collect();
    let mut want_act: Vec<Vec<f32>> = Vec::new();
    let mut want_out: Vec<Vec<f32>> = Vec::new();
    for number in CHOSEN_NUMBERS {
        let (act, out) = wanted_experts(&gate_up, &down, number, &x, INNER, HIDDEN);
        want_act.push(act);
        want_out.push(out);
    }
    let mut router = vec![-1.0f32; ALL_EXPERTS];
    for (rank, number) in CHOSEN_NUMBERS.into_iter().enumerate() {
        router[number] = 8.0 - rank as f32;
    }
    let chosen = pick_experts(&eight_per_token(), router.clone());
    let chosen_numbers: Vec<usize> = chosen.iter().map(|(number, _)| *number).collect();
    assert_eq!(
        chosen_numbers,
        CHOSEN_NUMBERS.to_vec(),
        "the router's top 8"
    );
    let want_block: Vec<f32> = (0..HIDDEN)
        .map(|index| {
            (0..CHOSEN_EXPERTS)
                .map(|expert| chosen[expert].1 * want_out[expert][index])
                .sum::<f32>()
        })
        .collect();
    let in_vram = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
    assert_eq!(
        in_vram.placement().layers,
        vec![LayerPlacement {
            group: group.clone(),
            in_vram: ALL_EXPERTS,
            in_pinned: 0,
        }]
    );
    let in_pinned = Gpu::open_with_use(&weights, Some(0), None).expect("open the GPU");
    assert_eq!(
        in_pinned.placement().layers,
        vec![LayerPlacement {
            group: group.clone(),
            in_vram: 0,
            in_pinned: ALL_EXPERTS,
        }]
    );
    let mut counts = vec![0; ALL_EXPERTS];
    counts[..8].fill(5);
    let uses = ExpertUse {
        layers: vec![counts],
    };
    let split =
        Gpu::open_with_use(&weights, Some(8 * RECORD_BYTES), Some(&uses)).expect("open the GPU");
    assert_eq!(
        split.placement().layers,
        vec![LayerPlacement {
            group: group.clone(),
            in_vram: 8,
            in_pinned: 8,
        }]
    );
    for gpu in [&in_vram, &in_pinned, &split] {
        let mut work = gpu
            .expert_work(INNER, HIDDEN)
            .expect("allocate the expert buffers");
        let (act, out, block) = run_experts(gpu, &mut work, &group, &router, &x);
        for (want, got) in want_act.iter().zip(act.chunks(INNER)) {
            check("act", want, got).expect("the gate and up halves match the dequantized ones");
        }
        for (want, got) in want_out.iter().zip(out.chunks(HIDDEN)) {
            check("out", want, got).expect("the down halves match the dequantized ones");
        }
        check("block", &want_block, &block)
            .expect("the experts add up with their own weights, in order");
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

fn real_router(column: usize) -> Vec<f32> {
    let mut router = vec![0.0f32; CHOSEN_EXPERTS];
    for (rank, number) in REAL_ORDERS[column].into_iter().enumerate() {
        router[number] = (8.0 - rank as f32) * (column + 1) as f32;
    }
    router
}

fn real_x(column: usize) -> Vec<f32> {
    (0..REAL_HIDDEN)
        .map(|index| 0.3 * fraction(column * 4099 + index))
        .collect()
}

#[test]
fn the_expert_kernels_match_the_dequantized_experts_at_the_real_widths() {
    const ROUND: usize = 3;
    for inner in [REAL_INNER, SECOND_ROUND_INNER] {
        let group = layer_group(2);
        let tensors = group_tensors(&group, inner, REAL_HIDDEN);
        let (weights, dir) = expert_folder("local-llm-gpu-real-widths", CHOSEN_EXPERTS, &tensors);
        let gate_up = quantize_experts(
            &expert_values(0, CHOSEN_EXPERTS, 2 * inner, REAL_HIDDEN),
            CHOSEN_EXPERTS,
        )
        .dequantized;
        let down = quantize_experts(
            &expert_values(1, CHOSEN_EXPERTS, REAL_HIDDEN, inner),
            CHOSEN_EXPERTS,
        )
        .dequantized;
        let routers: Vec<Vec<f32>> = (0..ROUND).map(real_router).collect();
        let xs: Vec<Vec<f32>> = (0..ROUND).map(real_x).collect();
        let router = routers.concat();
        let x = xs.concat();
        for budget in [Some(usize::MAX), Some(0)] {
            let gpu = Gpu::open_with_use(&weights, budget, None).expect("open the GPU");
            let mut work = gpu
                .expert_work(inner, REAL_HIDDEN)
                .expect("allocate the expert buffers");
            let (act, out, _) = run_experts(&gpu, &mut work, &group, &router, &x);
            for column in 0..ROUND {
                for (rank, number) in REAL_ORDERS[column].into_iter().enumerate() {
                    let slot = column * CHOSEN_EXPERTS + rank;
                    let (want_act, want_out) =
                        wanted_experts(&gate_up, &down, number, &xs[column], inner, REAL_HIDDEN);
                    check("act", &want_act, &act[slot * inner..(slot + 1) * inner])
                        .expect("the gate and up halves match the dequantized ones");
                    check(
                        "out",
                        &want_out,
                        &out[slot * REAL_HIDDEN..(slot + 1) * REAL_HIDDEN],
                    )
                    .expect("the down halves match the dequantized ones");
                }
            }
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }
}

#[test]
fn every_positive_fp8_code_reaches_the_expert_kernels() {
    let group = layer_group(2);
    let experts = CHOSEN_EXPERTS;
    let scale_codes: Vec<u8> = (0..2 * INNER * HIDDEN / NVFP4_BLOCK)
        .map(|index| (index % 0x7F) as u8)
        .collect();
    let ones: Vec<u8> = (0..experts).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let named = [
        NewTensor::new(
            &format!("{group}.gate_up_proj"),
            Dtype::U8,
            vec![experts, 2 * INNER, HIDDEN / CODES_PER_BYTE],
        ),
        NewTensor::new(
            &format!("{group}.gate_up_proj.block_scales"),
            Dtype::F8E4M3,
            vec![experts, 2 * INNER, HIDDEN / NVFP4_BLOCK],
        ),
        NewTensor::new(
            &format!("{group}.gate_up_proj.tensor_scales"),
            Dtype::F32,
            vec![experts],
        ),
        NewTensor::new(
            &format!("{group}.down_proj"),
            Dtype::U8,
            vec![experts, HIDDEN, INNER / CODES_PER_BYTE],
        ),
        NewTensor::new(
            &format!("{group}.down_proj.block_scales"),
            Dtype::F8E4M3,
            vec![experts, HIDDEN, INNER / NVFP4_BLOCK],
        ),
        NewTensor::new(
            &format!("{group}.down_proj.tensor_scales"),
            Dtype::F32,
            vec![experts],
        ),
    ];
    let data = [
        vec![0x22; experts * 2 * INNER * HIDDEN / CODES_PER_BYTE],
        scale_codes.repeat(experts),
        ones.clone(),
        vec![0x22; experts * HIDDEN * INNER / CODES_PER_BYTE],
        vec![0x38; experts * HIDDEN * INNER / NVFP4_BLOCK],
        ones,
    ]
    .concat();
    let (weights, dir) = write_folder("local-llm-gpu-fp8", "{}", &named, data);
    let gpu = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
    let router: Vec<f32> = (0..experts)
        .map(|number| (experts - number) as f32)
        .collect();
    let x = vec![1.0f32; HIDDEN];
    let mut work = gpu
        .expert_work(INNER, HIDDEN)
        .expect("allocate the expert buffers");
    let (act, _, _) = run_experts(&gpu, &mut work, &group, &router, &x);
    let scale =
        |row: usize, block: usize| from_fp8(scale_codes[row * (HIDDEN / NVFP4_BLOCK) + block]);
    let want_act: Vec<f32> = (0..INNER)
        .map(|row| {
            let gate: f32 = (0..HIDDEN)
                .map(|col| from_fp4(2) * scale(row, col / NVFP4_BLOCK))
                .sum();
            let up: f32 = (0..HIDDEN)
                .map(|col| from_fp4(2) * scale(INNER + row, col / NVFP4_BLOCK))
                .sum();
            silu(gate) * up
        })
        .collect();
    for got in act[..CHOSEN_EXPERTS * INNER].chunks(INNER) {
        for (want, value) in want_act.iter().zip(got) {
            check("act", &[*want], &[*value]).expect("every positive FP8 code gives its own scale");
        }
    }
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn moe_combine_adds_the_experts_in_order_then_the_shared() {
    let gpu = Gpu::start().expect("start the GPU");
    let mut work = gpu.expert_work(1, 1).expect("allocate the expert buffers");
    let mut out = vec![0.0f32; MOST_DISTINCT];
    out[0] = 1e8;
    out[1] = -1e8;
    out[2] = 1.0;
    let mut factors = vec![0.0f32; FACTORS];
    factors[FACTOR_WEIGHT..FACTOR_WEIGHT + 3].fill(1.0);
    work.out
        .copy_from_host(&gpu.stream, &out)
        .expect("upload the outputs");
    work.factors
        .copy_from_host(&gpu.stream, &factors)
        .expect("upload the weights");
    let shared = DeviceBuffer::from_host(&gpu.stream, &[2.0f32]).expect("upload the shared expert");
    let gate_logit =
        DeviceBuffer::from_host(&gpu.stream, &[0.0f32]).expect("upload the gate logit");
    let mut block = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("allocate the block");
    gpu.combine_experts(&work, &shared, &gate_logit, &mut block);
    let got = block.to_host_vec(&gpu.stream).expect("copy the block back");
    check("moe_combine", &[2.0], &got)
        .expect("the experts add up in order, then the shared expert");
}

#[test]
fn hyper_mix_sum_adds_the_streams_in_order() {
    let gpu = Gpu::start().expect("start the GPU");
    let up = [0.0; STREAMS * QUANT_BLOCK];
    let normed = [1e8, -1e8, 1.0, 0.0].map(|value| [value; QUANT_BLOCK]);
    let got = mix_sum_on_the_gpu(&gpu, &up, normed.as_flattened(), 1);
    check("hyper_mix_sum", &[0.125; QUANT_BLOCK], &got).expect("the streams add up in order");
}

const STREAMS: usize = 4;
const COLUMNS: usize = 3;

fn wave(len: usize, phase: usize) -> Vec<f32> {
    (0..len).map(|index| fraction(index + phase)).collect()
}

fn columns_of(values: &[f32]) -> Vec<&[f32]> {
    values.chunks(values.len() / COLUMNS).collect()
}

fn assert_quantized(
    gpu: &Gpu,
    values: &DeviceBuffer<f32>,
    quantized: &mut super::dense::Quantized,
) {
    let got = quantized
        .words_mut()
        .to_host_vec(&gpu.stream)
        .expect("copy the quantized words back");
    let mut again = gpu.quantized(values.len());
    gpu.quantize(values, &mut again);
    let want = again
        .words_mut()
        .to_host_vec(&gpu.stream)
        .expect("copy the quantized words back");
    assert_eq!(got, want, "the kernel quantizes as quantize does");
}

fn mix_sum_on_the_gpu(gpu: &Gpu, up: &[f32], normed: &[f32], columns: u32) -> Vec<f32> {
    let up_dev = DeviceBuffer::from_host(&gpu.stream, up).expect("upload up");
    let normed_dev = DeviceBuffer::from_host(&gpu.stream, normed).expect("upload normed");
    let mixed_len = up.len() / STREAMS;
    let mut mixed = DeviceBuffer::<f32>::zeroed(&gpu.stream, mixed_len).expect("allocate mixed");
    let mut quantized = gpu.quantized(mixed_len);
    unsafe {
        gpu.module.hyper_mix_sum(
            &gpu.stream,
            LaunchConfig::for_num_elems((mixed_len / FLOATS_PER_QUAD) as u32),
            &up_dev,
            &normed_dev,
            STREAMS as f32,
            columns,
            &mut mixed,
            quantized.words_mut(),
        )
    }
    .expect("launch hyper_mix_sum");
    assert_quantized(gpu, &mixed, &mut quantized);
    mixed.to_host_vec(&gpu.stream).expect("copy mixed back")
}

fn check_hyper_mix_sum(gpu: &Gpu, hidden: usize) {
    let up = wave(COLUMNS * STREAMS * hidden, 0);
    let normed = wave(COLUMNS * STREAMS * hidden, 5);
    let joined = mix_sum_on_the_gpu(gpu, &up, &normed, COLUMNS as u32);
    let mut per_column = Vec::new();
    for (up_column, normed_column) in columns_of(&up).into_iter().zip(columns_of(&normed)) {
        per_column.extend(mix_sum_on_the_gpu(gpu, up_column, normed_column, 1));
    }
    assert_eq!(bits_of(&joined), bits_of(&per_column), "hidden {hidden}");
}

fn inject_on_the_gpu(
    gpu: &Gpu,
    x: &[f32],
    block: &[f32],
    logits: &[f32],
    columns: u32,
) -> Vec<f32> {
    let x_dev = DeviceBuffer::from_host(&gpu.stream, x).expect("upload x");
    let block_dev = DeviceBuffer::from_host(&gpu.stream, block).expect("upload block");
    let logits_dev = DeviceBuffer::from_host(&gpu.stream, logits).expect("upload logits");
    let out_len = x.len();
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, out_len).expect("allocate out");
    unsafe {
        gpu.module.hyper_inject(
            &gpu.stream,
            LaunchConfig::for_num_elems(out_len as u32),
            &x_dev,
            &block_dev,
            &logits_dev,
            STREAMS as f32,
            columns,
            &mut out,
        )
    }
    .expect("launch hyper_inject");
    out.to_host_vec(&gpu.stream).expect("copy out back")
}

fn check_hyper_inject(gpu: &Gpu, hidden: usize) {
    let x = wave(COLUMNS * STREAMS * hidden, 0);
    let block = wave(COLUMNS * hidden, 3);
    let logits = wave(COLUMNS * STREAMS, 9);
    let joined = inject_on_the_gpu(gpu, &x, &block, &logits, COLUMNS as u32);
    let mut per_column = Vec::new();
    let parts = columns_of(&x)
        .into_iter()
        .zip(columns_of(&block))
        .zip(columns_of(&logits));
    for ((x_column, block_column), logits_column) in parts {
        per_column.extend(inject_on_the_gpu(
            gpu,
            x_column,
            block_column,
            logits_column,
            1,
        ));
    }
    assert_eq!(bits_of(&joined), bits_of(&per_column), "hidden {hidden}");
}

fn ple_on_the_gpu(gpu: &Gpu, key: &[f32], query: &[f32], value: &[f32], columns: u32) -> Vec<f32> {
    let key_dev = DeviceBuffer::from_host(&gpu.stream, key).expect("upload key");
    let query_dev = DeviceBuffer::from_host(&gpu.stream, query).expect("upload query");
    let value_dev = DeviceBuffer::from_host(&gpu.stream, value).expect("upload value");
    let out_len = key.len();
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, out_len).expect("allocate out");
    unsafe {
        gpu.module.ple_gated_value(
            &gpu.stream,
            LaunchConfig::for_num_elems(out_len as u32),
            &key_dev,
            &query_dev,
            &value_dev,
            columns,
            &mut out,
        )
    }
    .expect("launch ple_gated_value");
    out.to_host_vec(&gpu.stream).expect("copy out back")
}

fn check_ple_gated_value(gpu: &Gpu, hidden: usize) {
    let key = wave(COLUMNS * STREAMS * hidden, 0);
    let query = wave(COLUMNS * STREAMS * hidden, 7);
    let value = wave(COLUMNS * hidden, 4);
    let joined = ple_on_the_gpu(gpu, &key, &query, &value, COLUMNS as u32);
    let mut per_column = Vec::new();
    let parts = columns_of(&key)
        .into_iter()
        .zip(columns_of(&query))
        .zip(columns_of(&value));
    for ((key_column, query_column), value_column) in parts {
        per_column.extend(ple_on_the_gpu(
            gpu,
            key_column,
            query_column,
            value_column,
            1,
        ));
    }
    assert_eq!(bits_of(&joined), bits_of(&per_column), "hidden {hidden}");
}

#[test]
fn the_column_kernels_give_the_bits_of_one_launch_a_column() {
    let gpu = Gpu::start().expect("start the GPU");
    for hidden in [64, 2048] {
        check_hyper_mix_sum(&gpu, hidden);
        check_hyper_inject(&gpu, hidden);
        check_ple_gated_value(&gpu, hidden);
    }
}

#[test]
fn a_view_is_a_window_on_its_buffer() {
    let gpu = Gpu::start().expect("start the GPU");
    let values: Vec<f32> = (0..32).map(|index| index as f32).collect();
    let buffer = DeviceBuffer::from_host(&gpu.stream, &values).expect("upload the buffer");
    let mut window = gpu.view_of(&buffer, 8, 8);
    let read = window.to_host_vec(&gpu.stream).expect("read the window");
    assert_eq!(read, values[8..16].to_vec());
    let ones = DeviceBuffer::from_host(&gpu.stream, &[1.0f32; 8]).expect("upload the ones");
    unsafe {
        gpu.module.add(
            &gpu.stream,
            LaunchConfig::for_num_elems(8),
            &ones,
            &ones,
            &mut window,
        )
    }
    .expect("launch add");
    drop(window);
    let mut want = values.clone();
    for value in &mut want[8..16] {
        *value = 2.0;
    }
    let after = buffer.to_host_vec(&gpu.stream).expect("read the buffer");
    assert_eq!(after, want);
}

#[test]
#[should_panic(expected = "the view 30+4 passes the buffer of 32")]
fn a_view_past_its_buffer_panics() {
    let gpu = Gpu::start().expect("start the GPU");
    let buffer = DeviceBuffer::<f32>::zeroed(&gpu.stream, 32).expect("allocate the buffer");
    gpu.view_of(&buffer, 30, 4);
}

#[test]
fn scaled_silu_matches_the_cpu_silu() {
    let values: Vec<f32> = (0..8)
        .map(|index| -30.0 + index as f32 * 60.0 / 7.0)
        .collect();
    let want: Vec<f32> = values.iter().map(|value| silu(*value)).collect();
    let gpu = Gpu::start().expect("start the GPU");
    let x = DeviceBuffer::from_host(&gpu.stream, &values).expect("upload x");
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, values.len()).expect("allocate out");
    unsafe {
        gpu.module.scaled_silu(
            &gpu.stream,
            LaunchConfig::for_num_elems(values.len() as u32),
            &x,
            1.0,
            &mut out,
        )
    }
    .expect("launch scaled_silu");
    let got = out.to_host_vec(&gpu.stream).expect("copy out back");
    check("scaled_silu", &want, &got).expect("the GPU matches the CPU");
}

#[test]
fn conv_silu_reads_the_dilated_history_as_the_cpu_does() {
    const CHANNELS: usize = 2;
    const SIZE: usize = 4;
    const DILATION: usize = 3;
    const STEPS: usize = 12;
    const LEN: usize = (SIZE - 1) * DILATION;
    let taps: Vec<f32> = (0..CHANNELS * SIZE).map(fraction).collect();
    let inputs: Vec<f32> = (0..STEPS * CHANNELS)
        .map(|index| fraction(index + 100))
        .collect();
    let padded: Vec<Vec<f32>> = (0..CHANNELS)
        .map(|channel| {
            let mut column = vec![0.0; LEN];
            column.extend((0..STEPS).map(|step| inputs[step * CHANNELS + channel]));
            column
        })
        .collect();
    let mut want = Vec::new();
    for step in 0..STEPS {
        for channel in 0..CHANNELS {
            let sum: f32 = (0..SIZE)
                .map(|tap| taps[channel * SIZE + tap] * padded[channel][step + tap * DILATION])
                .sum();
            want.push(silu(sum));
        }
    }
    let gpu = Gpu::start().expect("start the GPU");
    let taps_dev = DeviceBuffer::from_host(&gpu.stream, &taps).expect("upload the taps");
    let mut history =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, CHANNELS * LEN).expect("allocate the history");
    let mut next = DeviceBuffer::<f32>::zeroed(&gpu.stream, CHANNELS * LEN)
        .expect("allocate the next history");
    let mut got = Vec::new();
    for step in 0..STEPS {
        let x =
            DeviceBuffer::from_host(&gpu.stream, &inputs[step * CHANNELS..(step + 1) * CHANNELS])
                .expect("upload x");
        let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, CHANNELS).expect("allocate out");
        unsafe {
            gpu.module.conv_silu(
                &gpu.stream,
                LaunchConfig::for_num_elems(CHANNELS as u32),
                &x,
                &taps_dev,
                SIZE as u32,
                DILATION as u32,
                &history,
                &mut out,
            )
        }
        .expect("launch conv_silu");
        unsafe {
            gpu.module.shift_history(
                &gpu.stream,
                LaunchConfig::for_num_elems((CHANNELS * LEN) as u32),
                &x,
                &history,
                &mut next,
            )
        }
        .expect("launch shift_history");
        std::mem::swap(&mut history, &mut next);
        got.extend(out.to_host_vec(&gpu.stream).expect("copy out back"));
    }
    check("conv_silu", &want, &got).expect("the GPU matches the closed form");
}

#[test]
fn a_tiny_gate_is_floored_before_its_root() {
    let gpu = Gpu::start().expect("start the GPU");
    let key = DeviceBuffer::from_host(&gpu.stream, &[1e-9f32]).expect("upload the key");
    let query = DeviceBuffer::from_host(&gpu.stream, &[1.0f32]).expect("upload the query");
    let value = DeviceBuffer::from_host(&gpu.stream, &[1.0f32]).expect("upload the value");
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("allocate out");
    unsafe {
        gpu.module.ple_gated_value(
            &gpu.stream,
            LaunchConfig::for_num_elems(1),
            &key,
            &query,
            &value,
            1,
            &mut out,
        )
    }
    .expect("launch ple_gated_value");
    let got = out.to_host_vec(&gpu.stream).expect("copy out back");
    assert!(
        (got[0] - 0.50025).abs() < 1e-6,
        "the gate 1e-9 is floored to 1e-6, its root 1e-3, sigmoid of that 0.50025, got {}",
        got[0]
    );
}

#[test]
fn attention_takes_the_largest_score_out_before_the_exponent() {
    let gpu = Gpu::start().expect("start the GPU");
    let query = DeviceBuffer::from_host(&gpu.stream, &[100.0f32]).expect("upload the query");
    let keys = DeviceBuffer::from_host(&gpu.stream, &[100.0f32, 0.0]).expect("upload the keys");
    let values = DeviceBuffer::from_host(&gpu.stream, &[1.0f32, 0.0]).expect("upload the values");
    let position = DeviceBuffer::from_host(&gpu.stream, &[1u32]).expect("upload the position");
    let mut core = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("allocate the core");
    unsafe {
        gpu.module.attend(
            &gpu.stream,
            launch_blocks(1, 1),
            &query,
            &keys,
            &values,
            1,
            1,
            &position,
            &mut core,
        )
    }
    .expect("launch attend");
    let got = core.to_host_vec(&gpu.stream).expect("copy the core back");
    assert!(
        (got[0] - 1.0).abs() < 1e-6,
        "the score 10000 is taken out first, so the first key takes all the weight: 1, got {}",
        got[0]
    );
}

fn one_delta_step(key: f32, a_value: f32, memory_value: f32) -> f32 {
    let gpu = Gpu::start().expect("start the GPU");
    let mixed = DeviceBuffer::from_host(&gpu.stream, &[1.0f32, key, 0.0]).expect("upload mixed");
    let b = DeviceBuffer::from_host(&gpu.stream, &[0.0f32]).expect("upload b");
    let a = DeviceBuffer::from_host(&gpu.stream, &[a_value]).expect("upload a");
    let a_log = DeviceBuffer::from_host(&gpu.stream, &[0.01f32.ln()]).expect("upload A_log");
    let dt_bias = DeviceBuffer::from_host(&gpu.stream, &[0.0f32]).expect("upload dt_bias");
    let mut memory = DeviceBuffer::from_host(&gpu.stream, &[memory_value]).expect("upload memory");
    let mut core = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("allocate core");
    unsafe {
        gpu.module.delta_net_step(
            &gpu.stream,
            launch_blocks(1, BLOCK_THREADS),
            &mixed,
            &b,
            &a,
            &a_log,
            &dt_bias,
            &mut memory,
            &mut core,
        )
    }
    .expect("launch delta_net_step");
    core.to_host_vec(&gpu.stream).expect("copy core back")[0]
}

#[test]
fn delta_net_step_takes_the_large_branch_of_softplus() {
    let got = one_delta_step(1.0, 100.0, 1.0);
    check("delta_net_step", &[0.18394], &[got])
        .expect("above 20 the softplus is its input, so the decay is exp(-1)");
}

#[test]
fn delta_net_step_floors_a_tiny_key_before_its_root() {
    let got = one_delta_step(1e-4, 0.0, 1.0);
    check("delta_net_step", &[0.98818], &[got])
        .expect("the key 1e-4 is floored by 1e-6 before its root");
}

#[test]
fn rms_norm_groups_matches_the_cpu_for_groups_of_8192_and_2048() {
    let gpu = Gpu::start().expect("start the GPU");
    let weight: Vec<f32> = (0..2048).map(fraction).collect();
    let weight_dev = DeviceBuffer::from_host(&gpu.stream, &weight).expect("upload the weight");
    for (group, groups) in [(8192, 2), (2048, 1)] {
        let x: Vec<f32> = (0..group * groups)
            .map(|index| fraction(index + 7))
            .collect();
        let want = rms_norm(&x, &weight.repeat(x.len() / weight.len()), group, 1e-6);
        let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
        let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate out");
        unsafe {
            gpu.module.rms_norm_groups(
                &gpu.stream,
                launch_blocks(groups, BLOCK_THREADS),
                &x_dev,
                &weight_dev,
                group as u32,
                1e-6,
                &mut out,
            )
        }
        .expect("launch rms_norm_groups");
        let got = out.to_host_vec(&gpu.stream).expect("copy out back");
        check(&format!("rms_norm_groups of {group}"), &want, &got)
            .expect("the GPU matches the CPU");
    }
}

fn rms_on_the_gpu(gpu: &Gpu, x: &[f32], weight: &DeviceBuffer<f32>, hidden: usize) -> Vec<f32> {
    let x_dev = DeviceBuffer::from_host(&gpu.stream, x).expect("upload x");
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate out");
    unsafe {
        gpu.module.rms_norm_groups(
            &gpu.stream,
            launch_blocks(x.len() / hidden, BLOCK_THREADS),
            &x_dev,
            weight,
            hidden as u32,
            1e-6,
            &mut out,
        )
    }
    .expect("launch rms_norm_groups");
    out.to_host_vec(&gpu.stream).expect("copy out back")
}

fn inject_norm_on_the_gpu(
    gpu: &Gpu,
    x: &[f32],
    block: &[f32],
    logits: &[f32],
    weight: &DeviceBuffer<f32>,
) -> (Vec<f32>, Vec<f32>) {
    let x_dev = DeviceBuffer::from_host(&gpu.stream, x).expect("upload x");
    let block_dev = DeviceBuffer::from_host(&gpu.stream, block).expect("upload block");
    let logits_dev = DeviceBuffer::from_host(&gpu.stream, logits).expect("upload logits");
    let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate out");
    let mut normed = DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate normed");
    let mut quantized = gpu.quantized(x.len());
    unsafe {
        gpu.module.hyper_inject_norm(
            &gpu.stream,
            launch_blocks(logits.len(), BLOCK_THREADS),
            &x_dev,
            &block_dev,
            &logits_dev,
            weight,
            1e-6,
            &mut out,
            &mut normed,
            quantized.words_mut(),
        )
    }
    .expect("launch hyper_inject_norm");
    assert_quantized(gpu, &normed, &mut quantized);
    (
        out.to_host_vec(&gpu.stream).expect("copy out back"),
        normed.to_host_vec(&gpu.stream).expect("copy normed back"),
    )
}

#[test]
fn hyper_inject_norm_gives_the_bits_of_inject_then_rms_norm() {
    const HIDDEN: usize = 2048;
    let gpu = Gpu::start().expect("start the GPU");
    let weight_values = wave(HIDDEN, 5);
    let weight = DeviceBuffer::from_host(&gpu.stream, &weight_values).expect("upload weight");
    for columns in [1, ROUND_WIDTH] {
        let x = wave(columns * STREAMS * HIDDEN, 0);
        let block = wave(columns * HIDDEN, 3);
        let logits = wave(columns * STREAMS, 9);
        let injected = inject_on_the_gpu(&gpu, &x, &block, &logits, columns as u32);
        let want = rms_on_the_gpu(&gpu, &injected, &weight, HIDDEN);
        let (streams, normed) = inject_norm_on_the_gpu(&gpu, &x, &block, &logits, &weight);
        assert_eq!(
            bits_of(&streams),
            bits_of(&injected),
            "streams, {columns} columns"
        );
        assert_eq!(
            bits_of(&normed),
            bits_of(&want),
            "normed, {columns} columns"
        );
    }
}

#[test]
fn attend_over_700_positions_matches_the_cpu() {
    const HEAD_DIM: usize = 256;
    const QUERY_HEADS: usize = 4;
    const HEADS_PER_KEY: usize = 2;
    const KV_WIDTH: usize = QUERY_HEADS / HEADS_PER_KEY * HEAD_DIM;
    const POSITIONS: usize = 700;
    let query: Vec<f32> = (0..QUERY_HEADS * HEAD_DIM).map(fraction).collect();
    let keys: Vec<f32> = (0..POSITIONS * KV_WIDTH)
        .map(|index| fraction(index + 3))
        .collect();
    let values: Vec<f32> = (0..POSITIONS * KV_WIDTH)
        .map(|index| fraction(index + 5))
        .collect();
    let mut want = Vec::new();
    for head in 0..QUERY_HEADS {
        let kv_first = head / HEADS_PER_KEY * HEAD_DIM;
        let scores: Vec<f32> = (0..POSITIONS)
            .map(|position| {
                let key_first = position * KV_WIDTH + kv_first;
                let dot: f32 = (0..HEAD_DIM)
                    .map(|d| query[head * HEAD_DIM + d] * keys[key_first + d])
                    .sum();
                dot / (HEAD_DIM as f32).sqrt()
            })
            .collect();
        let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| (score - largest).exp()).collect();
        let total: f32 = weights.iter().sum();
        for d in 0..HEAD_DIM {
            let sum: f32 = (0..POSITIONS)
                .map(|position| weights[position] * values[position * KV_WIDTH + kv_first + d])
                .sum();
            want.push(sum / total);
        }
    }
    let gpu = Gpu::start().expect("start the GPU");
    let query_dev = DeviceBuffer::from_host(&gpu.stream, &query).expect("upload the query");
    let keys_dev = DeviceBuffer::from_host(&gpu.stream, &keys).expect("upload the keys");
    let values_dev = DeviceBuffer::from_host(&gpu.stream, &values).expect("upload the values");
    let position = DeviceBuffer::from_host(&gpu.stream, &[(POSITIONS - 1) as u32])
        .expect("upload the position");
    let mut core = DeviceBuffer::<f32>::zeroed(&gpu.stream, QUERY_HEADS * HEAD_DIM)
        .expect("allocate the core");
    unsafe {
        gpu.module.attend(
            &gpu.stream,
            launch_blocks(QUERY_HEADS, HEAD_DIM),
            &query_dev,
            &keys_dev,
            &values_dev,
            HEAD_DIM as u32,
            KV_WIDTH as u32,
            &position,
            &mut core,
        )
    }
    .expect("launch attend");
    let got = core.to_host_vec(&gpu.stream).expect("copy the core back");
    check("attend", &want, &got).expect("the GPU matches the reference");
}

#[test]
fn rotary_and_attend_by_columns_give_the_bits_of_one_column_at_a_time() {
    const HEAD_DIM: usize = 8;
    const HEADS: usize = 4;
    const KV_WIDTH: usize = 2 * HEAD_DIM;
    const QUERY_WIDTH: usize = HEADS * HEAD_DIM;
    const CONTEXT: usize = 140;
    let gpu = Gpu::start().expect("start the GPU");
    let up = |values: &[f32]| DeviceBuffer::from_host(&gpu.stream, values).expect("upload");
    let blank = |len: usize| DeviceBuffer::<f32>::zeroed(&gpu.stream, len).expect("allocate");
    let inv_freq = up(&[fraction(11), fraction(12)]);
    for columns in [1usize, 2, 5, 8] {
        for first in [0usize, 130] {
            let queries: Vec<f32> = (0..columns * QUERY_WIDTH)
                .map(|i| fraction(i + 1))
                .collect();
            let keys: Vec<f32> = (0..columns * KV_WIDTH).map(|i| fraction(i + 2)).collect();
            let values: Vec<f32> = (0..columns * KV_WIDTH).map(|i| fraction(i + 3)).collect();
            let cache: Vec<f32> = (0..CONTEXT * KV_WIDTH).map(|i| fraction(i + 4)).collect();
            let positions: Vec<u32> = (0..columns).map(|c| (first + c) as u32).collect();
            let mut old_keys = up(&cache);
            let mut old_values = up(&cache);
            let (mut want_query, mut want_key, mut want_core) =
                (Vec::new(), Vec::new(), Vec::new());
            for column in 0..columns {
                let position = DeviceBuffer::from_host(&gpu.stream, &positions[column..column + 1])
                    .expect("upload a position");
                let query_in = up(&queries[column * QUERY_WIDTH..(column + 1) * QUERY_WIDTH]);
                let key_in = up(&keys[column * KV_WIDTH..(column + 1) * KV_WIDTH]);
                let value_in = up(&values[column * KV_WIDTH..(column + 1) * KV_WIDTH]);
                let mut query = blank(QUERY_WIDTH);
                let mut key = blank(KV_WIDTH);
                let mut core = blank(QUERY_WIDTH);
                unsafe {
                    gpu.module.rotary(
                        &gpu.stream,
                        LaunchConfig::for_num_elems(QUERY_WIDTH as u32),
                        &query_in,
                        &inv_freq,
                        &position,
                        HEAD_DIM as u32,
                        &mut query,
                    )
                }
                .expect("launch rotary");
                unsafe {
                    gpu.module.rotary(
                        &gpu.stream,
                        LaunchConfig::for_num_elems(KV_WIDTH as u32),
                        &key_in,
                        &inv_freq,
                        &position,
                        HEAD_DIM as u32,
                        &mut key,
                    )
                }
                .expect("launch rotary");
                unsafe {
                    gpu.module.kv_append(
                        &gpu.stream,
                        LaunchConfig::for_num_elems(KV_WIDTH as u32),
                        &key,
                        &position,
                        &mut old_keys,
                    )
                }
                .expect("launch kv_append");
                unsafe {
                    gpu.module.kv_append(
                        &gpu.stream,
                        LaunchConfig::for_num_elems(KV_WIDTH as u32),
                        &value_in,
                        &position,
                        &mut old_values,
                    )
                }
                .expect("launch kv_append");
                unsafe {
                    gpu.module.attend(
                        &gpu.stream,
                        launch_blocks(HEADS, HEAD_DIM),
                        &query,
                        &old_keys,
                        &old_values,
                        HEAD_DIM as u32,
                        KV_WIDTH as u32,
                        &position,
                        &mut core,
                    )
                }
                .expect("launch attend");
                want_query.extend(query.to_host_vec(&gpu.stream).expect("copy back"));
                want_key.extend(key.to_host_vec(&gpu.stream).expect("copy back"));
                want_core.extend(core.to_host_vec(&gpu.stream).expect("copy back"));
            }
            let positions_dev =
                DeviceBuffer::from_host(&gpu.stream, &positions).expect("upload the positions");
            let mut new_keys = up(&cache);
            let mut new_values = up(&cache);
            let query_in = up(&queries);
            let key_in = up(&keys);
            let value_in = up(&values);
            let mut query = blank(columns * QUERY_WIDTH);
            let mut key = blank(columns * KV_WIDTH);
            let mut core = blank(columns * QUERY_WIDTH);
            unsafe {
                gpu.module.rotary_columns(
                    &gpu.stream,
                    LaunchConfig::for_num_elems((columns * QUERY_WIDTH) as u32),
                    &query_in,
                    &inv_freq,
                    &positions_dev,
                    HEAD_DIM as u32,
                    &mut query,
                )
            }
            .expect("launch rotary_columns");
            unsafe {
                gpu.module.rotary_columns(
                    &gpu.stream,
                    LaunchConfig::for_num_elems((columns * KV_WIDTH) as u32),
                    &key_in,
                    &inv_freq,
                    &positions_dev,
                    HEAD_DIM as u32,
                    &mut key,
                )
            }
            .expect("launch rotary_columns");
            unsafe {
                gpu.module.kv_append_columns(
                    &gpu.stream,
                    LaunchConfig::for_num_elems((columns * KV_WIDTH) as u32),
                    &key,
                    &positions_dev,
                    &mut new_keys,
                )
            }
            .expect("launch kv_append_columns");
            unsafe {
                gpu.module.kv_append_columns(
                    &gpu.stream,
                    LaunchConfig::for_num_elems((columns * KV_WIDTH) as u32),
                    &value_in,
                    &positions_dev,
                    &mut new_values,
                )
            }
            .expect("launch kv_append_columns");
            unsafe {
                gpu.module.attend_columns(
                    &gpu.stream,
                    launch_blocks(columns * HEADS, HEAD_DIM),
                    &query,
                    &new_keys,
                    &new_values,
                    HEAD_DIM as u32,
                    KV_WIDTH as u32,
                    &positions_dev,
                    &mut core,
                )
            }
            .expect("launch attend_columns");
            let label = format!("{columns} columns from position {first}");
            let got_query = query.to_host_vec(&gpu.stream).expect("copy back");
            assert_eq!(
                bits_of(&got_query),
                bits_of(&want_query),
                "the query, {label}"
            );
            let got_key = key.to_host_vec(&gpu.stream).expect("copy back");
            assert_eq!(bits_of(&got_key), bits_of(&want_key), "the key, {label}");
            let got_core = core.to_host_vec(&gpu.stream).expect("copy back");
            assert_eq!(bits_of(&got_core), bits_of(&want_core), "the core, {label}");
            let got_keys = new_keys.to_host_vec(&gpu.stream).expect("copy back");
            let want_keys = old_keys.to_host_vec(&gpu.stream).expect("copy back");
            assert_eq!(bits_of(&got_keys), bits_of(&want_keys), "the keys, {label}");
            let got_values = new_values.to_host_vec(&gpu.stream).expect("copy back");
            let want_values = old_values.to_host_vec(&gpu.stream).expect("copy back");
            assert_eq!(
                bits_of(&got_values),
                bits_of(&want_values),
                "the values, {label}"
            );
        }
    }
}

#[test]
fn kv_append_writes_its_row_at_the_position_and_nothing_past_the_cache() {
    const ROW: usize = 5;
    const CACHE_ROWS: usize = 3;
    let gpu = Gpu::start().expect("start the GPU");
    let row = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let rows = [
        (0u32, [row.to_vec(), vec![0.0; 2 * ROW]].concat()),
        (2u32, [vec![0.0; 2 * ROW], row.to_vec()].concat()),
        (3u32, vec![0.0; CACHE_ROWS * ROW]),
    ];
    for (at_position, want) in rows {
        let src = DeviceBuffer::from_host(&gpu.stream, &row).expect("upload the row");
        let position =
            DeviceBuffer::from_host(&gpu.stream, &[at_position]).expect("upload the position");
        let mut cache =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, CACHE_ROWS * ROW).expect("allocate the cache");
        unsafe {
            gpu.module.kv_append(
                &gpu.stream,
                LaunchConfig::for_num_elems(ROW as u32),
                &src,
                &position,
                &mut cache,
            )
        }
        .expect("launch kv_append");
        let got = cache.to_host_vec(&gpu.stream).expect("copy the cache back");
        assert_eq!(got, want, "kv_append at position {at_position}");
    }
}

const DELTA_KEY_HEADS: usize = 16;
const DELTA_VALUE_HEADS: usize = 32;
const DELTA_DIM: usize = 128;
const DELTA_STEPS: usize = 4;

struct DeltaInputs {
    mixed: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

fn unit_length(values: &[f32]) -> Vec<f32> {
    let square_sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (square_sum + 1e-6).sqrt();
    values.iter().map(|value| value * scale).collect()
}

fn softplus_by_hand(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn delta_net_by_hand(inputs: &DeltaInputs, memory: &mut [f32]) -> Vec<f32> {
    const KEY_SIZE: usize = DELTA_KEY_HEADS * DELTA_DIM;
    let root = (DELTA_DIM as f32).sqrt();
    let mut core = Vec::new();
    for head in 0..DELTA_VALUE_HEADS {
        let key_head = head / (DELTA_VALUE_HEADS / DELTA_KEY_HEADS);
        let query_first = key_head * DELTA_DIM;
        let key_first = KEY_SIZE + query_first;
        let query: Vec<f32> = unit_length(&inputs.mixed[query_first..][..DELTA_DIM])
            .iter()
            .map(|value| value / root)
            .collect();
        let key = unit_length(&inputs.mixed[key_first..][..DELTA_DIM]);
        let value = &inputs.mixed[2 * KEY_SIZE + head * DELTA_DIM..][..DELTA_DIM];
        let beta = sigmoid(inputs.b[head]);
        let decay_log =
            -inputs.a_log[head].exp() * softplus_by_hand(inputs.a[head] + inputs.dt_bias[head]);
        let decay = decay_log.exp();
        let cells = &mut memory[head * DELTA_DIM * DELTA_DIM..][..DELTA_DIM * DELTA_DIM];
        for cell in cells.iter_mut() {
            *cell *= decay;
        }
        let mut remembered = vec![0.0f32; DELTA_DIM];
        for (row, key_value) in cells.chunks(DELTA_DIM).zip(&key) {
            for (total, cell) in remembered.iter_mut().zip(row) {
                *total += key_value * cell;
            }
        }
        let delta: Vec<f32> = value
            .iter()
            .zip(&remembered)
            .map(|(target, old)| (target - old) * beta)
            .collect();
        for (row, key_value) in cells.chunks_mut(DELTA_DIM).zip(&key) {
            for (cell, change) in row.iter_mut().zip(&delta) {
                *cell += key_value * change;
            }
        }
        let mut out = vec![0.0f32; DELTA_DIM];
        for (row, query_value) in cells.chunks(DELTA_DIM).zip(&query) {
            for (total, cell) in out.iter_mut().zip(row) {
                *total += query_value * cell;
            }
        }
        core.extend(out);
    }
    core
}

#[test]
fn delta_net_step_with_the_real_head_size_matches_the_cpu() {
    let one_slice = DELTA_VALUE_HEADS;
    let four_slices = DELTA_VALUE_HEADS * DELTA_SLICES;
    let one_block_past_the_heads = four_slices + 1;
    for blocks in [one_slice, four_slices, one_block_past_the_heads] {
        check_delta_net_steps_on(blocks);
    }
}

fn check_delta_net_steps_on(blocks: usize) {
    let gpu = Gpu::start().expect("start the GPU");
    let mut memory = vec![0.0f32; DELTA_VALUE_HEADS * DELTA_DIM * DELTA_DIM];
    let mut memory_dev =
        DeviceBuffer::<f32>::zeroed(&gpu.stream, memory.len()).expect("allocate the memory");
    let mut want = Vec::new();
    let mut got = Vec::new();
    for step in 0..DELTA_STEPS {
        let inputs = DeltaInputs {
            mixed: (0..2 * DELTA_KEY_HEADS * DELTA_DIM + DELTA_VALUE_HEADS * DELTA_DIM)
                .map(|index| fraction(index + 97 * step))
                .collect(),
            b: (0..DELTA_VALUE_HEADS)
                .map(|head| fraction(head + 31 * step))
                .collect(),
            a: (0..DELTA_VALUE_HEADS)
                .map(|head| fraction(head + 53 * step + 5))
                .collect(),
            a_log: (0..DELTA_VALUE_HEADS)
                .map(|head| fraction(head + 11))
                .collect(),
            dt_bias: (0..DELTA_VALUE_HEADS)
                .map(|head| fraction(head + 13))
                .collect(),
        };
        want.extend(delta_net_by_hand(&inputs, &mut memory));
        let mixed = DeviceBuffer::from_host(&gpu.stream, &inputs.mixed).expect("upload mixed");
        let b = DeviceBuffer::from_host(&gpu.stream, &inputs.b).expect("upload b");
        let a = DeviceBuffer::from_host(&gpu.stream, &inputs.a).expect("upload a");
        let a_log = DeviceBuffer::from_host(&gpu.stream, &inputs.a_log).expect("upload A_log");
        let dt_bias =
            DeviceBuffer::from_host(&gpu.stream, &inputs.dt_bias).expect("upload dt_bias");
        let mut core = DeviceBuffer::<f32>::zeroed(&gpu.stream, DELTA_VALUE_HEADS * DELTA_DIM)
            .expect("allocate core");
        unsafe {
            gpu.module.delta_net_step(
                &gpu.stream,
                launch_blocks(blocks, BLOCK_THREADS),
                &mixed,
                &b,
                &a,
                &a_log,
                &dt_bias,
                &mut memory_dev,
                &mut core,
            )
        }
        .expect("launch delta_net_step");
        got.extend(core.to_host_vec(&gpu.stream).expect("copy core back"));
    }
    check(&format!("delta_net_step on {blocks} blocks"), &want, &got)
        .expect("the GPU matches the reference in 4 steps");
}

struct DeltaLayer {
    qkv: Vec<f32>,
    taps: Vec<f32>,
    beta: Vec<f32>,
    decay: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    memory: Vec<f32>,
    history: Vec<f32>,
}

struct Stepped {
    conv: Vec<f32>,
    core: Vec<f32>,
    memory: Vec<Vec<f32>>,
    history: Vec<Vec<f32>>,
}

const DELTA_LAYERS: usize = 2;
const DELTA_KERNEL_TAPS: usize = 4;
const DELTA_CHANNELS: usize = 2 * DELTA_KEY_HEADS * DELTA_DIM + DELTA_VALUE_HEADS * DELTA_DIM;
const DELTA_HISTORY: usize = DELTA_CHANNELS * (DELTA_KERNEL_TAPS - 1);
const DELTA_MEMORY: usize = DELTA_VALUE_HEADS * DELTA_DIM * DELTA_DIM;
const DELTA_CORE: usize = DELTA_VALUE_HEADS * DELTA_DIM;
const DELTA_HEADS_STRIDE: usize = 2 * DELTA_VALUE_HEADS + 2 * CHUNK_COLUMNS * DELTA_VALUE_HEADS;

fn delta_layer(layer: usize, columns: usize) -> DeltaLayer {
    let seed = |offset: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|index| fraction(index + offset + 101 * layer))
            .collect()
    };
    DeltaLayer {
        qkv: seed(1, columns * DELTA_CHANNELS),
        taps: seed(2, DELTA_CHANNELS * DELTA_KERNEL_TAPS),
        beta: seed(3, columns * DELTA_VALUE_HEADS),
        decay: seed(4, columns * DELTA_VALUE_HEADS),
        a_log: seed(5, DELTA_VALUE_HEADS),
        dt_bias: seed(6, DELTA_VALUE_HEADS),
        memory: seed(7, DELTA_MEMORY),
        history: seed(8, DELTA_HISTORY),
    }
}

fn stepped_one_by_one(gpu: &Gpu, layer: &DeltaLayer, columns: usize) -> Stepped {
    let up = |values: &[f32]| DeviceBuffer::from_host(&gpu.stream, values).expect("upload");
    let blank = |len: usize| DeviceBuffer::<f32>::zeroed(&gpu.stream, len).expect("allocate");
    let taps = up(&layer.taps);
    let a_log = up(&layer.a_log);
    let dt_bias = up(&layer.dt_bias);
    let mut memory = up(&layer.memory);
    let mut history = up(&layer.history);
    let mut stepped = Stepped {
        conv: Vec::new(),
        core: Vec::new(),
        memory: Vec::new(),
        history: Vec::new(),
    };
    for column in 0..columns {
        let qkv = up(&layer.qkv[column * DELTA_CHANNELS..][..DELTA_CHANNELS]);
        let beta = up(&layer.beta[column * DELTA_VALUE_HEADS..][..DELTA_VALUE_HEADS]);
        let decay = up(&layer.decay[column * DELTA_VALUE_HEADS..][..DELTA_VALUE_HEADS]);
        let mut conv = blank(DELTA_CHANNELS);
        let mut next = blank(DELTA_HISTORY);
        let mut core = blank(DELTA_CORE);
        unsafe {
            gpu.module.conv_silu(
                &gpu.stream,
                LaunchConfig::for_num_elems(DELTA_CHANNELS as u32),
                &qkv,
                &taps,
                DELTA_KERNEL_TAPS as u32,
                1,
                &history,
                &mut conv,
            )
        }
        .expect("launch conv_silu");
        unsafe {
            gpu.module.shift_history(
                &gpu.stream,
                LaunchConfig::for_num_elems(DELTA_HISTORY as u32),
                &qkv,
                &history,
                &mut next,
            )
        }
        .expect("launch shift_history");
        unsafe {
            gpu.module.delta_net_step(
                &gpu.stream,
                launch_blocks(DELTA_VALUE_HEADS * DELTA_SLICES, BLOCK_THREADS),
                &conv,
                &beta,
                &decay,
                &a_log,
                &dt_bias,
                &mut memory,
                &mut core,
            )
        }
        .expect("launch delta_net_step");
        history = next;
        stepped
            .conv
            .extend(conv.to_host_vec(&gpu.stream).expect("copy conv back"));
        stepped
            .core
            .extend(core.to_host_vec(&gpu.stream).expect("copy core back"));
        stepped
            .memory
            .push(memory.to_host_vec(&gpu.stream).expect("copy memory back"));
        stepped
            .history
            .push(history.to_host_vec(&gpu.stream).expect("copy history back"));
    }
    stepped
}

fn padded(values: &[f32], len: usize) -> Vec<f32> {
    let mut out = values.to_vec();
    out.resize(len, 0.0);
    out
}

fn heads_block(layer: &DeltaLayer) -> Vec<f32> {
    let mut heads = layer.a_log.clone();
    heads.extend(&layer.dt_bias);
    heads.extend(padded(&layer.beta, CHUNK_COLUMNS * DELTA_VALUE_HEADS));
    heads.extend(padded(&layer.decay, CHUNK_COLUMNS * DELTA_VALUE_HEADS));
    heads
}

fn check_delta_columns(gpu: &Gpu, layers: &[DeltaLayer], stepped: &[Stepped], columns: usize) {
    let up = |values: &[f32]| DeviceBuffer::from_host(&gpu.stream, values).expect("upload");
    let blank = |len: usize| DeviceBuffer::<f32>::zeroed(&gpu.stream, len).expect("allocate");
    let start_memory: Vec<f32> = layers.iter().flat_map(|l| l.memory.clone()).collect();
    let start_history: Vec<f32> = layers.iter().flat_map(|l| l.history.clone()).collect();
    let qkv_log: Vec<f32> = layers
        .iter()
        .flat_map(|l| padded(&l.qkv, DELTA_LOG_COLUMNS * DELTA_CHANNELS))
        .collect();
    let heads_log: Vec<f32> = layers.iter().flat_map(heads_block).collect();
    let shape = DeviceBuffer::from_host(
        &gpu.stream,
        &[
            DELTA_VALUE_HEADS as u32,
            DELTA_KEY_HEADS as u32,
            DELTA_DIM as u32,
            DELTA_DIM as u32,
        ],
    )
    .expect("upload the shape");
    let qkv = up(&qkv_log);
    let heads = up(&heads_log);
    let history = up(&start_history);
    let memory = up(&start_memory);
    let conv = blank(DELTA_LAYERS * DELTA_LOG_COLUMNS * DELTA_CHANNELS);
    for (index, layer) in layers.iter().enumerate() {
        let taps = up(&layer.taps);
        let qkv_layer = gpu.view_of(
            &qkv,
            index * DELTA_LOG_COLUMNS * DELTA_CHANNELS,
            columns * DELTA_CHANNELS,
        );
        let mut conv_layer = gpu.view_of(
            &conv,
            index * DELTA_LOG_COLUMNS * DELTA_CHANNELS,
            columns * DELTA_CHANNELS,
        );
        let history_layer = gpu.view_of(&history, index * DELTA_HISTORY, DELTA_HISTORY);
        unsafe {
            gpu.module.conv_silu_columns(
                &gpu.stream,
                LaunchConfig::for_num_elems((columns * DELTA_CHANNELS) as u32),
                &qkv_layer,
                &taps,
                DELTA_KERNEL_TAPS as u32,
                1,
                &history_layer,
                columns as u32,
                &mut conv_layer,
            )
        }
        .expect("launch conv_silu_columns");
    }
    let conv_host = conv.to_host_vec(&gpu.stream).expect("copy conv back");
    for (index, want) in stepped.iter().enumerate() {
        let first = index * DELTA_LOG_COLUMNS * DELTA_CHANNELS;
        assert_eq!(
            bits_of(&conv_host[first..][..columns * DELTA_CHANNELS]),
            bits_of(&want.conv),
            "layer {index}: the conv of {columns} columns"
        );
    }
    for index in 0..layers.len() {
        let mut conv_layer = gpu.view_of(
            &conv,
            index * DELTA_LOG_COLUMNS * DELTA_CHANNELS,
            columns * DELTA_CHANNELS,
        );
        unsafe {
            gpu.module.delta_unit_heads(
                &gpu.stream,
                launch_blocks(columns * 2 * DELTA_KEY_HEADS, UNIT_HEAD_THREADS),
                &shape,
                columns as u32,
                &mut conv_layer,
            )
        }
        .expect("launch delta_unit_heads");
    }
    for mode in [DELTA_WINDOW, DELTA_STEP] {
        for (index, want) in stepped.iter().enumerate() {
            let conv_layer = gpu.view_of(
                &conv,
                index * DELTA_LOG_COLUMNS * DELTA_CHANNELS,
                DELTA_LOG_COLUMNS * DELTA_CHANNELS,
            );
            let heads_layer = gpu.view_of(&heads, index * DELTA_HEADS_STRIDE, DELTA_HEADS_STRIDE);
            let mut memory_layer = gpu.view_of(&memory, index * DELTA_MEMORY, DELTA_MEMORY);
            let mut core = blank(columns * DELTA_CORE);
            unsafe {
                gpu.module.delta_net_columns(
                    &gpu.stream,
                    launch_blocks(DELTA_VALUE_HEADS * DELTA_SLICES, BLOCK_THREADS),
                    &conv_layer,
                    &heads_layer,
                    &shape,
                    columns as u32,
                    mode,
                    &mut memory_layer,
                    &mut core,
                )
            }
            .expect("launch delta_net_columns");
            let got = core.to_host_vec(&gpu.stream).expect("copy core back");
            assert_eq!(
                bits_of(&got),
                bits_of(&want.core),
                "layer {index}: the cores of {columns} columns in mode {mode}"
            );
        }
        let memory_host = memory.to_host_vec(&gpu.stream).expect("copy memory back");
        for (index, want) in stepped.iter().enumerate() {
            let got = &memory_host[index * DELTA_MEMORY..][..DELTA_MEMORY];
            let want_memory = match mode {
                DELTA_WINDOW => &layers[index].memory,
                _ => want.memory.last().expect("a column of memory"),
            };
            assert_eq!(
                bits_of(got),
                bits_of(want_memory),
                "layer {index}: the memory after {columns} columns in mode {mode}"
            );
        }
    }
    for count in 1..=columns {
        let mut history_after = up(&start_history);
        unsafe {
            gpu.module.history_commit(
                &gpu.stream,
                LaunchConfig::for_num_elems((DELTA_LAYERS * DELTA_CHANNELS) as u32),
                &qkv,
                DELTA_KERNEL_TAPS as u32 - 1,
                DELTA_CHANNELS as u32,
                count as u32,
                DELTA_LAYERS as u32,
                &mut history_after,
            )
        }
        .expect("launch history_commit");
        let got = history_after
            .to_host_vec(&gpu.stream)
            .expect("copy history back");
        for (index, want) in stepped.iter().enumerate() {
            assert_eq!(
                bits_of(&got[index * DELTA_HISTORY..][..DELTA_HISTORY]),
                bits_of(&want.history[count - 1]),
                "layer {index}: the history after {count} of {columns} columns"
            );
        }
        let mut memory_after = up(&start_memory);
        let mut sink = blank(1);
        unsafe {
            gpu.module.delta_net_columns(
                &gpu.stream,
                launch_blocks(
                    DELTA_LAYERS * DELTA_VALUE_HEADS * DELTA_SLICES,
                    BLOCK_THREADS,
                ),
                &conv,
                &heads,
                &shape,
                count as u32,
                DELTA_COMMIT,
                &mut memory_after,
                &mut sink,
            )
        }
        .expect("launch the memory commit");
        let got = memory_after
            .to_host_vec(&gpu.stream)
            .expect("copy memory back");
        for (index, want) in stepped.iter().enumerate() {
            assert_eq!(
                bits_of(&got[index * DELTA_MEMORY..][..DELTA_MEMORY]),
                bits_of(&want.memory[count - 1]),
                "layer {index}: the memory after {count} of {columns} columns committed"
            );
        }
    }
}

#[test]
fn delta_columns_give_the_bits_of_stepping_one_by_one() {
    let gpu = Gpu::start().expect("start the GPU");
    for columns in 1..=ROUND_WIDTH {
        let layers: Vec<DeltaLayer> = (0..DELTA_LAYERS)
            .map(|layer| delta_layer(layer, columns))
            .collect();
        let stepped: Vec<Stepped> = layers
            .iter()
            .map(|layer| stepped_one_by_one(&gpu, layer, columns))
            .collect();
        check_delta_columns(&gpu, &layers, &stepped, columns);
    }
}

#[test]
fn the_one_thread_4_bit_kernel_gives_the_dequantized_row_dots() {
    let gpu = Gpu::start().expect("start the GPU");
    check_one_thread_4_bit_kernel(&gpu, 96);
    check_one_thread_4_bit_kernel(&gpu, 2048);
}

fn check_one_thread_4_bit_kernel(gpu: &Gpu, cols: usize) {
    const ROWS: usize = 40;
    let values: Vec<f32> = (0..ROWS * cols).map(fraction).collect();
    let tensor_scale = nvfp4_tensor_scale(&values);
    let packed =
        quantize_nvfp4(&values, NVFP4_BLOCK, tensor_scale).expect("the numbers make whole blocks");
    let x: Vec<f32> = (0..cols).map(fraction).collect();
    let mut want = Vec::new();
    for row in dequantize_nvfp4(&packed).chunks(cols) {
        let mut dot: f32 = 0.0;
        for (value, x_value) in row.iter().zip(&x) {
            dot += value * x_value;
        }
        want.push(dot);
    }
    let codes = DeviceBuffer::from_host(&gpu.stream, &packed.codes).expect("upload the codes");
    let block_scales =
        DeviceBuffer::from_host(&gpu.stream, &packed.scales).expect("upload the block scales");
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
    let mut y = DeviceBuffer::<f32>::zeroed(&gpu.stream, ROWS).expect("allocate y");
    unsafe {
        gpu.module.nvfp4_matvec(
            &gpu.stream,
            LaunchConfig::for_num_elems(ROWS as u32),
            &codes,
            &block_scales,
            &x_dev,
            packed.tensor_scale,
            cols as u32,
            0,
            &mut y,
        )
    }
    .expect("launch nvfp4_matvec");
    let got = y.to_host_vec(&gpu.stream).expect("copy y back");
    check("nvfp4_matvec", &want, &got).expect("the one-thread kernel matches");
}

#[test]
fn dflash_open_keeps_the_reserve() {
    assert_eq!(reserve_bytes(false, false), VRAM_RESERVE_BYTES);
    assert_eq!(
        reserve_bytes(true, false),
        VRAM_RESERVE_BYTES + DFLASH_RESERVE_BYTES
    );
}

#[test]
fn the_low_reserve_keeps_600_mib() {
    assert_eq!(reserve_bytes(false, true), 600 << 20);
    assert_eq!(
        reserve_bytes(true, true),
        (600 << 20) + DFLASH_RESERVE_BYTES
    );
}

fn grouped_conv_by_hand(
    x: &[f32],
    dynamic: &[f32],
    base: &[f32],
    stage: usize,
    shape: (usize, usize, usize),
) -> Vec<f32> {
    let (columns, channels, group) = shape;
    let kernel = base.len() / (CONV_STAGES * channels);
    let groups = channels / group;
    let mut out = Vec::new();
    for column in 0..columns {
        for channel in 0..channels {
            let mut sum = 0.0f32;
            for offset in 0..kernel.min(column + 1) {
                let at = (column - offset) * channels + channel;
                let weight = base[(stage * kernel + offset) * channels + channel];
                let scale = dynamic[column * CONV_STAGES * kernel * groups
                    + (stage * kernel + offset) * groups
                    + channel / group];
                sum += weight * x[at] + scale * x[at];
            }
            out.push(sum);
        }
    }
    out
}

#[test]
fn dflash_grouped_conv_matches_the_host() {
    const COLUMNS: usize = 4;
    const CHANNELS: usize = 32;
    const GROUP: usize = 16;
    const KERNEL: usize = 2;
    let gpu = Gpu::start().expect("start the GPU");
    let x: Vec<f32> = (0..COLUMNS * CHANNELS).map(fraction).collect();
    let dynamic: Vec<f32> = (0..COLUMNS * CONV_STAGES * KERNEL * (CHANNELS / GROUP))
        .map(|index| fraction(index + 3))
        .collect();
    let base: Vec<f32> = (0..CONV_STAGES * KERNEL * CHANNELS)
        .map(|index| fraction(index + 11))
        .collect();
    let x_dev = DeviceBuffer::from_host(&gpu.stream, &x).expect("upload x");
    let dynamic_dev =
        DeviceBuffer::from_host(&gpu.stream, &dynamic).expect("upload the dynamic kernels");
    let base_dev = DeviceBuffer::from_host(&gpu.stream, &base).expect("upload the base kernels");
    for stage in 0..CONV_STAGES {
        let want = grouped_conv_by_hand(&x, &dynamic, &base, stage, (COLUMNS, CHANNELS, GROUP));
        let mut out = DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate out");
        unsafe {
            gpu.module.grouped_conv(
                &gpu.stream,
                LaunchConfig::for_num_elems(x.len() as u32),
                &x_dev,
                &dynamic_dev,
                &base_dev,
                stage as u32,
                GROUP as u32,
                CHANNELS as u32,
                &mut out,
            )
        }
        .expect("launch grouped_conv");
        let got = out.to_host_vec(&gpu.stream).expect("copy out back");
        let largest = want
            .iter()
            .fold(0.0f32, |largest, value| largest.max(value.abs()));
        for (index, (got_value, want_value)) in got.iter().zip(&want).enumerate() {
            assert!(
                (got_value - want_value).abs() <= 1e-4 * largest,
                "stage {stage}: value {index} is {got_value}, the host has {want_value}"
            );
        }
    }
}

#[test]
fn timer_marks_in_a_capture_time_the_work_between_them() {
    let values: Vec<f32> = (0..1000 * 300).map(fraction).collect();
    let matrices = [("timer.weight".to_string(), [1000, 300], bf16_bytes(&values))];
    let (weights, dir) = bf16_folder("local-llm-gpu-timer-marks", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    let x = DeviceBuffer::from_host(&gpu.stream, &vec![0.5f32; 300]).expect("upload x");
    let mut y = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1000).expect("allocate y");
    gpu.start_timer();
    let capture = gpu.begin_capture();
    for _ in 0..20 {
        gpu.multiply("timer.weight", &x, &mut y);
    }
    gpu.mark(Part::Experts);
    for _ in 0..200 {
        gpu.multiply("timer.weight", &x, &mut y);
    }
    gpu.mark(Part::Head);
    let graph = gpu.end_capture(capture).expect("end the capture");
    for _ in 0..60 {
        gpu.launch_graph(&graph);
    }
    gpu.take_timings();
    gpu.launch_graph(&graph);
    let timings = gpu.take_timings();
    assert!(timings.ms(Part::Experts) > 0.0);
    assert!(timings.ms(Part::Head) > 3.0 * timings.ms(Part::Experts));
    assert!(
        timings.ms(Part::Experts) + timings.ms(Part::Head) <= 1.5 * timings.ms(Part::LaunchAndWait)
    );
    assert_eq!(timings.marks, 2);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn timer_marks_outside_a_capture_record_nothing() {
    let matrices = [("timer.small".to_string(), [2, 16], bf16_bytes(&[0.5; 32]))];
    let (weights, dir) = bf16_folder("local-llm-gpu-timer-outside", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    let x = DeviceBuffer::from_host(&gpu.stream, &[0.5f32; 16]).expect("upload x");
    let mut y = DeviceBuffer::<f32>::zeroed(&gpu.stream, 2).expect("allocate y");
    gpu.start_timer();
    gpu.mark(Part::Experts);
    let capture = gpu.begin_capture();
    gpu.multiply("timer.small", &x, &mut y);
    gpu.mark(Part::Experts);
    let graph = gpu.end_capture(capture).expect("end the capture");
    assert_eq!(graph.marks, vec![(Part::Start, 0), (Part::Experts, 64)]);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn timer_off_leaves_a_graph_without_marks() {
    let matrices = [("timer.small".to_string(), [2, 16], bf16_bytes(&[0.5; 32]))];
    let (weights, dir) = bf16_folder("local-llm-gpu-timer-off", &matrices);
    let gpu = Gpu::open(&weights).expect("open the GPU");
    let x = DeviceBuffer::from_host(&gpu.stream, &[0.5f32; 16]).expect("upload x");
    let mut y = DeviceBuffer::<f32>::zeroed(&gpu.stream, 2).expect("allocate y");
    let capture = gpu.begin_capture();
    gpu.multiply("timer.small", &x, &mut y);
    gpu.mark(Part::Experts);
    let graph = gpu.end_capture(capture).expect("end the capture");
    assert!(graph.marks.is_empty());
    gpu.launch_graph(&graph);
    assert!(!gpu.timer_on());
    let timings = gpu.take_timings();
    for part in Part::ALL {
        assert_eq!(timings.ms(part), 0.0);
    }
    assert_eq!(timings.marks, 0);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}

#[test]
fn timer_host_time_adds_the_wall_time_of_its_work() {
    let gpu = Gpu::start().expect("start the GPU");
    let value = gpu.host_time(Part::Stage, || 7);
    assert_eq!(value, 7);
    assert_eq!(gpu.take_timings().ms(Part::Stage), 0.0);
    gpu.start_timer();
    let slept = gpu.host_time(Part::Stage, || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        7
    });
    assert_eq!(slept, 7);
    let timings = gpu.take_timings();
    assert!(timings.ms(Part::Stage) >= 20.0);
    assert!(timings.ms(Part::Stage) < 200.0);
    assert_eq!(gpu.take_timings().ms(Part::Stage), 0.0);
}

#[test]
fn rebalancing_experts_between_vram_and_pinned_keeps_the_same_outputs() {
    let group = layer_group(2);
    let tensors = group_tensors(&group, INNER, HIDDEN);
    let (weights, dir) = expert_folder("local-llm-gpu-rebalance", ALL_EXPERTS, &tensors);
    let mut router = vec![-1.0f32; ALL_EXPERTS];
    for (rank, number) in CHOSEN_NUMBERS.into_iter().enumerate() {
        router[number] = 8.0 - rank as f32;
    }
    let x: Vec<f32> = (0..HIDDEN).map(|index| 0.3 * fraction(index)).collect();
    let options = super::PlacementOptions {
        low_reserve: false,
        spare_slots: 0,
        pin_all: true,
        live_slots: 0,
    };
    let gpu = Gpu::open_with_options(&weights, Some(8 * RECORD_BYTES), None, None, options)
        .expect("open the GPU with all experts pinned");
    assert_eq!(gpu.current_expert_vram_bytes(), 8 * RECORD_BYTES);
    let mut work = gpu
        .expert_work(INNER, HIDDEN)
        .expect("allocate the expert buffers");
    let before = run_experts(&gpu, &mut work, &group, &router, &x);

    assert_eq!(gpu.rebalance_expert_vram(0), 1);
    assert_eq!(gpu.current_expert_vram_bytes(), 0);
    let homes = gpu
        .expert_layer(&group)
        .homes
        .to_host_vec(&gpu.stream)
        .expect("read the homes");
    let want: Vec<u32> = (0..ALL_EXPERTS as u32).map(|e| PINNED_HOME | e).collect();
    assert_eq!(homes, want);
    let pinned = run_experts(&gpu, &mut work, &group, &router, &x);
    assert_eq!(bits_of(&pinned.0), bits_of(&before.0));
    assert_eq!(bits_of(&pinned.1), bits_of(&before.1));
    assert_eq!(bits_of(&pinned.2), bits_of(&before.2));

    assert_eq!(gpu.rebalance_expert_vram(usize::MAX), 1);
    assert_eq!(gpu.current_expert_vram_bytes(), ALL_EXPERTS * RECORD_BYTES);
    let restored = run_experts(&gpu, &mut work, &group, &router, &x);
    assert_eq!(bits_of(&restored.0), bits_of(&before.0));
    assert_eq!(bits_of(&restored.1), bits_of(&before.1));
    assert_eq!(bits_of(&restored.2), bits_of(&before.2));

    gpu.make_room_for_kv(usize::MAX);
    assert_eq!(gpu.current_expert_vram_bytes(), 0);
    gpu.restore_expert_vram();
    assert_eq!(gpu.current_expert_vram_bytes(), ALL_EXPERTS * RECORD_BYTES);
    std::fs::remove_dir_all(&dir).expect("remove the test folder");
}
