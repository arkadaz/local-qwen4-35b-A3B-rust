pub mod dense;
pub mod dflash;
pub mod expert_use;
pub mod host_experts;
pub mod kv;
pub mod model;
mod selector;
pub mod swaps;
pub mod tiles;
pub mod timer;

use crate::cpu::expert_int8::CHUNK_VALUES;
use crate::cpu::ngram::GATE_FLOOR;
use crate::formats::{
    Int8Rows, bf16_bytes_to_f32, from_bf16, from_f16, from_fp4, from_fp8, quantize_int8_rows,
    to_f16,
};
use crate::weights::{Dtype, Tensor, WeightSet};
use cuda_core::{
    CudaContext, DeviceBuffer, IntoResult, LaunchConfig, PinnedHostBuffer, RawDeviceBuffer, Stream,
    sys,
};
use cuda_device::vector::{F32x4, U16x8, U32x4, as_vectors};
use cuda_device::{
    DisjointSlice, SharedArray, WarpIndex, cuda_module, device, kernel, thread, warp,
};
use dflash::{PREDECESSOR, SUCCESSOR};
use expert_use::{ExpertUse, placing_order};
use host_experts::HostExperts;
use kv::{DFLASH_WINDOW, KV_PAGE_MASK, KV_PAGE_SHIFT, KV_PAGE_TOKENS};
use rayon::prelude::*;
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;
use timer::{Part, Timer, Timings};

const GPU_NUMBER: usize = 0;
const BF16_BYTES: usize = 2;
const WARP_SIZE: usize = 32;
const HALF_WARP: usize = WARP_SIZE / 2;
const ROWS_PER_WARP: usize = WARP_SIZE / HALF_WARP;
const NVFP4_BLOCK: usize = 16;
const CODES_PER_BYTE: usize = 2;
const CODE_BITS: u32 = 4;
const CODE_MASK: u8 = (1 << CODE_BITS) - 1;
const WORD_BYTES: usize = 4;
const WORD_CODES: usize = WORD_BYTES * CODES_PER_BYTE;
const FP4_CODES: usize = 16;
const FP8_CODES: usize = 256;
const FLOATS_PER_QUAD: usize = 4;
const QUADS_PER_WORD: usize = WORD_CODES / FLOATS_PER_QUAD;
const VECTOR_BYTES: usize = 16;
const WORDS_PER_VECTOR: usize = VECTOR_BYTES / WORD_BYTES;
const VECTOR_CODES: usize = WORD_CODES * WORDS_PER_VECTOR;
const QUADS_PER_VECTOR: usize = VECTOR_CODES / FLOATS_PER_QUAD;
const BLOCKS_PER_VECTOR: usize = VECTOR_CODES / NVFP4_BLOCK;
const F32_BYTES: usize = 4;
const MIB: usize = 1 << 20;
const VRAM_RESERVE_BYTES: usize = 3456 * MIB;
const VRAM_RESERVE_LOW_BYTES: usize = 600 << 20;
const DFLASH_RESERVE_BYTES: usize = 256 * MIB;
const SPARE_SLOTS_PER_LAYER: usize = 10;
const INJECT_MAX: f32 = 2.0;
const L2_NORM_EPS: f32 = 1e-6;
const SOFTPLUS_THRESHOLD: f32 = 20.0;
const LOAD_VALUES: usize = 8;
const BLOCK_THREADS: usize = 256;
const WARPS_PER_BLOCK: usize = BLOCK_THREADS / WARP_SIZE;
const EXPERT_BLOCKS: usize = 560;
const WIDE_MIN_COLS: usize = 256;
const BLOCK_ROW_LIMIT: usize = 512;
const INT8_WIDE_ROWS: usize = 2;
const ROWS_PER_CONVERT_JOB: usize = 256;
pub const PREFILL_Q_COLS: usize = 4;
pub const PREFILL_ATTN_THREADS: usize = 256;
const PREFILL_KV_TILE: usize = 16;
const KV_SH_STRIDE: usize = MAX_HEAD_DIM / 2 + 4;
const PREFILL_Q_ROWS: usize = PREFILL_Q_COLS * MAX_GQA_GROUP;
pub const PREFILL_ATTN_MIN_COLS: usize = 16;
const MAX_HEAD_DIM: usize = 256;
const SCORE_TILE: usize = 2048;
pub const ATTN_SPLITS: usize = 16;
pub const MAX_GQA_GROUP: usize = 8;
pub const ATTN_SPLIT_STRIDE: usize = MAX_HEAD_DIM + 2;
pub const DELTA_SLICES: usize = 4;
const STATE_SLICE: usize = 4096;
pub const DELTA_WINDOW: u32 = 0;
pub const DELTA_STEP: u32 = 1;
pub const DELTA_COMMIT: u32 = 2;
pub const CHOSEN_EXPERTS: usize = 8;
pub const ROUND_WIDTH: usize = 8;
pub const CHUNK_COLUMNS: usize = 64;
pub const PREFILL_CHUNK: usize = 3072;
pub const CHUNK_BATCH: usize = 16;
pub const CHUNK_SLOTS: usize = PREFILL_CHUNK * CHOSEN_EXPERTS;
const MAX_CHUNK_EXPERTS: usize = 512;
pub const MAX_CHUNK_BATCHES: usize = MAX_CHUNK_EXPERTS + CHUNK_SLOTS / CHUNK_BATCH;
pub const CHUNK_BATCH_WORDS: usize = 5;
const MOST_DISTINCT: usize = ROUND_WIDTH * CHOSEN_EXPERTS;
const FACTOR_DOWN: usize = MOST_DISTINCT;
const FACTOR_WEIGHT: usize = 2 * MOST_DISTINCT;
const FACTORS: usize = 3 * MOST_DISTINCT;
const NO_RANK: u32 = u32::MAX;
const PLAN_COUNT: usize = 0;
const PLAN_COLUMNS: usize = 1;
const PLAN_HOMES: usize = 2;
const PLAN_RANKS: usize = PLAN_HOMES + MOST_DISTINCT;
const PLAN_LEN: usize = PLAN_RANKS + MOST_DISTINCT * ROUND_WIDTH;
const BOX_SEQUENCE: usize = 0;
const BOX_DONE: usize = 1;
const BOX_ERROR: usize = 2;
const BOX_GROUP: usize = 3;
const BOX_PLAN: usize = 4;
const BOX_FACTORS: usize = BOX_PLAN + PLAN_LEN;
const BOX_SERVED: usize = BOX_FACTORS + FACTORS;
const BOX_INPUT: usize = BOX_SERVED + MOST_DISTINCT;
const WAIT_POLLS: u32 = 20_000_000;
fn box_output(hidden: usize) -> usize {
    BOX_INPUT + ROUND_WIDTH * hidden
}
fn box_words(hidden: usize) -> usize {
    box_output(hidden) + MOST_DISTINCT * hidden
}
pub const PINNED_HOME: u32 = 1 << 31;
pub const MTP_PREFIX: &str = "mtp.";
pub const DFLASH_PREFIX: &str = "dflash.";
const CONV_STAGES: usize = 2;
const QUANT_BLOCK: usize = 32;
const QUANT_LEVELS: f32 = 127.0;
const DENSE_CHUNK: usize = 512;

#[derive(Default)]
pub struct Placement {
    pub layers: Vec<LayerPlacement>,
    pub vram_bytes: usize,
    pub pinned_bytes: usize,
}

#[derive(Debug, PartialEq)]
pub struct LayerPlacement {
    pub group: String,
    pub in_vram: usize,
    pub in_pinned: usize,
}

impl Placement {
    pub fn vram_experts(&self) -> usize {
        self.layers.iter().map(|layer| layer.in_vram).sum()
    }

    pub fn pinned_experts(&self) -> usize {
        self.layers.iter().map(|layer| layer.in_pinned).sum()
    }
}

fn launch_blocks(blocks: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;
    use cuda_device::dotprod::dp4a_s32;
    use cuda_device::launch_bounds;

    #[kernel]
    pub fn bf16_matvec(w: &[u8], x: &[f32], cols: u32, mut y: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let row = index.get();
        let slot = match y.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let cols = cols as usize;
        let mut sum: f32 = 0.0;
        for (col, x_value) in x.iter().enumerate() {
            let at = (row * cols + col) * BF16_BYTES;
            let bits = u16::from_le_bytes([w[at], w[at + 1]]);
            sum += from_bf16(bits) * x_value;
        }
        *slot = sum;
    }

    #[kernel]
    pub fn bf16_matvec_warp(w: &[u16], x: &[f32], cols: u32, mut y: DisjointSlice<f32, WarpIndex>) {
        let row = thread::index_1d().get() / WARP_SIZE;
        let rows = y.len();
        let lane = warp::lane_id() as usize;
        let cols = cols as usize;
        let mut sum: f32 = 0.0;
        if row < rows {
            let mut col = lane;
            while col < cols {
                sum += from_bf16(w[row * cols + col]) * x[col];
                col += WARP_SIZE;
            }
        }
        let total = warp::reduce_sum_f32(sum);
        store_warp_total(total, &mut y);
    }

    #[kernel]
    pub fn bf16_matvec_wide(w: &[u16], x: &[f32], cols: u32, mut y: DisjointSlice<f32, WarpIndex>) {
        let row = thread::index_1d().get() / WARP_SIZE;
        let rows = y.len();
        let lane = warp::lane_id() as usize;
        let groups = cols as usize / LOAD_VALUES;
        let vectors = match as_vectors::<U16x8>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let mut sum: f32 = 0.0;
        if row < rows {
            let row_vectors = &vectors[row * groups..(row + 1) * groups];
            sum = stride_sum(row_vectors, x, lane, WARP_SIZE);
        }
        let total = warp::reduce_sum_f32(sum);
        store_warp_total(total, &mut y);
    }

    #[kernel]
    pub fn bf16_matvec_block(w: &[u16], x: &[f32], cols: u32, mut y: DisjointSlice<f32>) {
        static mut WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        let row = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let vectors = match as_vectors::<U16x8>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let groups = cols as usize / LOAD_VALUES;
        let row_vectors = &vectors[row * groups..(row + 1) * groups];
        let sum = stride_sum(row_vectors, x, t, BLOCK_THREADS);
        let total = warp::reduce_sum_f32(sum);
        if warp::lane_id() == 0 {
            unsafe { (&raw mut WARP_TOTALS[t / WARP_SIZE]).write(total) };
        }
        thread::sync_threads();
        if t == 0 && row < y.len() {
            let mut block_total: f32 = 0.0;
            for warp_index in 0..WARPS_PER_BLOCK {
                block_total += unsafe { (&raw const WARP_TOTALS[warp_index]).read() };
            }
            unsafe { *y.as_mut_ptr().add(row) = block_total };
        }
    }

    fn stride_sum(row_vectors: &[U16x8], x: &[f32], first: usize, step: usize) -> f32 {
        let mut sum: f32 = 0.0;
        let mut group = first;
        while group < row_vectors.len() {
            let weights = row_vectors[group].0;
            let first_col = group * LOAD_VALUES;
            for (lane, bits) in weights.iter().enumerate() {
                sum += from_bf16(*bits) * x[first_col + lane];
            }
            group += step;
        }
        sum
    }

    #[device]
    fn store_warp_total(total: f32, y: &mut DisjointSlice<f32, WarpIndex>) {
        let warp_slot = match thread::warp_index() {
            Some(warp_slot) => warp_slot,
            None => return,
        };
        let slot = match y.get_mut(warp_slot) {
            Some(slot) => slot,
            None => return,
        };
        *slot = total;
    }

    #[kernel]
    pub fn int8_matvec_wide(
        w: &[u32],
        row_scales: &[f32],
        x: &[f32],
        cols: u32,
        mut y: DisjointSlice<f32, WarpIndex>,
    ) {
        let row = thread::index_1d().get() / WARP_SIZE;
        let rows = y.len();
        let lane = warp::lane_id() as usize;
        let groups = cols as usize / VECTOR_BYTES;
        let vectors = match as_vectors::<U32x4>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let mut sum: f32 = 0.0;
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let mut scale: f32 = 0.0;
        if row < rows {
            let row_vectors = &vectors[row * groups..(row + 1) * groups];
            sum = int8_stride_sum(row_vectors, quads, lane, WARP_SIZE);
            scale = row_scales[row];
        }
        let total = warp::reduce_sum_f32(sum);
        store_warp_total(total * scale, &mut y);
    }

    #[kernel]
    pub fn int8_matvec_block(
        w: &[u32],
        row_scales: &[f32],
        x: &[f32],
        cols: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut INT8_WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        let row = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let vectors = match as_vectors::<U32x4>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let groups = cols as usize / VECTOR_BYTES;
        let row_vectors = &vectors[row * groups..(row + 1) * groups];
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let sum = int8_stride_sum(row_vectors, quads, t, BLOCK_THREADS);
        let total = warp::reduce_sum_f32(sum);
        if warp::lane_id() == 0 {
            unsafe { (&raw mut INT8_WARP_TOTALS[t / WARP_SIZE]).write(total) };
        }
        thread::sync_threads();
        if t == 0 && row < y.len() {
            let mut block_total: f32 = 0.0;
            for warp_index in 0..WARPS_PER_BLOCK {
                block_total += unsafe { (&raw const INT8_WARP_TOTALS[warp_index]).read() };
            }
            unsafe { *y.as_mut_ptr().add(row) = block_total * row_scales[row] };
        }
    }

    fn int8_stride_sum(row_vectors: &[U32x4], quads: &[F32x4], first: usize, step: usize) -> f32 {
        let mut sum: f32 = 0.0;
        let mut group = first;
        while group < row_vectors.len() {
            let words = row_vectors[group].0;
            for (word_index, &word) in words.iter().enumerate() {
                let x_values = quads[group * WORDS_PER_VECTOR + word_index].0;
                for (byte, x_value) in x_values.iter().enumerate() {
                    let code = (word >> (8 * byte)) as u8 as i8;
                    sum += code as f32 * x_value;
                }
            }
            group += step;
        }
        sum
    }

    #[kernel]
    pub fn int8_matmul_wide(
        w: &[u32],
        row_scales: &[f32],
        x: &[f32],
        cols: u32,
        columns: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let first_row = (thread::index_1d().get() / WARP_SIZE) * INT8_WIDE_ROWS;
        let rows = row_scales.len();
        let lane = warp::lane_id() as usize;
        let columns = columns as usize;
        let groups = cols as usize / VECTOR_BYTES;
        let vectors = match as_vectors::<U32x4>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let sums = int8_warp_sums(vectors, quads, groups, first_row, rows, columns, lane);
        let mut offset = 0;
        #[unroll]
        while offset < INT8_WIDE_ROWS {
            let row = first_row + offset;
            if row < rows {
                let totals = reduce_columns(sums[offset], columns);
                if lane == 0 {
                    for (column, total) in totals.iter().enumerate() {
                        if column < columns {
                            unsafe {
                                *y.as_mut_ptr().add(column * rows + row) = *total * row_scales[row]
                            };
                        }
                    }
                }
            }
            offset += 1;
        }
    }

    #[device]
    fn int8_warp_sums(
        vectors: &[U32x4],
        quads: &[F32x4],
        groups: usize,
        first_row: usize,
        rows: usize,
        columns: usize,
        lane: usize,
    ) -> [[f32; ROUND_WIDTH]; INT8_WIDE_ROWS] {
        let mut sums = [[0.0f32; ROUND_WIDTH]; INT8_WIDE_ROWS];
        let mut group = lane;
        while group < groups {
            let mut words = [[0u32; WORDS_PER_VECTOR]; INT8_WIDE_ROWS];
            let mut offset = 0;
            #[unroll]
            while offset < INT8_WIDE_ROWS {
                if first_row + offset < rows {
                    words[offset] = vectors[(first_row + offset) * groups + group].0;
                }
                offset += 1;
            }
            sums = add_group_to_rows(sums, words, quads, group, columns);
            group += WARP_SIZE;
        }
        sums
    }

    #[device]
    fn add_group_to_rows(
        mut sums: [[f32; ROUND_WIDTH]; INT8_WIDE_ROWS],
        words: [[u32; WORDS_PER_VECTOR]; INT8_WIDE_ROWS],
        quads: &[F32x4],
        group: usize,
        columns: usize,
    ) -> [[f32; ROUND_WIDTH]; INT8_WIDE_ROWS] {
        let quads_per_column = quads.len() / columns;
        let mut word_index = 0;
        #[unroll]
        while word_index < WORDS_PER_VECTOR {
            let quad = group * WORDS_PER_VECTOR + word_index;
            let mut column = 0;
            #[unroll]
            while column < ROUND_WIDTH {
                if column < columns {
                    let x_values = quads[column * quads_per_column + quad].0;
                    let mut offset = 0;
                    #[unroll]
                    while offset < INT8_WIDE_ROWS {
                        sums[offset][column] =
                            add_word(sums[offset][column], words[offset][word_index], x_values);
                        offset += 1;
                    }
                }
                column += 1;
            }
            word_index += 1;
        }
        sums
    }

    #[kernel]
    pub fn int8_matmul_block(
        w: &[u32],
        row_scales: &[f32],
        x: &[f32],
        cols: u32,
        columns: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut COLUMN_WARP_TOTALS: SharedArray<f32, { ROUND_WIDTH * WARPS_PER_BLOCK }> =
            SharedArray::UNINIT;
        let row = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let rows = row_scales.len();
        let columns = columns as usize;
        let groups = cols as usize / VECTOR_BYTES;
        let vectors = match as_vectors::<U32x4>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let row_vectors = &vectors[row * groups..(row + 1) * groups];
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let sums = int8_stride_sums(row_vectors, quads, columns, t, BLOCK_THREADS);
        let totals = reduce_columns(sums, columns);
        if warp::lane_id() == 0 {
            for (column, total) in totals.iter().enumerate() {
                let at = column * WARPS_PER_BLOCK + t / WARP_SIZE;
                unsafe { (&raw mut COLUMN_WARP_TOTALS[at]).write(*total) };
            }
        }
        thread::sync_threads();
        if t == 0 && row < rows {
            for column in 0..columns {
                let mut block_total: f32 = 0.0;
                for warp_index in 0..WARPS_PER_BLOCK {
                    let at = column * WARPS_PER_BLOCK + warp_index;
                    block_total += unsafe { (&raw const COLUMN_WARP_TOTALS[at]).read() };
                }
                unsafe { *y.as_mut_ptr().add(column * rows + row) = block_total * row_scales[row] };
            }
        }
    }

    #[kernel]
    pub fn int8_matmul_block_pair(
        w_a: &[u32],
        scales_a: &[f32],
        w_b: &[u32],
        scales_b: &[f32],
        x: &[f32],
        mut y_a: DisjointSlice<f32>,
        mut y_b: DisjointSlice<f32>,
    ) {
        static mut COLUMN_WARP_TOTALS: SharedArray<f32, { ROUND_WIDTH * WARPS_PER_BLOCK }> =
            SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let rows_a = scales_a.len();
        let on_b = block >= rows_a;
        let (w, row_scales, row) = if on_b {
            (w_b, scales_b, block - rows_a)
        } else {
            (w_a, scales_a, block)
        };
        let rows = row_scales.len();
        if row >= rows {
            return;
        }
        let cols = 4 * w_a.len() / rows_a;
        let columns = x.len() / cols;
        let groups = cols / VECTOR_BYTES;
        let vectors = match as_vectors::<U32x4>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let row_vectors = &vectors[row * groups..(row + 1) * groups];
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let sums = int8_stride_sums(row_vectors, quads, columns, t, BLOCK_THREADS);
        let totals = reduce_columns(sums, columns);
        if warp::lane_id() == 0 {
            for (column, total) in totals.iter().enumerate() {
                let at = column * WARPS_PER_BLOCK + t / WARP_SIZE;
                unsafe { (&raw mut COLUMN_WARP_TOTALS[at]).write(*total) };
            }
        }
        thread::sync_threads();
        if t == 0 {
            for column in 0..columns {
                let mut block_total: f32 = 0.0;
                for warp_index in 0..WARPS_PER_BLOCK {
                    let at = column * WARPS_PER_BLOCK + warp_index;
                    block_total += unsafe { (&raw const COLUMN_WARP_TOTALS[at]).read() };
                }
                let value = block_total * row_scales[row];
                let at = column * rows + row;
                if on_b {
                    unsafe { *y_b.as_mut_ptr().add(at) = value };
                } else {
                    unsafe { *y_a.as_mut_ptr().add(at) = value };
                }
            }
        }
    }

    #[device]
    fn put_word(q: &mut DisjointSlice<u32>, at: usize, word: u32) {
        if at < q.len() {
            unsafe { *q.as_mut_ptr().add(at) = word };
        }
    }

    #[device]
    fn code_byte(value: f32, scale: f32) -> u32 {
        let level = if scale == 0.0 {
            0.0
        } else {
            (value / scale).round_ties_even()
        };
        let code = level.clamp(-QUANT_LEVELS, QUANT_LEVELS) as i8;
        code as u8 as u32
    }

    #[device]
    fn pack_word(quad: [f32; FLOATS_PER_QUAD], scale: f32) -> u32 {
        code_byte(quad[0], scale)
            | (code_byte(quad[1], scale) << 8)
            | (code_byte(quad[2], scale) << 16)
            | (code_byte(quad[3], scale) << 24)
    }

    #[device]
    fn quantize_block_amax(quad: [f32; FLOATS_PER_QUAD]) -> f32 {
        let mut amax = quad[0]
            .abs()
            .max(quad[1].abs())
            .max(quad[2].abs())
            .max(quad[3].abs());
        amax = amax.max(warp::shuffle_xor_f32(amax, 1));
        amax = amax.max(warp::shuffle_xor_f32(amax, 2));
        amax.max(warp::shuffle_xor_f32(amax, 4))
    }

    #[kernel]
    pub fn quantize_activation(x: &[f32], mut q: DisjointSlice<u32>) {
        let word = thread::index_1d().get();
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let quad = quads
            .get(word)
            .map_or([0.0; FLOATS_PER_QUAD], |quad| quad.0);
        let scale = quantize_block_amax(quad) / QUANT_LEVELS;
        if word < quads.len() {
            put_word(&mut q, word, pack_word(quad, scale));
            if word.is_multiple_of(QUANT_BLOCK / FLOATS_PER_QUAD) {
                put_word(
                    &mut q,
                    quads.len() + word / (QUANT_BLOCK / FLOATS_PER_QUAD),
                    scale.to_bits(),
                );
            }
        }
    }

    #[kernel]
    pub fn scaled_silu_quantize(x: &[f32], divisor: f32, mut q: DisjointSlice<u32>) {
        let word = thread::index_1d().get();
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let raw = quads
            .get(word)
            .map_or([0.0; FLOATS_PER_QUAD], |quad| quad.0);
        let quad = [
            silu(raw[0] / divisor),
            silu(raw[1] / divisor),
            silu(raw[2] / divisor),
            silu(raw[3] / divisor),
        ];
        let scale = quantize_block_amax(quad) / QUANT_LEVELS;
        if word < quads.len() {
            put_word(&mut q, word, pack_word(quad, scale));
            if word.is_multiple_of(QUANT_BLOCK / FLOATS_PER_QUAD) {
                put_word(
                    &mut q,
                    quads.len() + word / (QUANT_BLOCK / FLOATS_PER_QUAD),
                    scale.to_bits(),
                );
            }
        }
    }

    #[kernel]
    pub fn swiglu_quantize(
        gate: &[f32],
        up: &[f32],
        mut out: DisjointSlice<f32>,
        mut q: DisjointSlice<u32>,
    ) {
        let word = thread::index_1d().get();
        let g_quads = match as_vectors::<F32x4>(gate) {
            Some(quads) => quads,
            None => return,
        };
        let u_quads = match as_vectors::<F32x4>(up) {
            Some(quads) => quads,
            None => return,
        };
        let g = g_quads
            .get(word)
            .map_or([0.0; FLOATS_PER_QUAD], |quad| quad.0);
        let u = u_quads
            .get(word)
            .map_or([0.0; FLOATS_PER_QUAD], |quad| quad.0);
        let quad = [
            silu(g[0]) * u[0],
            silu(g[1]) * u[1],
            silu(g[2]) * u[2],
            silu(g[3]) * u[3],
        ];
        let scale = quantize_block_amax(quad) / QUANT_LEVELS;
        if word < g_quads.len() {
            let base = word * FLOATS_PER_QUAD;
            if base + 3 < out.len() {
                unsafe {
                    *out.as_mut_ptr().add(base) = quad[0];
                    *out.as_mut_ptr().add(base + 1) = quad[1];
                    *out.as_mut_ptr().add(base + 2) = quad[2];
                    *out.as_mut_ptr().add(base + 3) = quad[3];
                }
            }
            put_word(&mut q, word, pack_word(quad, scale));
            if word.is_multiple_of(QUANT_BLOCK / FLOATS_PER_QUAD) {
                put_word(
                    &mut q,
                    g_quads.len() + word / (QUANT_BLOCK / FLOATS_PER_QUAD),
                    scale.to_bits(),
                );
            }
        }
    }

    #[kernel]
    pub fn rms_norm_groups_quantize(
        x: &[f32],
        weight: &[f32],
        group: u32,
        eps: f32,
        mut out: DisjointSlice<f32>,
        mut q: DisjointSlice<u32>,
    ) {
        static mut WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        let group_index = thread::blockIdx_x() as usize;
        let thread_index = thread::threadIdx_x() as usize;
        let group = group as usize;
        let first = group_index * group;
        if first + group > x.len() {
            return;
        }
        let mut square_sum: f32 = 0.0;
        let mut offset = thread_index;
        while offset < group {
            let value = x[first + offset];
            square_sum += value * value;
            offset += BLOCK_THREADS;
        }
        let total = warp::reduce_sum_f32(square_sum);
        if warp::lane_id() == 0 {
            unsafe { (&raw mut WARP_TOTALS[thread_index / WARP_SIZE]).write(total) };
        }
        thread::sync_threads();
        let mut group_sum: f32 = 0.0;
        for warp_index in 0..WARPS_PER_BLOCK {
            group_sum += unsafe { (&raw const WARP_TOTALS[warp_index]).read() };
        }
        let scale = 1.0 / (group_sum / group as f32 + eps).sqrt();
        let total_words = x.len() / FLOATS_PER_QUAD;
        let w_len = weight.len();
        let mut base = 0usize;
        while base < group {
            let off = base + thread_index * FLOATS_PER_QUAD;
            let mut quad = [0.0f32; FLOATS_PER_QUAD];
            if off + 3 < group {
                let at = first + off;
                let q0 = x[at] * scale * (1.0 + weight[at % w_len]);
                let q1 = x[at + 1] * scale * (1.0 + weight[(at + 1) % w_len]);
                let q2 = x[at + 2] * scale * (1.0 + weight[(at + 2) % w_len]);
                let q3 = x[at + 3] * scale * (1.0 + weight[(at + 3) % w_len]);
                quad = [q0, q1, q2, q3];
                if at + 3 < out.len() {
                    unsafe {
                        *out.as_mut_ptr().add(at) = q0;
                        *out.as_mut_ptr().add(at + 1) = q1;
                        *out.as_mut_ptr().add(at + 2) = q2;
                        *out.as_mut_ptr().add(at + 3) = q3;
                    }
                }
            }
            let q_scale = quantize_block_amax(quad) / QUANT_LEVELS;
            if off + 3 < group {
                let word = (first + off) / FLOATS_PER_QUAD;
                put_word(&mut q, word, pack_word(quad, q_scale));
                if word.is_multiple_of(QUANT_BLOCK / FLOATS_PER_QUAD) {
                    put_word(
                        &mut q,
                        total_words + word / (QUANT_BLOCK / FLOATS_PER_QUAD),
                        q_scale.to_bits(),
                    );
                }
            }
            base += BLOCK_THREADS * FLOATS_PER_QUAD;
        }
    }

    #[kernel]
    pub fn gated_rms_norm_quantize(
        core: &[f32],
        gate: &[f32],
        weight: &[f32],
        eps: f32,
        mut q: DisjointSlice<u32>,
    ) {
        let warp_idx = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        let lane = warp::lane_id() as usize;
        let size = weight.len();
        let groups = core.len() / size;
        if warp_idx >= groups {
            return;
        }
        let first = warp_idx * size;
        let mut square_sum: f32 = 0.0;
        let mut off = lane;
        while off < size {
            let value = core[first + off];
            square_sum += value * value;
            off += WARP_SIZE;
        }
        let group_sum = warp::reduce_sum_f32(square_sum);
        let scale_rms = 1.0 / (group_sum / size as f32 + eps).sqrt();
        let total_words = core.len() / FLOATS_PER_QUAD;
        let mut base = 0usize;
        while base < size {
            let off = base + lane * FLOATS_PER_QUAD;
            let mut quad = [0.0f32; FLOATS_PER_QUAD];
            if off + 3 < size {
                let at = first + off;
                quad = [
                    weight[off] * core[at] * scale_rms * sigmoid(gate[at]),
                    weight[off + 1] * core[at + 1] * scale_rms * sigmoid(gate[at + 1]),
                    weight[off + 2] * core[at + 2] * scale_rms * sigmoid(gate[at + 2]),
                    weight[off + 3] * core[at + 3] * scale_rms * sigmoid(gate[at + 3]),
                ];
            }
            let q_scale = quantize_block_amax(quad) / QUANT_LEVELS;
            if off + 3 < size {
                let word = (first + off) / FLOATS_PER_QUAD;
                put_word(&mut q, word, pack_word(quad, q_scale));
                if word.is_multiple_of(QUANT_BLOCK / FLOATS_PER_QUAD) {
                    put_word(
                        &mut q,
                        total_words + word / (QUANT_BLOCK / FLOATS_PER_QUAD),
                        q_scale.to_bits(),
                    );
                }
            }
            base += WARP_SIZE * FLOATS_PER_QUAD;
        }
    }

    #[device]
    fn dense_dot(weight: [u32; WORDS_PER_VECTOR], code: [u32; WORDS_PER_VECTOR]) -> i32 {
        let dot = dp4a_s32(weight[0], code[0], 0);
        let dot = dp4a_s32(weight[1], code[1], dot);
        let dot = dp4a_s32(weight[2], code[2], dot);
        dp4a_s32(weight[3], code[3], dot)
    }

    #[device]
    fn dense_column_sums(
        weights: &[U32x4],
        codes: &[U32x4],
        scales: &[u32],
        cols: usize,
        columns: usize,
        lane: usize,
    ) -> [f32; ROUND_WIDTH] {
        let lanes = DENSE_CHUNK / VECTOR_BYTES;
        let groups = cols / VECTOR_BYTES;
        let mut sums = [0.0f32; ROUND_WIDTH];
        let mut chunk = 0;
        while chunk < cols / DENSE_CHUNK {
            let weight = weights[chunk * lanes + lane].0;
            let mut column = 0;
            #[unroll]
            while column < ROUND_WIDTH {
                if column < columns {
                    let code = codes[column * groups + chunk * lanes + lane].0;
                    let lane_dot = dense_dot(weight, code);
                    let block_dot = lane_dot + warp::shuffle_xor(lane_dot as u32, 1) as i32;
                    let block = column * cols / QUANT_BLOCK
                        + chunk * (DENSE_CHUNK / QUANT_BLOCK)
                        + lane / 2;
                    sums[column] += f32::from_bits(scales[block]) * block_dot as f32;
                }
                column += 1;
            }
            chunk += 1;
        }
        sums
    }

    #[device]
    fn parity_sum(value: f32) -> f32 {
        let mut sum = value;
        sum += warp::shuffle_xor_f32(sum, 2);
        sum += warp::shuffle_xor_f32(sum, 4);
        sum += warp::shuffle_xor_f32(sum, 8);
        sum += warp::shuffle_xor_f32(sum, 16);
        sum
    }

    #[device]
    fn dense_row_totals(
        row_weights: &[U32x4],
        codes: &[U32x4],
        scales: &[u32],
        cols: usize,
        columns: usize,
        lane: usize,
    ) -> [f32; ROUND_WIDTH] {
        let sums = dense_column_sums(row_weights, codes, scales, cols, columns, lane);
        let mut totals = [0.0f32; ROUND_WIDTH];
        let mut column = 0;
        #[unroll]
        while column < ROUND_WIDTH {
            if column < columns {
                totals[column] = parity_sum(sums[column]);
            }
            column += 1;
        }
        totals
    }

    #[device]
    fn write_dense_totals(
        totals: [f32; ROUND_WIDTH],
        columns: usize,
        row: usize,
        rows: usize,
        row_scale: f32,
        y: &mut DisjointSlice<f32>,
    ) {
        let mut column = 0;
        #[unroll]
        while column < ROUND_WIDTH {
            if column < columns {
                let at = column * rows + row;
                if at < y.len() {
                    unsafe { *y.as_mut_ptr().add(at) = totals[column] * row_scale };
                }
            }
            column += 1;
        }
    }

    #[kernel]
    pub fn dense_matmul(w: &[u32], row_scales: &[f32], q: &[u32], mut y: DisjointSlice<f32>) {
        let row = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        let rows = row_scales.len();
        if row >= rows {
            return;
        }
        let weights = match as_vectors::<U32x4>(w) {
            Some(weights) => weights,
            None => return,
        };
        let codes = match as_vectors::<U32x4>(q) {
            Some(codes) => codes,
            None => return,
        };
        let cols = WORD_BYTES * w.len() / rows;
        let columns = y.len() / rows;
        let groups = cols / VECTOR_BYTES;
        let lane = warp::lane_id() as usize;
        let totals = dense_row_totals(
            &weights[row * groups..(row + 1) * groups],
            codes,
            &q[columns * cols / WORD_BYTES..],
            cols,
            columns,
            lane,
        );
        if lane == 0 {
            write_dense_totals(totals, columns, row, rows, row_scales[row], &mut y);
        }
    }

    #[kernel]
    pub fn dense_matmul_pair(
        w_a: &[u32],
        scales_a: &[f32],
        w_b: &[u32],
        scales_b: &[f32],
        q: &[u32],
        mut y_a: DisjointSlice<f32>,
        mut y_b: DisjointSlice<f32>,
    ) {
        let warp_index = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        let rows_a = scales_a.len();
        let on_b = warp_index >= rows_a;
        let row = if on_b {
            warp_index - rows_a
        } else {
            warp_index
        };
        let (w, row_scales) = if on_b {
            (w_b, scales_b)
        } else {
            (w_a, scales_a)
        };
        let rows = row_scales.len();
        if row >= rows {
            return;
        }
        let weights = match as_vectors::<U32x4>(w) {
            Some(weights) => weights,
            None => return,
        };
        let codes = match as_vectors::<U32x4>(q) {
            Some(codes) => codes,
            None => return,
        };
        let cols = WORD_BYTES * w_a.len() / rows_a;
        let columns = y_a.len() / rows_a;
        let groups = cols / VECTOR_BYTES;
        let lane = warp::lane_id() as usize;
        let totals = dense_row_totals(
            &weights[row * groups..(row + 1) * groups],
            codes,
            &q[columns * cols / WORD_BYTES..],
            cols,
            columns,
            lane,
        );
        if lane == 0 {
            if on_b {
                write_dense_totals(totals, columns, row, rows, row_scales[row], &mut y_b);
            } else {
                write_dense_totals(totals, columns, row, rows, row_scales[row], &mut y_a);
            }
        }
    }

    #[kernel]
    pub fn dense_matmul_tiles(w: &[u32], row_scales: &[f32], q: &[u32], mut y: DisjointSlice<f32>) {
        let rows = row_scales.len();
        let tiles = rows.div_ceil(16);
        let warp_index = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        if warp_index >= tiles {
            return;
        }
        let tile_row = warp_index * 16;
        let lane = warp::lane_id() as usize;
        let group = lane / 4;
        let part = lane % 4;
        let row0 = tile_row + group;
        let row1 = row0 + 8;
        let cols = WORD_BYTES * w.len() / rows;
        let columns = y.len() / rows;
        let row_words = cols / WORD_BYTES;
        let blocks = cols / QUANT_BLOCK;
        let scales = &q[columns * row_words..];
        const MAX_GROUPS: usize = CHUNK_COLUMNS / ROUND_WIDTH;
        let mut totals = [[0.0f32; 4]; MAX_GROUPS];
        let mut kb = 0usize;
        while kb < blocks {
            let w_at = kb * (QUANT_BLOCK / WORD_BYTES);
            let a = [
                if row0 < rows {
                    w[row0 * row_words + w_at + part]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part]
                } else {
                    0
                },
                if row0 < rows {
                    w[row0 * row_words + w_at + part + 4]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part + 4]
                } else {
                    0
                },
            ];
            let mut g = 0usize;
            #[unroll]
            while g < MAX_GROUPS {
                let base_col = g * ROUND_WIDTH;
                if base_col < columns {
                    let col = base_col + group;
                    let b = if col < columns {
                        let at = col * row_words + w_at + part;
                        [q[at], q[at + 4]]
                    } else {
                        [0u32; 2]
                    };
                    let c = unsafe { cuda_device::wmma::mma_m16n8k32_s32_s8([0i32; 4], a, b) };
                    let out0 = base_col + part * 2;
                    let out1 = out0 + 1;
                    let s0 = if out0 < columns {
                        f32::from_bits(scales[out0 * blocks + kb])
                    } else {
                        0.0
                    };
                    let s1 = if out1 < columns {
                        f32::from_bits(scales[out1 * blocks + kb])
                    } else {
                        0.0
                    };
                    totals[g][0] += c[0] as f32 * s0;
                    totals[g][1] += c[1] as f32 * s1;
                    totals[g][2] += c[2] as f32 * s0;
                    totals[g][3] += c[3] as f32 * s1;
                }
                g += 1;
            }
            kb += 1;
        }
        let mut g = 0usize;
        #[unroll]
        while g < MAX_GROUPS {
            let base_col = g * ROUND_WIDTH;
            if base_col < columns {
                let out0 = base_col + part * 2;
                let out1 = out0 + 1;
                if out0 < columns {
                    if row0 < rows {
                        let at = out0 * rows + row0;
                        if at < y.len() {
                            unsafe { *y.as_mut_ptr().add(at) = totals[g][0] * row_scales[row0] };
                        }
                    }
                    if row1 < rows {
                        let at = out0 * rows + row1;
                        if at < y.len() {
                            unsafe { *y.as_mut_ptr().add(at) = totals[g][2] * row_scales[row1] };
                        }
                    }
                }
                if out1 < columns {
                    if row0 < rows {
                        let at = out1 * rows + row0;
                        if at < y.len() {
                            unsafe { *y.as_mut_ptr().add(at) = totals[g][1] * row_scales[row0] };
                        }
                    }
                    if row1 < rows {
                        let at = out1 * rows + row1;
                        if at < y.len() {
                            unsafe { *y.as_mut_ptr().add(at) = totals[g][3] * row_scales[row1] };
                        }
                    }
                }
            }
            g += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn dense_matmul_pair_tiles(
        w_a: &[u32],
        scales_a: &[f32],
        w_b: &[u32],
        scales_b: &[f32],
        q: &[u32],
        mut y_a: DisjointSlice<f32>,
        mut y_b: DisjointSlice<f32>,
    ) {
        let rows_a = scales_a.len();
        let tiles_a = rows_a.div_ceil(16);
        let rows_b = scales_b.len();
        let tiles_b = rows_b.div_ceil(16);
        let warp_index = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        if warp_index >= tiles_a + tiles_b {
            return;
        }
        let on_b = warp_index >= tiles_a;
        let (w, row_scales, rows, tile_row, target_a, target_b) = if on_b {
            (
                w_b,
                scales_b,
                rows_b,
                (warp_index - tiles_a) * 16,
                false,
                true,
            )
        } else {
            (w_a, scales_a, rows_a, warp_index * 16, true, false)
        };
        let _ = (target_a, target_b);
        let lane = warp::lane_id() as usize;
        let group = lane / 4;
        let part = lane % 4;
        let row0 = tile_row + group;
        let row1 = row0 + 8;
        let cols = WORD_BYTES * w_a.len() / rows_a;
        let columns = y_a.len() / rows_a;
        let row_words = cols / WORD_BYTES;
        let blocks = cols / QUANT_BLOCK;
        let scales = &q[columns * row_words..];
        const MAX_GROUPS: usize = CHUNK_COLUMNS / ROUND_WIDTH;
        let mut totals = [[0.0f32; 4]; MAX_GROUPS];
        let mut kb = 0usize;
        while kb < blocks {
            let w_at = kb * (QUANT_BLOCK / WORD_BYTES);
            let a = [
                if row0 < rows {
                    w[row0 * row_words + w_at + part]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part]
                } else {
                    0
                },
                if row0 < rows {
                    w[row0 * row_words + w_at + part + 4]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part + 4]
                } else {
                    0
                },
            ];
            let mut g = 0usize;
            #[unroll]
            while g < MAX_GROUPS {
                let base_col = g * ROUND_WIDTH;
                if base_col < columns {
                    let col = base_col + group;
                    let b = if col < columns {
                        let at = col * row_words + w_at + part;
                        [q[at], q[at + 4]]
                    } else {
                        [0u32; 2]
                    };
                    let c = unsafe { cuda_device::wmma::mma_m16n8k32_s32_s8([0i32; 4], a, b) };
                    let out0 = base_col + part * 2;
                    let out1 = out0 + 1;
                    let s0 = if out0 < columns {
                        f32::from_bits(scales[out0 * blocks + kb])
                    } else {
                        0.0
                    };
                    let s1 = if out1 < columns {
                        f32::from_bits(scales[out1 * blocks + kb])
                    } else {
                        0.0
                    };
                    totals[g][0] += c[0] as f32 * s0;
                    totals[g][1] += c[1] as f32 * s1;
                    totals[g][2] += c[2] as f32 * s0;
                    totals[g][3] += c[3] as f32 * s1;
                }
                g += 1;
            }
            kb += 1;
        }
        let mut g = 0usize;
        #[unroll]
        while g < MAX_GROUPS {
            let base_col = g * ROUND_WIDTH;
            if base_col < columns {
                let out0 = base_col + part * 2;
                let out1 = out0 + 1;
                if out0 < columns {
                    let at0 = out0 * rows + row0;
                    let at1 = out0 * rows + row1;
                    if row0 < rows {
                        let value = totals[g][0] * row_scales[row0];
                        if on_b {
                            if at0 < y_b.len() {
                                unsafe { *y_b.as_mut_ptr().add(at0) = value };
                            }
                        } else if at0 < y_a.len() {
                            unsafe { *y_a.as_mut_ptr().add(at0) = value };
                        }
                    }
                    if row1 < rows {
                        let value = totals[g][2] * row_scales[row1];
                        if on_b {
                            if at1 < y_b.len() {
                                unsafe { *y_b.as_mut_ptr().add(at1) = value };
                            }
                        } else if at1 < y_a.len() {
                            unsafe { *y_a.as_mut_ptr().add(at1) = value };
                        }
                    }
                }
                if out1 < columns {
                    let at0 = out1 * rows + row0;
                    let at1 = out1 * rows + row1;
                    if row0 < rows {
                        let value = totals[g][1] * row_scales[row0];
                        if on_b {
                            if at0 < y_b.len() {
                                unsafe { *y_b.as_mut_ptr().add(at0) = value };
                            }
                        } else if at0 < y_a.len() {
                            unsafe { *y_a.as_mut_ptr().add(at0) = value };
                        }
                    }
                    if row1 < rows {
                        let value = totals[g][3] * row_scales[row1];
                        if on_b {
                            if at1 < y_b.len() {
                                unsafe { *y_b.as_mut_ptr().add(at1) = value };
                            }
                        } else if at1 < y_a.len() {
                            unsafe { *y_a.as_mut_ptr().add(at1) = value };
                        }
                    }
                }
            }
            g += 1;
        }
    }

    #[kernel]
    pub fn dense_matmul_split_tiles(
        w: &[u32],
        row_scales: &[f32],
        q: &[u32],
        mut y: DisjointSlice<f32>,
    ) {
        const MAX_GROUPS: usize = CHUNK_COLUMNS / ROUND_WIDTH;
        let rows = row_scales.len();
        let tiles = rows.div_ceil(16);
        let warp_index = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        if warp_index >= tiles * MAX_GROUPS {
            return;
        }
        let tile = warp_index / MAX_GROUPS;
        let group_index = warp_index % MAX_GROUPS;
        let base_col = group_index * ROUND_WIDTH;
        let columns = y.len() / rows;
        if base_col >= columns {
            return;
        }
        let tile_row = tile * 16;
        let lane = warp::lane_id() as usize;
        let group = lane / 4;
        let part = lane % 4;
        let row0 = tile_row + group;
        let row1 = row0 + 8;
        let cols = WORD_BYTES * w.len() / rows;
        let row_words = cols / WORD_BYTES;
        let blocks = cols / QUANT_BLOCK;
        let scales = &q[columns * row_words..];
        let mut total = [0.0f32; 4];
        let mut kb = 0usize;
        while kb < blocks {
            let w_at = kb * (QUANT_BLOCK / WORD_BYTES);
            let a = [
                if row0 < rows {
                    w[row0 * row_words + w_at + part]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part]
                } else {
                    0
                },
                if row0 < rows {
                    w[row0 * row_words + w_at + part + 4]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part + 4]
                } else {
                    0
                },
            ];
            let col = base_col + group;
            let b = if col < columns {
                let at = col * row_words + w_at + part;
                [q[at], q[at + 4]]
            } else {
                [0u32; 2]
            };
            let c = unsafe { cuda_device::wmma::mma_m16n8k32_s32_s8([0i32; 4], a, b) };
            let out0 = base_col + part * 2;
            let out1 = out0 + 1;
            let s0 = if out0 < columns {
                f32::from_bits(scales[out0 * blocks + kb])
            } else {
                0.0
            };
            let s1 = if out1 < columns {
                f32::from_bits(scales[out1 * blocks + kb])
            } else {
                0.0
            };
            total[0] += c[0] as f32 * s0;
            total[1] += c[1] as f32 * s1;
            total[2] += c[2] as f32 * s0;
            total[3] += c[3] as f32 * s1;
            kb += 1;
        }
        let out0 = base_col + part * 2;
        let out1 = out0 + 1;
        if out0 < columns {
            if row0 < rows {
                let at = out0 * rows + row0;
                if at < y.len() {
                    unsafe { *y.as_mut_ptr().add(at) = total[0] * row_scales[row0] };
                }
            }
            if row1 < rows {
                let at = out0 * rows + row1;
                if at < y.len() {
                    unsafe { *y.as_mut_ptr().add(at) = total[2] * row_scales[row1] };
                }
            }
        }
        if out1 < columns {
            if row0 < rows {
                let at = out1 * rows + row0;
                if at < y.len() {
                    unsafe { *y.as_mut_ptr().add(at) = total[1] * row_scales[row0] };
                }
            }
            if row1 < rows {
                let at = out1 * rows + row1;
                if at < y.len() {
                    unsafe { *y.as_mut_ptr().add(at) = total[3] * row_scales[row1] };
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn dense_matmul_pair_split_tiles(
        w_a: &[u32],
        scales_a: &[f32],
        w_b: &[u32],
        scales_b: &[f32],
        q: &[u32],
        mut y_a: DisjointSlice<f32>,
        mut y_b: DisjointSlice<f32>,
    ) {
        const MAX_GROUPS: usize = CHUNK_COLUMNS / ROUND_WIDTH;
        let rows_a = scales_a.len();
        let tiles_a = rows_a.div_ceil(16);
        let rows_b = scales_b.len();
        let tiles_b = rows_b.div_ceil(16);
        let warp_index = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        if warp_index >= (tiles_a + tiles_b) * MAX_GROUPS {
            return;
        }
        let tile_warp = warp_index / MAX_GROUPS;
        let group_index = warp_index % MAX_GROUPS;
        let base_col = group_index * ROUND_WIDTH;
        let on_b = tile_warp >= tiles_a;
        let (w, row_scales, rows, tile_row) = if on_b {
            (w_b, scales_b, rows_b, (tile_warp - tiles_a) * 16)
        } else {
            (w_a, scales_a, rows_a, tile_warp * 16)
        };
        let columns = y_a.len() / rows_a;
        if base_col >= columns {
            return;
        }
        let lane = warp::lane_id() as usize;
        let group = lane / 4;
        let part = lane % 4;
        let row0 = tile_row + group;
        let row1 = row0 + 8;
        let cols = WORD_BYTES * w_a.len() / rows_a;
        let row_words = cols / WORD_BYTES;
        let blocks = cols / QUANT_BLOCK;
        let scales = &q[columns * row_words..];
        let mut total = [0.0f32; 4];
        let mut kb = 0usize;
        while kb < blocks {
            let w_at = kb * (QUANT_BLOCK / WORD_BYTES);
            let a = [
                if row0 < rows {
                    w[row0 * row_words + w_at + part]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part]
                } else {
                    0
                },
                if row0 < rows {
                    w[row0 * row_words + w_at + part + 4]
                } else {
                    0
                },
                if row1 < rows {
                    w[row1 * row_words + w_at + part + 4]
                } else {
                    0
                },
            ];
            let col = base_col + group;
            let b = if col < columns {
                let at = col * row_words + w_at + part;
                [q[at], q[at + 4]]
            } else {
                [0u32; 2]
            };
            let c = unsafe { cuda_device::wmma::mma_m16n8k32_s32_s8([0i32; 4], a, b) };
            let out0 = base_col + part * 2;
            let out1 = out0 + 1;
            let s0 = if out0 < columns {
                f32::from_bits(scales[out0 * blocks + kb])
            } else {
                0.0
            };
            let s1 = if out1 < columns {
                f32::from_bits(scales[out1 * blocks + kb])
            } else {
                0.0
            };
            total[0] += c[0] as f32 * s0;
            total[1] += c[1] as f32 * s1;
            total[2] += c[2] as f32 * s0;
            total[3] += c[3] as f32 * s1;
            kb += 1;
        }
        let out0 = base_col + part * 2;
        let out1 = out0 + 1;
        if out0 < columns {
            if row0 < rows {
                let at = out0 * rows + row0;
                let value = total[0] * row_scales[row0];
                if on_b {
                    if at < y_b.len() {
                        unsafe { *y_b.as_mut_ptr().add(at) = value };
                    }
                } else if at < y_a.len() {
                    unsafe { *y_a.as_mut_ptr().add(at) = value };
                }
            }
            if row1 < rows {
                let at = out0 * rows + row1;
                let value = total[2] * row_scales[row1];
                if on_b {
                    if at < y_b.len() {
                        unsafe { *y_b.as_mut_ptr().add(at) = value };
                    }
                } else if at < y_a.len() {
                    unsafe { *y_a.as_mut_ptr().add(at) = value };
                }
            }
        }
        if out1 < columns {
            if row0 < rows {
                let at = out1 * rows + row0;
                let value = total[1] * row_scales[row0];
                if on_b {
                    if at < y_b.len() {
                        unsafe { *y_b.as_mut_ptr().add(at) = value };
                    }
                } else if at < y_a.len() {
                    unsafe { *y_a.as_mut_ptr().add(at) = value };
                }
            }
            if row1 < rows {
                let at = out1 * rows + row1;
                let value = total[3] * row_scales[row1];
                if on_b {
                    if at < y_b.len() {
                        unsafe { *y_b.as_mut_ptr().add(at) = value };
                    }
                } else if at < y_a.len() {
                    unsafe { *y_a.as_mut_ptr().add(at) = value };
                }
            }
        }
    }

    #[kernel]
    pub fn int8_matmul_columns(
        w: &[u32],
        row_scales: &[f32],
        x: &[f32],
        cols: u32,
        columns: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let row = thread::blockIdx_x() as usize * WARPS_PER_BLOCK
            + thread::threadIdx_x() as usize / WARP_SIZE;
        let rows = row_scales.len();
        if row >= rows {
            return;
        }
        let cols = cols as usize;
        let columns = columns as usize;
        let groups = cols / VECTOR_BYTES;
        let vectors = match as_vectors::<U32x4>(w) {
            Some(vectors) => vectors,
            None => return,
        };
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let quads_per_column = quads.len() / columns;
        let lane = warp::lane_id() as usize;
        const MAX_GROUPS: usize = 4;
        let mut cached = [[0u32; WORDS_PER_VECTOR]; MAX_GROUPS];
        let mut g = 0usize;
        #[unroll]
        while g < MAX_GROUPS {
            let group = lane + g * WARP_SIZE;
            if group < groups {
                cached[g] = vectors[row * groups + group].0;
            }
            g += 1;
        }
        let mut base = 0usize;
        while base < columns {
            let take = (columns - base).min(ROUND_WIDTH);
            let mut sums = [0.0f32; ROUND_WIDTH];
            let mut g = 0usize;
            #[unroll]
            while g < MAX_GROUPS {
                let group = lane + g * WARP_SIZE;
                if group < groups {
                    let words = cached[g];
                    let mut word_index = 0usize;
                    #[unroll]
                    while word_index < WORDS_PER_VECTOR {
                        let quad = group * WORDS_PER_VECTOR + word_index;
                        let mut column = 0usize;
                        #[unroll]
                        while column < ROUND_WIDTH {
                            if column < take {
                                let x_values = quads[(base + column) * quads_per_column + quad].0;
                                sums[column] = add_word(sums[column], words[word_index], x_values);
                            }
                            column += 1;
                        }
                        word_index += 1;
                    }
                }
                g += 1;
            }
            let totals = reduce_columns(sums, take);
            if lane == 0 {
                let mut column = 0usize;
                while column < take {
                    let at = (base + column) * rows + row;
                    if at < y.len() {
                        unsafe { *y.as_mut_ptr().add(at) = totals[column] * row_scales[row] };
                    }
                    column += 1;
                }
            }
            base += ROUND_WIDTH;
        }
    }

    #[device]
    fn int8_stride_sums(
        row_vectors: &[U32x4],
        quads: &[F32x4],
        columns: usize,
        first: usize,
        step: usize,
    ) -> [f32; ROUND_WIDTH] {
        let quads_per_column = quads.len() / columns;
        let mut sums = [0.0f32; ROUND_WIDTH];
        let mut group = first;
        while group < row_vectors.len() {
            let words = row_vectors[group].0;
            for (word_index, &word) in words.iter().enumerate() {
                let quad = group * WORDS_PER_VECTOR + word_index;
                let mut column = 0;
                #[unroll]
                while column < ROUND_WIDTH {
                    if column < columns {
                        sums[column] = add_word(
                            sums[column],
                            word,
                            quads[column * quads_per_column + quad].0,
                        );
                    }
                    column += 1;
                }
            }
            group += step;
        }
        sums
    }

    fn add_word(sum: f32, word: u32, x_values: [f32; FLOATS_PER_QUAD]) -> f32 {
        let mut total = sum;
        for (byte, x_value) in x_values.iter().enumerate() {
            let code = (word >> (8 * byte)) as u8 as i8;
            total += code as f32 * x_value;
        }
        total
    }

    #[device]
    fn reduce_columns<const N: usize>(sums: [f32; N], columns: usize) -> [f32; N] {
        let mut totals = [0.0f32; N];
        let mut column = 0;
        #[unroll]
        while column < N {
            if column < columns {
                totals[column] = warp::reduce_sum_f32(sums[column]);
            }
            column += 1;
        }
        totals
    }

    fn reduce_half_columns<const N: usize>(sums: [f32; N], columns: usize) -> [f32; N] {
        let mut totals = [0.0f32; N];
        for (column, total) in totals.iter_mut().enumerate() {
            if column < columns {
                *total = half_warp_sum(sums[column]);
            }
        }
        totals
    }

    fn half_warp_sum(value: f32) -> f32 {
        let mut sum = value;
        sum += warp::shuffle_xor_f32(sum, 8);
        sum += warp::shuffle_xor_f32(sum, 4);
        sum += warp::shuffle_xor_f32(sum, 2);
        sum += warp::shuffle_xor_f32(sum, 1);
        sum
    }

    #[kernel]
    pub fn nvfp4_matvec(
        codes: &[u8],
        block_scales: &[u8],
        x: &[f32],
        tensor_scale: f32,
        cols: u32,
        first_row: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let tensor_row = first_row as usize + index.get();
        let slot = match y.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let cols = cols as usize;
        let blocks_per_row = cols / NVFP4_BLOCK;
        let mut sum: f32 = 0.0;
        for col in 0..cols {
            let at = tensor_row * cols + col;
            let byte = codes[at / CODES_PER_BYTE];
            let code = if at.is_multiple_of(CODES_PER_BYTE) {
                byte & CODE_MASK
            } else {
                byte >> CODE_BITS
            };
            let block_scale =
                from_fp8(block_scales[tensor_row * blocks_per_row + col / NVFP4_BLOCK]);
            let value = from_fp4(code) * block_scale * tensor_scale;
            sum += value * x[col];
        }
        *slot = sum;
    }

    fn fill_tables(fp4: *mut f32, fp8: *mut f32) {
        let code = thread::threadIdx_x() as usize;
        if code < FP4_CODES {
            unsafe { fp4.add(code).write(from_fp4(code as u8)) };
        }
        if code < FP8_CODES {
            unsafe { fp8.add(code).write(from_fp8(code as u8)) };
        }
    }

    fn table_value(table: *const f32, code: u8) -> f32 {
        unsafe { table.add(code as usize).read() }
    }

    fn byte_at(records: &[u32], at: usize) -> u8 {
        let word = records[at / WORD_BYTES];
        (word >> (8 * (at % WORD_BYTES))) as u8
    }

    fn block_scales(fp8: *const f32, records: &[u32], at: usize) -> [f32; 2] {
        [
            table_value(fp8, byte_at(records, at)),
            table_value(fp8, byte_at(records, at + 1)),
        ]
    }

    fn byte_dot(byte: u8, fp4: *const f32, low: f32, high: f32) -> f32 {
        table_value(fp4, byte & CODE_MASK) * low + table_value(fp4, byte >> CODE_BITS) * high
    }

    fn word_dot(word: u32, quads: &[F32x4], first_quad: usize, fp4: *const f32) -> f32 {
        let codes = word.to_le_bytes();
        let low = quads[first_quad].0;
        let high = quads[first_quad + 1].0;
        let mut sum = byte_dot(codes[0], fp4, low[0], low[1]);
        sum += byte_dot(codes[1], fp4, low[2], low[3]);
        sum += byte_dot(codes[2], fp4, high[0], high[1]);
        sum += byte_dot(codes[3], fp4, high[2], high[3]);
        sum
    }

    fn vector_dot(
        vector: U32x4,
        quads: &[F32x4],
        first_quad: usize,
        fp4: *const f32,
        scales: [f32; 2],
    ) -> f32 {
        let words = vector.0;
        let first_block = word_dot(words[0], quads, first_quad, fp4)
            + word_dot(words[1], quads, first_quad + QUADS_PER_WORD, fp4);
        let second_block = word_dot(words[2], quads, first_quad + 2 * QUADS_PER_WORD, fp4)
            + word_dot(words[3], quads, first_quad + 3 * QUADS_PER_WORD, fp4);
        scales[0] * first_block + scales[1] * second_block
    }

    fn expert_records<'a>(
        home: u32,
        vram_records: &'a [u32],
        pinned_records: &'a [u32],
    ) -> &'a [u32] {
        if (home & PINNED_HOME) == 0 {
            vram_records
        } else {
            pinned_records
        }
    }

    fn expert_slot(home: u32) -> usize {
        (home & !PINNED_HOME) as usize
    }

    fn picked_ranks(plan: &[u32], distinct_expert: usize) -> [u32; ROUND_WIDTH] {
        let mut ranks = [NO_RANK; ROUND_WIDTH];
        for (column, rank) in ranks.iter_mut().enumerate() {
            *rank = plan[PLAN_RANKS + distinct_expert * ROUND_WIDTH + column];
        }
        ranks
    }

    #[kernel]
    pub fn experts_gate_up(
        vram_records: &[u32],
        pinned_records: &[u32],
        x: &[f32],
        plan: &[u32],
        factors: &[f32],
        record_bytes: u32,
        mut act: DisjointSlice<f32>,
    ) {
        static mut FP4: SharedArray<f32, FP4_CODES> = SharedArray::UNINIT;
        static mut FP8: SharedArray<f32, FP8_CODES> = SharedArray::UNINIT;
        let distinct = plan[PLAN_COUNT] as usize;
        let inner = act.len() / MOST_DISTINCT;
        let fp4 = unsafe { &raw mut FP4[0] };
        let fp8 = unsafe { &raw mut FP8[0] };
        fill_tables(fp4, fp8);
        thread::sync_threads();
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let columns = plan[PLAN_COLUMNS] as usize;
        let hidden = x.len() / columns;
        let quads_per_column = hidden / FLOATS_PER_QUAD;
        let lane = warp::lane_id() as usize;
        let warps = distinct * inner;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let distinct_expert = warp_number / inner;
            let row = warp_number % inner;
            let home = plan[PLAN_HOMES + distinct_expert];
            let records = expert_records(home, vram_records, pinned_records);
            let codes = match as_vectors::<U32x4>(records) {
                Some(codes) => codes,
                None => return,
            };
            let record = expert_slot(home) * record_bytes as usize;
            let row_bytes = hidden / CODES_PER_BYTE;
            let row_blocks = hidden / NVFP4_BLOCK;
            let scales_at = record + inner * hidden;
            let gate_vectors = (record + row * row_bytes) / VECTOR_BYTES;
            let up_vectors = (record + (inner + row) * row_bytes) / VECTOR_BYTES;
            let gate_scales = scales_at + row * row_blocks;
            let up_scales = scales_at + (inner + row) * row_blocks;
            let vectors = row_bytes / VECTOR_BYTES;
            let ranks = picked_ranks(plan, distinct_expert);
            let mut gate = [0.0f32; ROUND_WIDTH];
            let mut up = [0.0f32; ROUND_WIDTH];
            let mut vector = lane;
            while vector < vectors {
                let first_quad = vector * QUADS_PER_VECTOR;
                let gate_block = gate_scales + vector * BLOCKS_PER_VECTOR;
                let up_block = up_scales + vector * BLOCKS_PER_VECTOR;
                for (column, rank) in ranks.iter().enumerate() {
                    if *rank != NO_RANK {
                        let column_quad = column * quads_per_column + first_quad;
                        gate[column] += vector_dot(
                            codes[gate_vectors + vector],
                            quads,
                            column_quad,
                            fp4,
                            block_scales(fp8, records, gate_block),
                        );
                        up[column] += vector_dot(
                            codes[up_vectors + vector],
                            quads,
                            column_quad,
                            fp4,
                            block_scales(fp8, records, up_block),
                        );
                    }
                }
                vector += WARP_SIZE;
            }
            let gate_totals = reduce_columns(gate, columns);
            let up_totals = reduce_columns(up, columns);
            let tensor_scale = factors[distinct_expert];
            for (column, rank) in ranks.iter().enumerate() {
                if *rank != NO_RANK && lane == 0 {
                    let gate_total = gate_totals[column] * tensor_scale;
                    let up_total = up_totals[column] * tensor_scale;
                    let value = silu(gate_total) * up_total;
                    let slot = column * CHOSEN_EXPERTS + *rank as usize;
                    unsafe { act.as_mut_ptr().add(slot * inner + row).write(value) };
                }
            }
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    #[kernel]
    pub fn experts_down(
        vram_records: &[u32],
        pinned_records: &[u32],
        act: &[f32],
        plan: &[u32],
        factors: &[f32],
        record_bytes: u32,
        mut out: DisjointSlice<f32>,
    ) {
        static mut FP4: SharedArray<f32, FP4_CODES> = SharedArray::UNINIT;
        static mut FP8: SharedArray<f32, FP8_CODES> = SharedArray::UNINIT;
        let distinct = plan[PLAN_COUNT] as usize;
        let hidden = out.len() / MOST_DISTINCT;
        let warps_per_expert = hidden / ROWS_PER_WARP;
        let fp4 = unsafe { &raw mut FP4[0] };
        let fp8 = unsafe { &raw mut FP8[0] };
        fill_tables(fp4, fp8);
        thread::sync_threads();
        let quads = match as_vectors::<F32x4>(act) {
            Some(quads) => quads,
            None => return,
        };
        let columns = plan[PLAN_COLUMNS] as usize;
        let inner = act.len() / MOST_DISTINCT;
        let lane = warp::lane_id() as usize;
        let lane_in_half = lane % HALF_WARP;
        let warps = distinct * warps_per_expert;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let distinct_expert = warp_number / warps_per_expert;
            let row = (warp_number % warps_per_expert) * ROWS_PER_WARP + lane / HALF_WARP;
            let home = plan[PLAN_HOMES + distinct_expert];
            let records = expert_records(home, vram_records, pinned_records);
            let codes = match as_vectors::<U32x4>(records) {
                Some(codes) => codes,
                None => return,
            };
            let record = expert_slot(home) * record_bytes as usize;
            let gate_up_codes = inner * hidden;
            let gate_up_scales = 2 * inner * hidden / NVFP4_BLOCK;
            let down_codes_at = record + gate_up_codes + gate_up_scales;
            let down_scales_at = down_codes_at + hidden * inner / CODES_PER_BYTE;
            let row_bytes = inner / CODES_PER_BYTE;
            let row_blocks = inner / NVFP4_BLOCK;
            let code_vectors = (down_codes_at + row * row_bytes) / VECTOR_BYTES;
            let scales_at = down_scales_at + row * row_blocks;
            let quads_per_slot = inner / FLOATS_PER_QUAD;
            let vectors = row_bytes / VECTOR_BYTES;
            let ranks = picked_ranks(plan, distinct_expert);
            let mut sums = [0.0f32; ROUND_WIDTH];
            let mut vector = lane_in_half;
            while vector < vectors {
                let block = scales_at + vector * BLOCKS_PER_VECTOR;
                for (column, rank) in ranks.iter().enumerate() {
                    if *rank != NO_RANK {
                        let slot = column * CHOSEN_EXPERTS + *rank as usize;
                        let first_quad = slot * quads_per_slot + vector * QUADS_PER_VECTOR;
                        sums[column] += vector_dot(
                            codes[code_vectors + vector],
                            quads,
                            first_quad,
                            fp4,
                            block_scales(fp8, records, block),
                        );
                    }
                }
                vector += HALF_WARP;
            }
            let totals = reduce_half_columns(sums, columns);
            let tensor_scale = factors[FACTOR_DOWN + distinct_expert];
            for (column, rank) in ranks.iter().enumerate() {
                if *rank != NO_RANK && lane_in_half == 0 {
                    let slot = column * CHOSEN_EXPERTS + *rank as usize;
                    let value = totals[column] * tensor_scale;
                    unsafe { out.as_mut_ptr().add(slot * hidden + row).write(value) };
                }
            }
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    const TILE_ROWS: usize = 16;
    const HALF_TILE_ROWS: usize = 8;
    const LANES_PER_COLUMN: usize = 4;
    pub const TILE_VALUES: usize = 64;

    #[derive(Clone, Copy)]
    struct TileRun {
        first: u32,
        second: u32,
        scale: f32,
    }

    #[derive(Clone, Copy)]
    struct TileMatrix {
        codes: usize,
        row_bytes: usize,
        scales: usize,
        row_blocks: usize,
    }

    fn tile_run(
        records: &[u32],
        matrix: TileMatrix,
        row: usize,
        group: usize,
        quad: usize,
    ) -> TileRun {
        let codes_at = matrix.codes
            + row * matrix.row_bytes
            + group * TILE_VALUES / CODES_PER_BYTE
            + quad * NVFP4_BLOCK / CODES_PER_BYTE;
        let scale_at =
            matrix.scales + row * matrix.row_blocks + group * TILE_VALUES / NVFP4_BLOCK + quad;
        TileRun {
            first: records[codes_at / WORD_BYTES],
            second: records[codes_at / WORD_BYTES + 1],
            scale: from_fp8(byte_at(records, scale_at)),
        }
    }

    fn run_pair(run: TileRun, byte: usize) -> u32 {
        let word = if byte < WORD_BYTES {
            run.first
        } else {
            run.second
        };
        let codes = (word >> (8 * (byte % WORD_BYTES))) as u8;
        let low = from_fp4(codes & CODE_MASK) * run.scale;
        let high = from_fp4(codes >> CODE_BITS) * run.scale;
        cuda_device::convert::cvt_f16x2_f32(low, high)
    }

    fn k16_product(lo: TileRun, hi: TileRun, byte: usize, b: [u32; 2]) -> [f32; 4] {
        let a = [
            run_pair(lo, byte),
            run_pair(hi, byte),
            run_pair(lo, byte + 1),
            run_pair(hi, byte + 1),
        ];
        unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16([0.0; 4], a, b) }
    }

    fn group_sums(lo: TileRun, hi: TileRun, b: [[u32; 2]; 4]) -> [f32; 4] {
        let c0 = k16_product(lo, hi, 0, b[0]);
        let c1 = k16_product(lo, hi, 2, b[1]);
        let c2 = k16_product(lo, hi, 4, b[2]);
        let c3 = k16_product(lo, hi, 6, b[3]);
        [
            (c0[0] + c1[0]) + (c2[0] + c3[0]),
            (c0[1] + c1[1]) + (c2[1] + c3[1]),
            (c0[2] + c1[2]) + (c2[2] + c3[2]),
            (c0[3] + c1[3]) + (c2[3] + c3[3]),
        ]
    }

    fn add_group(total: [f32; 4], group: [f32; 4]) -> [f32; 4] {
        [
            total[0] + group[0],
            total[1] + group[1],
            total[2] + group[2],
            total[3] + group[3],
        ]
    }

    fn activation_pair(x: &[f32], start: Option<usize>, at: usize) -> u32 {
        match start {
            Some(start) => cuda_device::convert::cvt_f16x2_f32(x[start + at], x[start + at + 1]),
            None => 0,
        }
    }

    fn activation_fragment(x: &[f32], start: Option<usize>, at: usize) -> [u32; 2] {
        [
            activation_pair(x, start, at),
            activation_pair(x, start, at + 2),
        ]
    }

    fn group_fragments(x: &[f32], start: Option<usize>, first: usize) -> [[u32; 2]; 4] {
        [
            activation_fragment(x, start, first),
            activation_fragment(x, start, first + 4),
            activation_fragment(x, start, first + 8),
            activation_fragment(x, start, first + 12),
        ]
    }

    fn gated(gate: f32, up: f32, scale: f32) -> f32 {
        silu(gate * scale) * (up * scale)
    }

    fn store_element(
        target: &mut DisjointSlice<f32>,
        plan: &[u32],
        distinct_expert: usize,
        column: usize,
        row: usize,
        width: usize,
        value: f32,
    ) {
        let rank = plan[PLAN_RANKS + distinct_expert * ROUND_WIDTH + column];
        if rank != NO_RANK {
            let at = (column * CHOSEN_EXPERTS + rank as usize) * width + row;
            if at < target.len() {
                unsafe { target.as_mut_ptr().add(at).write(value) };
            }
        }
    }

    #[kernel]
    pub fn experts_gate_up_tiles(
        vram_records: &[u32],
        pinned_records: &[u32],
        x: &[f32],
        plan: &[u32],
        factors: &[f32],
        record_bytes: u32,
        mut act: DisjointSlice<f32>,
    ) {
        let distinct = plan[PLAN_COUNT] as usize;
        let inner = act.len() / MOST_DISTINCT;
        let columns = plan[PLAN_COLUMNS] as usize;
        let hidden = x.len() / columns;
        let lane = warp::lane_id() as usize;
        let lane_column = lane / LANES_PER_COLUMN;
        let quad = lane % LANES_PER_COLUMN;
        let start = if lane_column < columns {
            Some(lane_column * hidden)
        } else {
            None
        };
        let tiles = inner / TILE_ROWS;
        let warps = distinct * tiles;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let distinct_expert = warp_number / tiles;
            let tile_row = (warp_number % tiles) * TILE_ROWS;
            let home = plan[PLAN_HOMES + distinct_expert];
            let records = expert_records(home, vram_records, pinned_records);
            let record = expert_slot(home) * record_bytes as usize;
            let matrix = TileMatrix {
                codes: record,
                row_bytes: hidden / CODES_PER_BYTE,
                scales: record + inner * hidden,
                row_blocks: hidden / NVFP4_BLOCK,
            };
            let row = tile_row + lane_column;
            let mut gate = [0.0f32; 4];
            let mut up = [0.0f32; 4];
            for group in 0..hidden / TILE_VALUES {
                let b = group_fragments(x, start, group * TILE_VALUES + quad * NVFP4_BLOCK);
                let gate_lo = tile_run(records, matrix, row, group, quad);
                let gate_hi = tile_run(records, matrix, row + HALF_TILE_ROWS, group, quad);
                let up_lo = tile_run(records, matrix, inner + row, group, quad);
                let up_hi = tile_run(records, matrix, inner + row + HALF_TILE_ROWS, group, quad);
                gate = add_group(gate, group_sums(gate_lo, gate_hi, b));
                up = add_group(up, group_sums(up_lo, up_hi, b));
            }
            let scale = factors[distinct_expert];
            let column = 2 * quad;
            store_element(
                &mut act,
                plan,
                distinct_expert,
                column,
                row,
                inner,
                gated(gate[0], up[0], scale),
            );
            store_element(
                &mut act,
                plan,
                distinct_expert,
                column + 1,
                row,
                inner,
                gated(gate[1], up[1], scale),
            );
            store_element(
                &mut act,
                plan,
                distinct_expert,
                column,
                row + HALF_TILE_ROWS,
                inner,
                gated(gate[2], up[2], scale),
            );
            store_element(
                &mut act,
                plan,
                distinct_expert,
                column + 1,
                row + HALF_TILE_ROWS,
                inner,
                gated(gate[3], up[3], scale),
            );
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    #[kernel]
    pub fn experts_down_tiles(
        vram_records: &[u32],
        pinned_records: &[u32],
        act: &[f32],
        plan: &[u32],
        factors: &[f32],
        record_bytes: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let distinct = plan[PLAN_COUNT] as usize;
        let hidden = out.len() / MOST_DISTINCT;
        let inner = act.len() / MOST_DISTINCT;
        let lane = warp::lane_id() as usize;
        let lane_column = lane / LANES_PER_COLUMN;
        let quad = lane % LANES_PER_COLUMN;
        let tiles = hidden / TILE_ROWS;
        let warps = distinct * tiles;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let distinct_expert = warp_number / tiles;
            let tile_row = (warp_number % tiles) * TILE_ROWS;
            let home = plan[PLAN_HOMES + distinct_expert];
            let records = expert_records(home, vram_records, pinned_records);
            let record = expert_slot(home) * record_bytes as usize;
            let codes = record + inner * hidden + 2 * inner * hidden / NVFP4_BLOCK;
            let matrix = TileMatrix {
                codes,
                row_bytes: inner / CODES_PER_BYTE,
                scales: codes + hidden * inner / CODES_PER_BYTE,
                row_blocks: inner / NVFP4_BLOCK,
            };
            let rank = plan[PLAN_RANKS + distinct_expert * ROUND_WIDTH + lane_column];
            let start = if rank == NO_RANK {
                None
            } else {
                Some((lane_column * CHOSEN_EXPERTS + rank as usize) * inner)
            };
            let row = tile_row + lane_column;
            let mut total = [0.0f32; 4];
            for group in 0..inner / TILE_VALUES {
                let b = group_fragments(act, start, group * TILE_VALUES + quad * NVFP4_BLOCK);
                let lo = tile_run(records, matrix, row, group, quad);
                let hi = tile_run(records, matrix, row + HALF_TILE_ROWS, group, quad);
                total = add_group(total, group_sums(lo, hi, b));
            }
            let scale = factors[FACTOR_DOWN + distinct_expert];
            let column = 2 * quad;
            store_element(
                &mut out,
                plan,
                distinct_expert,
                column,
                row,
                hidden,
                total[0] * scale,
            );
            store_element(
                &mut out,
                plan,
                distinct_expert,
                column + 1,
                row,
                hidden,
                total[1] * scale,
            );
            store_element(
                &mut out,
                plan,
                distinct_expert,
                column,
                row + HALF_TILE_ROWS,
                hidden,
                total[2] * scale,
            );
            store_element(
                &mut out,
                plan,
                distinct_expert,
                column + 1,
                row + HALF_TILE_ROWS,
                hidden,
                total[3] * scale,
            );
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    fn rank_in_column(logits: &[f32], experts: usize, column: usize, t: usize) -> u32 {
        let score = logits[column * experts + t];
        let mut rank: usize = 0;
        for (number, other) in logits
            .iter()
            .skip(column * experts)
            .take(experts)
            .enumerate()
        {
            if *other > score || (*other == score && number < t) {
                rank += 1;
            }
        }
        if rank < CHOSEN_EXPERTS {
            rank as u32
        } else {
            NO_RANK
        }
    }

    fn ranks_of(logits: &[f32], experts: usize, columns: usize, t: usize) -> [u32; ROUND_WIDTH] {
        let mut ranks = [NO_RANK; ROUND_WIDTH];
        for (column, rank) in ranks.iter_mut().enumerate() {
            if column < columns {
                *rank = rank_in_column(logits, experts, column, t);
            }
        }
        ranks
    }

    fn count_picks(ranks: &[u32; ROUND_WIDTH]) -> u32 {
        let mut picks: u32 = 0;
        for rank in ranks {
            if *rank != NO_RANK {
                picks += 1;
            }
        }
        picks
    }

    fn flags_below(flags: *const u32, end: usize) -> u32 {
        let mut count: u32 = 0;
        for number in 0..end {
            count += unsafe { flags.add(number).read() };
        }
        count
    }

    #[kernel]
    pub fn pick_experts(
        logits: &[f32],
        gate_up_scales: &[f32],
        down_scales: &[f32],
        homes: &[u32],
        mut plan: DisjointSlice<u32>,
        mut factors: DisjointSlice<f32>,
        mut counts: DisjointSlice<u32>,
    ) {
        static mut RANKED: SharedArray<f32, MOST_DISTINCT> = SharedArray::UNINIT;
        static mut PICKED: SharedArray<u32, BLOCK_THREADS> = SharedArray::UNINIT;
        let t = thread::threadIdx_x() as usize;
        let experts = gate_up_scales.len();
        let columns = logits.len() / experts;
        let ranks = if t < experts {
            ranks_of(logits, experts, columns, t)
        } else {
            [NO_RANK; ROUND_WIDTH]
        };
        let picks = count_picks(&ranks);
        unsafe { (&raw mut PICKED[t]).write(u32::from(picks > 0)) };
        for (column, rank) in ranks.iter().enumerate() {
            if *rank != NO_RANK {
                let score = logits[column * experts + t];
                unsafe { (&raw mut RANKED[column * CHOSEN_EXPERTS + *rank as usize]).write(score) };
            }
        }
        thread::sync_threads();
        let flags = unsafe { &raw const PICKED[0] };
        if t == 0 {
            unsafe {
                plan.as_mut_ptr()
                    .add(PLAN_COUNT)
                    .write(flags_below(flags, experts));
                plan.as_mut_ptr().add(PLAN_COLUMNS).write(columns as u32);
            }
        }
        if t < columns {
            let row = unsafe { &raw const RANKED[t * CHOSEN_EXPERTS] };
            let largest = unsafe { row.read() };
            let mut total: f32 = 0.0;
            for rank in 0..CHOSEN_EXPERTS {
                total += (unsafe { row.add(rank).read() } - largest).exp();
            }
            for rank in 0..CHOSEN_EXPERTS {
                let weight = (unsafe { row.add(rank).read() } - largest).exp();
                unsafe {
                    factors
                        .as_mut_ptr()
                        .add(FACTOR_WEIGHT + t * CHOSEN_EXPERTS + rank)
                        .write(weight / total)
                };
            }
        }
        if picks > 0 {
            let position = flags_below(flags, t) as usize;
            unsafe {
                plan.as_mut_ptr().add(PLAN_HOMES + position).write(homes[t]);
                factors.as_mut_ptr().add(position).write(gate_up_scales[t]);
                factors
                    .as_mut_ptr()
                    .add(FACTOR_DOWN + position)
                    .write(down_scales[t]);
            }
            for (column, rank) in ranks.iter().enumerate() {
                unsafe {
                    plan.as_mut_ptr()
                        .add(PLAN_RANKS + position * ROUND_WIDTH + column)
                        .write(*rank)
                };
            }
            unsafe {
                let pick_slot = counts.as_mut_ptr().add(t);
                pick_slot.write(pick_slot.read() + picks);
                let read_slot = counts.as_mut_ptr().add(experts + t);
                read_slot.write(read_slot.read() + 1);
            }
        }
    }

    #[kernel]
    pub fn moe_combine(
        out: &[f32],
        factors: &[f32],
        shared: &[f32],
        gate_logit: &[f32],
        mut block: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let hidden = out.len() / MOST_DISTINCT;
        let slot = match block.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let column = i / hidden;
        let position = i % hidden;
        let mut sum: f32 = 0.0;
        for rank in 0..CHOSEN_EXPERTS {
            let expert = column * CHOSEN_EXPERTS + rank;
            sum += factors[FACTOR_WEIGHT + expert] * out[expert * hidden + position];
        }
        *slot = sum + sigmoid(gate_logit[column]) * shared[i];
    }

    fn put<T>(slots: &mut DisjointSlice<T>, index: usize, value: T) {
        if index < slots.len() {
            unsafe { slots.as_mut_ptr().add(index).write(value) };
        }
    }

    fn word_at(mailbox: &mut DisjointSlice<u32>, index: usize) -> u32 {
        if index < mailbox.len() {
            unsafe { mailbox.as_mut_ptr().add(index).read_volatile() }
        } else {
            0
        }
    }

    fn compact_vram(
        picked_plan: &[u32],
        picked_factors: &[f32],
        plan: &mut DisjointSlice<u32>,
        factors: &mut DisjointSlice<f32>,
    ) {
        let distinct = picked_plan[PLAN_COUNT] as usize;
        let mut vram = 0;
        for position in 0..distinct {
            let home = picked_plan[PLAN_HOMES + position];
            if (home & PINNED_HOME) == 0 {
                put(plan, PLAN_HOMES + vram, home);
                for column in 0..ROUND_WIDTH {
                    let rank = picked_plan[PLAN_RANKS + position * ROUND_WIDTH + column];
                    put(plan, PLAN_RANKS + vram * ROUND_WIDTH + column, rank);
                }
                put(factors, vram, picked_factors[position]);
                put(
                    factors,
                    FACTOR_DOWN + vram,
                    picked_factors[FACTOR_DOWN + position],
                );
                vram += 1;
            }
        }
        put(plan, PLAN_COUNT, vram as u32);
        put(plan, PLAN_COLUMNS, picked_plan[PLAN_COLUMNS]);
    }

    #[kernel]
    pub fn split_for_host(
        picked_plan: &[u32],
        picked_factors: &[f32],
        x: &[f32],
        mut plan: DisjointSlice<u32>,
        mut factors: DisjointSlice<f32>,
        mut mailbox: DisjointSlice<u32>,
        group: u32,
    ) {
        let t = thread::threadIdx_x() as usize;
        let mut index = t;
        while index < picked_plan.len() {
            put(&mut mailbox, BOX_PLAN + index, picked_plan[index]);
            index += BLOCK_THREADS;
        }
        index = t;
        while index < picked_factors.len() {
            put(
                &mut mailbox,
                BOX_FACTORS + index,
                picked_factors[index].to_bits(),
            );
            if index >= FACTOR_WEIGHT {
                put(&mut factors, index, picked_factors[index]);
            }
            index += BLOCK_THREADS;
        }
        index = t;
        while index < x.len() {
            put(&mut mailbox, BOX_INPUT + index, x[index].to_bits());
            index += BLOCK_THREADS;
        }
        index = t;
        while index < MOST_DISTINCT {
            put(&mut mailbox, BOX_SERVED + index, 0);
            index += BLOCK_THREADS;
        }
        cuda_device::fence::threadfence_system();
        thread::sync_threads();
        if t == 0 {
            compact_vram(picked_plan, picked_factors, &mut plan, &mut factors);
            put(&mut mailbox, BOX_GROUP, group);
            let sequence = word_at(&mut mailbox, BOX_SEQUENCE) + 1;
            put(&mut mailbox, BOX_SEQUENCE, sequence);
        }
    }

    #[kernel]
    pub fn wait_for_host(mut mailbox: DisjointSlice<u32>, polls: u32) {
        let sequence = word_at(&mut mailbox, BOX_SEQUENCE);
        let mut left = polls;
        while word_at(&mut mailbox, BOX_DONE) != sequence {
            if left == 0 {
                put(&mut mailbox, BOX_ERROR, 1);
                return;
            }
            left -= 1;
            unsafe { cuda_device::barrier::nanosleep(1000) };
        }
    }

    #[kernel]
    pub fn merge_from_host(mailbox: &[u32], output_at: u32, mut out: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let hidden = out.len() / MOST_DISTINCT;
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        if mailbox[BOX_SERVED + i / hidden] != 0 {
            *slot = f32::from_bits(mailbox[output_at as usize + i]);
        }
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }

    fn signed_root(gate: f32) -> f32 {
        let root = gate.abs().max(GATE_FLOOR).sqrt();
        if gate > 0.0 {
            root
        } else if gate < 0.0 {
            -root
        } else {
            0.0
        }
    }

    #[kernel]
    pub fn scaled_silu(x: &[f32], divisor: f32, mut out: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = silu(x[i] / divisor);
    }

    #[kernel]
    pub fn rms_norm_groups(
        x: &[f32],
        weight: &[f32],
        group: u32,
        eps: f32,
        mut out: DisjointSlice<f32>,
    ) {
        static mut WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        let group_index = thread::blockIdx_x() as usize;
        let thread_index = thread::threadIdx_x() as usize;
        let group = group as usize;
        let first = group_index * group;
        let mut square_sum: f32 = 0.0;
        let mut offset = thread_index;
        while offset < group {
            let value = x[first + offset];
            square_sum += value * value;
            offset += BLOCK_THREADS;
        }
        let total = warp::reduce_sum_f32(square_sum);
        if warp::lane_id() == 0 {
            unsafe { (&raw mut WARP_TOTALS[thread_index / WARP_SIZE]).write(total) };
        }
        thread::sync_threads();
        let mut group_sum: f32 = 0.0;
        for warp_index in 0..WARPS_PER_BLOCK {
            group_sum += unsafe { (&raw const WARP_TOTALS[warp_index]).read() };
        }
        let scale = 1.0 / (group_sum / group as f32 + eps).sqrt();
        offset = thread_index;
        while offset < group {
            let at = first + offset;
            unsafe {
                *out.as_mut_ptr().add(at) = x[at] * scale * (1.0 + weight[at % weight.len()])
            };
            offset += BLOCK_THREADS;
        }
    }

    #[kernel]
    pub fn hyper_mix_sum(
        up: &[f32],
        normed: &[f32],
        hc_count: f32,
        columns: u32,
        mut mixed: DisjointSlice<f32>,
    ) {
        let mixed_len = mixed.len();
        let hidden = mixed_len / columns as usize;
        let streams = up.len() / mixed_len;
        let index = thread::index_1d();
        let j = index.get();
        let slot = match mixed.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let column = j / hidden;
        let within = j % hidden;
        let mut total: f32 = 0.0;
        for stream in 0..streams {
            let at = column * streams * hidden + stream * hidden + within;
            total += sigmoid(up[at]) * normed[at] / hc_count;
        }
        *slot = total;
    }

    #[kernel]
    pub fn hyper_inject(
        x: &[f32],
        block: &[f32],
        logits: &[f32],
        hc_count: f32,
        columns: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let streams = hc_count as usize;
        let hidden = block.len() / columns as usize;
        let column = i / (streams * hidden);
        let weight = INJECT_MAX * sigmoid(logits[i / hidden] / hc_count);
        *slot = x[i] + weight * block[column * hidden + i % hidden];
    }

    #[kernel]
    pub fn hyper_inject_norm(
        x: &[f32],
        block: &[f32],
        logits: &[f32],
        norm_weight: &[f32],
        eps: f32,
        mut out: DisjointSlice<f32>,
        mut normed: DisjointSlice<f32>,
    ) {
        static mut WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        let group_index = thread::blockIdx_x() as usize;
        if group_index >= logits.len() {
            return;
        }
        let thread_index = thread::threadIdx_x() as usize;
        let streams = x.len() / block.len();
        let columns = logits.len() / streams;
        let group = block.len() / columns;
        let first = group_index * group;
        let block_first = group_index / streams * group;
        let weight = INJECT_MAX * sigmoid(logits[group_index] / streams as f32);
        let mut square_sum: f32 = 0.0;
        let mut offset = thread_index;
        while offset < group {
            let value = x[first + offset] + weight * block[block_first + offset];
            unsafe { *out.as_mut_ptr().add(first + offset) = value };
            square_sum += value * value;
            offset += BLOCK_THREADS;
        }
        let total = warp::reduce_sum_f32(square_sum);
        if warp::lane_id() == 0 {
            unsafe { (&raw mut WARP_TOTALS[thread_index / WARP_SIZE]).write(total) };
        }
        thread::sync_threads();
        let mut group_sum: f32 = 0.0;
        for warp_index in 0..WARPS_PER_BLOCK {
            group_sum += unsafe { (&raw const WARP_TOTALS[warp_index]).read() };
        }
        let scale = 1.0 / (group_sum / group as f32 + eps).sqrt();
        offset = thread_index;
        while offset < group {
            let at = first + offset;
            let value = unsafe { *out.as_mut_ptr().add(at) };
            unsafe {
                *normed.as_mut_ptr().add(at) =
                    value * scale * (1.0 + norm_weight[at % norm_weight.len()])
            };
            offset += BLOCK_THREADS;
        }
    }

    #[kernel]
    pub fn add(a: &[f32], b: &[f32], mut out: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = a[i] + b[i];
    }

    #[kernel]
    pub fn ple_gated_value(
        key_normed: &[f32],
        query_normed: &[f32],
        value: &[f32],
        columns: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let out_len = out.len();
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let hidden = value.len() / columns as usize;
        let streams = out_len / value.len();
        let column = i / (streams * hidden);
        let first = i / hidden * hidden;
        let mut dot: f32 = 0.0;
        for offset in 0..hidden {
            dot += key_normed[first + offset] * query_normed[first + offset];
        }
        let gate = dot / (hidden as f32).sqrt();
        let weight = sigmoid(signed_root(gate));
        *slot = weight * value[column * hidden + i % hidden];
    }

    #[kernel]
    pub fn conv_silu(
        x: &[f32],
        taps: &[f32],
        kernel_size: u32,
        dilation: u32,
        history: &[f32],
        mut out: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let channel = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let size = kernel_size as usize;
        let dilation = dilation as usize;
        let base = channel * (size - 1) * dilation;
        let mut past_sum: f32 = 0.0;
        for tap in 0..size - 1 {
            past_sum += taps[channel * size + tap] * history[base + tap * dilation];
        }
        *slot = silu(past_sum + taps[channel * size + size - 1] * x[channel]);
    }

    #[kernel]
    pub fn shift_history(x: &[f32], history: &[f32], mut next: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match next.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let len = history.len() / x.len();
        let channel = i / len;
        let at = i % len;
        *slot = if at + 1 < len {
            history[i + 1]
        } else {
            x[channel]
        };
    }

    fn softplus(x: f32) -> f32 {
        if x > SOFTPLUS_THRESHOLD {
            x
        } else {
            (1.0 + x.exp()).ln()
        }
    }

    #[kernel]
    pub fn delta_net_step(
        mixed: &[f32],
        b: &[f32],
        a: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        mut memory: DisjointSlice<f32>,
        mut core: DisjointSlice<f32>,
    ) {
        static mut WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f32, BLOCK_THREADS> = SharedArray::UNINIT;
        static mut DELTAS: SharedArray<f32, BLOCK_THREADS> = SharedArray::UNINIT;
        let value_heads = b.len();
        let value_dim = core.len() / value_heads;
        let key_dim = memory.len() / core.len();
        let key_heads = (mixed.len() - core.len()) / (2 * key_dim);
        let key_size = key_heads * key_dim;
        let slices = thread::gridDim_x() as usize / value_heads;
        let block = thread::blockIdx_x() as usize;
        let head = block / slices;
        if head >= value_heads {
            return;
        }
        let slice = block % slices;
        let width = value_dim / slices;
        let thread_index = thread::threadIdx_x() as usize;
        let within = thread_index % width;
        let part = thread_index / width;
        let parts = BLOCK_THREADS / width;
        let column = slice * width + within;
        let key_head = head / (value_heads / key_heads);
        let query_first = key_head * key_dim;
        let key_first = key_size + query_first;
        let norm_half = BLOCK_THREADS / 2;
        let norm_first = if thread_index < norm_half {
            key_first
        } else {
            query_first
        };
        let mut square_sum: f32 = 0.0;
        let mut element = thread_index % norm_half;
        while element < key_dim {
            let value = mixed[norm_first + element];
            square_sum += value * value;
            element += norm_half;
        }
        let square_total = warp::reduce_sum_f32(square_sum);
        if warp::lane_id() == 0 {
            unsafe { (&raw mut WARP_TOTALS[thread_index / WARP_SIZE]).write(square_total) };
        }
        thread::sync_threads();
        let mut key_total: f32 = 0.0;
        let mut query_total: f32 = 0.0;
        for warp_index in 0..WARPS_PER_BLOCK / 2 {
            key_total += unsafe { (&raw const WARP_TOTALS[warp_index]).read() };
            query_total +=
                unsafe { (&raw const WARP_TOTALS[WARPS_PER_BLOCK / 2 + warp_index]).read() };
        }
        let key_scale = 1.0 / (key_total + L2_NORM_EPS).sqrt();
        let query_scale = 1.0 / (query_total + L2_NORM_EPS).sqrt();
        let query_root = (key_dim as f32).sqrt();
        let beta = sigmoid(b[head]);
        let decay = (-a_log[head].exp() * softplus(a[head] + dt_bias[head])).exp();
        let cells = memory.as_mut_ptr();
        let first = head * key_dim * value_dim + column;
        let mut remembered: f32 = 0.0;
        let mut k = part;
        while k < key_dim {
            let cell = first + k * value_dim;
            let decayed = unsafe { *cells.add(cell) } * decay;
            unsafe { *cells.add(cell) = decayed };
            remembered += mixed[key_first + k] * key_scale * decayed;
            k += parts;
        }
        unsafe { (&raw mut SUMS[thread_index]).write(remembered) };
        thread::sync_threads();
        if part == 0 {
            let mut remembered_total: f32 = 0.0;
            for sum_part in 0..parts {
                remembered_total += unsafe { (&raw const SUMS[sum_part * width + within]).read() };
            }
            let value = mixed[2 * key_size + head * value_dim + column];
            unsafe { (&raw mut DELTAS[within]).write((value - remembered_total) * beta) };
        }
        thread::sync_threads();
        let delta = unsafe { (&raw const DELTAS[within]).read() };
        let mut out: f32 = 0.0;
        k = part;
        while k < key_dim {
            let cell = first + k * value_dim;
            let key = mixed[key_first + k] * key_scale;
            let query = mixed[query_first + k] * query_scale / query_root;
            let next = unsafe { *cells.add(cell) } + key * delta;
            unsafe { *cells.add(cell) = next };
            out += query * next;
            k += parts;
        }
        unsafe { (&raw mut SUMS[thread_index]).write(out) };
        thread::sync_threads();
        if part == 0 {
            let mut out_total: f32 = 0.0;
            for sum_part in 0..parts {
                out_total += unsafe { (&raw const SUMS[sum_part * width + within]).read() };
            }
            unsafe { *core.as_mut_ptr().add(head * value_dim + column) = out_total };
        }
    }

    #[kernel]
    pub fn delta_conv_columns(
        qkv: &[f32],
        taps: &[f32],
        kernel_size: u32,
        history: &[f32],
        columns: u32,
        mut conv: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let size = kernel_size as usize;
        let past = size - 1;
        let channels = history.len() / past;
        let column = i / channels;
        if column >= columns as usize {
            return;
        }
        let channel = i % channels;
        let slot = match conv.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let mut past_sum: f32 = 0.0;
        for tap in 0..past {
            let before = column + tap;
            let value = if before < past {
                history[channel * past + before]
            } else {
                qkv[(before - past) * channels + channel]
            };
            past_sum += taps[channel * size + tap] * value;
        }
        *slot = silu(past_sum + taps[channel * size + past] * qkv[column * channels + channel]);
    }

    #[kernel]
    pub fn delta_history_commit(
        qkv: &[f32],
        kernel_size: u32,
        channels: u32,
        count: u32,
        layers: u32,
        mut history: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let channel_count = channels as usize;
        let past = kernel_size as usize - 1;
        if i >= layers as usize * channel_count {
            return;
        }
        let layer = i / channel_count;
        let channel = i % channel_count;
        let first = layer * channel_count * past + channel * past;
        if first + past > history.len() {
            return;
        }
        let qkv_first = layer * CHUNK_COLUMNS * channel_count + channel;
        let cells = history.as_mut_ptr();
        for at in 0..past {
            let source = count as usize + at;
            let value = if source < past {
                unsafe { *cells.add(first + source) }
            } else {
                qkv[qkv_first + (source - past) * channel_count]
            };
            unsafe { *cells.add(first + at) = value };
        }
    }

    #[kernel]
    pub fn delta_net_columns(
        conv: &[f32],
        heads: &[f32],
        shape: &[u32],
        columns: u32,
        mode: u32,
        mut memory: DisjointSlice<f32>,
        mut core: DisjointSlice<f32>,
    ) {
        static mut WARP_TOTALS: SharedArray<f32, WARPS_PER_BLOCK> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f32, BLOCK_THREADS> = SharedArray::UNINIT;
        static mut DELTAS: SharedArray<f32, BLOCK_THREADS> = SharedArray::UNINIT;
        static mut CELLS: SharedArray<f32, STATE_SLICE> = SharedArray::UNINIT;
        let value_heads = shape[0] as usize;
        let key_heads = shape[1] as usize;
        let key_dim = shape[2] as usize;
        let value_dim = shape[3] as usize;
        let memory_len = memory.len();
        let memory_layer = value_heads * key_dim * value_dim;
        let layers = memory_len / memory_layer;
        let layer_heads = layers * value_heads;
        let slices = thread::gridDim_x() as usize / layer_heads;
        let block = thread::blockIdx_x() as usize;
        if slices == 0 || block >= layer_heads * slices {
            return;
        }
        let width = value_dim / slices;
        if key_dim * width > STATE_SLICE {
            return;
        }
        let per_layer = value_heads * slices;
        let layer = block / per_layer;
        let head = (block % per_layer) / slices;
        let slice = block % slices;
        let key_size = key_heads * key_dim;
        let channels = 2 * key_size + value_heads * value_dim;
        let conv_layer = CHUNK_COLUMNS * channels;
        let heads_layer = 2 * value_heads + 2 * CHUNK_COLUMNS * value_heads;
        let conv_first = layer * conv_layer;
        let heads_first = layer * heads_layer;
        let cell_first = layer * memory_layer + head * key_dim * value_dim + slice * width;
        let state_len = key_dim * width;
        let thread_index = thread::threadIdx_x() as usize;
        let within = thread_index % width;
        let part = thread_index / width;
        let parts = BLOCK_THREADS / width;
        let column = slice * width + within;
        let key_head = head / (value_heads / key_heads);
        let query_first = key_head * key_dim;
        let key_first = key_size + query_first;
        let norm_half = BLOCK_THREADS / 2;
        let cells = memory.as_mut_ptr();
        let mut loaded = thread_index;
        while loaded < state_len {
            let at = cell_first + (loaded / width) * value_dim + loaded % width;
            if at < memory_len {
                unsafe { (&raw mut CELLS[loaded]).write(*cells.add(at)) };
            }
            loaded += BLOCK_THREADS;
        }
        thread::sync_threads();
        for step_column in 0..columns as usize {
            let conv_at = conv_first + step_column * channels;
            let norm_start = if thread_index < norm_half {
                key_first
            } else {
                query_first
            };
            let mut square_sum: f32 = 0.0;
            let mut element = thread_index % norm_half;
            while element < key_dim {
                let value = conv[conv_at + norm_start + element];
                square_sum += value * value;
                element += norm_half;
            }
            let square_total = warp::reduce_sum_f32(square_sum);
            if warp::lane_id() == 0 {
                unsafe { (&raw mut WARP_TOTALS[thread_index / WARP_SIZE]).write(square_total) };
            }
            thread::sync_threads();
            let mut key_total: f32 = 0.0;
            let mut query_total: f32 = 0.0;
            for warp_index in 0..WARPS_PER_BLOCK / 2 {
                key_total += unsafe { (&raw const WARP_TOTALS[warp_index]).read() };
                query_total +=
                    unsafe { (&raw const WARP_TOTALS[WARPS_PER_BLOCK / 2 + warp_index]).read() };
            }
            let key_scale = 1.0 / (key_total + L2_NORM_EPS).sqrt();
            let query_scale = 1.0 / (query_total + L2_NORM_EPS).sqrt();
            let query_root = (key_dim as f32).sqrt();
            let beta_at = heads_first + 2 * value_heads + step_column * value_heads + head;
            let decay_at = beta_at + CHUNK_COLUMNS * value_heads;
            let beta = sigmoid(heads[beta_at]);
            let decay = (-heads[heads_first + head].exp()
                * softplus(heads[decay_at] + heads[heads_first + value_heads + head]))
            .exp();
            let mut remembered: f32 = 0.0;
            let mut k = part;
            while k < key_dim {
                let cell = k * width + within;
                let decayed = unsafe { (&raw const CELLS[cell]).read() } * decay;
                unsafe { (&raw mut CELLS[cell]).write(decayed) };
                remembered += conv[conv_at + key_first + k] * key_scale * decayed;
                k += parts;
            }
            unsafe { (&raw mut SUMS[thread_index]).write(remembered) };
            thread::sync_threads();
            if part == 0 {
                let mut remembered_total: f32 = 0.0;
                for sum_part in 0..parts {
                    remembered_total +=
                        unsafe { (&raw const SUMS[sum_part * width + within]).read() };
                }
                let value = conv[conv_at + 2 * key_size + head * value_dim + column];
                unsafe { (&raw mut DELTAS[within]).write((value - remembered_total) * beta) };
            }
            thread::sync_threads();
            let delta = unsafe { (&raw const DELTAS[within]).read() };
            let mut out: f32 = 0.0;
            k = part;
            while k < key_dim {
                let cell = k * width + within;
                let key = conv[conv_at + key_first + k] * key_scale;
                let query = conv[conv_at + query_first + k] * query_scale / query_root;
                let next = unsafe { (&raw const CELLS[cell]).read() } + key * delta;
                unsafe { (&raw mut CELLS[cell]).write(next) };
                out += query * next;
                k += parts;
            }
            unsafe { (&raw mut SUMS[thread_index]).write(out) };
            thread::sync_threads();
            if part == 0 {
                let mut out_total: f32 = 0.0;
                for sum_part in 0..parts {
                    out_total += unsafe { (&raw const SUMS[sum_part * width + within]).read() };
                }
                let index = step_column * value_heads * value_dim + head * value_dim + column;
                if mode != DELTA_COMMIT && index < core.len() {
                    unsafe { *core.as_mut_ptr().add(index) = out_total };
                }
            }
        }
        if mode != DELTA_WINDOW {
            let mut stored = thread_index;
            while stored < state_len {
                let at = cell_first + (stored / width) * value_dim + stored % width;
                if at < memory_len {
                    unsafe { *cells.add(at) = (&raw const CELLS[stored]).read() };
                }
                stored += BLOCK_THREADS;
            }
        }
    }

    #[kernel]
    pub fn gated_rms_norm(
        core: &[f32],
        gate: &[f32],
        weight: &[f32],
        eps: f32,
        mut out: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let size = weight.len();
        let first = i / size * size;
        let mut square_sum: f32 = 0.0;
        for offset in 0..size {
            let value = core[first + offset];
            square_sum += value * value;
        }
        let scale = 1.0 / (square_sum / size as f32 + eps).sqrt();
        *slot = weight[i % size] * core[i] * scale * sigmoid(gate[i]);
    }

    #[kernel]
    pub fn split_query_gate(
        query_gate: &[f32],
        head_dim: u32,
        mut query: DisjointSlice<f32>,
        mut gate: DisjointSlice<f32>,
    ) {
        let query_index = thread::index_1d();
        let i = query_index.get();
        let query_slot = match query.get_mut(query_index) {
            Some(slot) => slot,
            None => return,
        };
        let gate_slot = match gate.get_mut(thread::index_1d()) {
            Some(slot) => slot,
            None => return,
        };
        let head_dim = head_dim as usize;
        let head = i / head_dim;
        let at = head * 2 * head_dim + i % head_dim;
        *query_slot = query_gate[at];
        *gate_slot = query_gate[at + head_dim];
    }

    #[kernel]
    pub fn rotary(
        values: &[f32],
        inv_freq: &[f32],
        position: &[u32],
        head_dim: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let head_dim = head_dim as usize;
        let half = inv_freq.len();
        let head_first = i / head_dim * head_dim;
        let within = i - head_first;
        if within >= 2 * half {
            *slot = values[i];
            return;
        }
        let pair = within % half;
        let (sin, cos) = (position[0] as f32 * inv_freq[pair]).sin_cos();
        let low = values[head_first + pair];
        let high = values[head_first + pair + half];
        *slot = if within < half {
            low * cos - high * sin
        } else {
            high * cos + low * sin
        };
    }

    #[kernel]
    pub fn rotary_columns(
        values: &[f32],
        inv_freq: &[f32],
        positions: &[u32],
        head_dim: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let width = out.len() / positions.len();
        let index = thread::index_1d();
        let i = index.get();
        let column = i / width;
        if column >= positions.len() {
            return;
        }
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let head_dim = head_dim as usize;
        let half = inv_freq.len();
        let within = (i - column * width) % head_dim;
        let head_at = i - within;
        if within >= 2 * half {
            *slot = values[i];
            return;
        }
        let pair = within % half;
        let (sin, cos) = (positions[column] as f32 * inv_freq[pair]).sin_cos();
        let low = values[head_at + pair];
        let high = values[head_at + pair + half];
        *slot = if within < half {
            low * cos - high * sin
        } else {
            high * cos + low * sin
        };
    }

    #[kernel]
    pub fn kv_append(src: &[f32], position: &[u32], mut cache: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= src.len() {
            return;
        }
        let at = position[0] as usize * src.len() + i;
        if at >= cache.len() {
            return;
        }
        unsafe { *cache.as_mut_ptr().add(at) = src[i] };
    }

    #[kernel]
    pub fn kv_append_columns(src: &[f32], positions: &[u32], mut cache: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= src.len() {
            return;
        }
        let width = src.len() / positions.len();
        let column = i / width;
        if column >= positions.len() {
            return;
        }
        let local = i - column * width;
        let at = positions[column] as usize * width + local;
        if at >= cache.len() {
            return;
        }
        unsafe { *cache.as_mut_ptr().add(at) = src[i] };
    }

    #[device]
    fn fill_score_tile(
        query_head: *const f32,
        scores: *mut f32,
        keys: &[f32],
        layout: [usize; 4],
        tile: [usize; 2],
        scale: f32,
    ) {
        let [head_dim, kv_width, kv_first, within] = layout;
        let [tile_start, tile_len] = tile;
        let mut local = within;
        while local < tile_len {
            let key_first = (tile_start + local) * kv_width + kv_first;
            let mut dot: f32 = 0.0;
            for d in 0..head_dim {
                dot += unsafe { *query_head.add(d) } * keys[key_first + d];
            }
            unsafe { *scores.add(local) = dot * scale };
            local += head_dim;
        }
        thread::sync_threads();
    }

    #[device]
    fn attend_over_cache(
        query_head: *const f32,
        scores: *mut f32,
        keys: &[f32],
        values: &[f32],
        layout: [usize; 4],
        positions: usize,
    ) -> f32 {
        let [head_dim, kv_width, kv_first, within] = layout;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut largest = f32::NEG_INFINITY;
        let mut tile_start = 0;
        while tile_start < positions {
            let remaining = positions - tile_start;
            let tile_len = if remaining < SCORE_TILE {
                remaining
            } else {
                SCORE_TILE
            };
            fill_score_tile(
                query_head,
                scores,
                keys,
                layout,
                [tile_start, tile_len],
                scale,
            );
            for local in 0..tile_len {
                largest = largest.max(unsafe { *scores.add(local) });
            }
            thread::sync_threads();
            tile_start += SCORE_TILE;
        }
        let mut total: f32 = 0.0;
        let mut acc: f32 = 0.0;
        let mut tile_start = 0;
        while tile_start < positions {
            let remaining = positions - tile_start;
            let tile_len = if remaining < SCORE_TILE {
                remaining
            } else {
                SCORE_TILE
            };
            fill_score_tile(
                query_head,
                scores,
                keys,
                layout,
                [tile_start, tile_len],
                scale,
            );
            for local in 0..tile_len {
                let weight = (unsafe { *scores.add(local) } - largest).exp();
                total += weight;
                acc += weight * values[(tile_start + local) * kv_width + kv_first + within];
            }
            thread::sync_threads();
            tile_start += SCORE_TILE;
        }
        acc / total
    }

    #[kernel]
    pub fn attend(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        head_dim: u32,
        kv_width: u32,
        position: &[u32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut QUERY_HEAD: SharedArray<f32, MAX_HEAD_DIM> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f32, SCORE_TILE> = SharedArray::UNINIT;
        let head = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let head_dim = head_dim as usize;
        let kv_width = kv_width as usize;
        let heads_per_kv = query.len() / kv_width;
        let kv_first = head / heads_per_kv * head_dim;
        let positions = position[0] as usize + 1;
        unsafe { (&raw mut QUERY_HEAD[within]).write(query[head * head_dim + within]) };
        thread::sync_threads();
        let value = attend_over_cache(
            unsafe { &raw const QUERY_HEAD[0] },
            unsafe { &raw mut SCORES[0] },
            keys,
            values,
            [head_dim, kv_width, kv_first, within],
            positions,
        );
        unsafe { *out.as_mut_ptr().add(head * head_dim + within) = value };
    }

    #[kernel]
    pub fn attend_columns(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        head_dim: u32,
        kv_width: u32,
        positions: &[u32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut QUERY_HEAD: SharedArray<f32, MAX_HEAD_DIM> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f32, SCORE_TILE> = SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let head_dim = head_dim as usize;
        let kv_width = kv_width as usize;
        let columns = positions.len();
        let width = query.len() / columns;
        let heads = width / head_dim;
        let column = block / heads;
        let head = block % heads;
        if column >= columns {
            return;
        }
        let heads_per_kv = width / kv_width;
        let kv_first = head / heads_per_kv * head_dim;
        let count = positions[column] as usize + 1;
        unsafe {
            (&raw mut QUERY_HEAD[within]).write(query[column * width + head * head_dim + within])
        };
        thread::sync_threads();
        let value = attend_over_cache(
            unsafe { &raw const QUERY_HEAD[0] },
            unsafe { &raw mut SCORES[0] },
            keys,
            values,
            [head_dim, kv_width, kv_first, within],
            count,
        );
        let at = block * head_dim + within;
        if at >= out.len() {
            return;
        }
        unsafe { *out.as_mut_ptr().add(at) = value };
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn pick_experts_chunk(
        router: &[f32],
        gate_up_scales: &[f32],
        down_scales: &[f32],
        homes: &[u32],
        columns: u32,
        mut header: DisjointSlice<u32>,
        mut batch_tasks: DisjointSlice<u32>,
        mut slot_tokens: DisjointSlice<u32>,
        mut token_slots: DisjointSlice<u32>,
        mut token_weights: DisjointSlice<f32>,
    ) {
        let experts = gate_up_scales.len();
        let columns = columns as usize;
        let tid = thread::threadIdx_x() as usize;
        let mut col = tid;
        while col < columns {
            let row_start = col * experts;
            let mut chosen = [0usize; CHOSEN_EXPERTS];
            let mut chosen_logits = [f32::NEG_INFINITY; CHOSEN_EXPERTS];
            for rank in 0..CHOSEN_EXPERTS {
                let mut best_expert = 0usize;
                let mut best_logit = f32::NEG_INFINITY;
                for expert in 0..experts {
                    let mut already = false;
                    for &prev in &chosen[..rank] {
                        if prev == expert {
                            already = true;
                        }
                    }
                    if !already {
                        let logit = router[row_start + expert];
                        if logit > best_logit {
                            best_logit = logit;
                            best_expert = expert;
                        }
                    }
                }
                chosen[rank] = best_expert;
                chosen_logits[rank] = best_logit;
            }
            let largest = chosen_logits[0];
            let mut sum: f32 = 0.0;
            let mut weights = [0.0f32; CHOSEN_EXPERTS];
            for rank in 0..CHOSEN_EXPERTS {
                let w = (chosen_logits[rank] - largest).exp();
                weights[rank] = w;
                sum += w;
            }
            let inv_sum = 1.0 / sum;
            for rank in 0..CHOSEN_EXPERTS {
                let idx = col * CHOSEN_EXPERTS + rank;
                unsafe {
                    token_slots.as_mut_ptr().add(idx).write(chosen[rank] as u32);
                    token_weights
                        .as_mut_ptr()
                        .add(idx)
                        .write(weights[rank] * inv_sum);
                }
            }
            col += BLOCK_THREADS;
        }
        thread::sync_threads();
        if tid == 0 {
            let mut counts = [0u16; MAX_CHUNK_EXPERTS];
            let mut bases = [0u16; MAX_CHUNK_EXPERTS];
            let mut written = [0u16; MAX_CHUNK_EXPERTS];
            let total_picks = columns * CHOSEN_EXPERTS;
            for i in 0..total_picks {
                let e = unsafe { token_slots.as_mut_ptr().add(i).read() } as usize;
                counts[e] += 1;
            }
            let mut slot_cursor = 0usize;
            let mut batch_cursor = 0usize;
            for e in 0..experts {
                let count = counts[e] as usize;
                if count == 0 {
                    continue;
                }
                bases[e] = slot_cursor as u16;
                let gu_bits = gate_up_scales[e].to_bits();
                let down_bits = down_scales[e].to_bits();
                let home = homes[e];
                let b_at = batch_cursor * CHUNK_BATCH_WORDS;
                unsafe {
                    batch_tasks.as_mut_ptr().add(b_at).write(home);
                    batch_tasks
                        .as_mut_ptr()
                        .add(b_at + 1)
                        .write(slot_cursor as u32);
                    batch_tasks.as_mut_ptr().add(b_at + 2).write(count as u32);
                    batch_tasks.as_mut_ptr().add(b_at + 3).write(gu_bits);
                    batch_tasks.as_mut_ptr().add(b_at + 4).write(down_bits);
                }
                batch_cursor += 1;
                slot_cursor += count;
            }
            for t in 0..columns {
                for r in 0..CHOSEN_EXPERTS {
                    let idx = t * CHOSEN_EXPERTS + r;
                    let e = unsafe { token_slots.as_mut_ptr().add(idx).read() } as usize;
                    let pick_slot = bases[e] as usize + written[e] as usize;
                    written[e] += 1;
                    unsafe {
                        slot_tokens.as_mut_ptr().add(pick_slot).write(t as u32);
                        token_slots.as_mut_ptr().add(idx).write(pick_slot as u32);
                    }
                }
            }
            unsafe {
                header.as_mut_ptr().write(batch_cursor as u32);
                header.as_mut_ptr().add(1).write(columns as u32);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn experts_gate_up_chunk(
        vram_records: &[u32],
        pinned_records: &[u32],
        x: &[f32],
        header: &[u32],
        batch_tasks: &[u32],
        slot_tokens: &[u32],
        record_bytes: u32,
        inner: u32,
        hidden: u32,
        mut act: DisjointSlice<f32>,
    ) {
        static mut FP4: SharedArray<f32, FP4_CODES> = SharedArray::UNINIT;
        static mut FP8: SharedArray<f32, FP8_CODES> = SharedArray::UNINIT;
        let batches = header[0] as usize;
        let inner = inner as usize;
        let hidden = hidden as usize;
        let fp4 = unsafe { &raw mut FP4[0] };
        let fp8 = unsafe { &raw mut FP8[0] };
        fill_tables(fp4, fp8);
        thread::sync_threads();
        let quads = match as_vectors::<F32x4>(x) {
            Some(quads) => quads,
            None => return,
        };
        let quads_per_column = hidden / FLOATS_PER_QUAD;
        let lane = warp::lane_id() as usize;
        let warps = batches * inner;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let batch_idx = warp_number / inner;
            let row = warp_number % inner;
            let b_at = batch_idx * CHUNK_BATCH_WORDS;
            let home = batch_tasks[b_at];
            let slot_start = batch_tasks[b_at + 1] as usize;
            let count = batch_tasks[b_at + 2] as usize;
            let tensor_scale = f32::from_bits(batch_tasks[b_at + 3]);
            let records = expert_records(home, vram_records, pinned_records);
            let codes = match as_vectors::<U32x4>(records) {
                Some(codes) => codes,
                None => return,
            };
            let record = expert_slot(home) * record_bytes as usize;
            let row_bytes = hidden / CODES_PER_BYTE;
            let row_blocks = hidden / NVFP4_BLOCK;
            let scales_at = record + inner * hidden;
            let gate_vectors = (record + row * row_bytes) / VECTOR_BYTES;
            let up_vectors = (record + (inner + row) * row_bytes) / VECTOR_BYTES;
            let gate_scales = scales_at + row * row_blocks;
            let up_scales = scales_at + (inner + row) * row_blocks;
            let vectors = row_bytes / VECTOR_BYTES;
            const MAX_ROW_VECTORS: usize = 2;
            let mut gate_codes = [U32x4::splat(0); MAX_ROW_VECTORS];
            let mut up_codes = [U32x4::splat(0); MAX_ROW_VECTORS];
            let mut gate_scales_v = [[0.0f32; 2]; MAX_ROW_VECTORS];
            let mut up_scales_v = [[0.0f32; 2]; MAX_ROW_VECTORS];
            let mut v = 0usize;
            #[unroll]
            while v < MAX_ROW_VECTORS {
                let vector = lane + v * WARP_SIZE;
                if vector < vectors {
                    gate_codes[v] = codes[gate_vectors + vector];
                    up_codes[v] = codes[up_vectors + vector];
                    gate_scales_v[v] =
                        block_scales(fp8, records, gate_scales + vector * BLOCKS_PER_VECTOR);
                    up_scales_v[v] =
                        block_scales(fp8, records, up_scales + vector * BLOCKS_PER_VECTOR);
                }
                v += 1;
            }
            let mut group = 0usize;
            while group < count {
                let take = (count - group).min(CHUNK_BATCH);
                let mut batch_tokens = [0usize; CHUNK_BATCH];
                for k in 0..take {
                    batch_tokens[k] = slot_tokens[slot_start + group + k] as usize;
                }
                let mut gate = [0.0f32; CHUNK_BATCH];
                let mut up = [0.0f32; CHUNK_BATCH];
                let mut v = 0usize;
                #[unroll]
                while v < MAX_ROW_VECTORS {
                    let vector = lane + v * WARP_SIZE;
                    if vector < vectors {
                        let first_quad = vector * QUADS_PER_VECTOR;
                        let gate_code = gate_codes[v];
                        let up_code = up_codes[v];
                        let gate_bscales = gate_scales_v[v];
                        let up_bscales = up_scales_v[v];
                        for k in 0..take {
                            let column_quad = batch_tokens[k] * quads_per_column + first_quad;
                            gate[k] += vector_dot(gate_code, quads, column_quad, fp4, gate_bscales);
                            up[k] += vector_dot(up_code, quads, column_quad, fp4, up_bscales);
                        }
                    }
                    v += 1;
                }
                let gate_totals = reduce_columns(gate, take);
                let up_totals = reduce_columns(up, take);
                if lane == 0 {
                    for k in 0..take {
                        let gate_total = gate_totals[k] * tensor_scale;
                        let up_total = up_totals[k] * tensor_scale;
                        let value = silu(gate_total) * up_total;
                        let slot = slot_start + group + k;
                        unsafe { act.as_mut_ptr().add(slot * inner + row).write(value) };
                    }
                }
                group += CHUNK_BATCH;
            }
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn experts_down_chunk(
        vram_records: &[u32],
        pinned_records: &[u32],
        act: &[f32],
        header: &[u32],
        batch_tasks: &[u32],
        record_bytes: u32,
        inner: u32,
        hidden: u32,
        mut out: DisjointSlice<f32>,
    ) {
        static mut FP4: SharedArray<f32, FP4_CODES> = SharedArray::UNINIT;
        static mut FP8: SharedArray<f32, FP8_CODES> = SharedArray::UNINIT;
        let batches = header[0] as usize;
        let inner = inner as usize;
        let hidden = hidden as usize;
        let warps_per_expert = hidden / ROWS_PER_WARP;
        let fp4 = unsafe { &raw mut FP4[0] };
        let fp8 = unsafe { &raw mut FP8[0] };
        fill_tables(fp4, fp8);
        thread::sync_threads();
        let quads = match as_vectors::<F32x4>(act) {
            Some(quads) => quads,
            None => return,
        };
        let lane = warp::lane_id() as usize;
        let lane_in_half = lane % HALF_WARP;
        let warps = batches * warps_per_expert;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let batch_idx = warp_number / warps_per_expert;
            let row = (warp_number % warps_per_expert) * ROWS_PER_WARP + lane / HALF_WARP;
            let b_at = batch_idx * CHUNK_BATCH_WORDS;
            let home = batch_tasks[b_at];
            let slot_start = batch_tasks[b_at + 1] as usize;
            let count = batch_tasks[b_at + 2] as usize;
            let tensor_scale = f32::from_bits(batch_tasks[b_at + 4]);
            let records = expert_records(home, vram_records, pinned_records);
            let codes = match as_vectors::<U32x4>(records) {
                Some(codes) => codes,
                None => return,
            };
            let record = expert_slot(home) * record_bytes as usize;
            let gate_up_codes = inner * hidden;
            let gate_up_scales = 2 * inner * hidden / NVFP4_BLOCK;
            let down_codes_at = record + gate_up_codes + gate_up_scales;
            let down_scales_at = down_codes_at + hidden * inner / CODES_PER_BYTE;
            let row_bytes = inner / CODES_PER_BYTE;
            let row_blocks = inner / NVFP4_BLOCK;
            let code_vectors = (down_codes_at + row * row_bytes) / VECTOR_BYTES;
            let scales_at = down_scales_at + row * row_blocks;
            let quads_per_slot = inner / FLOATS_PER_QUAD;
            let vectors = row_bytes / VECTOR_BYTES;
            const MAX_DOWN_VECTORS: usize = 1;
            let mut row_codes = [U32x4::splat(0); MAX_DOWN_VECTORS];
            let mut row_scales = [[0.0f32; 2]; MAX_DOWN_VECTORS];
            let mut v = 0usize;
            #[unroll]
            while v < MAX_DOWN_VECTORS {
                let vector = lane_in_half + v * HALF_WARP;
                if vector < vectors {
                    row_codes[v] = codes[code_vectors + vector];
                    row_scales[v] =
                        block_scales(fp8, records, scales_at + vector * BLOCKS_PER_VECTOR);
                }
                v += 1;
            }
            let mut group = 0usize;
            while group < count {
                let take = (count - group).min(CHUNK_BATCH);
                let mut sums = [0.0f32; CHUNK_BATCH];
                let mut v = 0usize;
                #[unroll]
                while v < MAX_DOWN_VECTORS {
                    let vector = lane_in_half + v * HALF_WARP;
                    if vector < vectors {
                        let code = row_codes[v];
                        let bscales = row_scales[v];
                        for (k, sum) in sums.iter_mut().take(take).enumerate() {
                            let slot = slot_start + group + k;
                            let first_quad = slot * quads_per_slot + vector * QUADS_PER_VECTOR;
                            *sum += vector_dot(code, quads, first_quad, fp4, bscales);
                        }
                    }
                    v += 1;
                }
                let totals = reduce_half_columns(sums, take);
                if lane_in_half == 0 {
                    for (k, total) in totals.iter().take(take).enumerate() {
                        let slot = slot_start + group + k;
                        let value = *total * tensor_scale;
                        unsafe { out.as_mut_ptr().add(slot * hidden + row).write(value) };
                    }
                }
                group += CHUNK_BATCH;
            }
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    const TOKEN_GROUPS: usize = 8;
    const GATE_UP_TOKEN_GROUPS: usize = 4;
    const GROUP_SLOTS: usize = ROUND_WIDTH;
    const PASS_SLOTS: usize = TOKEN_GROUPS * GROUP_SLOTS;
    const GATE_UP_PASS_SLOTS: usize = GATE_UP_TOKEN_GROUPS * GROUP_SLOTS;
    const TILE_K_STEPS: usize = NVFP4_BLOCK / FLOATS_PER_QUAD;
    const NO_START: u32 = u32::MAX;

    fn tile_a(lo: TileRun, hi: TileRun, byte: usize) -> [u32; 4] {
        [
            run_pair(lo, byte),
            run_pair(hi, byte),
            run_pair(lo, byte + 1),
            run_pair(hi, byte + 1),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn experts_gate_up_chunk_tiles(
        vram_records: &[u32],
        pinned_records: &[u32],
        x: &[f32],
        header: &[u32],
        batch_tasks: &[u32],
        slot_tokens: &[u32],
        record_bytes: u32,
        inner: u32,
        hidden: u32,
        mut act: DisjointSlice<f32>,
    ) {
        let batches = header[0] as usize;
        let inner = inner as usize;
        let hidden = hidden as usize;
        let lane = warp::lane_id() as usize;
        let lane_column = lane / LANES_PER_COLUMN;
        let quad = lane % LANES_PER_COLUMN;
        let tiles = inner / TILE_ROWS;
        let warps = batches * tiles;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let batch_idx = warp_number / tiles;
            let tile_row = (warp_number % tiles) * TILE_ROWS;
            let b_at = batch_idx * CHUNK_BATCH_WORDS;
            let home = batch_tasks[b_at];
            let slot_start = batch_tasks[b_at + 1] as usize;
            let count = batch_tasks[b_at + 2] as usize;
            let scale = f32::from_bits(batch_tasks[b_at + 3]);
            let records = expert_records(home, vram_records, pinned_records);
            let record = expert_slot(home) * record_bytes as usize;
            let matrix = TileMatrix {
                codes: record,
                row_bytes: hidden / CODES_PER_BYTE,
                scales: record + inner * hidden,
                row_blocks: hidden / NVFP4_BLOCK,
            };
            let row = tile_row + lane_column;
            let mut pass = 0usize;
            while pass < count {
                let pass_count = (count - pass).min(GATE_UP_PASS_SLOTS);
                let mut starts = [NO_START; GATE_UP_TOKEN_GROUPS];
                let mut g = 0usize;
                #[unroll]
                while g < GATE_UP_TOKEN_GROUPS {
                    let in_pass = g * GROUP_SLOTS + lane_column;
                    if in_pass < pass_count {
                        let token = slot_tokens[slot_start + pass + in_pass] as usize;
                        starts[g] = (token * hidden) as u32;
                    }
                    g += 1;
                }
                let mut gate = [[0.0f32; 4]; GATE_UP_TOKEN_GROUPS];
                let mut up = [[0.0f32; 4]; GATE_UP_TOKEN_GROUPS];
                for group in 0..hidden / TILE_VALUES {
                    let k_first = group * TILE_VALUES + quad * NVFP4_BLOCK;
                    let gate_lo = tile_run(records, matrix, row, group, quad);
                    let gate_hi = tile_run(records, matrix, row + HALF_TILE_ROWS, group, quad);
                    let up_lo = tile_run(records, matrix, inner + row, group, quad);
                    let up_hi =
                        tile_run(records, matrix, inner + row + HALF_TILE_ROWS, group, quad);
                    let mut step = 0usize;
                    #[unroll]
                    while step < TILE_K_STEPS {
                        let byte = step * 2;
                        let k_at = k_first + step * FLOATS_PER_QUAD;
                        let gate_a = tile_a(gate_lo, gate_hi, byte);
                        let up_a = tile_a(up_lo, up_hi, byte);
                        let mut g = 0usize;
                        #[unroll]
                        while g < GATE_UP_TOKEN_GROUPS {
                            if g * GROUP_SLOTS < pass_count {
                                let start = if starts[g] == NO_START {
                                    None
                                } else {
                                    Some(starts[g] as usize)
                                };
                                let b = activation_fragment(x, start, k_at);
                                gate[g] = unsafe {
                                    cuda_device::wmma::mma_m16n8k16_f32_f16(gate[g], gate_a, b)
                                };
                                up[g] = unsafe {
                                    cuda_device::wmma::mma_m16n8k16_f32_f16(up[g], up_a, b)
                                };
                            }
                            g += 1;
                        }
                        step += 1;
                    }
                }
                let out_column = 2 * quad;
                let mut g = 0usize;
                #[unroll]
                while g < GATE_UP_TOKEN_GROUPS {
                    let group_offset = g * GROUP_SLOTS;
                    if group_offset + out_column < pass_count {
                        let slot = slot_start + pass + group_offset + out_column;
                        put(
                            &mut act,
                            slot * inner + row,
                            gated(gate[g][0], up[g][0], scale),
                        );
                        put(
                            &mut act,
                            slot * inner + row + HALF_TILE_ROWS,
                            gated(gate[g][2], up[g][2], scale),
                        );
                    }
                    if group_offset + out_column + 1 < pass_count {
                        let slot = slot_start + pass + group_offset + out_column + 1;
                        put(
                            &mut act,
                            slot * inner + row,
                            gated(gate[g][1], up[g][1], scale),
                        );
                        put(
                            &mut act,
                            slot * inner + row + HALF_TILE_ROWS,
                            gated(gate[g][3], up[g][3], scale),
                        );
                    }
                    g += 1;
                }
                pass += GATE_UP_PASS_SLOTS;
            }
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn experts_down_chunk_tiles(
        vram_records: &[u32],
        pinned_records: &[u32],
        act: &[f32],
        header: &[u32],
        batch_tasks: &[u32],
        slot_tokens: &[u32],
        record_bytes: u32,
        inner: u32,
        hidden: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let _ = slot_tokens;
        let batches = header[0] as usize;
        let inner = inner as usize;
        let hidden = hidden as usize;
        let lane = warp::lane_id() as usize;
        let lane_column = lane / LANES_PER_COLUMN;
        let quad = lane % LANES_PER_COLUMN;
        let tiles = hidden / TILE_ROWS;
        let warps = batches * tiles;
        let mut warp_number = thread::index_1d().get() / WARP_SIZE;
        while warp_number < warps {
            let batch_idx = warp_number / tiles;
            let tile_row = (warp_number % tiles) * TILE_ROWS;
            let b_at = batch_idx * CHUNK_BATCH_WORDS;
            let home = batch_tasks[b_at];
            let slot_start = batch_tasks[b_at + 1] as usize;
            let count = batch_tasks[b_at + 2] as usize;
            let scale = f32::from_bits(batch_tasks[b_at + 4]);
            let records = expert_records(home, vram_records, pinned_records);
            let record = expert_slot(home) * record_bytes as usize;
            let codes = record + inner * hidden + 2 * inner * hidden / NVFP4_BLOCK;
            let matrix = TileMatrix {
                codes,
                row_bytes: inner / CODES_PER_BYTE,
                scales: codes + hidden * inner / CODES_PER_BYTE,
                row_blocks: inner / NVFP4_BLOCK,
            };
            let row = tile_row + lane_column;
            let group_stride = GROUP_SLOTS * inner;
            let mut pass = 0usize;
            while pass < count {
                let pass_count = (count - pass).min(PASS_SLOTS);
                let pass_lane_off = (slot_start + pass + lane_column) * inner;
                let mut total = [[0.0f32; 4]; TOKEN_GROUPS];
                for group in 0..inner / TILE_VALUES {
                    let k_first = group * TILE_VALUES + quad * NVFP4_BLOCK;
                    let lo = tile_run(records, matrix, row, group, quad);
                    let hi = tile_run(records, matrix, row + HALF_TILE_ROWS, group, quad);
                    let mut step = 0usize;
                    #[unroll]
                    while step < TILE_K_STEPS {
                        let a = tile_a(lo, hi, step * 2);
                        let k_at = k_first + step * FLOATS_PER_QUAD;
                        let mut g = 0usize;
                        #[unroll]
                        while g < TOKEN_GROUPS {
                            let group_offset = g * GROUP_SLOTS;
                            if group_offset < pass_count {
                                let start = if group_offset + lane_column < pass_count {
                                    Some(pass_lane_off + g * group_stride)
                                } else {
                                    None
                                };
                                let b = activation_fragment(act, start, k_at);
                                total[g] = unsafe {
                                    cuda_device::wmma::mma_m16n8k16_f32_f16(total[g], a, b)
                                };
                            }
                            g += 1;
                        }
                        step += 1;
                    }
                }
                let out_column = 2 * quad;
                let mut g = 0usize;
                #[unroll]
                while g < TOKEN_GROUPS {
                    let group_offset = g * GROUP_SLOTS;
                    if group_offset + out_column < pass_count {
                        let slot = slot_start + pass + group_offset + out_column;
                        put(&mut out, slot * hidden + row, total[g][0] * scale);
                        put(
                            &mut out,
                            slot * hidden + row + HALF_TILE_ROWS,
                            total[g][2] * scale,
                        );
                    }
                    if group_offset + out_column + 1 < pass_count {
                        let slot = slot_start + pass + group_offset + out_column + 1;
                        put(&mut out, slot * hidden + row, total[g][1] * scale);
                        put(
                            &mut out,
                            slot * hidden + row + HALF_TILE_ROWS,
                            total[g][3] * scale,
                        );
                    }
                    g += 1;
                }
                pass += PASS_SLOTS;
            }
            warp_number += thread::gridDim_x() as usize * WARPS_PER_BLOCK;
        }
    }

    #[kernel]
    pub fn moe_combine_chunk(
        expert_out: &[f32],
        token_slots: &[u32],
        token_weights: &[f32],
        shared: &[f32],
        gate_logit: &[f32],
        mut block: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= block.len() {
            return;
        }
        let hidden = block.len() / gate_logit.len();
        let token = i / hidden;
        let dim = i - token * hidden;
        let mut sum: f32 = 0.0;
        for r in 0..CHOSEN_EXPERTS {
            let pick_idx = token * CHOSEN_EXPERTS + r;
            let slot = token_slots[pick_idx] as usize;
            let weight = token_weights[pick_idx];
            sum += weight * expert_out[slot * hidden + dim];
        }
        sum += shared[i] * sigmoid(gate_logit[token]);
        unsafe { *block.as_mut_ptr().add(i) = sum };
    }

    #[kernel]
    pub fn kv_append_paged(src: &[f32], position: &[u32], ptrs: &[u64]) {
        let i = thread::index_1d().get();
        if i >= src.len() {
            return;
        }
        let pos = position[0] as usize;
        let base = ptrs[pos >> KV_PAGE_SHIFT];
        if base == 0 {
            return;
        }
        let at = (pos & KV_PAGE_MASK) * src.len() + i;
        unsafe { (base as *mut u16).add(at).write(to_f16(src[i])) };
    }

    #[kernel]
    pub fn kv_append_paged_columns(src: &[f32], positions: &[u32], ptrs: &[u64]) {
        let i = thread::index_1d().get();
        if i >= src.len() {
            return;
        }
        let width = src.len() / positions.len();
        let column = i / width;
        if column >= positions.len() {
            return;
        }
        let pos = positions[column] as usize;
        let base = ptrs[pos >> KV_PAGE_SHIFT];
        if base == 0 {
            return;
        }
        let local = i - column * width;
        let at = (pos & KV_PAGE_MASK) * width + local;
        unsafe { (base as *mut u16).add(at).write(to_f16(src[i])) };
    }

    #[device]
    fn fill_score_tile_paged(
        query_head: *const f32,
        scores: *mut f32,
        key_ptrs: &[u64],
        layout: [usize; 4],
        tile: [usize; 2],
        scale: f32,
    ) {
        let [head_dim, kv_width, kv_first, within] = layout;
        let [tile_start, tile_len] = tile;
        let mut local = within;
        while local < tile_len {
            let pos = tile_start + local;
            let page_base = key_ptrs[pos >> KV_PAGE_SHIFT];
            let mut score = 0.0f32;
            if page_base != 0 {
                let page_ptr = page_base as *const u16;
                let key_first = (pos & KV_PAGE_MASK) * kv_width + kv_first;
                let mut dot: f32 = 0.0;
                for d in 0..head_dim {
                    let k_val = from_f16(unsafe { *page_ptr.add(key_first + d) });
                    dot += unsafe { *query_head.add(d) } * k_val;
                }
                score = dot * scale;
            }
            unsafe { *scores.add(local) = score };
            local += head_dim;
        }
        thread::sync_threads();
    }

    #[device]
    fn attend_over_paged_cache_scalar(
        query_head: *const f32,
        scores: *mut f32,
        key_ptrs: &[u64],
        value_ptrs: &[u64],
        layout: [usize; 4],
        positions: usize,
        scale: f32,
    ) -> f32 {
        let [_head_dim, kv_width, kv_first, within] = layout;
        let mut largest = f32::NEG_INFINITY;
        let mut tile_start = 0;
        while tile_start < positions {
            let remaining = positions - tile_start;
            let tile_len = if remaining < SCORE_TILE {
                remaining
            } else {
                SCORE_TILE
            };
            fill_score_tile_paged(
                query_head,
                scores,
                key_ptrs,
                layout,
                [tile_start, tile_len],
                scale,
            );
            for local in 0..tile_len {
                largest = largest.max(unsafe { *scores.add(local) });
            }
            thread::sync_threads();
            tile_start += SCORE_TILE;
        }
        let mut total: f32 = 0.0;
        let mut acc: f32 = 0.0;
        let mut tile_start = 0;
        while tile_start < positions {
            let remaining = positions - tile_start;
            let tile_len = if remaining < SCORE_TILE {
                remaining
            } else {
                SCORE_TILE
            };
            fill_score_tile_paged(
                query_head,
                scores,
                key_ptrs,
                layout,
                [tile_start, tile_len],
                scale,
            );
            for local in 0..tile_len {
                let pos = tile_start + local;
                let weight = (unsafe { *scores.add(local) } - largest).exp();
                total += weight;
                let v_base = value_ptrs[pos >> KV_PAGE_SHIFT];
                if v_base != 0 {
                    let v_ptr = v_base as *const u16;
                    let v_val = from_f16(unsafe {
                        *v_ptr.add((pos & KV_PAGE_MASK) * kv_width + kv_first + within)
                    });
                    acc += weight * v_val;
                }
            }
            thread::sync_threads();
            tile_start += SCORE_TILE;
        }
        acc / total
    }

    #[device]
    fn attend_over_paged_cache(
        query_head: *const f32,
        scores: *mut f32,
        key_ptrs: &[u64],
        value_ptrs: &[u64],
        layout: [usize; 4],
        positions: usize,
    ) -> f32 {
        let [head_dim, kv_width, kv_first, within] = layout;
        let scale = 1.0 / (head_dim as f32).sqrt();
        if head_dim < WARP_SIZE || !head_dim.is_multiple_of(WARP_SIZE) {
            return attend_over_paged_cache_scalar(
                query_head, scores, key_ptrs, value_ptrs, layout, positions, scale,
            );
        }
        let warps = head_dim / WARP_SIZE;
        let warp_id = within / WARP_SIZE;
        let lane = within % WARP_SIZE;
        let mut running_max = f32::NEG_INFINITY;
        let mut running_sum = 0.0f32;
        let mut acc = 0.0f32;
        let mut page_idx = 0usize;
        while page_idx * KV_PAGE_TOKENS < positions {
            let page_start = page_idx * KV_PAGE_TOKENS;
            let remaining = positions - page_start;
            let page_len = if remaining < KV_PAGE_TOKENS {
                remaining
            } else {
                KV_PAGE_TOKENS
            };
            let k_base = key_ptrs[page_idx];
            let v_base = value_ptrs[page_idx];
            let mut local_max = f32::NEG_INFINITY;
            if k_base == 0 {
                let mut t = within;
                while t < page_len {
                    unsafe { *scores.add(t) = 0.0 };
                    t += head_dim;
                }
                if page_len > 0 {
                    local_max = 0.0;
                }
            } else {
                let k_ptr = k_base as *const u16;
                let mut p = warp_id;
                while p < page_len {
                    let k_row = unsafe { k_ptr.add(p * kv_width + kv_first) };
                    let mut dot = 0.0f32;
                    let mut d = lane;
                    while d < head_dim {
                        let k_val = from_f16(unsafe { *k_row.add(d) });
                        dot += unsafe { *query_head.add(d) } * k_val;
                        d += WARP_SIZE;
                    }
                    let s = warp::reduce_sum_f32(dot) * scale;
                    if lane == 0 {
                        unsafe { *scores.add(p) = s };
                    }
                    if s > local_max {
                        local_max = s;
                    }
                    p += warps;
                }
            }
            let mut wmax = local_max;
            let mut off = (WARP_SIZE / 2) as u32;
            while off > 0 {
                let other = warp::shuffle_xor_f32(wmax, off);
                if other > wmax {
                    wmax = other;
                }
                off >>= 1;
            }
            if lane == 0 {
                unsafe { *scores.add(KV_PAGE_TOKENS + warp_id) = wmax };
            }
            thread::sync_threads();
            let mut tile_max = f32::NEG_INFINITY;
            for w in 0..warps {
                let m = unsafe { *scores.add(KV_PAGE_TOKENS + w) };
                if m > tile_max {
                    tile_max = m;
                }
            }
            let new_max = running_max.max(tile_max);
            let rescale = if running_max == f32::NEG_INFINITY {
                0.0
            } else {
                (running_max - new_max).exp()
            };
            let mut local_sum = 0.0f32;
            let mut t = within;
            while t < page_len {
                let w = (unsafe { *scores.add(t) } - new_max).exp();
                unsafe { *scores.add(t) = w };
                local_sum += w;
                t += head_dim;
            }
            let wsum = warp::reduce_sum_f32(local_sum);
            thread::sync_threads();
            if lane == 0 {
                unsafe { *scores.add(KV_PAGE_TOKENS + warp_id) = wsum };
            }
            thread::sync_threads();
            let mut tile_sum = 0.0f32;
            for w in 0..warps {
                tile_sum += unsafe { *scores.add(KV_PAGE_TOKENS + w) };
            }
            running_max = new_max;
            running_sum = running_sum * rescale + tile_sum;
            acc *= rescale;
            if v_base != 0 {
                let v_ptr = v_base as *const u16;
                let v_col = unsafe { v_ptr.add(kv_first + within) };
                for t in 0..page_len {
                    let w = unsafe { *scores.add(t) };
                    let v_val = from_f16(unsafe { *v_col.add(t * kv_width) });
                    acc += w * v_val;
                }
            }
            thread::sync_threads();
            page_idx += 1;
        }
        acc / running_sum
    }

    #[kernel]
    pub fn attend_paged(
        query: &[f32],
        key_ptrs: &[u64],
        value_ptrs: &[u64],
        head_dim: u32,
        kv_width: u32,
        position: &[u32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut QUERY_HEAD: SharedArray<f32, MAX_HEAD_DIM> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f32, SCORE_TILE> = SharedArray::UNINIT;
        let head = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let head_dim = head_dim as usize;
        let kv_width = kv_width as usize;
        let heads_per_kv = query.len() / kv_width;
        let kv_first = head / heads_per_kv * head_dim;
        let positions = position[0] as usize + 1;
        unsafe { (&raw mut QUERY_HEAD[within]).write(query[head * head_dim + within]) };
        thread::sync_threads();
        let value = attend_over_paged_cache(
            unsafe { &raw const QUERY_HEAD[0] },
            unsafe { &raw mut SCORES[0] },
            key_ptrs,
            value_ptrs,
            [head_dim, kv_width, kv_first, within],
            positions,
        );
        unsafe { *out.as_mut_ptr().add(head * head_dim + within) = value };
    }

    #[kernel]
    pub fn attend_paged_columns(
        query: &[f32],
        key_ptrs: &[u64],
        value_ptrs: &[u64],
        head_dim: u32,
        kv_width: u32,
        positions: &[u32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut QUERY_HEAD: SharedArray<f32, MAX_HEAD_DIM> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f32, SCORE_TILE> = SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let head_dim = head_dim as usize;
        let kv_width = kv_width as usize;
        let columns = positions.len();
        let width = query.len() / columns;
        let heads = width / head_dim;
        let column = block / heads;
        let head = block % heads;
        if column >= columns {
            return;
        }
        let heads_per_kv = width / kv_width;
        let kv_first = head / heads_per_kv * head_dim;
        let count = positions[column] as usize + 1;
        unsafe {
            (&raw mut QUERY_HEAD[within]).write(query[column * width + head * head_dim + within])
        };
        thread::sync_threads();
        let value = attend_over_paged_cache(
            unsafe { &raw const QUERY_HEAD[0] },
            unsafe { &raw mut SCORES[0] },
            key_ptrs,
            value_ptrs,
            [head_dim, kv_width, kv_first, within],
            count,
        );
        let at = block * head_dim + within;
        if at >= out.len() {
            return;
        }
        unsafe { *out.as_mut_ptr().add(at) = value };
    }

    #[kernel]
    pub fn attend_paged_gqa_prefill_split(
        query: &[f32],
        key_ptrs: &[u64],
        value_ptrs: &[u64],
        kv_width: u32,
        positions: &[u32],
        mut split_work: DisjointSlice<f32>,
    ) {
        static mut KV_SH: SharedArray<u32, { PREFILL_KV_TILE * KV_SH_STRIDE }> =
            SharedArray::UNINIT;
        static mut S_PARTIAL: SharedArray<f32, { 4 * PREFILL_Q_ROWS * PREFILL_KV_TILE }> =
            SharedArray::UNINIT;
        static mut P_SH: SharedArray<u32, { PREFILL_Q_ROWS * (PREFILL_KV_TILE / 2) }> =
            SharedArray::UNINIT;
        static mut ROW_MAX: SharedArray<f32, PREFILL_Q_ROWS> = SharedArray::UNINIT;
        static mut ROW_SUM: SharedArray<f32, PREFILL_Q_ROWS> = SharedArray::UNINIT;
        static mut ROW_RESCALE: SharedArray<f32, PREFILL_Q_ROWS> = SharedArray::UNINIT;
        static mut ROW_LIMIT: SharedArray<u32, PREFILL_Q_ROWS> = SharedArray::UNINIT;

        let block = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let split = block % ATTN_SPLITS;
        let kv_pair = block / ATTN_SPLITS;
        let kv_width = kv_width as usize;
        let columns = positions.len();
        let q_width = query.len() / columns;
        let q_heads = q_width / MAX_HEAD_DIM;
        let kv_heads = kv_width / MAX_HEAD_DIM;
        let heads_per_kv = q_heads / kv_heads;
        let col_tile = kv_pair / kv_heads;
        let kv_head = kv_pair % kv_heads;
        let col_base = col_tile * PREFILL_Q_COLS;
        if col_base >= columns {
            return;
        }

        let mut max_pos = 0usize;
        let mut c_idx = 0usize;
        #[unroll]
        while c_idx < PREFILL_Q_COLS {
            let col = col_base + c_idx;
            if col < columns {
                let p = positions[col] as usize + 1;
                if p > max_pos {
                    max_pos = p;
                }
            }
            c_idx += 1;
        }
        let total_pages = (max_pos + KV_PAGE_TOKENS - 1) >> KV_PAGE_SHIFT;
        let total_q_rows = PREFILL_Q_COLS * heads_per_kv;
        if split >= total_pages {
            if within < total_q_rows {
                let col = col_base + within / heads_per_kv;
                if col < columns {
                    let h = within % heads_per_kv;
                    let q_head = kv_head * heads_per_kv + h;
                    let dst = ((col * q_heads + q_head) * ATTN_SPLITS + split) * ATTN_SPLIT_STRIDE;
                    unsafe {
                        let ptr = split_work.as_mut_ptr().add(dst);
                        *ptr.add(MAX_HEAD_DIM) = f32::NEG_INFINITY;
                        *ptr.add(MAX_HEAD_DIM + 1) = 0.0;
                    }
                }
            }
            return;
        }

        if within < PREFILL_Q_ROWS {
            unsafe {
                (&raw mut ROW_MAX[within]).write(f32::NEG_INFINITY);
                (&raw mut ROW_SUM[within]).write(0.0);
                (&raw mut ROW_RESCALE[within]).write(0.0);
                let lim = if within < total_q_rows {
                    let col = col_base + within / heads_per_kv;
                    if col < columns { positions[col] + 1 } else { 0 }
                } else {
                    0
                };
                (&raw mut ROW_LIMIT[within]).write(lim);
            }
        }
        thread::sync_threads();

        let warp_id = within / WARP_SIZE;
        let lane = within % WARP_SIZE;
        let row_group = warp_id / 4;
        let d_group = warp_id % 4;
        let group = lane / 4;
        let quad = lane % 4;
        let row0 = row_group * 16 + group;
        let row1 = row0 + 8;
        let scale = 1.0 / (MAX_HEAD_DIM as f32).sqrt();

        let q_layout = [
            q_width,
            col_base,
            columns,
            kv_head,
            heads_per_kv,
            total_q_rows,
        ];
        let q_k0 = prefill_q_frag(query, q_layout, row0, row1, d_group * 64, quad, scale);
        let q_k1 = prefill_q_frag(query, q_layout, row0, row1, d_group * 64 + 16, quad, scale);
        let q_k2 = prefill_q_frag(query, q_layout, row0, row1, d_group * 64 + 32, quad, scale);
        let q_k3 = prefill_q_frag(query, q_layout, row0, row1, d_group * 64 + 48, quad, scale);

        let kv_first_half = (kv_head * MAX_HEAD_DIM) / 2;
        let kv_half = kv_width / 2;
        let half_dim = MAX_HEAD_DIM / 2;
        let mut acc0 = [0.0f32; 4];
        let mut acc1 = [0.0f32; 4];
        let mut acc2 = [0.0f32; 4];
        let mut acc3 = [0.0f32; 4];
        let mut acc4 = [0.0f32; 4];
        let mut acc5 = [0.0f32; 4];
        let mut acc6 = [0.0f32; 4];
        let mut acc7 = [0.0f32; 4];
        let half_warp = lane / 16;
        let t_lane = lane % 16;

        let mut page_idx = split;
        while page_idx < total_pages {
            let page_start = page_idx * KV_PAGE_TOKENS;
            let remaining = max_pos - page_start;
            let page_len = if remaining < KV_PAGE_TOKENS {
                remaining
            } else {
                KV_PAGE_TOKENS
            };
            let k_base = key_ptrs[page_idx];
            let v_base = value_ptrs[page_idx];
            let mut t_start = 0usize;
            while t_start < page_len {
                let tile_rem = page_len - t_start;
                let tile_len = if tile_rem < PREFILL_KV_TILE {
                    tile_rem
                } else {
                    PREFILL_KV_TILE
                };

                if k_base != 0 {
                    let k_ptr_u32 = k_base as *const u32;
                    for load_i in 0..8usize {
                        let idx = within + load_i * PREFILL_ATTN_THREADS;
                        let t = idx / half_dim;
                        let d2 = idx % half_dim;
                        let val = if t < tile_len {
                            unsafe { *k_ptr_u32.add((t_start + t) * kv_half + kv_first_half + d2) }
                        } else {
                            0u32
                        };
                        unsafe { (&raw mut KV_SH[t * KV_SH_STRIDE + d2]).write(val) };
                    }
                    thread::sync_threads();

                    for nt in 0..2usize {
                        let t_base = nt * 8;
                        let t_k = t_base + group;
                        let mut s = [0.0f32; 4];
                        let d2_0 = d_group * 32 + quad;
                        s = unsafe {
                            cuda_device::wmma::mma_m16n8k16_f32_f16(
                                s,
                                q_k0,
                                [
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0]).read(),
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 4]).read(),
                                ],
                            )
                        };
                        s = unsafe {
                            cuda_device::wmma::mma_m16n8k16_f32_f16(
                                s,
                                q_k1,
                                [
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 8]).read(),
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 12]).read(),
                                ],
                            )
                        };
                        s = unsafe {
                            cuda_device::wmma::mma_m16n8k16_f32_f16(
                                s,
                                q_k2,
                                [
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 16]).read(),
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 20]).read(),
                                ],
                            )
                        };
                        s = unsafe {
                            cuda_device::wmma::mma_m16n8k16_f32_f16(
                                s,
                                q_k3,
                                [
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 24]).read(),
                                    (&raw const KV_SH[t_k * KV_SH_STRIDE + d2_0 + 28]).read(),
                                ],
                            )
                        };
                        let s_base = d_group * PREFILL_Q_ROWS * PREFILL_KV_TILE;
                        unsafe {
                            (&raw mut S_PARTIAL
                                [s_base + row0 * PREFILL_KV_TILE + t_base + 2 * quad])
                                .write(s[0]);
                            (&raw mut S_PARTIAL
                                [s_base + row0 * PREFILL_KV_TILE + t_base + 2 * quad + 1])
                                .write(s[1]);
                            (&raw mut S_PARTIAL
                                [s_base + row1 * PREFILL_KV_TILE + t_base + 2 * quad])
                                .write(s[2]);
                            (&raw mut S_PARTIAL
                                [s_base + row1 * PREFILL_KV_TILE + t_base + 2 * quad + 1])
                                .write(s[3]);
                        }
                    }
                    thread::sync_threads();
                }

                for step_r in 0..2usize {
                    let r = warp_id * 4 + step_r * 2 + half_warp;
                    let lim = unsafe { (&raw const ROW_LIMIT[r]).read() } as usize;
                    let global_t = page_start + t_start + t_lane;
                    let valid = r < total_q_rows && t_lane < tile_len && global_t < lim;
                    let val = if !valid {
                        f32::NEG_INFINITY
                    } else if k_base == 0 {
                        0.0
                    } else {
                        let s0 =
                            unsafe { (&raw const S_PARTIAL[r * PREFILL_KV_TILE + t_lane]).read() };
                        let s1 = unsafe {
                            (&raw const S_PARTIAL
                                [PREFILL_Q_ROWS * PREFILL_KV_TILE + r * PREFILL_KV_TILE + t_lane])
                                .read()
                        };
                        let s2 = unsafe {
                            (&raw const S_PARTIAL[2 * PREFILL_Q_ROWS * PREFILL_KV_TILE
                                + r * PREFILL_KV_TILE
                                + t_lane])
                                .read()
                        };
                        let s3 = unsafe {
                            (&raw const S_PARTIAL[3 * PREFILL_Q_ROWS * PREFILL_KV_TILE
                                + r * PREFILL_KV_TILE
                                + t_lane])
                                .read()
                        };
                        s0 + s1 + s2 + s3
                    };
                    let mut tmax = val;
                    tmax = tmax.max(warp::shuffle_xor_f32(tmax, 8));
                    tmax = tmax.max(warp::shuffle_xor_f32(tmax, 4));
                    tmax = tmax.max(warp::shuffle_xor_f32(tmax, 2));
                    tmax = tmax.max(warp::shuffle_xor_f32(tmax, 1));
                    let old_max = unsafe { (&raw const ROW_MAX[r]).read() };
                    let new_max = old_max.max(tmax);
                    let rescale = if old_max == f32::NEG_INFINITY || new_max == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (old_max - new_max).exp()
                    };
                    let wt = if valid && new_max > f32::NEG_INFINITY {
                        (val - new_max).exp()
                    } else {
                        0.0
                    };
                    let mut tsum = wt;
                    tsum += warp::shuffle_xor_f32(tsum, 8);
                    tsum += warp::shuffle_xor_f32(tsum, 4);
                    tsum += warp::shuffle_xor_f32(tsum, 2);
                    tsum += warp::shuffle_xor_f32(tsum, 1);
                    if t_lane == 0 {
                        let old_sum = unsafe { (&raw const ROW_SUM[r]).read() };
                        unsafe {
                            (&raw mut ROW_MAX[r]).write(new_max);
                            (&raw mut ROW_SUM[r]).write(old_sum * rescale + tsum);
                            (&raw mut ROW_RESCALE[r]).write(rescale);
                        }
                    }
                    let other_wt = warp::shuffle_xor_f32(wt, 1);
                    if (t_lane & 1) == 0 {
                        let packed_p = cuda_device::convert::cvt_f16x2_f32(wt, other_wt);
                        unsafe { (&raw mut P_SH[r * 8 + t_lane / 2]).write(packed_p) };
                    }
                }

                for load_i in 0..8usize {
                    let idx = within + load_i * PREFILL_ATTN_THREADS;
                    let t = idx / half_dim;
                    let d2 = idx % half_dim;
                    let val = if v_base != 0 && t < tile_len {
                        let v_ptr_u32 = v_base as *const u32;
                        unsafe { *v_ptr_u32.add((t_start + t) * kv_half + kv_first_half + d2) }
                    } else {
                        0u32
                    };
                    unsafe { (&raw mut KV_SH[t * KV_SH_STRIDE + d2]).write(val) };
                }
                thread::sync_threads();

                let r0_scale = unsafe { (&raw const ROW_RESCALE[row0]).read() };
                let r1_scale = unsafe { (&raw const ROW_RESCALE[row1]).read() };
                let a = [
                    unsafe { (&raw const P_SH[row0 * 8 + quad]).read() },
                    unsafe { (&raw const P_SH[row1 * 8 + quad]).read() },
                    unsafe { (&raw const P_SH[row0 * 8 + quad + 4]).read() },
                    unsafe { (&raw const P_SH[row1 * 8 + quad + 4]).read() },
                ];
                let shift = (group & 1) * 16;
                let sh_ptr = unsafe { &raw const KV_SH[0] };
                let d_base = d_group * 64 + group;
                let r_scales = [r0_scale, r1_scale];
                let has_v = v_base != 0;
                acc0 = prefill_pv_step(acc0, a, sh_ptr, [d_base, quad, shift], r_scales, has_v);
                acc1 = prefill_pv_step(acc1, a, sh_ptr, [d_base + 8, quad, shift], r_scales, has_v);
                acc2 =
                    prefill_pv_step(acc2, a, sh_ptr, [d_base + 16, quad, shift], r_scales, has_v);
                acc3 =
                    prefill_pv_step(acc3, a, sh_ptr, [d_base + 24, quad, shift], r_scales, has_v);
                acc4 =
                    prefill_pv_step(acc4, a, sh_ptr, [d_base + 32, quad, shift], r_scales, has_v);
                acc5 =
                    prefill_pv_step(acc5, a, sh_ptr, [d_base + 40, quad, shift], r_scales, has_v);
                acc6 =
                    prefill_pv_step(acc6, a, sh_ptr, [d_base + 48, quad, shift], r_scales, has_v);
                acc7 =
                    prefill_pv_step(acc7, a, sh_ptr, [d_base + 56, quad, shift], r_scales, has_v);
                thread::sync_threads();
                t_start += PREFILL_KV_TILE;
            }
            page_idx += ATTN_SPLITS;
        }

        if row0 < total_q_rows {
            let col = col_base + row0 / heads_per_kv;
            if col < columns {
                let h = row0 % heads_per_kv;
                let q_head = kv_head * heads_per_kv + h;
                let dst = ((col * q_heads + q_head) * ATTN_SPLITS + split) * ATTN_SPLIT_STRIDE;
                let ptr = unsafe { split_work.as_mut_ptr().add(dst) };
                let d0 = d_group * 64 + 2 * quad;
                unsafe {
                    *ptr.add(d0) = acc0[0];
                    *ptr.add(d0 + 1) = acc0[1];
                    *ptr.add(d0 + 8) = acc1[0];
                    *ptr.add(d0 + 9) = acc1[1];
                    *ptr.add(d0 + 16) = acc2[0];
                    *ptr.add(d0 + 17) = acc2[1];
                    *ptr.add(d0 + 24) = acc3[0];
                    *ptr.add(d0 + 25) = acc3[1];
                    *ptr.add(d0 + 32) = acc4[0];
                    *ptr.add(d0 + 33) = acc4[1];
                    *ptr.add(d0 + 40) = acc5[0];
                    *ptr.add(d0 + 41) = acc5[1];
                    *ptr.add(d0 + 48) = acc6[0];
                    *ptr.add(d0 + 49) = acc6[1];
                    *ptr.add(d0 + 56) = acc7[0];
                    *ptr.add(d0 + 57) = acc7[1];
                }
                if d_group == 0 && quad == 0 {
                    unsafe {
                        *ptr.add(MAX_HEAD_DIM) = (&raw const ROW_MAX[row0]).read();
                        *ptr.add(MAX_HEAD_DIM + 1) = (&raw const ROW_SUM[row0]).read();
                    }
                }
            }
        }
        if row1 < total_q_rows {
            let col = col_base + row1 / heads_per_kv;
            if col < columns {
                let h = row1 % heads_per_kv;
                let q_head = kv_head * heads_per_kv + h;
                let dst = ((col * q_heads + q_head) * ATTN_SPLITS + split) * ATTN_SPLIT_STRIDE;
                let ptr = unsafe { split_work.as_mut_ptr().add(dst) };
                let d0 = d_group * 64 + 2 * quad;
                unsafe {
                    *ptr.add(d0) = acc0[2];
                    *ptr.add(d0 + 1) = acc0[3];
                    *ptr.add(d0 + 8) = acc1[2];
                    *ptr.add(d0 + 9) = acc1[3];
                    *ptr.add(d0 + 16) = acc2[2];
                    *ptr.add(d0 + 17) = acc2[3];
                    *ptr.add(d0 + 24) = acc3[2];
                    *ptr.add(d0 + 25) = acc3[3];
                    *ptr.add(d0 + 32) = acc4[2];
                    *ptr.add(d0 + 33) = acc4[3];
                    *ptr.add(d0 + 40) = acc5[2];
                    *ptr.add(d0 + 41) = acc5[3];
                    *ptr.add(d0 + 48) = acc6[2];
                    *ptr.add(d0 + 49) = acc6[3];
                    *ptr.add(d0 + 56) = acc7[2];
                    *ptr.add(d0 + 57) = acc7[3];
                }
                if d_group == 0 && quad == 0 {
                    unsafe {
                        *ptr.add(MAX_HEAD_DIM) = (&raw const ROW_MAX[row1]).read();
                        *ptr.add(MAX_HEAD_DIM + 1) = (&raw const ROW_SUM[row1]).read();
                    }
                }
            }
        }
    }

    #[device]
    fn prefill_q_pair(query: &[f32], layout: [usize; 6], row: usize, d: usize, scale: f32) -> u32 {
        let [
            q_width,
            col_base,
            columns,
            kv_head,
            heads_per_kv,
            total_q_rows,
        ] = layout;
        if row < total_q_rows {
            let col = col_base + row / heads_per_kv;
            if col < columns {
                let h = row % heads_per_kv;
                let q_at = col * q_width + (kv_head * heads_per_kv + h) * MAX_HEAD_DIM + d;
                return cuda_device::convert::cvt_f16x2_f32(
                    query[q_at] * scale,
                    query[q_at + 1] * scale,
                );
            }
        }
        0u32
    }

    #[device]
    fn prefill_q_frag(
        query: &[f32],
        layout: [usize; 6],
        row0: usize,
        row1: usize,
        d_k: usize,
        quad: usize,
        scale: f32,
    ) -> [u32; 4] {
        let d0 = d_k + 2 * quad;
        let d1 = d0 + 8;
        [
            prefill_q_pair(query, layout, row0, d0, scale),
            prefill_q_pair(query, layout, row1, d0, scale),
            prefill_q_pair(query, layout, row0, d1, scale),
            prefill_q_pair(query, layout, row1, d1, scale),
        ]
    }

    #[device]
    fn prefill_pv_step(
        mut acc: [f32; 4],
        a: [u32; 4],
        kv_sh: *const u32,
        coords: [usize; 3],
        r_scales: [f32; 2],
        has_v: bool,
    ) -> [f32; 4] {
        let [d_dim, quad, shift] = coords;
        acc[0] *= r_scales[0];
        acc[1] *= r_scales[0];
        acc[2] *= r_scales[1];
        acc[3] *= r_scales[1];
        if has_v {
            let d_half = d_dim / 2;
            let v0 = unsafe { *kv_sh.add((2 * quad) * KV_SH_STRIDE + d_half) };
            let v1 = unsafe { *kv_sh.add((2 * quad + 1) * KV_SH_STRIDE + d_half) };
            let v2 = unsafe { *kv_sh.add((2 * quad + 8) * KV_SH_STRIDE + d_half) };
            let v3 = unsafe { *kv_sh.add((2 * quad + 9) * KV_SH_STRIDE + d_half) };
            let b0 = ((v0 >> shift) & 0xFFFF) | (((v1 >> shift) & 0xFFFF) << 16);
            let b1 = ((v2 >> shift) & 0xFFFF) | (((v3 >> shift) & 0xFFFF) << 16);
            acc = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc, a, [b0, b1]) };
        }
        acc
    }

    #[kernel]
    #[launch_bounds(256, 3)]
    pub fn attend_paged_gqa_split(
        query: &[f32],
        key_ptrs: &[u64],
        value_ptrs: &[u64],
        kv_width: u32,
        positions: &[u32],
        mut split_work: DisjointSlice<f32>,
    ) {
        static mut QUERY_GQA: SharedArray<f32, { MAX_GQA_GROUP * MAX_HEAD_DIM }> =
            SharedArray::UNINIT;
        static mut SCORES_GQA: SharedArray<f32, { MAX_GQA_GROUP * KV_PAGE_TOKENS }> =
            SharedArray::UNINIT;
        static mut REDUCE_GQA: SharedArray<f32, { MAX_GQA_GROUP * WARPS_PER_BLOCK }> =
            SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let split = block % ATTN_SPLITS;
        let kv_pair = block / ATTN_SPLITS;
        let kv_width = kv_width as usize;
        let columns = positions.len();
        let q_width = query.len() / columns;
        let q_heads = q_width / MAX_HEAD_DIM;
        let kv_heads = kv_width / MAX_HEAD_DIM;
        let heads_per_kv = q_heads / kv_heads;
        let column = kv_pair / kv_heads;
        let kv_head = kv_pair % kv_heads;
        if column >= columns {
            return;
        }
        let positions_count = positions[column] as usize + 1;
        let total_pages = (positions_count + KV_PAGE_TOKENS - 1) >> KV_PAGE_SHIFT;
        if split >= total_pages {
            let mut h = 0usize;
            #[unroll]
            while h < MAX_GQA_GROUP {
                if h < heads_per_kv {
                    let q_head = kv_head * heads_per_kv + h;
                    let dst =
                        ((column * q_heads + q_head) * ATTN_SPLITS + split) * ATTN_SPLIT_STRIDE;
                    unsafe {
                        *split_work.as_mut_ptr().add(dst + within) = 0.0;
                        if within == 0 {
                            *split_work.as_mut_ptr().add(dst + MAX_HEAD_DIM) = f32::NEG_INFINITY;
                            *split_work.as_mut_ptr().add(dst + MAX_HEAD_DIM + 1) = 0.0;
                        }
                    }
                }
                h += 1;
            }
            return;
        }
        let q_base = column * q_width + kv_head * heads_per_kv * MAX_HEAD_DIM;
        let mut h = 0usize;
        #[unroll]
        while h < MAX_GQA_GROUP {
            if h < heads_per_kv {
                unsafe {
                    (&raw mut QUERY_GQA[h * MAX_HEAD_DIM + within])
                        .write(query[q_base + h * MAX_HEAD_DIM + within]);
                }
            }
            h += 1;
        }
        thread::sync_threads();
        let warp_id = within / WARP_SIZE;
        let lane = within % WARP_SIZE;
        let scale = 1.0 / (MAX_HEAD_DIM as f32).sqrt();
        let kv_first = kv_head * MAX_HEAD_DIM;
        let kv_half = kv_width / 2;
        let kv_first_half = kv_first / 2;
        let half_dim = MAX_HEAD_DIM / 2;
        let is_hi = (within & 1) != 0;
        let v_half_col = kv_first_half + within / 2;
        let mut running_max = [f32::NEG_INFINITY; MAX_GQA_GROUP];
        let mut running_sum = [0.0f32; MAX_GQA_GROUP];
        let mut acc = [0.0f32; MAX_GQA_GROUP];
        let mut page_idx = split;
        while page_idx < total_pages {
            let page_start = page_idx * KV_PAGE_TOKENS;
            let remaining = positions_count - page_start;
            let page_len = if remaining < KV_PAGE_TOKENS {
                remaining
            } else {
                KV_PAGE_TOKENS
            };
            let k_base = key_ptrs[page_idx];
            let v_base = value_ptrs[page_idx];
            let mut local_max = [f32::NEG_INFINITY; MAX_GQA_GROUP];
            if k_base == 0 {
                if within < page_len {
                    let mut h = 0usize;
                    #[unroll]
                    while h < MAX_GQA_GROUP {
                        if h < heads_per_kv {
                            unsafe {
                                (&raw mut SCORES_GQA[h * KV_PAGE_TOKENS + within]).write(0.0);
                            }
                        }
                        h += 1;
                    }
                }
                let mut h = 0usize;
                #[unroll]
                while h < MAX_GQA_GROUP {
                    if h < heads_per_kv {
                        local_max[h] = 0.0;
                    }
                    h += 1;
                }
            } else {
                let k_ptr_u32 = k_base as *const u32;
                let mut p = warp_id;
                while p < page_len {
                    let k_row = unsafe { k_ptr_u32.add(p * kv_half + kv_first_half) };
                    let mut dots = [0.0f32; MAX_GQA_GROUP];
                    let mut d2 = lane;
                    while d2 < half_dim {
                        let packed = unsafe { *k_row.add(d2) };
                        let (k0, k1) = cuda_device::convert::cvt_f32x2_f16x2(packed);
                        let d = d2 * 2;
                        let mut h = 0usize;
                        #[unroll]
                        while h < MAX_GQA_GROUP {
                            if h < heads_per_kv {
                                let q0 =
                                    unsafe { (&raw const QUERY_GQA[h * MAX_HEAD_DIM + d]).read() };
                                let q1 = unsafe {
                                    (&raw const QUERY_GQA[h * MAX_HEAD_DIM + d + 1]).read()
                                };
                                dots[h] += q0 * k0 + q1 * k1;
                            }
                            h += 1;
                        }
                        d2 += WARP_SIZE;
                    }
                    let mut h = 0usize;
                    #[unroll]
                    while h < MAX_GQA_GROUP {
                        if h < heads_per_kv {
                            let s = warp::reduce_sum_f32(dots[h]) * scale;
                            if lane == 0 {
                                unsafe {
                                    (&raw mut SCORES_GQA[h * KV_PAGE_TOKENS + p]).write(s);
                                }
                            }
                            if s > local_max[h] {
                                local_max[h] = s;
                            }
                        }
                        h += 1;
                    }
                    p += WARPS_PER_BLOCK;
                }
            }
            let mut h = 0usize;
            #[unroll]
            while h < MAX_GQA_GROUP {
                if h < heads_per_kv {
                    let mut wmax = local_max[h];
                    let mut off = (WARP_SIZE / 2) as u32;
                    while off > 0 {
                        let other = warp::shuffle_xor_f32(wmax, off);
                        if other > wmax {
                            wmax = other;
                        }
                        off >>= 1;
                    }
                    if lane == 0 {
                        unsafe {
                            (&raw mut REDUCE_GQA[h * WARPS_PER_BLOCK + warp_id]).write(wmax);
                        }
                    }
                }
                h += 1;
            }
            thread::sync_threads();
            let mut new_max = [f32::NEG_INFINITY; MAX_GQA_GROUP];
            let mut rescale = [0.0f32; MAX_GQA_GROUP];
            let mut wsum = [0.0f32; MAX_GQA_GROUP];
            let mut h = 0usize;
            #[unroll]
            while h < MAX_GQA_GROUP {
                if h < heads_per_kv {
                    let mut tile_max = f32::NEG_INFINITY;
                    let mut w = 0usize;
                    #[unroll]
                    while w < WARPS_PER_BLOCK {
                        let m = unsafe { (&raw const REDUCE_GQA[h * WARPS_PER_BLOCK + w]).read() };
                        if m > tile_max {
                            tile_max = m;
                        }
                        w += 1;
                    }
                    let nm = running_max[h].max(tile_max);
                    new_max[h] = nm;
                    rescale[h] = if running_max[h] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (running_max[h] - nm).exp()
                    };
                    let weight = if within < page_len {
                        let s =
                            unsafe { (&raw const SCORES_GQA[h * KV_PAGE_TOKENS + within]).read() };
                        let wt = (s - nm).exp();
                        unsafe {
                            (&raw mut SCORES_GQA[h * KV_PAGE_TOKENS + within]).write(wt);
                        }
                        wt
                    } else {
                        0.0
                    };
                    wsum[h] = warp::reduce_sum_f32(weight);
                }
                h += 1;
            }
            thread::sync_threads();
            if lane == 0 {
                let mut h = 0usize;
                #[unroll]
                while h < MAX_GQA_GROUP {
                    if h < heads_per_kv {
                        unsafe {
                            (&raw mut REDUCE_GQA[h * WARPS_PER_BLOCK + warp_id]).write(wsum[h]);
                        }
                    }
                    h += 1;
                }
            }
            thread::sync_threads();
            let mut h = 0usize;
            #[unroll]
            while h < MAX_GQA_GROUP {
                if h < heads_per_kv {
                    let mut tile_sum = 0.0f32;
                    let mut w = 0usize;
                    #[unroll]
                    while w < WARPS_PER_BLOCK {
                        tile_sum +=
                            unsafe { (&raw const REDUCE_GQA[h * WARPS_PER_BLOCK + w]).read() };
                        w += 1;
                    }
                    running_max[h] = new_max[h];
                    running_sum[h] = running_sum[h] * rescale[h] + tile_sum;
                    acc[h] *= rescale[h];
                }
                h += 1;
            }
            if v_base != 0 {
                let v_ptr_u32 = v_base as *const u32;
                for t in 0..page_len {
                    let packed = unsafe { *v_ptr_u32.add(t * kv_half + v_half_col) };
                    let v_val = if is_hi {
                        cuda_device::convert::cvt_f32_f16x2_hi(packed)
                    } else {
                        cuda_device::convert::cvt_f32_f16x2_lo(packed)
                    };
                    let mut h = 0usize;
                    #[unroll]
                    while h < MAX_GQA_GROUP {
                        if h < heads_per_kv {
                            let w =
                                unsafe { (&raw const SCORES_GQA[h * KV_PAGE_TOKENS + t]).read() };
                            acc[h] += w * v_val;
                        }
                        h += 1;
                    }
                }
            }
            thread::sync_threads();
            page_idx += ATTN_SPLITS;
        }
        let mut h = 0usize;
        #[unroll]
        while h < MAX_GQA_GROUP {
            if h < heads_per_kv {
                let q_head = kv_head * heads_per_kv + h;
                let dst = ((column * q_heads + q_head) * ATTN_SPLITS + split) * ATTN_SPLIT_STRIDE;
                unsafe {
                    *split_work.as_mut_ptr().add(dst + within) = acc[h];
                    if within == 0 {
                        *split_work.as_mut_ptr().add(dst + MAX_HEAD_DIM) = running_max[h];
                        *split_work.as_mut_ptr().add(dst + MAX_HEAD_DIM + 1) = running_sum[h];
                    }
                }
            }
            h += 1;
        }
    }

    #[kernel]
    pub fn attend_paged_gqa_reduce(split_work: &[f32], mut out: DisjointSlice<f32>) {
        let block = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let base = block * ATTN_SPLITS * ATTN_SPLIT_STRIDE;
        let mut g_max = f32::NEG_INFINITY;
        let mut g_sum = 0.0f32;
        let mut g_acc = 0.0f32;
        let mut s = 0usize;
        #[unroll]
        while s < ATTN_SPLITS {
            let off = base + s * ATTN_SPLIT_STRIDE;
            let l_s = split_work[off + MAX_HEAD_DIM + 1];
            if l_s > 0.0 {
                let m_s = split_work[off + MAX_HEAD_DIM];
                let a_s = split_work[off + within];
                let new_max = g_max.max(m_s);
                let scale_old = if g_max == f32::NEG_INFINITY {
                    0.0
                } else {
                    (g_max - new_max).exp()
                };
                let scale_new = (m_s - new_max).exp();
                g_acc = g_acc * scale_old + a_s * scale_new;
                g_sum = g_sum * scale_old + l_s * scale_new;
                g_max = new_max;
            }
            s += 1;
        }
        let val = g_acc / g_sum;
        let at = block * MAX_HEAD_DIM + within;
        if at < out.len() {
            unsafe { *out.as_mut_ptr().add(at) = val };
        }
    }

    #[kernel]
    pub fn kv_append_ring(src: &[f32], position: &[u32], mut cache: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= src.len() {
            return;
        }
        let ring_slots = cache.len() / src.len();
        let slot = (position[0] as usize) % ring_slots;
        let at = slot * src.len() + i;
        unsafe { *cache.as_mut_ptr().add(at) = src[i] };
    }

    #[kernel]
    pub fn kv_append_ring_columns(src: &[f32], positions: &[u32], mut cache: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= src.len() {
            return;
        }
        let width = src.len() / positions.len();
        let column = i / width;
        if column >= positions.len() {
            return;
        }
        let ring_slots = cache.len() / width;
        let slot = (positions[column] as usize) % ring_slots;
        let local = i - column * width;
        let at = slot * width + local;
        unsafe { *cache.as_mut_ptr().add(at) = src[i] };
    }

    #[device]
    fn fill_score_tile_ring(
        query_head: *const f32,
        scores: *mut f32,
        keys: &[f32],
        layout: [usize; 4],
        tile: [usize; 3],
        scale: f32,
    ) {
        let [head_dim, kv_width, kv_first, within] = layout;
        let [tile_start, tile_len, ring_slots] = tile;
        let mut local = within;
        while local < tile_len {
            let slot = (tile_start + local) % ring_slots;
            let key_first = slot * kv_width + kv_first;
            let mut dot: f32 = 0.0;
            for d in 0..head_dim {
                dot += unsafe { *query_head.add(d) } * keys[key_first + d];
            }
            unsafe { *scores.add(local) = dot * scale };
            local += head_dim;
        }
        thread::sync_threads();
    }

    #[device]
    fn attend_over_ring(
        query_head: *const f32,
        scores: *mut f32,
        keys: &[f32],
        values: &[f32],
        layout: [usize; 4],
        ring: [usize; 3],
    ) -> f32 {
        let [head_dim, kv_width, kv_first, within] = layout;
        let [first_pos, positions, ring_slots] = ring;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut largest = f32::NEG_INFINITY;
        let mut offset = 0;
        while offset < positions {
            let remaining = positions - offset;
            let tile_len = if remaining < SCORE_TILE {
                remaining
            } else {
                SCORE_TILE
            };
            fill_score_tile_ring(
                query_head,
                scores,
                keys,
                layout,
                [first_pos + offset, tile_len, ring_slots],
                scale,
            );
            for local in 0..tile_len {
                largest = largest.max(unsafe { *scores.add(local) });
            }
            thread::sync_threads();
            offset += SCORE_TILE;
        }
        let mut total: f32 = 0.0;
        let mut acc: f32 = 0.0;
        let mut offset = 0;
        while offset < positions {
            let remaining = positions - offset;
            let tile_len = if remaining < SCORE_TILE {
                remaining
            } else {
                SCORE_TILE
            };
            fill_score_tile_ring(
                query_head,
                scores,
                keys,
                layout,
                [first_pos + offset, tile_len, ring_slots],
                scale,
            );
            for local in 0..tile_len {
                let slot = (first_pos + offset + local) % ring_slots;
                let weight = (unsafe { *scores.add(local) } - largest).exp();
                total += weight;
                acc += weight * values[slot * kv_width + kv_first + within];
            }
            thread::sync_threads();
            offset += SCORE_TILE;
        }
        acc / total
    }

    #[kernel]
    pub fn attend_ring(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        head_dim: u32,
        kv_width: u32,
        position: &[u32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut QUERY_HEAD: SharedArray<f32, MAX_HEAD_DIM> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f32, SCORE_TILE> = SharedArray::UNINIT;
        let head = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let head_dim = head_dim as usize;
        let kv_width = kv_width as usize;
        let heads_per_kv = query.len() / kv_width;
        let kv_first = head / heads_per_kv * head_dim;
        let total_pos = position[0] as usize + 1;
        let first_pos = total_pos.saturating_sub(DFLASH_WINDOW);
        let positions = total_pos - first_pos;
        let ring_slots = keys.len() / kv_width;
        unsafe { (&raw mut QUERY_HEAD[within]).write(query[head * head_dim + within]) };
        thread::sync_threads();
        let value = attend_over_ring(
            unsafe { &raw const QUERY_HEAD[0] },
            unsafe { &raw mut SCORES[0] },
            keys,
            values,
            [head_dim, kv_width, kv_first, within],
            [first_pos, positions, ring_slots],
        );
        unsafe { *out.as_mut_ptr().add(head * head_dim + within) = value };
    }

    #[kernel]
    pub fn attend_ring_columns(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        head_dim: u32,
        kv_width: u32,
        positions: &[u32],
        mut out: DisjointSlice<f32>,
    ) {
        static mut QUERY_HEAD: SharedArray<f32, MAX_HEAD_DIM> = SharedArray::UNINIT;
        static mut SCORES: SharedArray<f32, SCORE_TILE> = SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let within = thread::threadIdx_x() as usize;
        let head_dim = head_dim as usize;
        let kv_width = kv_width as usize;
        let columns = positions.len();
        let width = query.len() / columns;
        let heads = width / head_dim;
        let column = block / heads;
        let head = block % heads;
        if column >= columns {
            return;
        }
        let heads_per_kv = width / kv_width;
        let kv_first = head / heads_per_kv * head_dim;
        let total_pos = positions[column] as usize + 1;
        let first_pos = total_pos.saturating_sub(DFLASH_WINDOW);
        let count = total_pos - first_pos;
        let ring_slots = keys.len() / kv_width;
        unsafe {
            (&raw mut QUERY_HEAD[within]).write(query[column * width + head * head_dim + within])
        };
        thread::sync_threads();
        let value = attend_over_ring(
            unsafe { &raw const QUERY_HEAD[0] },
            unsafe { &raw mut SCORES[0] },
            keys,
            values,
            [head_dim, kv_width, kv_first, within],
            [first_pos, count, ring_slots],
        );
        let at = block * head_dim + within;
        if at >= out.len() {
            return;
        }
        unsafe { *out.as_mut_ptr().add(at) = value };
    }

    #[kernel]
    pub fn mul_sigmoid(core: &[f32], gate: &[f32], mut out: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = core[i] * sigmoid(gate[i]);
    }

    #[kernel]
    pub fn swiglu(gate: &[f32], up: &[f32], up_offset: u32, mut act: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match act.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = silu(gate[i]) * up[up_offset as usize + i];
    }

    #[kernel]
    pub fn add_scaled(y: &[f32], scale: f32, mut out: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot += scale * y[i];
    }

    #[kernel]
    pub fn grouped_conv(
        x: &[f32],
        dynamic: &[f32],
        base: &[f32],
        stage: u32,
        group_size: u32,
        channels: u32,
        mut out: DisjointSlice<f32>,
    ) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        let stage = stage as usize;
        let group_size = group_size as usize;
        let channels = channels as usize;
        let groups = channels / group_size;
        let kernel = base.len() / (CONV_STAGES * channels);
        let column = i / channels;
        let channel = i - column * channels;
        let group = channel / group_size;
        let mut sum = 0.0f32;
        for offset in 0..kernel.min(column + 1) {
            let at = (column - offset) * channels + channel;
            let weight = base[(stage * kernel + offset) * channels + channel];
            let scale = dynamic[column * CONV_STAGES * kernel * groups
                + (stage * kernel + offset) * groups
                + group];
            sum += weight * x[at] + scale * x[at];
        }
        *slot = sum;
    }

    #[kernel]
    pub fn add_sigmoid_scaled(y: &[f32], gate_logit: &[f32], mut out: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match out.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot += sigmoid(gate_logit[0]) * y[i];
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlacementOptions {
    pub low_reserve: bool,
    pub spare_slots: usize,
}

pub struct Gpu {
    stream: Arc<Stream>,
    module: kernels::LoadedModule,
    matrices: HashMap<String, Matrix>,
    host: OnceCell<HostExperts>,
    experts: HashMap<String, ExpertLayer>,
    placement: Placement,
    options: PlacementOptions,
    stand_in: DeviceBuffer<u32>,
    timer: RefCell<Option<Timer>>,
    swaps: RefCell<swaps::Swaps>,
}

struct Matrix {
    rows: usize,
    cols: usize,
    weights: Weights,
}

enum Weights {
    Bf16 {
        words: DeviceBuffer<u16>,
    },
    Int8 {
        words: DeviceBuffer<u32>,
        row_scales: DeviceBuffer<f32>,
    },
}

#[derive(Clone, Copy)]
enum Bf16Kernel {
    Warp,
    Block,
    Wide,
}

fn bf16_kernel_for(matrix: &Matrix) -> Bf16Kernel {
    if !matrix.cols.is_multiple_of(LOAD_VALUES) || matrix.cols < WIDE_MIN_COLS {
        return Bf16Kernel::Warp;
    }
    if matrix.rows <= BLOCK_ROW_LIMIT {
        return Bf16Kernel::Block;
    }
    Bf16Kernel::Wide
}

#[derive(Clone, Copy)]
enum Int8Kernel {
    Wide,
    Block,
}

fn int8_kernel_for(matrix: &Matrix) -> Int8Kernel {
    if matrix.rows <= BLOCK_ROW_LIMIT {
        return Int8Kernel::Block;
    }
    Int8Kernel::Wide
}

fn is_block_int8(matrix: &Matrix) -> bool {
    let is_int8 = match &matrix.weights {
        Weights::Int8 { .. } => true,
        Weights::Bf16 { .. } => false,
    };
    let is_block = match int8_kernel_for(matrix) {
        Int8Kernel::Block => true,
        Int8Kernel::Wide => false,
    };
    is_int8 && is_block
}

fn pairs_in_one_launch(a: &Matrix, b: &Matrix) -> bool {
    a.cols == b.cols && is_block_int8(a) && is_block_int8(b)
}

fn round_columns(what: &str, len: usize, per_column: usize) -> usize {
    let columns = len / per_column;
    let fits = columns * per_column == len && (1..=ROUND_WIDTH).contains(&columns);
    if !fits {
        panic!(
            "{what} has {len} values, a round takes 1 to {ROUND_WIDTH} whole columns of {per_column}"
        );
    }
    columns
}

fn checked_columns(name: &str, matrix: &Matrix, x_len: usize, y_len: usize) -> usize {
    let columns = x_len / matrix.cols;
    let is_int8 = match &matrix.weights {
        Weights::Int8 { .. } => true,
        Weights::Bf16 { .. } => false,
    };
    let fits = x_len == columns * matrix.cols
        && y_len == columns * matrix.rows
        && (1..=CHUNK_COLUMNS).contains(&columns)
        && (is_int8 || columns == 1);
    if !fits {
        panic!(
            "multiply {name} ({} x {}): x has {x_len} values and y {y_len}, a launch takes 1 to {CHUNK_COLUMNS} columns, BF16 only 1",
            matrix.rows, matrix.cols
        );
    }
    columns
}

fn matrix_bytes(matrix: &Matrix) -> usize {
    match &matrix.weights {
        Weights::Bf16 { .. } => matrix.rows * matrix.cols * BF16_BYTES,
        Weights::Int8 { .. } => matrix.rows * matrix.cols + matrix.rows * F32_BYTES,
    }
}

struct ExpertLayer {
    record_bytes: usize,
    gate_up_scales: DeviceBuffer<f32>,
    down_scales: DeviceBuffer<f32>,
    homes: DeviceBuffer<u32>,
    vram: Option<DeviceBuffer<u32>>,
    pinned: Option<PinnedHostBuffer<u8>>,
}

pub struct ExpertWork {
    plan: DeviceBuffer<u32>,
    factors: DeviceBuffer<f32>,
    picked_plan: DeviceBuffer<u32>,
    picked_factors: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    counts: HashMap<String, DeviceBuffer<u32>>,
}

pub struct ExpertChunkWork {
    header: DeviceBuffer<u32>,
    batch_tasks: DeviceBuffer<u32>,
    slot_tokens: DeviceBuffer<u32>,
    token_slots: DeviceBuffer<u32>,
    token_weights: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    inner: usize,
    hidden: usize,
}

#[derive(Default)]
pub struct PickHomes {
    pub vram: u64,
    pub pinned: u64,
    pub reads_vram: u64,
    pub reads_pinned: u64,
    pub vram_bytes: u64,
    pub pinned_bytes: u64,
}

impl PickHomes {
    pub fn since(&self, before: &PickHomes) -> PickHomes {
        PickHomes {
            vram: self.vram - before.vram,
            pinned: self.pinned - before.pinned,
            reads_vram: self.reads_vram - before.reads_vram,
            reads_pinned: self.reads_pinned - before.reads_pinned,
            vram_bytes: self.vram_bytes - before.vram_bytes,
            pinned_bytes: self.pinned_bytes - before.pinned_bytes,
        }
    }
}

struct ExpertSource<'a> {
    name: String,
    rows: usize,
    cols: usize,
    codes: &'a [u8],
    block_scales: &'a [u8],
    tensor_scales: Vec<f32>,
}

struct ExpertGroup<'a> {
    name: String,
    gate_up: ExpertSource<'a>,
    down: ExpertSource<'a>,
}

impl ExpertGroup<'_> {
    fn experts(&self) -> usize {
        self.gate_up.tensor_scales.len()
    }

    fn bytes(&self) -> usize {
        self.gate_up.codes.len()
            + self.gate_up.block_scales.len()
            + self.down.codes.len()
            + self.down.block_scales.len()
    }

    fn record_bytes(&self) -> usize {
        self.bytes() / self.experts()
    }
}

fn is_matrix_in_vram(tensor: &Tensor) -> bool {
    tensor.dtype == Dtype::Bf16
        && tensor.shape.len() == 2
        && (tensor.name.starts_with(MTP_PREFIX) || !tensor.name.contains("embed"))
        && !tensor.name.contains(".indexer.")
        && !tensor.name.starts_with("model.visual.")
}

fn is_dflash_matrix(tensor: &Tensor) -> bool {
    tensor.dtype == Dtype::Bf16
        && tensor.shape.len() == 2
        && tensor.name != PREDECESSOR
        && tensor.name != SUCCESSOR
}

fn bf16_matrix_on_card(stream: &Stream, tensor: &Tensor, bytes: &[u8]) -> Result<Matrix, String> {
    let buffer = match DeviceBuffer::from_host(stream, bytes) {
        Ok(buffer) => buffer,
        Err(error) => return Err(format!("upload {}: {error:?}", tensor.name)),
    };
    let words = match buffer.cast_chunks::<u16>() {
        Ok(words) => words,
        Err(_) => return Err(format!("{} is not whole bf16 values", tensor.name)),
    };
    Ok(Matrix {
        rows: tensor.shape[0],
        cols: tensor.shape[1],
        weights: Weights::Bf16 { words },
    })
}

fn int8_matrix_on_card(stream: &Stream, tensor: &Tensor, bytes: &[u8]) -> Result<Matrix, String> {
    let rows = tensor.shape[0];
    let cols = tensor.shape[1];
    if !cols.is_multiple_of(VECTOR_BYTES) {
        return Err(format!(
            "{}: the 8-bit kernels need cols to be a multiple of {VECTOR_BYTES}, got {rows} x {cols}",
            tensor.name
        ));
    }
    let quantized = int8_matrix(bytes, cols);
    let codes = match DeviceBuffer::from_host(stream, quantized.codes.as_slice()) {
        Ok(codes) => codes,
        Err(error) => return Err(format!("upload {}: {error:?}", tensor.name)),
    };
    let words = match codes.cast_chunks::<u32>() {
        Ok(words) => words,
        Err(_) => return Err(format!("{} is not whole 32-bit words", tensor.name)),
    };
    let row_scales = match DeviceBuffer::from_host(stream, quantized.row_scales.as_slice()) {
        Ok(row_scales) => row_scales,
        Err(error) => {
            return Err(format!(
                "upload the row scales of {}: {error:?}",
                tensor.name
            ));
        }
    };
    Ok(Matrix {
        rows,
        cols,
        weights: Weights::Int8 { words, row_scales },
    })
}

fn int8_matrix(bytes: &[u8], cols: usize) -> Int8Rows {
    let job_bytes = ROWS_PER_CONVERT_JOB * cols * BF16_BYTES;
    let jobs: Vec<Int8Rows> = bytes
        .par_chunks(job_bytes)
        .map(|job| quantize_int8_rows(&bf16_bytes_to_f32(job), cols))
        .collect();
    let mut codes = Vec::new();
    let mut row_scales = Vec::new();
    for job in jobs {
        codes.extend(job.codes);
        row_scales.extend(job.row_scales);
    }
    Int8Rows { codes, row_scales }
}

impl Gpu {
    pub fn start() -> Result<Gpu, String> {
        let ctx = match CudaContext::new(GPU_NUMBER) {
            Ok(ctx) => ctx,
            Err(error) => return Err(format!("open GPU {GPU_NUMBER}: {error:?}")),
        };
        let module = match kernels::load(&ctx) {
            Ok(module) => module,
            Err(error) => return Err(format!("load the kernels: {error:?}")),
        };
        let stream = match ctx.new_stream() {
            Ok(stream) => stream,
            Err(error) => return Err(format!("make the stream: {error:?}")),
        };
        let stand_in = match DeviceBuffer::<u32>::zeroed(&stream, WORDS_PER_VECTOR) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the stand-in records: {error:?}")),
        };
        let copy = match ctx.new_stream() {
            Ok(stream) => stream,
            Err(error) => return Err(format!("make the copy stream: {error:?}")),
        };
        Ok(Gpu {
            stream,
            module,
            matrices: HashMap::new(),
            host: OnceCell::new(),
            experts: HashMap::new(),
            placement: Placement::default(),
            options: PlacementOptions::default(),
            stand_in,
            timer: RefCell::new(None),
            swaps: RefCell::new(swaps::Swaps::new(copy)),
        })
    }

    pub fn options(&self) -> PlacementOptions {
        self.options
    }

    pub fn open(weights: &WeightSet) -> Result<Gpu, String> {
        Gpu::open_with_use(weights, None, None)
    }

    pub fn open_with_use(
        weights: &WeightSet,
        expert_vram_bytes: Option<usize>,
        uses: Option<&ExpertUse>,
    ) -> Result<Gpu, String> {
        Gpu::open_with_dflash(weights, expert_vram_bytes, uses, None)
    }

    pub fn open_with_dflash(
        weights: &WeightSet,
        expert_vram_bytes: Option<usize>,
        uses: Option<&ExpertUse>,
        dflash: Option<&WeightSet>,
    ) -> Result<Gpu, String> {
        Gpu::open_with_options(
            weights,
            expert_vram_bytes,
            uses,
            dflash,
            PlacementOptions::default(),
        )
    }

    pub fn open_with_options(
        weights: &WeightSet,
        expert_vram_bytes: Option<usize>,
        uses: Option<&ExpertUse>,
        dflash: Option<&WeightSet>,
        options: PlacementOptions,
    ) -> Result<Gpu, String> {
        match Gpu::start() {
            Ok(mut gpu) => {
                gpu.options = options;
                match gpu.load_weights(weights, expert_vram_bytes, uses, dflash) {
                    Ok(()) => Ok(gpu),
                    Err(reason) => Err(reason),
                }
            }
            Err(reason) => Err(reason),
        }
    }

    fn load_weights(
        &mut self,
        weights: &WeightSet,
        expert_vram_bytes: Option<usize>,
        uses: Option<&ExpertUse>,
        dflash: Option<&WeightSet>,
    ) -> Result<(), String> {
        match expert_groups(weights) {
            Ok(groups) => self.load_groups(weights, groups, expert_vram_bytes, uses, dflash),
            Err(reason) => Err(reason),
        }
    }

    fn load_groups(
        &mut self,
        weights: &WeightSet,
        groups: Vec<ExpertGroup>,
        expert_vram_bytes: Option<usize>,
        uses: Option<&ExpertUse>,
        dflash: Option<&WeightSet>,
    ) -> Result<(), String> {
        let eight_bit = !groups.is_empty();
        let (mut drafter, layers): (Vec<ExpertGroup>, Vec<ExpertGroup>) = groups
            .into_iter()
            .partition(|group| group.name.starts_with(MTP_PREFIX));
        if dflash.is_some() {
            drafter.clear();
        }
        let experts_in_layer: Vec<usize> = layers.iter().map(ExpertGroup::experts).collect();
        let reserve = reserve_bytes(dflash.is_some(), self.options.low_reserve);
        match placing_order(uses, &experts_in_layer) {
            Ok(order) => match self.upload_weights(weights, eight_bit, dflash) {
                Ok(()) => match self.place_drafter(weights, drafter) {
                    Ok(()) => {
                        self.place_groups(weights, layers, expert_vram_bytes, &order, reserve)
                    }
                    Err(reason) => Err(reason),
                },
                Err(reason) => Err(reason),
            },
            Err(reason) => Err(reason),
        }
    }

    fn upload_weights(
        &mut self,
        weights: &WeightSet,
        eight_bit: bool,
        dflash: Option<&WeightSet>,
    ) -> Result<(), String> {
        match self.upload_matrices(weights, eight_bit, dflash.is_none()) {
            Ok(()) => self.upload_dflash(dflash),
            Err(reason) => Err(reason),
        }
    }

    fn upload_matrices(
        &mut self,
        weights: &WeightSet,
        eight_bit: bool,
        with_mtp: bool,
    ) -> Result<(), String> {
        let mut failure = None;
        for tensor in weights.tensors() {
            if !is_matrix_in_vram(tensor) || (!with_mtp && tensor.name.starts_with(MTP_PREFIX)) {
                continue;
            }
            let bytes = weights
                .bytes(&tensor.name)
                .expect("the set holds the bytes of each of its tensors");
            let uploaded = if eight_bit {
                int8_matrix_on_card(&self.stream, tensor, bytes)
            } else {
                bf16_matrix_on_card(&self.stream, tensor, bytes)
            };
            match uploaded {
                Ok(matrix) => {
                    self.matrices.insert(tensor.name.clone(), matrix);
                }
                Err(reason) => {
                    failure = Some(reason);
                    break;
                }
            }
        }
        match failure {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    fn upload_dflash(&mut self, dflash: Option<&WeightSet>) -> Result<(), String> {
        let weights = match dflash {
            Some(weights) => weights,
            None => return Ok(()),
        };
        let mut failure = None;
        for tensor in weights.tensors() {
            if !is_dflash_matrix(tensor) {
                continue;
            }
            let bytes = weights
                .bytes(&tensor.name)
                .expect("the set holds the bytes of each of its tensors");
            match int8_matrix_on_card(&self.stream, tensor, bytes) {
                Ok(matrix) => {
                    self.matrices
                        .insert(format!("{DFLASH_PREFIX}{}", tensor.name), matrix);
                }
                Err(reason) => {
                    failure = Some(reason);
                    break;
                }
            }
        }
        match failure {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    fn place_groups(
        &mut self,
        weights: &WeightSet,
        groups: Vec<ExpertGroup>,
        expert_vram_bytes: Option<usize>,
        order: &[(usize, usize)],
        reserve: usize,
    ) -> Result<(), String> {
        if groups.is_empty() {
            return Ok(());
        }
        match expert_budget(expert_vram_bytes, reserve) {
            Ok(budget_bytes) => self.place_by_budget(weights, groups, budget_bytes, order),
            Err(reason) => Err(reason),
        }
    }

    fn place_drafter(
        &mut self,
        weights: &WeightSet,
        drafter: Vec<ExpertGroup>,
    ) -> Result<(), String> {
        let whole: Vec<Vec<bool>> = drafter
            .iter()
            .map(|group| vec![true; group.experts()])
            .collect();
        self.place_each(weights, drafter, &whole)
    }

    fn place_by_budget(
        &mut self,
        weights: &WeightSet,
        groups: Vec<ExpertGroup>,
        budget_bytes: usize,
        order: &[(usize, usize)],
    ) -> Result<(), String> {
        let in_vram = in_vram_by_group(&groups, budget_bytes, order);
        self.place_each(weights, groups, &in_vram)
    }

    fn place_each(
        &mut self,
        weights: &WeightSet,
        groups: Vec<ExpertGroup>,
        in_vram: &[Vec<bool>],
    ) -> Result<(), String> {
        let mut failure = None;
        for (group, flags) in groups.into_iter().zip(in_vram) {
            match self.place_group(weights, group, flags) {
                Ok(()) => {}
                Err(reason) => {
                    failure = Some(reason);
                    break;
                }
            }
        }
        match failure {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    fn place_group(
        &mut self,
        weights: &WeightSet,
        group: ExpertGroup,
        in_vram: &[bool],
    ) -> Result<(), String> {
        let (vram_numbers, pinned_numbers) = split_numbers(in_vram);
        let spare_slots = if pinned_numbers.is_empty() || group.name.starts_with(MTP_PREFIX) {
            0
        } else {
            self.options.spare_slots
        };
        match self.upload_vram(&group, &vram_numbers) {
            Ok(vram) => match self.pin_records(&group, &pinned_numbers, spare_slots) {
                Ok(pinned) => {
                    self.insert_layer(group, in_vram, vram, pinned, spare_slots);
                    weights.forget()
                }
                Err(reason) => Err(reason),
            },
            Err(reason) => Err(reason),
        }
    }

    fn upload_vram(
        &self,
        group: &ExpertGroup,
        numbers: &[usize],
    ) -> Result<Option<DeviceBuffer<u32>>, String> {
        if numbers.is_empty() {
            return Ok(None);
        }
        let mut records = vec![0u8; numbers.len() * group.record_bytes()];
        write_records(&mut records, group, numbers);
        let uploaded = match DeviceBuffer::from_host(&self.stream, records.as_slice()) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("upload {}: {error:?}", group.name)),
        };
        match uploaded.cast_chunks::<u32>() {
            Ok(words) => Ok(Some(words)),
            Err(_) => Err(format!("view the records of {} as words", group.name)),
        }
    }

    fn pin_records(
        &self,
        group: &ExpertGroup,
        numbers: &[usize],
        spare_slots: usize,
    ) -> Result<Option<PinnedHostBuffer<u8>>, String> {
        if numbers.is_empty() {
            return Ok(None);
        }
        let bytes = (numbers.len() + spare_slots) * group.record_bytes();
        let mut records = match PinnedHostBuffer::<u8>::zeroed(self.stream.context(), bytes) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("pin {bytes} bytes of {}: {error:?}", group.name)),
        };
        write_records(records.as_mut_slice(), group, numbers);
        Ok(Some(records))
    }

    fn insert_layer(
        &mut self,
        group: ExpertGroup,
        in_vram: &[bool],
        vram: Option<DeviceBuffer<u32>>,
        pinned: Option<PinnedHostBuffer<u8>>,
        spare_slots: usize,
    ) {
        let record_bytes = group.record_bytes();
        let vram_experts = in_vram.iter().filter(|is_in_vram| **is_in_vram).count();
        let pinned_experts = in_vram.len() - vram_experts;
        let homes_host = homes_of(in_vram);
        if !group.name.starts_with(MTP_PREFIX) {
            self.placement.layers.push(LayerPlacement {
                group: group.name.clone(),
                in_vram: vram_experts,
                in_pinned: pinned_experts,
            });
            self.placement.vram_bytes += vram_experts * record_bytes;
            self.placement.pinned_bytes += pinned_experts * record_bytes;
            let spare = (pinned_experts..pinned_experts + spare_slots).collect();
            self.swaps.get_mut().add_layer(swaps::SwapLayer::new(
                group.name.clone(),
                homes_host.clone(),
                spare,
            ));
        }
        let homes = DeviceBuffer::from_host(&self.stream, homes_host.as_slice())
            .expect("upload the expert homes");
        let gate_up_scales =
            DeviceBuffer::from_host(&self.stream, group.gate_up.tensor_scales.as_slice())
                .expect("upload the gate_up scales");
        let down_scales =
            DeviceBuffer::from_host(&self.stream, group.down.tensor_scales.as_slice())
                .expect("upload the down scales");
        let layer = ExpertLayer {
            record_bytes,
            gate_up_scales,
            down_scales,
            homes,
            vram,
            pinned,
        };
        self.experts.insert(group.name, layer);
    }

    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    #[cfg(test)]
    fn read_matvec(
        &self,
        name: &str,
        x: &[f32],
        launch: impl FnOnce(&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Vec<f32> {
        let matrix = self.matrix(name);
        let outputs = x.len() / matrix.cols * matrix.rows;
        let x_dev = DeviceBuffer::from_host(&self.stream, x).expect("upload x to the GPU");
        let mut y =
            DeviceBuffer::<f32>::zeroed(&self.stream, outputs).expect("allocate y on the GPU");
        launch(&x_dev, &mut y);
        y.to_host_vec(&self.stream)
            .expect("copy y back from the GPU")
    }

    #[cfg(test)]
    pub fn matvec(&self, name: &str, x: &[f32]) -> Vec<f32> {
        self.read_matvec(name, x, |x_dev, y| self.multiply(name, x_dev, y))
    }

    #[cfg(test)]
    fn matvec_with(&self, name: &str, x: &[f32], kernel: Bf16Kernel) -> Vec<f32> {
        self.read_matvec(name, x, |x_dev, y| {
            self.launch_bf16(kernel, self.matrix(name), x_dev, y)
        })
    }

    #[cfg(test)]
    fn matvec_int8_with(&self, name: &str, x: &[f32], kernel: Int8Kernel) -> Vec<f32> {
        self.read_matvec(name, x, |x_dev, y| {
            self.launch_int8(kernel, self.matrix(name), x_dev, y)
        })
    }

    #[cfg(test)]
    fn matmul_int8_with(&self, name: &str, x: &[f32], kernel: Int8Kernel) -> Vec<f32> {
        self.read_matvec(name, x, |x_dev, y| {
            self.launch_int8_matmul(kernel, self.matrix(name), x_dev, y)
        })
    }

    fn matrix(&self, name: &str) -> &Matrix {
        match self.matrices.get(name) {
            Some(matrix) => matrix,
            None => panic!("no matrix named {name} in VRAM"),
        }
    }

    pub fn multiply(&self, name: &str, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>) {
        let matrix = self.matrix(name);
        self.count_reads(matrix_bytes(matrix));
        let columns = checked_columns(name, matrix, x.len(), y.len());
        match &matrix.weights {
            Weights::Bf16 { .. } => self.launch_bf16(bf16_kernel_for(matrix), matrix, x, y),
            Weights::Int8 { .. } if columns == 1 => {
                self.launch_int8(int8_kernel_for(matrix), matrix, x, y)
            }
            Weights::Int8 { .. } if columns <= ROUND_WIDTH => {
                self.launch_int8_matmul(int8_kernel_for(matrix), matrix, x, y)
            }
            Weights::Int8 { .. } => self.launch_int8_matmul_columns(matrix, x, y),
        }
    }

    pub fn multiply_pair(
        &self,
        a: &str,
        b: &str,
        x: &DeviceBuffer<f32>,
        y_a: &mut DeviceBuffer<f32>,
        y_b: &mut DeviceBuffer<f32>,
    ) {
        let matrix_a = self.matrix(a);
        let matrix_b = self.matrix(b);
        if !pairs_in_one_launch(matrix_a, matrix_b) || x.len() / matrix_a.cols > ROUND_WIDTH {
            self.multiply(a, x, y_a);
            self.multiply(b, x, y_b);
            return;
        }
        self.count_reads(matrix_bytes(matrix_a));
        self.count_reads(matrix_bytes(matrix_b));
        checked_columns(a, matrix_a, x.len(), y_a.len());
        checked_columns(b, matrix_b, x.len(), y_b.len());
        self.launch_int8_pair(matrix_a, matrix_b, x, y_a, y_b);
    }

    fn launch_bf16(
        &self,
        kernel: Bf16Kernel,
        matrix: &Matrix,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) {
        let words = match &matrix.weights {
            Weights::Bf16 { words } => words,
            Weights::Int8 { .. } => {
                panic!("a matrix of {} x {} is in 8 bits", matrix.rows, matrix.cols)
            }
        };
        let warp_per_row = LaunchConfig::for_num_elems((matrix.rows * WARP_SIZE) as u32);
        let cols = matrix.cols as u32;
        match kernel {
            Bf16Kernel::Warp => unsafe {
                self.module
                    .bf16_matvec_warp(&self.stream, warp_per_row, words, x, cols, y)
            }
            .expect("launch bf16_matvec_warp"),
            Bf16Kernel::Block => {
                let block_per_row = launch_blocks(matrix.rows, BLOCK_THREADS);
                unsafe {
                    self.module
                        .bf16_matvec_block(&self.stream, block_per_row, words, x, cols, y)
                }
                .expect("launch bf16_matvec_block")
            }
            Bf16Kernel::Wide => unsafe {
                self.module
                    .bf16_matvec_wide(&self.stream, warp_per_row, words, x, cols, y)
            }
            .expect("launch bf16_matvec_wide"),
        }
    }

    fn launch_int8(
        &self,
        kernel: Int8Kernel,
        matrix: &Matrix,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) {
        let (words, row_scales) = match &matrix.weights {
            Weights::Int8 { words, row_scales } => (words, row_scales),
            Weights::Bf16 { .. } => {
                panic!("a matrix of {} x {} is in BF16", matrix.rows, matrix.cols)
            }
        };
        let cols = matrix.cols as u32;
        match kernel {
            Int8Kernel::Wide => {
                let warp_per_row = LaunchConfig::for_num_elems((matrix.rows * WARP_SIZE) as u32);
                unsafe {
                    self.module.int8_matvec_wide(
                        &self.stream,
                        warp_per_row,
                        words,
                        row_scales,
                        x,
                        cols,
                        y,
                    )
                }
                .expect("launch int8_matvec_wide")
            }
            Int8Kernel::Block => {
                let block_per_row = launch_blocks(matrix.rows, BLOCK_THREADS);
                unsafe {
                    self.module.int8_matvec_block(
                        &self.stream,
                        block_per_row,
                        words,
                        row_scales,
                        x,
                        cols,
                        y,
                    )
                }
                .expect("launch int8_matvec_block")
            }
        }
    }

    fn launch_int8_matmul(
        &self,
        kernel: Int8Kernel,
        matrix: &Matrix,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) {
        let (words, row_scales) = match &matrix.weights {
            Weights::Int8 { words, row_scales } => (words, row_scales),
            Weights::Bf16 { .. } => {
                panic!("a matrix of {} x {} is in BF16", matrix.rows, matrix.cols)
            }
        };
        let cols = matrix.cols as u32;
        let columns = (x.len() / matrix.cols) as u32;
        match kernel {
            Int8Kernel::Wide => {
                let warps = matrix.rows.div_ceil(INT8_WIDE_ROWS);
                let warp_threads = LaunchConfig::for_num_elems((warps * WARP_SIZE) as u32);
                unsafe {
                    self.module.int8_matmul_wide(
                        &self.stream,
                        warp_threads,
                        words,
                        row_scales,
                        x,
                        cols,
                        columns,
                        y,
                    )
                }
                .expect("launch int8_matmul_wide")
            }
            Int8Kernel::Block => {
                let block_per_row = launch_blocks(matrix.rows, BLOCK_THREADS);
                unsafe {
                    self.module.int8_matmul_block(
                        &self.stream,
                        block_per_row,
                        words,
                        row_scales,
                        x,
                        cols,
                        columns,
                        y,
                    )
                }
                .expect("launch int8_matmul_block")
            }
        }
    }

    fn launch_int8_matmul_columns(
        &self,
        matrix: &Matrix,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) {
        let (words, row_scales) = match &matrix.weights {
            Weights::Int8 { words, row_scales } => (words, row_scales),
            Weights::Bf16 { .. } => {
                panic!("a matrix of {} x {} is in BF16", matrix.rows, matrix.cols)
            }
        };
        let cols = matrix.cols as u32;
        let columns = (x.len() / matrix.cols) as u32;
        let warp_threads = LaunchConfig::for_num_elems((matrix.rows * WARP_SIZE) as u32);
        unsafe {
            self.module.int8_matmul_columns(
                &self.stream,
                warp_threads,
                words,
                row_scales,
                x,
                cols,
                columns,
                y,
            )
        }
        .expect("launch int8_matmul_columns");
    }

    fn launch_int8_pair(
        &self,
        a: &Matrix,
        b: &Matrix,
        x: &DeviceBuffer<f32>,
        y_a: &mut DeviceBuffer<f32>,
        y_b: &mut DeviceBuffer<f32>,
    ) {
        let (words_a, scales_a) = match &a.weights {
            Weights::Int8 { words, row_scales } => (words, row_scales),
            Weights::Bf16 { .. } => panic!("a matrix of {} x {} is in BF16", a.rows, a.cols),
        };
        let (words_b, scales_b) = match &b.weights {
            Weights::Int8 { words, row_scales } => (words, row_scales),
            Weights::Bf16 { .. } => panic!("a matrix of {} x {} is in BF16", b.rows, b.cols),
        };
        unsafe {
            self.module.int8_matmul_block_pair(
                &self.stream,
                launch_blocks(a.rows + b.rows, BLOCK_THREADS),
                words_a,
                scales_a,
                words_b,
                scales_b,
                x,
                y_a,
                y_b,
            )
        }
        .expect("launch int8_matmul_block_pair");
    }

    #[cfg(test)]
    pub fn matvec_bf16(&self, bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let x_dev = DeviceBuffer::from_host(&self.stream, x).expect("upload x to the GPU");
        let mut y = DeviceBuffer::<f32>::zeroed(&self.stream, rows).expect("allocate y on the GPU");
        self.multiply_bf16_expert(bytes, rows, cols, &x_dev, &mut y);
        y.to_host_vec(&self.stream)
            .expect("copy y back from the GPU")
    }

    pub fn multiply_bf16_expert(
        &self,
        bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) {
        let w = DeviceBuffer::from_host(&self.stream, bytes).expect("upload W to the GPU");
        unsafe {
            self.module.bf16_matvec(
                &self.stream,
                LaunchConfig::for_num_elems(rows as u32),
                &w,
                x,
                cols as u32,
                y,
            )
        }
        .expect("launch bf16_matvec");
        self.stream.synchronize().expect("wait for the GPU");
    }

    pub fn expert_work(&self, inner: usize, hidden: usize) -> Result<ExpertWork, String> {
        self.swaps.borrow_mut().restart_counts();
        let plan = match DeviceBuffer::<u32>::zeroed(&self.stream, PLAN_LEN) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the expert plan: {error:?}")),
        };
        let factors = match DeviceBuffer::<f32>::zeroed(&self.stream, FACTORS) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the expert factors: {error:?}")),
        };
        let picked_plan = match DeviceBuffer::<u32>::zeroed(&self.stream, PLAN_LEN) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the picked plan: {error:?}")),
        };
        let picked_factors = match DeviceBuffer::<f32>::zeroed(&self.stream, FACTORS) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the picked factors: {error:?}")),
        };
        let act = match DeviceBuffer::<f32>::zeroed(&self.stream, MOST_DISTINCT * inner) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the expert activations: {error:?}")),
        };
        let out = match DeviceBuffer::<f32>::zeroed(&self.stream, MOST_DISTINCT * hidden) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("allocate the expert outputs: {error:?}")),
        };
        let mut counts = HashMap::new();
        for (group, layer) in &self.experts {
            match DeviceBuffer::<u32>::zeroed(&self.stream, 2 * layer.gate_up_scales.len()) {
                Ok(table) => {
                    counts.insert(group.clone(), table);
                }
                Err(error) => return Err(format!("allocate the picks of {group}: {error:?}")),
            }
        }
        Ok(ExpertWork {
            plan,
            factors,
            picked_plan,
            picked_factors,
            act,
            out,
            counts,
        })
    }

    fn expert_layer(&self, group: &str) -> &ExpertLayer {
        match self.experts.get(group) {
            Some(layer) => layer,
            None => panic!("no experts named {group} on the GPU"),
        }
    }

    pub fn choose_experts(&self, group: &str, router: &DeviceBuffer<f32>, work: &mut ExpertWork) {
        self.pick(
            group,
            router,
            &mut work.plan,
            &mut work.factors,
            &mut work.counts,
        );
    }

    fn pick(
        &self,
        group: &str,
        router: &DeviceBuffer<f32>,
        plan: &mut DeviceBuffer<u32>,
        factors: &mut DeviceBuffer<f32>,
        counts: &mut HashMap<String, DeviceBuffer<u32>>,
    ) {
        let layer = self.expert_layer(group);
        round_columns(
            "the router scores",
            router.len(),
            layer.gate_up_scales.len(),
        );
        let counts = counts
            .get_mut(group)
            .expect("the work counts every expert group");
        unsafe {
            self.module.pick_experts(
                &self.stream,
                launch_blocks(1, BLOCK_THREADS),
                router,
                &layer.gate_up_scales,
                &layer.down_scales,
                &layer.homes,
                plan,
                factors,
                counts,
            )
        }
        .expect("launch pick_experts");
    }

    pub fn host_fits(&self, work: &ExpertWork) -> bool {
        let hidden = work.out.len() / MOST_DISTINCT;
        let inner = work.act.len() / MOST_DISTINCT;
        hidden.is_multiple_of(CHUNK_VALUES) && inner.is_multiple_of(CHUNK_VALUES)
    }

    pub fn choose_experts_split(
        &self,
        group: &str,
        router: &DeviceBuffer<f32>,
        x: &DeviceBuffer<f32>,
        work: &mut ExpertWork,
    ) {
        let layer = self.expert_layer(group);
        let hidden = work.out.len() / MOST_DISTINCT;
        let inner = work.act.len() / MOST_DISTINCT;
        let host = self.host.get_or_init(|| {
            let mailbox = PinnedHostBuffer::<u32>::zeroed(self.stream.context(), box_words(hidden))
                .expect("pin the CPU experts' mailbox");
            HostExperts::start(mailbox, hidden, inner).expect("start the CPU experts")
        });
        host.register(
            layer_number(group) as u32,
            layer.pinned.as_ref(),
            layer.record_bytes,
        );
        self.pick(
            group,
            router,
            &mut work.picked_plan,
            &mut work.picked_factors,
            &mut work.counts,
        );
        let mut mailbox = self.pinned_view(host.mailbox());
        unsafe {
            self.module.split_for_host(
                &self.stream,
                launch_blocks(1, BLOCK_THREADS),
                &work.picked_plan,
                &work.picked_factors,
                x,
                &mut work.plan,
                &mut work.factors,
                &mut mailbox,
                layer_number(group) as u32,
            )
        }
        .expect("launch split_for_host");
    }

    pub fn merge_host_experts(&self, work: &mut ExpertWork) {
        let host = self
            .host
            .get()
            .expect("the CPU experts started by choose_experts_split");
        let hidden = work.out.len() / MOST_DISTINCT;
        let mut mailbox = self.pinned_view(host.mailbox());
        unsafe {
            self.module
                .wait_for_host(&self.stream, launch_blocks(1, 1), &mut mailbox, WAIT_POLLS)
        }
        .expect("launch wait_for_host");
        unsafe {
            self.module.merge_from_host(
                &self.stream,
                LaunchConfig::for_num_elems(work.out.len() as u32),
                &mailbox,
                box_output(hidden) as u32,
                &mut work.out,
            )
        }
        .expect("launch merge_from_host");
    }

    pub fn check_host_experts(&self) {
        let host = match self.host.get() {
            Some(host) => host,
            None => return,
        };
        host.check();
    }

    #[cfg(test)]
    fn host(&self) -> Option<&HostExperts> {
        self.host.get()
    }

    #[cfg(test)]
    fn host_mut(&mut self) -> Option<&mut HostExperts> {
        self.host.get_mut()
    }

    fn count_tables<'a>(&self, work: &'a ExpertWork) -> Vec<(&'a String, &'a DeviceBuffer<u32>)> {
        let mut tables: Vec<(&String, &DeviceBuffer<u32>)> = work
            .counts
            .iter()
            .filter(|(group, _)| !group.starts_with(MTP_PREFIX))
            .collect();
        tables.sort_by(|a, b| layer_number(a.0).cmp(&layer_number(b.0)).then(a.0.cmp(b.0)));
        tables
    }

    pub fn read_counts(&self, work: &ExpertWork) -> ExpertUse {
        let layers = self
            .count_tables(work)
            .into_iter()
            .map(|(_, table)| {
                let mut counts = table
                    .to_host_vec(&self.stream)
                    .expect("copy the expert picks back");
                counts.truncate(counts.len() / 2);
                counts
            })
            .collect();
        ExpertUse { layers }
    }

    pub fn read_pick_homes(&self, work: &ExpertWork) -> PickHomes {
        let mut picks = PickHomes::default();
        for (group, table) in self.count_tables(work) {
            let layer = self.expert_layer(group);
            let counts = table
                .to_host_vec(&self.stream)
                .expect("copy the expert picks back");
            let experts = counts.len() / 2;
            let homes = layer
                .homes
                .to_host_vec(&self.stream)
                .expect("copy the expert homes back");
            for (number, home) in homes.iter().enumerate() {
                let pick_count = u64::from(counts[number]);
                let read_count = u64::from(counts[experts + number]);
                if (*home & PINNED_HOME) == 0 {
                    picks.vram += pick_count;
                    picks.reads_vram += read_count;
                    picks.vram_bytes += read_count * layer.record_bytes as u64;
                } else {
                    picks.pinned += pick_count;
                    picks.reads_pinned += read_count;
                    picks.pinned_bytes += read_count * layer.record_bytes as u64;
                }
            }
        }
        picks
    }

    fn pinned_view<T: cuda_core::DeviceCopy>(
        &self,
        records: &PinnedHostBuffer<T>,
    ) -> DeviceBuffer<u32> {
        let bytes = records.len() * std::mem::size_of::<T>();
        let storage = unsafe {
            RawDeviceBuffer::borrowed_from_raw_parts(
                records.as_ptr() as u64,
                bytes,
                self.stream.context().clone(),
            )
        };
        unsafe { DeviceBuffer::<u32>::from_storage(storage, bytes / WORD_BYTES) }
            .expect("view the pinned records as words")
    }

    fn view_of<T: cuda_core::DeviceCopy>(
        &self,
        buffer: &DeviceBuffer<T>,
        first: usize,
        len: usize,
    ) -> DeviceBuffer<T> {
        assert!(
            first + len <= buffer.len(),
            "the view {first}+{len} passes the buffer of {}",
            buffer.len()
        );
        let size = std::mem::size_of::<T>();
        let storage = unsafe {
            RawDeviceBuffer::borrowed_from_raw_parts(
                buffer.cu_deviceptr() + (first * size) as u64,
                len * size,
                self.stream.context().clone(),
            )
        };
        unsafe { DeviceBuffer::<T>::from_storage(storage, len) }
            .expect("view a window of the buffer")
    }

    pub fn multiply_experts(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertWork) {
        let layer = self.expert_layer(group);
        let inner = work.act.len() / MOST_DISTINCT;
        let hidden = work.out.len() / MOST_DISTINCT;
        if !inner.is_multiple_of(VECTOR_CODES) || !hidden.is_multiple_of(VECTOR_CODES) {
            panic!(
                "the expert kernels need inner and hidden to be multiples of {VECTOR_CODES}, got {inner} and {hidden}"
            );
        }
        round_columns("the experts' input", x.len(), hidden);
        let pinned = layer
            .pinned
            .as_ref()
            .map(|records| self.pinned_view(records));
        let pinned_records = pinned.as_ref().unwrap_or(&self.stand_in);
        let vram_records = layer.vram.as_ref().unwrap_or(&self.stand_in);
        unsafe {
            self.module.experts_gate_up(
                &self.stream,
                launch_blocks(EXPERT_BLOCKS, BLOCK_THREADS),
                vram_records,
                pinned_records,
                x,
                &work.plan,
                &work.factors,
                layer.record_bytes as u32,
                &mut work.act,
            )
        }
        .expect("launch experts_gate_up");
        unsafe {
            self.module.experts_down(
                &self.stream,
                launch_blocks(EXPERT_BLOCKS, BLOCK_THREADS),
                vram_records,
                pinned_records,
                &work.act,
                &work.plan,
                &work.factors,
                layer.record_bytes as u32,
                &mut work.out,
            )
        }
        .expect("launch experts_down");
    }

    pub fn combine_experts(
        &self,
        work: &ExpertWork,
        shared: &DeviceBuffer<f32>,
        gate_logit: &DeviceBuffer<f32>,
        block: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.module.moe_combine(
                &self.stream,
                LaunchConfig::for_num_elems(block.len() as u32),
                &work.out,
                &work.factors,
                shared,
                gate_logit,
                block,
            )
        }
        .expect("launch moe_combine");
    }

    pub fn expert_chunk_work(
        &self,
        inner: usize,
        hidden: usize,
    ) -> Result<ExpertChunkWork, String> {
        let header = match DeviceBuffer::<u32>::zeroed(&self.stream, 2) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk header: {e:?}")),
        };
        let batch_tasks = match DeviceBuffer::<u32>::zeroed(
            &self.stream,
            MAX_CHUNK_BATCHES * CHUNK_BATCH_WORDS,
        ) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk batch tasks: {e:?}")),
        };
        let slot_tokens = match DeviceBuffer::<u32>::zeroed(&self.stream, CHUNK_SLOTS) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk slot tokens: {e:?}")),
        };
        let token_slots = match DeviceBuffer::<u32>::zeroed(&self.stream, CHUNK_SLOTS) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk token slots: {e:?}")),
        };
        let token_weights = match DeviceBuffer::<f32>::zeroed(&self.stream, CHUNK_SLOTS) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk token weights: {e:?}")),
        };
        let act = match DeviceBuffer::<f32>::zeroed(&self.stream, CHUNK_SLOTS * inner) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk expert act: {e:?}")),
        };
        let out = match DeviceBuffer::<f32>::zeroed(&self.stream, CHUNK_SLOTS * hidden) {
            Ok(b) => b,
            Err(e) => return Err(format!("allocate chunk expert out: {e:?}")),
        };
        Ok(ExpertChunkWork {
            header,
            batch_tasks,
            slot_tokens,
            token_slots,
            token_weights,
            act,
            out,
            inner,
            hidden,
        })
    }

    pub fn choose_experts_chunk(
        &self,
        group: &str,
        router: &DeviceBuffer<f32>,
        columns: usize,
        work: &mut ExpertChunkWork,
    ) {
        let layer = self.expert_layer(group);
        unsafe {
            self.module.pick_experts_chunk(
                &self.stream,
                launch_blocks(1, BLOCK_THREADS),
                router,
                &layer.gate_up_scales,
                &layer.down_scales,
                &layer.homes,
                columns as u32,
                &mut work.header,
                &mut work.batch_tasks,
                &mut work.slot_tokens,
                &mut work.token_slots,
                &mut work.token_weights,
            )
        }
        .expect("launch pick_experts_chunk");
    }

    pub fn multiply_experts_chunk(
        &self,
        group: &str,
        x: &DeviceBuffer<f32>,
        work: &mut ExpertChunkWork,
    ) {
        let layer = self.expert_layer(group);
        let pinned = layer
            .pinned
            .as_ref()
            .map(|records| self.pinned_view(records));
        let pinned_records = pinned.as_ref().unwrap_or(&self.stand_in);
        let vram_records = layer.vram.as_ref().unwrap_or(&self.stand_in);
        unsafe {
            self.module.experts_gate_up_chunk(
                &self.stream,
                launch_blocks(EXPERT_BLOCKS, BLOCK_THREADS),
                vram_records,
                pinned_records,
                x,
                &work.header,
                &work.batch_tasks,
                &work.slot_tokens,
                layer.record_bytes as u32,
                work.inner as u32,
                work.hidden as u32,
                &mut work.act,
            )
        }
        .expect("launch experts_gate_up_chunk");
        unsafe {
            self.module.experts_down_chunk(
                &self.stream,
                launch_blocks(EXPERT_BLOCKS, BLOCK_THREADS),
                vram_records,
                pinned_records,
                &work.act,
                &work.header,
                &work.batch_tasks,
                layer.record_bytes as u32,
                work.inner as u32,
                work.hidden as u32,
                &mut work.out,
            )
        }
        .expect("launch experts_down_chunk");
    }

    pub fn multiply_experts_chunk_tiles(
        &self,
        group: &str,
        x: &DeviceBuffer<f32>,
        work: &mut ExpertChunkWork,
    ) {
        if !tiles::tiles_fit(work.inner, work.hidden) {
            panic!(
                "the expert chunk tiles need inner and hidden to be multiples of {}, got {} and {}",
                kernels::TILE_VALUES,
                work.inner,
                work.hidden
            );
        }
        let layer = self.expert_layer(group);
        let pinned = layer
            .pinned
            .as_ref()
            .map(|records| self.pinned_view(records));
        let pinned_records = pinned.as_ref().unwrap_or(&self.stand_in);
        let vram_records = layer.vram.as_ref().unwrap_or(&self.stand_in);
        unsafe {
            self.module.experts_gate_up_chunk_tiles(
                &self.stream,
                launch_blocks(EXPERT_BLOCKS, BLOCK_THREADS),
                vram_records,
                pinned_records,
                x,
                &work.header,
                &work.batch_tasks,
                &work.slot_tokens,
                layer.record_bytes as u32,
                work.inner as u32,
                work.hidden as u32,
                &mut work.act,
            )
        }
        .expect("launch experts_gate_up_chunk_tiles");
        unsafe {
            self.module.experts_down_chunk_tiles(
                &self.stream,
                launch_blocks(EXPERT_BLOCKS, BLOCK_THREADS),
                vram_records,
                pinned_records,
                &work.act,
                &work.header,
                &work.batch_tasks,
                &work.slot_tokens,
                layer.record_bytes as u32,
                work.inner as u32,
                work.hidden as u32,
                &mut work.out,
            )
        }
        .expect("launch experts_down_chunk_tiles");
    }

    pub fn combine_experts_chunk(
        &self,
        work: &ExpertChunkWork,
        shared: &DeviceBuffer<f32>,
        gate_logit: &DeviceBuffer<f32>,
        block: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.module.moe_combine_chunk(
                &self.stream,
                LaunchConfig::for_num_elems(block.len() as u32),
                &work.out,
                &work.token_slots,
                &work.token_weights,
                shared,
                gate_logit,
                block,
            )
        }
        .expect("launch moe_combine_chunk");
    }

    pub fn begin_capture(&self) -> Capture {
        unsafe {
            self.stream
                .begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
        }
        .expect("begin the token's capture");
        self.with_timer(Timer::clear_plan);
        self.mark(Part::Start);
        Capture {
            stream: self.stream.clone(),
            active: true,
        }
    }

    pub fn end_capture(&self, mut capture: Capture) -> Result<TokenGraph, String> {
        capture.active = false;
        let graph = match unsafe { self.stream.end_capture() } {
            Ok(graph) => graph,
            Err(error) => return Err(format!("end the token's capture: {error:?}")),
        };
        let mut exec = std::ptr::null_mut();
        let instantiated =
            unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }.result();
        unsafe { sys::cuGraphDestroy(graph) };
        match instantiated {
            Ok(()) => Ok(TokenGraph {
                exec,
                stream: self.stream.clone(),
                marks: self.take_marks(),
            }),
            Err(error) => Err(format!("instantiate the token's graph: {error:?}")),
        }
    }

    pub fn launch_graph(&self, graph: &TokenGraph) {
        if graph.marks.is_empty() {
            self.launch(graph);
            return;
        }
        let started = Instant::now();
        self.launch(graph);
        self.stream
            .synchronize()
            .expect("wait for the token's graph");
        let waited = started.elapsed();
        self.with_timer(|timer| timer.collect(&graph.marks, waited));
    }

    fn launch(&self, graph: &TokenGraph) {
        unsafe { sys::cuGraphLaunch(graph.exec, self.stream.cu_stream()) }
            .result()
            .expect("launch the token's graph");
    }

    pub fn start_timer(&self) {
        *self.timer.borrow_mut() = Some(Timer::default());
    }

    pub fn timer_on(&self) -> bool {
        self.timer.borrow().is_some()
    }

    pub fn take_timings(&self) -> Timings {
        match self.timer.borrow_mut().as_mut() {
            Some(timer) => timer.take(),
            None => Timings::default(),
        }
    }

    pub fn mark(&self, part: Part) {
        if self.timer_on() && self.is_capturing() {
            self.with_timer(|timer| timer.mark(&self.stream, part));
        }
    }

    pub fn count_reads(&self, bytes: usize) {
        if self.timer_on() && self.is_capturing() {
            self.with_timer(|timer| timer.count_reads(bytes as u64));
        }
    }

    pub fn host_time<T>(&self, part: Part, work: impl FnOnce() -> T) -> T {
        if !self.timer_on() {
            return work();
        }
        let started = Instant::now();
        let value = work();
        let elapsed = started.elapsed();
        self.with_timer(|timer| timer.add_host(part, elapsed));
        value
    }

    fn is_capturing(&self) -> bool {
        let mut status = sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
        unsafe { sys::cuStreamIsCapturing(self.stream.cu_stream(), &mut status) }
            .result()
            .expect("ask whether the stream is capturing");
        status == sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE
    }

    fn with_timer(&self, record: impl FnOnce(&mut Timer)) {
        let mut slot = self.timer.borrow_mut();
        let timer = match slot.as_mut() {
            Some(timer) => timer,
            None => return,
        };
        record(timer);
    }

    fn take_marks(&self) -> Vec<(Part, u64)> {
        match self.timer.borrow_mut().as_mut() {
            Some(timer) => timer.take_plan(),
            None => Vec::new(),
        }
    }
}

pub struct TokenGraph {
    exec: sys::CUgraphExec,
    stream: Arc<Stream>,
    marks: Vec<(Part, u64)>,
}

impl Drop for TokenGraph {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        unsafe { sys::cuGraphExecDestroy(self.exec) };
    }
}

pub struct Capture {
    stream: Arc<Stream>,
    active: bool,
}

impl Drop for Capture {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let _ = self.stream.context().bind_to_thread();
        let graph = match unsafe { self.stream.end_capture() } {
            Ok(graph) => graph,
            Err(_) => return,
        };
        unsafe { sys::cuGraphDestroy(graph) };
    }
}

fn reserve_bytes(dflash: bool, low: bool) -> usize {
    let base = if low {
        VRAM_RESERVE_LOW_BYTES
    } else {
        VRAM_RESERVE_BYTES
    };
    if dflash {
        base + DFLASH_RESERVE_BYTES
    } else {
        base
    }
}

fn expert_budget(expert_vram_bytes: Option<usize>, reserve: usize) -> Result<usize, String> {
    match expert_vram_bytes {
        Some(bytes) => Ok(bytes),
        None => free_vram_bytes().map(|free| free.saturating_sub(reserve)),
    }
}

fn free_vram_bytes() -> Result<usize, String> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let status = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    match status.result() {
        Ok(()) => Ok(free),
        Err(error) => Err(format!("read the free VRAM: {error:?}")),
    }
}

fn expert_groups(weights: &WeightSet) -> Result<Vec<ExpertGroup<'_>>, String> {
    let experts = weights
        .tensors()
        .into_iter()
        .filter(|tensor| tensor.dtype == Dtype::U8 && tensor.shape.len() == 3);
    let mut sources = Vec::new();
    let mut failure = None;
    for tensor in experts {
        match expert_source(weights, tensor) {
            Ok(source) => sources.push(source),
            Err(reason) => {
                failure = Some(reason);
                break;
            }
        }
    }
    match failure {
        Some(reason) => Err(reason),
        None => group_by_layer(sources),
    }
}

fn expert_source<'a>(weights: &'a WeightSet, tensor: &Tensor) -> Result<ExpertSource<'a>, String> {
    let codes = weights
        .bytes(&tensor.name)
        .expect("the set holds the bytes of each of its tensors");
    let block_scales_name = format!("{}.block_scales", tensor.name);
    let block_scales = match weights.bytes(&block_scales_name) {
        Ok(bytes) => bytes,
        Err(reason) => return Err(format!("experts {}: {reason}", tensor.name)),
    };
    let tensor_scales_name = format!("{}.tensor_scales", tensor.name);
    let tensor_scale_bytes = match weights.bytes(&tensor_scales_name) {
        Ok(bytes) => bytes,
        Err(reason) => return Err(format!("experts {}: {reason}", tensor.name)),
    };
    let (tensor_scales, _) = tensor_scale_bytes.as_chunks::<F32_BYTES>();
    Ok(ExpertSource {
        name: tensor.name.clone(),
        rows: tensor.shape[1],
        cols: tensor.shape[2] * CODES_PER_BYTE,
        codes,
        block_scales,
        tensor_scales: tensor_scales
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect(),
    })
}

fn group_by_layer(sources: Vec<ExpertSource<'_>>) -> Result<Vec<ExpertGroup<'_>>, String> {
    let mut by_layer: BTreeMap<(usize, String), Vec<ExpertSource>> = BTreeMap::new();
    for source in sources {
        let name = group_name(&source.name).to_string();
        by_layer
            .entry((layer_number(&name), name))
            .or_default()
            .push(source);
    }
    let mut groups = Vec::new();
    let mut failure = None;
    for ((_, name), members) in by_layer {
        match expert_group(name, members) {
            Ok(group) => groups.push(group),
            Err(reason) => {
                failure = Some(reason);
                break;
            }
        }
    }
    match failure {
        Some(reason) => Err(reason),
        None => Ok(groups),
    }
}

fn expert_group<'a>(
    name: String,
    members: Vec<ExpertSource<'a>>,
) -> Result<ExpertGroup<'a>, String> {
    let mut gate_up = None;
    let mut down = None;
    for member in members {
        if member.name.ends_with(".gate_up_proj") {
            gate_up = Some(member);
        } else if member.name.ends_with(".down_proj") {
            down = Some(member);
        } else {
            return Err(format!(
                "experts {name}: {} is neither gate_up_proj nor down_proj",
                member.name
            ));
        }
    }
    match (gate_up, down) {
        (Some(gate_up), Some(down)) => {
            if fits_together(&gate_up, &down) {
                Ok(ExpertGroup {
                    name,
                    gate_up,
                    down,
                })
            } else {
                Err(format!(
                    "experts {name}: gate_up_proj and down_proj have different shapes"
                ))
            }
        }
        _ => Err(format!(
            "experts {name}: needs one gate_up_proj and one down_proj"
        )),
    }
}

fn fits_together(gate_up: &ExpertSource, down: &ExpertSource) -> bool {
    down.rows == gate_up.cols
        && gate_up.rows == 2 * down.cols
        && down.tensor_scales.len() == gate_up.tensor_scales.len()
}

fn in_vram_by_group(
    groups: &[ExpertGroup],
    budget_bytes: usize,
    order: &[(usize, usize)],
) -> Vec<Vec<bool>> {
    let mut in_vram: Vec<Vec<bool>> = groups
        .iter()
        .map(|group| vec![false; group.experts()])
        .collect();
    let mut vram_left = budget_bytes;
    let mut vram_full = false;
    for (layer, number) in order {
        let record_bytes = groups[*layer].record_bytes();
        let fits_in_vram = !vram_full && record_bytes <= vram_left;
        if fits_in_vram {
            vram_left -= record_bytes;
            in_vram[*layer][*number] = true;
        } else {
            vram_full = true;
        }
    }
    in_vram
}

fn split_numbers(in_vram: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let mut vram = Vec::new();
    let mut pinned = Vec::new();
    for (number, is_in_vram) in in_vram.iter().enumerate() {
        if *is_in_vram {
            vram.push(number);
        } else {
            pinned.push(number);
        }
    }
    (vram, pinned)
}

fn homes_of(in_vram: &[bool]) -> Vec<u32> {
    let mut vram_slots = 0;
    let mut pinned_slots = 0;
    let mut homes = Vec::new();
    for is_in_vram in in_vram {
        if *is_in_vram {
            homes.push(vram_slots);
            vram_slots += 1;
        } else {
            homes.push(PINNED_HOME | pinned_slots);
            pinned_slots += 1;
        }
    }
    homes
}

fn write_records(target: &mut [u8], group: &ExpertGroup, numbers: &[usize]) {
    let experts = group.experts();
    let gate_up_codes = group.gate_up.codes.len() / experts;
    let gate_up_scales = group.gate_up.block_scales.len() / experts;
    let down_codes = group.down.codes.len() / experts;
    for (record, number) in target.chunks_exact_mut(group.record_bytes()).zip(numbers) {
        let (gate_up_codes_out, rest) = record.split_at_mut(gate_up_codes);
        let (gate_up_scales_out, rest) = rest.split_at_mut(gate_up_scales);
        let (down_codes_out, down_scales_out) = rest.split_at_mut(down_codes);
        copy_expert(gate_up_codes_out, group.gate_up.codes, *number);
        copy_expert(gate_up_scales_out, group.gate_up.block_scales, *number);
        copy_expert(down_codes_out, group.down.codes, *number);
        copy_expert(down_scales_out, group.down.block_scales, *number);
    }
}

fn copy_expert(out: &mut [u8], source: &[u8], number: usize) {
    let from = number * out.len();
    out.copy_from_slice(&source[from..from + out.len()]);
}

fn group_name(tensor_name: &str) -> &str {
    match tensor_name.rfind('.') {
        Some(dot) => &tensor_name[..dot],
        None => tensor_name,
    }
}

fn layer_number(group: &str) -> usize {
    let parts: Vec<&str> = group.split('.').collect();
    match parts.windows(2).find(|pair| pair[0] == "layers") {
        Some(pair) => pair[1].parse().unwrap_or(0),
        None => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::expert_use::ExpertUse;
    use super::timer::Part;
    use super::{
        BLOCK_THREADS, Bf16Kernel, CHOSEN_EXPERTS, CHUNK_COLUMNS, CODES_PER_BYTE, CONV_STAGES,
        DELTA_COMMIT, DELTA_SLICES, DELTA_STEP, DELTA_WINDOW, DFLASH_RESERVE_BYTES, ExpertWork,
        FACTOR_DOWN, FACTOR_WEIGHT, FACTORS, Gpu, Int8Kernel, LayerPlacement, MOST_DISTINCT,
        NO_RANK, NVFP4_BLOCK, PINNED_HOME, PLAN_COLUMNS, PLAN_COUNT, PLAN_HOMES, PLAN_LEN,
        PLAN_RANKS, ROUND_WIDTH, VRAM_RESERVE_BYTES, int8_kernel_for, is_matrix_in_vram,
        launch_blocks, reserve_bytes,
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

    pub(super) fn expert_values(
        tensor: usize,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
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
            let quantized =
                quantize_experts(&expert_values(tensor, experts, *rows, *cols), experts);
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
        gpu.choose_experts(group, &router_dev, work);
        gpu.multiply_experts(group, &x_dev, work);
        let act = work.act.to_host_vec(&gpu.stream).expect("copy act back");
        let out = work.out.to_host_vec(&gpu.stream).expect("copy out back");
        let shared = DeviceBuffer::<f32>::zeroed(&gpu.stream, columns * hidden)
            .expect("allocate the shared");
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

    fn bf16_folder(
        dir_name: &str,
        matrices: &[(String, [usize; 2], Vec<u8>)],
    ) -> (WeightSet, PathBuf) {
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
        let gpu =
            Gpu::open_with_use(&weights, Some(SMALL_GROUP_BYTES), None).expect("open the GPU");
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
            let mut b_one =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, 4 * columns).expect("allocate b");
            gpu.multiply("int8.pair.a", &x_dev, &mut a_one);
            gpu.multiply("int8.pair.b", &x_dev, &mut b_one);
            let mut a_pair =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, 256 * columns).expect("allocate a");
            let mut b_pair =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, 4 * columns).expect("allocate b");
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
        let homes_dev = DeviceBuffer::from_host(&gpu.stream, homes).expect("upload the homes");
        let mut plan =
            DeviceBuffer::<u32>::zeroed(&gpu.stream, PLAN_LEN).expect("allocate the plan");
        let mut factors =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, FACTORS).expect("allocate the factors");
        unsafe {
            gpu.module.pick_experts(
                &gpu.stream,
                launch_blocks(1, BLOCK_THREADS),
                &logits_dev,
                &gate_up_dev,
                &down_dev,
                &homes_dev,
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
                let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, 2 * experts)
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
            let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, 2 * BLOCK_THREADS)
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
            let mut counts =
                DeviceBuffer::<u32>::zeroed(&gpu.stream, 2 * experts).expect("allocate the counts");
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
            let want = [picked.clone(), picked].concat();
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
        let mut counts = DeviceBuffer::<u32>::zeroed(&gpu.stream, 2 * BLOCK_THREADS)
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
            [picks, reads].concat(),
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
                let act_slots =
                    column * CHOSEN_EXPERTS * INNER..(column + 1) * CHOSEN_EXPERTS * INNER;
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
        let down = quantize_experts(&expert_values(1, ALL_EXPERTS, HIDDEN, INNER), ALL_EXPERTS)
            .dequantized;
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
        let split = Gpu::open_with_use(&weights, Some(8 * RECORD_BYTES), Some(&uses))
            .expect("open the GPU");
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
            let (weights, dir) =
                expert_folder("local-llm-gpu-real-widths", CHOSEN_EXPERTS, &tensors);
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
                        let (want_act, want_out) = wanted_experts(
                            &gate_up,
                            &down,
                            number,
                            &xs[column],
                            inner,
                            REAL_HIDDEN,
                        );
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
                check("act", &[*want], &[*value])
                    .expect("every positive FP8 code gives its own scale");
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
        let shared =
            DeviceBuffer::from_host(&gpu.stream, &[2.0f32]).expect("upload the shared expert");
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
        let up = [0.0; 4];
        let normed = [1e8, -1e8, 1.0, 0.0];
        let up_dev = DeviceBuffer::from_host(&gpu.stream, &up).expect("upload up");
        let normed_dev = DeviceBuffer::from_host(&gpu.stream, &normed).expect("upload normed");
        let mut mixed = DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("allocate mixed");
        unsafe {
            gpu.module.hyper_mix_sum(
                &gpu.stream,
                LaunchConfig::for_num_elems(1),
                &up_dev,
                &normed_dev,
                4.0,
                1,
                &mut mixed,
            )
        }
        .expect("launch hyper_mix_sum");
        let got = mixed.to_host_vec(&gpu.stream).expect("copy mixed back");
        check("hyper_mix_sum", &[0.125], &got).expect("the streams add up in order");
    }

    const STREAMS: usize = 4;
    const COLUMNS: usize = 3;

    fn wave(len: usize, phase: usize) -> Vec<f32> {
        (0..len).map(|index| fraction(index + phase)).collect()
    }

    fn columns_of(values: &[f32]) -> Vec<&[f32]> {
        values.chunks(values.len() / COLUMNS).collect()
    }

    fn mix_sum_on_the_gpu(gpu: &Gpu, up: &[f32], normed: &[f32], columns: u32) -> Vec<f32> {
        let up_dev = DeviceBuffer::from_host(&gpu.stream, up).expect("upload up");
        let normed_dev = DeviceBuffer::from_host(&gpu.stream, normed).expect("upload normed");
        let mixed_len = up.len() / STREAMS;
        let mut mixed =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, mixed_len).expect("allocate mixed");
        unsafe {
            gpu.module.hyper_mix_sum(
                &gpu.stream,
                LaunchConfig::for_num_elems(mixed_len as u32),
                &up_dev,
                &normed_dev,
                STREAMS as f32,
                columns,
                &mut mixed,
            )
        }
        .expect("launch hyper_mix_sum");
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

    fn ple_on_the_gpu(
        gpu: &Gpu,
        key: &[f32],
        query: &[f32],
        value: &[f32],
        columns: u32,
    ) -> Vec<f32> {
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
            let x = DeviceBuffer::from_host(
                &gpu.stream,
                &inputs[step * CHANNELS..(step + 1) * CHANNELS],
            )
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
        let values =
            DeviceBuffer::from_host(&gpu.stream, &[1.0f32, 0.0]).expect("upload the values");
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
        let mixed =
            DeviceBuffer::from_host(&gpu.stream, &[1.0f32, key, 0.0]).expect("upload mixed");
        let b = DeviceBuffer::from_host(&gpu.stream, &[0.0f32]).expect("upload b");
        let a = DeviceBuffer::from_host(&gpu.stream, &[a_value]).expect("upload a");
        let a_log = DeviceBuffer::from_host(&gpu.stream, &[0.01f32.ln()]).expect("upload A_log");
        let dt_bias = DeviceBuffer::from_host(&gpu.stream, &[0.0f32]).expect("upload dt_bias");
        let mut memory =
            DeviceBuffer::from_host(&gpu.stream, &[memory_value]).expect("upload memory");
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
        let mut normed =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate normed");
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
            )
        }
        .expect("launch hyper_inject_norm");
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
                    let position =
                        DeviceBuffer::from_host(&gpu.stream, &positions[column..column + 1])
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
            let mut cache = DeviceBuffer::<f32>::zeroed(&gpu.stream, CACHE_ROWS * ROW)
                .expect("allocate the cache");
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

    fn padded(values: &[f32], per_column: usize) -> Vec<f32> {
        let mut out = values.to_vec();
        out.resize(CHUNK_COLUMNS * per_column, 0.0);
        out
    }

    fn heads_block(layer: &DeltaLayer) -> Vec<f32> {
        let mut heads = layer.a_log.clone();
        heads.extend(&layer.dt_bias);
        heads.extend(padded(&layer.beta, DELTA_VALUE_HEADS));
        heads.extend(padded(&layer.decay, DELTA_VALUE_HEADS));
        heads
    }

    fn check_delta_columns(gpu: &Gpu, layers: &[DeltaLayer], stepped: &[Stepped], columns: usize) {
        let up = |values: &[f32]| DeviceBuffer::from_host(&gpu.stream, values).expect("upload");
        let blank = |len: usize| DeviceBuffer::<f32>::zeroed(&gpu.stream, len).expect("allocate");
        let start_memory: Vec<f32> = layers.iter().flat_map(|l| l.memory.clone()).collect();
        let start_history: Vec<f32> = layers.iter().flat_map(|l| l.history.clone()).collect();
        let qkv_log: Vec<f32> = layers
            .iter()
            .flat_map(|l| padded(&l.qkv, DELTA_CHANNELS))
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
        let conv = blank(DELTA_LAYERS * CHUNK_COLUMNS * DELTA_CHANNELS);
        for (index, layer) in layers.iter().enumerate() {
            let taps = up(&layer.taps);
            let qkv_layer = gpu.view_of(
                &qkv,
                index * CHUNK_COLUMNS * DELTA_CHANNELS,
                columns * DELTA_CHANNELS,
            );
            let mut conv_layer = gpu.view_of(
                &conv,
                index * CHUNK_COLUMNS * DELTA_CHANNELS,
                columns * DELTA_CHANNELS,
            );
            let history_layer = gpu.view_of(&history, index * DELTA_HISTORY, DELTA_HISTORY);
            unsafe {
                gpu.module.delta_conv_columns(
                    &gpu.stream,
                    LaunchConfig::for_num_elems((columns * DELTA_CHANNELS) as u32),
                    &qkv_layer,
                    &taps,
                    DELTA_KERNEL_TAPS as u32,
                    &history_layer,
                    columns as u32,
                    &mut conv_layer,
                )
            }
            .expect("launch delta_conv_columns");
        }
        let conv_host = conv.to_host_vec(&gpu.stream).expect("copy conv back");
        for (index, want) in stepped.iter().enumerate() {
            let first = index * CHUNK_COLUMNS * DELTA_CHANNELS;
            assert_eq!(
                bits_of(&conv_host[first..][..columns * DELTA_CHANNELS]),
                bits_of(&want.conv),
                "layer {index}: the conv of {columns} columns"
            );
        }
        for mode in [DELTA_WINDOW, DELTA_STEP] {
            for (index, want) in stepped.iter().enumerate() {
                let conv_layer = gpu.view_of(
                    &conv,
                    index * CHUNK_COLUMNS * DELTA_CHANNELS,
                    CHUNK_COLUMNS * DELTA_CHANNELS,
                );
                let heads_layer =
                    gpu.view_of(&heads, index * DELTA_HEADS_STRIDE, DELTA_HEADS_STRIDE);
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
                gpu.module.delta_history_commit(
                    &gpu.stream,
                    LaunchConfig::for_num_elems((DELTA_LAYERS * DELTA_CHANNELS) as u32),
                    &qkv,
                    DELTA_KERNEL_TAPS as u32,
                    DELTA_CHANNELS as u32,
                    count as u32,
                    DELTA_LAYERS as u32,
                    &mut history_after,
                )
            }
            .expect("launch delta_history_commit");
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
        let packed = quantize_nvfp4(&values, NVFP4_BLOCK, tensor_scale)
            .expect("the numbers make whole blocks");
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
        let base_dev =
            DeviceBuffer::from_host(&gpu.stream, &base).expect("upload the base kernels");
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
            timings.ms(Part::Experts) + timings.ms(Part::Head)
                <= 1.5 * timings.ms(Part::LaunchAndWait)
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
}
