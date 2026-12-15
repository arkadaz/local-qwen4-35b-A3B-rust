use crate::cpu::{self, IN, OUT, Problem};
use crate::timing::{Measurement, median_ms_gpu};
use cuda_core::{DeviceBuffer, LaunchConfig, Stream};
use cuda_device::{
    DisjointSlice, Index2D, SharedArray, WarpIndex, cuda_module, kernel, thread, warp,
};
use local_llm::formats::{from_bf16, to_bf16};
use std::time::{Duration, Instant};

const TILE: usize = 32;
const WAKE_UP: Duration = Duration::from_millis(500);

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    pub fn empty() {}

    #[kernel]
    pub fn copy(input: &[f32], mut output: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let i = index.get();
        let slot = match output.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = input[i];
    }

    #[kernel]
    pub fn try3_naive(w: &[f32], x: &[f32], mut y: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let row = index.get() % OUT;
        let token = index.get() / OUT;
        let mut sum = 0.0;
        for j in 0..IN {
            sum += w[row * IN + j] * x[token * IN + j];
        }
        let slot = match y.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = sum;
    }

    #[kernel]
    pub fn try4_warp(w: &[f32], x: &[f32], mut y: DisjointSlice<f32, WarpIndex>) {
        let answer = thread::index_1d().get() / 32;
        let row = answer % OUT;
        let token = answer / OUT;
        let lane = warp::lane_id() as usize;
        let mut sum = 0.0;
        for step in 0..IN / 32 {
            let j = step * 32 + lane;
            sum += w[row * IN + j] * x[token * IN + j];
        }
        let total = warp::reduce_sum_f32(sum);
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
    pub fn try4_warp_bf16(w: &[u16], x: &[f32], mut y: DisjointSlice<f32, WarpIndex>) {
        let answer = thread::index_1d().get() / 32;
        let row = answer % OUT;
        let token = answer / OUT;
        let lane = warp::lane_id() as usize;
        let mut sum = 0.0;
        for step in 0..IN / 32 {
            let j = step * 32 + lane;
            let weight = f32::from_bits(u32::from(w[row * IN + j]) << 16);
            sum += weight * x[token * IN + j];
        }
        let total = warp::reduce_sum_f32(sum);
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
    pub fn try5_tiles(w: &[f32], x: &[f32], mut y: DisjointSlice<f32, Index2D<OUT>>) {
        static mut W_TILE: SharedArray<f32, { TILE * (TILE + 1) }> = SharedArray::UNINIT;
        static mut X_TILE: SharedArray<f32, { TILE * TILE }> = SharedArray::UNINIT;
        let tx = thread::threadIdx_x() as usize;
        let ty = thread::threadIdx_y() as usize;
        let first_row = thread::blockIdx_x() as usize * TILE;
        let token = thread::blockIdx_y() as usize * TILE + ty;
        let has_token = token * IN < x.len();
        let mut sum = 0.0;
        for tile in 0..IN / TILE {
            let start = tile * TILE;
            let weight = w[(first_row + ty) * IN + start + tx];
            let input = if has_token {
                x[token * IN + start + tx]
            } else {
                0.0
            };
            unsafe {
                W_TILE[ty * (TILE + 1) + tx] = weight;
                X_TILE[ty * TILE + tx] = input;
            }
            thread::sync_threads();
            for j in 0..TILE {
                sum += unsafe { X_TILE[ty * TILE + j] * W_TILE[tx * (TILE + 1) + j] };
            }
            thread::sync_threads();
        }
        let index = match thread::index_2d::<OUT>() {
            Some(index) => index,
            None => return,
        };
        let slot = match y.get_mut(index) {
            Some(slot) => slot,
            None => return,
        };
        *slot = sum;
    }
}

fn bf16_answer_key(p: &Problem, w_bf16: &[u16]) -> Vec<f32> {
    let rounded_w: Vec<f32> = w_bf16.iter().map(|bits| from_bf16(*bits)).collect();
    let rounded = Problem {
        w: rounded_w,
        x: p.x.clone(),
        n: p.n,
    };
    cpu::try1_one_core(&rounded)
}

struct GpuRun {
    ms: f64,
    got: Vec<f32>,
}

fn run(stream: &Stream, answers: usize, mut launch: impl FnMut(&mut DeviceBuffer<f32>)) -> GpuRun {
    let mut y = DeviceBuffer::<f32>::zeroed(stream, answers).expect("allocate y on the GPU");
    let woken_at = Instant::now();
    while woken_at.elapsed() < WAKE_UP {
        launch(&mut y);
        stream.synchronize().expect("wait for the GPU");
    }
    let gpu_ms = median_ms_gpu(stream, || launch(&mut y));
    let copied = y.to_host_vec(stream).expect("copy y back from the GPU");
    GpuRun {
        ms: gpu_ms,
        got: copied,
    }
}

pub fn ladder(
    stream: &Stream,
    module: &kernels::LoadedModule,
    p: &Problem,
    want: &[f32],
) -> Vec<Measurement> {
    let w_bf16: Vec<u16> = p.w.iter().map(|value| to_bf16(*value)).collect();
    let want_bf16 = bf16_answer_key(p, &w_bf16);
    let bf16_cost = cpu::largest_difference(want, &want_bf16) * 100.0;
    println!("BF16 weights n={}: answers move by {:.3}%", p.n, bf16_cost);

    let w = DeviceBuffer::from_host(stream, &p.w).expect("copy W to the GPU");
    let w_small = DeviceBuffer::from_host(stream, &w_bf16).expect("copy BF16 W to the GPU");
    let x = DeviceBuffer::from_host(stream, &p.x).expect("copy x to the GPU");
    let answers = p.n * OUT;
    let one_thread_each = LaunchConfig::for_num_elems(answers as u32);
    let one_warp_each = LaunchConfig::for_num_elems((answers * 32) as u32);
    let tiles = LaunchConfig {
        grid_dim: ((OUT / TILE) as u32, p.n.div_ceil(TILE) as u32, 1),
        block_dim: (TILE as u32, TILE as u32, 1),
        shared_mem_bytes: 0,
    };

    let naive = run(stream, answers, |y| {
        unsafe { module.try3_naive(stream, one_thread_each, &w, &x, y) }.expect("launch try3");
    });
    cpu::verify("try3_naive", p, want, &naive.got);
    let by_warp = run(stream, answers, |y| {
        unsafe { module.try4_warp(stream, one_warp_each, &w, &x, y) }.expect("launch try4");
    });
    cpu::verify("try4_warp", p, want, &by_warp.got);
    let by_warp_bf16 = run(stream, answers, |y| {
        unsafe { module.try4_warp_bf16(stream, one_warp_each, &w_small, &x, y) }
            .expect("launch try4 bf16");
    });
    cpu::verify("try4_warp_bf16", p, &want_bf16, &by_warp_bf16.got);
    let by_tiles = run(stream, answers, |y| {
        unsafe { module.try5_tiles(stream, tiles, &w, &x, y) }.expect("launch try5");
    });
    cpu::verify("try5_tiles", p, want, &by_tiles.got);

    let f32_bytes = OUT * IN * size_of::<f32>();
    let bf16_bytes = OUT * IN * size_of::<u16>();
    vec![
        cpu::row("try3_naive", p, naive.ms, f32_bytes),
        cpu::row("try4_warp", p, by_warp.ms, f32_bytes),
        cpu::row("try4_warp_bf16", p, by_warp_bf16.ms, bf16_bytes),
        cpu::row("try5_tiles", p, by_tiles.ms, f32_bytes),
    ]
}
