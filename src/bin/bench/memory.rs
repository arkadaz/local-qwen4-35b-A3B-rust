use crate::gpu::kernels::LoadedModule;
use crate::timing::{Measurement, median_ms, median_ms_gpu};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, PinnedHostBuffer, Stream};
use rayon::prelude::*;
use std::hint::black_box;
use std::sync::Arc;

pub const LAUNCHES: usize = 1000;
const BUFFER_BYTES: usize = 1024 * 1024 * 1024;
const PINNED_TRIES_GIB: [usize; 6] = [1, 2, 4, 8, 16, 20];

pub fn launch_cost(stream: &Stream, module: &LoadedModule) -> Measurement {
    let one_thread = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    let total_ms = median_ms(|| {
        for _ in 0..LAUNCHES {
            unsafe { module.empty(stream, one_thread) }.expect("launch empty");
        }
        stream.synchronize().expect("wait for the GPU");
    });
    Measurement {
        name: "launch empty x1000".to_string(),
        ms: total_ms,
        bytes: 0,
        flops: 0,
    }
}

pub fn vram_copy(stream: &Stream, module: &LoadedModule) -> Measurement {
    let count = BUFFER_BYTES / size_of::<f32>();
    let input = DeviceBuffer::<f32>::zeroed(stream, count).expect("allocate 1 GiB input");
    let mut output = DeviceBuffer::<f32>::zeroed(stream, count).expect("allocate 1 GiB output");
    let config = LaunchConfig::for_num_elems(count as u32);
    let gpu_ms = median_ms_gpu(stream, || {
        unsafe { module.copy(stream, config, &input, &mut output) }.expect("launch copy");
    });
    Measurement {
        name: "vram copy".to_string(),
        ms: gpu_ms,
        bytes: 2 * BUFFER_BYTES,
        flops: 0,
    }
}

pub fn ram_read() -> Measurement {
    let total_bytes = 4 * BUFFER_BYTES;
    let values = vec![1u32; total_bytes / size_of::<u32>()];
    let cpu_ms = median_ms(|| {
        let total: u32 = values.par_iter().sum();
        black_box(total);
    });
    Measurement {
        name: "ram read".to_string(),
        ms: cpu_ms,
        bytes: total_bytes,
        flops: 0,
    }
}

pub fn upload_normal(stream: &Stream) -> Measurement {
    let count = BUFFER_BYTES / size_of::<f32>();
    let values = vec![1.0f32; count];
    let mut on_gpu = DeviceBuffer::<f32>::zeroed(stream, count).expect("allocate 1 GiB on the GPU");
    let gpu_ms = median_ms_gpu(stream, || {
        on_gpu
            .copy_from_host(stream, &values)
            .expect("copy 1 GiB to the GPU");
    });
    Measurement {
        name: "upload normal".to_string(),
        ms: gpu_ms,
        bytes: BUFFER_BYTES,
        flops: 0,
    }
}

pub fn upload_pinned(ctx: &Arc<CudaContext>, stream: &Stream) -> Measurement {
    let count = BUFFER_BYTES / size_of::<f32>();
    let pinned = PinnedHostBuffer::<f32>::zeroed(ctx, count).expect("allocate 1 GiB pinned RAM");
    let mut on_gpu = DeviceBuffer::<f32>::zeroed(stream, count).expect("allocate 1 GiB on the GPU");
    let gpu_ms = median_ms_gpu(stream, || {
        unsafe { on_gpu.copy_from_pinned_host_async(stream, &pinned) }
            .expect("copy pinned RAM to the GPU");
    });
    Measurement {
        name: "upload pinned".to_string(),
        ms: gpu_ms,
        bytes: BUFFER_BYTES,
        flops: 0,
    }
}

pub fn largest_pinned_gib(ctx: &Arc<CudaContext>) -> usize {
    let mut largest_gib = 0;
    for size_gib in PINNED_TRIES_GIB {
        match PinnedHostBuffer::<u8>::zeroed(ctx, size_gib * BUFFER_BYTES) {
            Ok(_) => largest_gib = size_gib,
            Err(error) => {
                println!("pinning {} GiB failed: {:?}", size_gib, error);
                break;
            }
        }
    }
    largest_gib
}
