mod cpu;
mod gpu;
mod memory;
mod timing;

use cuda_core::CudaContext;
use std::time::{SystemTime, UNIX_EPOCH};

const RESULTS_PATH: &str = "bench/results.csv";
const CPU_PEAK_GFLOP_PER_S: f64 = 2_560.0;
const GPU_PEAK_GFLOP_PER_S: f64 = 43_900.0;

fn main() {
    let run = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock is after 1970")
        .as_secs();
    let ctx = CudaContext::new(0).expect("open GPU 0");
    let stream = ctx.default_stream();
    let module = gpu::kernels::load(&ctx).expect("load the kernels");

    let launch = memory::launch_cost(&stream, &module);
    let us_per_launch = launch.ms * 1000.0 / memory::LAUNCHES as f64;
    println!("launch cost: {:.2} us per kernel", us_per_launch);
    timing::append_csv(RESULTS_PATH, run, &[launch]);

    let vram = memory::vram_copy(&stream, &module);
    let ram = memory::ram_read();
    let vram_gb_per_s = timing::gb_per_s(&vram);
    let ram_gb_per_s = timing::gb_per_s(&ram);
    let speeds = vec![
        vram,
        ram,
        memory::upload_normal(&stream),
        memory::upload_pinned(&ctx, &stream),
    ];
    timing::print_bars("memory speed", &speeds, timing::gb_per_s, "GB/s");
    timing::append_csv(RESULTS_PATH, run, &speeds);

    let pinned_gib = memory::largest_pinned_gib(&ctx);
    println!("largest pinned buffer: {} GiB", pinned_gib);

    for tokens in [1, 512] {
        let problem = cpu::Problem::new(tokens);
        let want = cpu::try1_one_core(&problem);
        let mut ladder = vec![
            cpu::measure("try1_one_core", &problem, cpu::try1_one_core, &want),
            cpu::measure("try2_all_cores", &problem, cpu::try2_all_cores, &want),
            cpu::measure("try2_blocks", &problem, cpu::try2_blocks, &want),
            cpu::measure("try2_sums16", &problem, cpu::try2_sums16, &want),
            cpu::measure(
                "try2_sums16_avx512",
                &problem,
                cpu::try2_sums16_avx512,
                &want,
            ),
            cpu::ceiling("ceiling cpu", &problem, ram_gb_per_s, CPU_PEAK_GFLOP_PER_S),
        ];
        ladder.extend(gpu::ladder(&stream, &module, &problem, &want));
        ladder.push(cpu::ceiling(
            "ceiling gpu",
            &problem,
            vram_gb_per_s,
            GPU_PEAK_GFLOP_PER_S,
        ));
        let title = format!("ladder n={}", tokens);
        timing::print_bars(&title, &ladder, timing::gflop_per_s, "GFLOP/s");
        timing::append_csv(RESULTS_PATH, run, &ladder);
    }
}
