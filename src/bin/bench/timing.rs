use cuda_core::Stream;
use cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT as EVENT_WITH_TIMING;
use std::fs::OpenOptions;
use std::io::Write;
use std::time::Instant;

const LONG_RUN_MS: f64 = 1000.0;

pub fn median_ms(mut work: impl FnMut()) -> f64 {
    median_of_runs(|| run_ms(&mut work))
}

pub fn median_ms_gpu(stream: &Stream, mut work: impl FnMut()) -> f64 {
    median_of_runs(|| run_ms_gpu(stream, &mut work))
}

fn median_of_runs(mut one_run_ms: impl FnMut() -> f64) -> f64 {
    let warm_up_ms = one_run_ms();
    let mut runs = 10;
    if warm_up_ms > LONG_RUN_MS {
        runs = 3;
    }
    let mut times_ms = Vec::new();
    for _ in 0..runs {
        times_ms.push(one_run_ms());
    }
    times_ms.sort_by(f64::total_cmp);
    times_ms[runs / 2]
}

fn run_ms(work: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    work();
    start.elapsed().as_secs_f64() * 1000.0
}

fn run_ms_gpu(stream: &Stream, work: &mut impl FnMut()) -> f64 {
    let start = stream
        .record_event(Some(EVENT_WITH_TIMING))
        .expect("record start event");
    work();
    let end = stream
        .record_event(Some(EVENT_WITH_TIMING))
        .expect("record end event");
    let gpu_ms = start.elapsed_ms(&end).expect("read GPU time");
    f64::from(gpu_ms)
}

pub struct Measurement {
    pub name: String,
    pub ms: f64,
    pub bytes: usize,
    pub flops: usize,
}

pub fn gb_per_s(m: &Measurement) -> f64 {
    m.bytes as f64 / m.ms / 1e6
}

pub fn gflop_per_s(m: &Measurement) -> f64 {
    m.flops as f64 / m.ms / 1e6
}

const BAR_WIDTH: f64 = 40.0;

pub fn print_bars(title: &str, rows: &[Measurement], value: fn(&Measurement) -> f64, unit: &str) {
    println!();
    println!("{} ({})", title, unit);
    let mut largest = 0.0;
    for row in rows {
        let amount = value(row);
        if amount > largest {
            largest = amount;
        }
    }
    for row in rows {
        let amount = value(row);
        let length = (amount / largest * BAR_WIDTH).round() as usize;
        println!("{:<26} {} {:.1}", row.name, "█".repeat(length), amount);
    }
}

pub fn append_csv(path: &str, run: u64, rows: &[Measurement]) {
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .expect("open the results file");
    for row in rows {
        let gb = gb_per_s(row);
        let gflop = gflop_per_s(row);
        writeln!(
            file,
            "{},{},{:.4},{:.1},{:.1}",
            run, row.name, row.ms, gb, gflop
        )
        .expect("write a results row");
    }
}
