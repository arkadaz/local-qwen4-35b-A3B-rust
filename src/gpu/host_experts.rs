use super::{
    BOX_DONE, BOX_ERROR, BOX_FACTORS, BOX_GROUP, BOX_INPUT, BOX_PLAN, BOX_SEQUENCE, BOX_SERVED,
    CHOSEN_EXPERTS, FACTOR_DOWN, NO_RANK, PINNED_HOME, PLAN_COLUMNS, PLAN_COUNT, PLAN_HOMES,
    PLAN_RANKS, ROUND_WIDTH, box_output,
};
use crate::cpu::expert_int8::{expert_forward, quantize, vnni_available};
use cuda_core::PinnedHostBuffer;
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

type Groups = Arc<Mutex<HashMap<u32, PinnedGroup>>>;

struct PinnedGroup {
    records: usize,
    record_bytes: usize,
}

struct Job {
    slot: usize,
    column: usize,
    home: u32,
    gate_scale: f32,
    down_scale: f32,
}

pub struct HostExperts {
    mailbox: PinnedHostBuffer<u32>,
    groups: Groups,
    answering: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl HostExperts {
    pub fn start(
        mailbox: PinnedHostBuffer<u32>,
        hidden: usize,
        inner: usize,
    ) -> Result<HostExperts, String> {
        if !vnni_available() {
            return Err("cpu_experts needs AVX-512 VNNI".to_string());
        }
        let groups: Groups = Arc::new(Mutex::new(HashMap::new()));
        let answering = Arc::new(AtomicBool::new(true));
        let address = mailbox.as_ptr() as usize;
        let thread = {
            let groups = Arc::clone(&groups);
            let answering = Arc::clone(&answering);
            std::thread::spawn(move || serve(address, groups, answering, hidden, inner))
        };
        Ok(HostExperts {
            mailbox,
            groups,
            answering,
            thread: Some(thread),
        })
    }

    pub fn mailbox(&self) -> &PinnedHostBuffer<u32> {
        &self.mailbox
    }

    pub fn register(
        &self,
        layer: u32,
        records: Option<&PinnedHostBuffer<u8>>,
        record_bytes: usize,
    ) {
        let records = match records {
            Some(records) => records,
            None => return,
        };
        let mut groups = self.groups.lock().expect("lock the CPU expert groups");
        groups.insert(
            layer,
            PinnedGroup {
                records: records.as_ptr() as usize,
                record_bytes,
            },
        );
    }

    pub fn word(&self, index: usize) -> u32 {
        read_word(self.mailbox.as_ptr() as usize, index)
    }

    pub fn check(&self) {
        if self.word(BOX_ERROR) != 0 {
            panic!("the CPU experts did not answer in time");
        }
    }

    pub fn stop(&mut self) {
        self.answering.store(false, Ordering::Relaxed);
        self.thread
            .take()
            .into_iter()
            .for_each(|thread| thread.join().expect("join the CPU experts"));
    }
}

impl Drop for HostExperts {
    fn drop(&mut self) {
        self.stop();
    }
}

fn read_word(mailbox: usize, index: usize) -> u32 {
    unsafe { (mailbox as *const u32).add(index).read_volatile() }
}

fn write_word(mailbox: usize, index: usize, value: u32) {
    unsafe { (mailbox as *mut u32).add(index).write_volatile(value) }
}

fn flag<'a>(mailbox: usize, index: usize) -> &'a AtomicU32 {
    unsafe { AtomicU32::from_ptr((mailbox as *mut u32).add(index)) }
}

fn host_threads() -> usize {
    let all = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(2);
    all.saturating_sub(1).max(1)
}

fn serve(mailbox: usize, groups: Groups, answering: Arc<AtomicBool>, hidden: usize, inner: usize) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(host_threads())
        .build()
        .expect("build the CPU expert pool");
    let mut answered = 0;
    while answering.load(Ordering::Relaxed) {
        let sequence = flag(mailbox, BOX_SEQUENCE).load(Ordering::Acquire);
        if sequence == answered {
            std::thread::yield_now();
            continue;
        }
        let registry = groups.lock().expect("lock the CPU expert groups");
        answer(&pool, mailbox, &registry, hidden, inner);
        answered = sequence;
        flag(mailbox, BOX_DONE).store(sequence, Ordering::Release);
    }
}

fn answer(
    pool: &rayon::ThreadPool,
    mailbox: usize,
    groups: &HashMap<u32, PinnedGroup>,
    hidden: usize,
    inner: usize,
) {
    let jobs = pinned_jobs(mailbox);
    if jobs.is_empty() {
        return;
    }
    let layer = read_word(mailbox, BOX_GROUP);
    let group = groups
        .get(&layer)
        .expect("the pinned records of the layer are registered");
    let outputs: Vec<(usize, Vec<f32>)> = pool.install(|| {
        jobs.par_iter()
            .map(|job| (job.slot, run_job(mailbox, group, job, hidden, inner)))
            .collect()
    });
    for (slot, out) in outputs {
        write_word(mailbox, BOX_SERVED + slot, 1);
        for (row, value) in out.iter().enumerate() {
            write_word(
                mailbox,
                box_output(hidden) + slot * hidden + row,
                value.to_bits(),
            );
        }
    }
}

fn pinned_jobs(mailbox: usize) -> Vec<Job> {
    let distinct = read_word(mailbox, BOX_PLAN + PLAN_COUNT) as usize;
    let columns = read_word(mailbox, BOX_PLAN + PLAN_COLUMNS) as usize;
    let mut jobs = Vec::new();
    for position in 0..distinct {
        let home = read_word(mailbox, BOX_PLAN + PLAN_HOMES + position);
        if (home & PINNED_HOME) == 0 {
            continue;
        }
        for column in 0..columns {
            let rank = read_word(
                mailbox,
                BOX_PLAN + PLAN_RANKS + position * ROUND_WIDTH + column,
            );
            if rank != NO_RANK {
                jobs.push(Job {
                    slot: column * CHOSEN_EXPERTS + rank as usize,
                    column,
                    home,
                    gate_scale: f32::from_bits(read_word(mailbox, BOX_FACTORS + position)),
                    down_scale: f32::from_bits(read_word(
                        mailbox,
                        BOX_FACTORS + FACTOR_DOWN + position,
                    )),
                });
            }
        }
    }
    jobs
}

fn run_job(
    mailbox: usize,
    group: &PinnedGroup,
    job: &Job,
    hidden: usize,
    inner: usize,
) -> Vec<f32> {
    let x: Vec<f32> = (0..hidden)
        .map(|index| f32::from_bits(read_word(mailbox, BOX_INPUT + job.column * hidden + index)))
        .collect();
    let record_at = group.records + (job.home & !PINNED_HOME) as usize * group.record_bytes;
    let record = unsafe { std::slice::from_raw_parts(record_at as *const u8, group.record_bytes) };
    expert_forward(
        record,
        hidden,
        inner,
        (job.gate_scale, job.down_scale),
        &quantize(&x),
    )
}

#[cfg(test)]
mod tests {
    use super::super::tests::{
        ALL_EXPERTS, CHOSEN_NUMBERS, REAL_HIDDEN, REAL_INNER, eight_per_token, expert_folder,
        expert_values, fraction, group_tensors, layer_group, quantize_experts, wanted_experts,
    };
    use super::super::{
        BOX_DONE, BOX_ERROR, BOX_SEQUENCE, BOX_SERVED, ExpertWork, Gpu, MOST_DISTINCT,
    };
    use crate::cpu::router::pick_experts;
    use crate::gpu::expert_use::ExpertUse;
    use crate::weights::WeightSet;
    use cuda_core::DeviceBuffer;

    const RECORD_BYTES: usize = REAL_INNER * REAL_HIDDEN * 27 / 16;
    const VRAM_EXPERTS: usize = 8;
    const PINNED_PICKS: usize = 3;
    const RINGS_PER_GRAPH: usize = 2;
    const RINGS_IN_TWO_LAUNCHES: u32 = 2 * RINGS_PER_GRAPH as u32;

    fn input() -> Vec<f32> {
        (0..REAL_HIDDEN)
            .map(|index| 0.3 * fraction(index))
            .collect()
    }

    fn router() -> Vec<f32> {
        let mut router = vec![-1.0f32; ALL_EXPERTS];
        for (rank, number) in CHOSEN_NUMBERS.into_iter().enumerate() {
            router[number] = 8.0 - rank as f32;
        }
        router
    }

    fn largest(values: &[f32]) -> f32 {
        values.iter().map(|value| value.abs()).fold(0.0, f32::max)
    }

    fn out_bits(gpu: &Gpu, out: &DeviceBuffer<f32>) -> Vec<u32> {
        let values = out.to_host_vec(&gpu.stream).expect("copy the outputs back");
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn open_split(weights: &WeightSet) -> Gpu {
        let mut counts = vec![0; ALL_EXPERTS];
        counts[..VRAM_EXPERTS].fill(5);
        let uses = ExpertUse {
            layers: vec![counts],
        };
        Gpu::open_with_use(weights, Some(VRAM_EXPERTS * RECORD_BYTES), Some(&uses))
            .expect("open the GPU")
    }

    fn run_split(gpu: &Gpu, work: &mut ExpertWork, group: &str, x: &[f32]) -> Vec<f32> {
        let x_dev = DeviceBuffer::from_host(&gpu.stream, x).expect("upload x to the GPU");
        let router_dev =
            DeviceBuffer::from_host(&gpu.stream, &router()).expect("upload the router's scores");
        gpu.choose_experts_split(group, &router_dev, &x_dev, work);
        gpu.multiply_experts(group, &x_dev, work);
        gpu.merge_host_experts(work);
        let shared =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate the shared");
        let gate_logit =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, 1).expect("allocate the gate logit");
        let mut block =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, x.len()).expect("allocate the block");
        gpu.combine_experts(work, &shared, &gate_logit, &mut block);
        block.to_host_vec(&gpu.stream).expect("copy the block back")
    }

    #[test]
    fn the_mailbox_rings_and_the_host_answers() {
        let group = layer_group(2);
        let tensors = group_tensors(&group, REAL_INNER, REAL_HIDDEN);
        let (weights, dir) = expert_folder("local-llm-gpu-mailbox", ALL_EXPERTS, &tensors);
        let gpu = open_split(&weights);
        let mut work = gpu
            .expert_work(REAL_INNER, REAL_HIDDEN)
            .expect("allocate the expert buffers");
        run_split(&gpu, &mut work, &group, &input());
        gpu.check_host_experts();
        let host = gpu.host().expect("the CPU experts started");
        assert_eq!(host.word(BOX_DONE), host.word(BOX_SEQUENCE));
        assert_eq!(host.word(BOX_ERROR), 0);
        let served: u32 = (0..MOST_DISTINCT)
            .map(|slot| host.word(BOX_SERVED + slot))
            .sum();
        assert_eq!(served, PINNED_PICKS as u32);
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    #[should_panic(expected = "the CPU experts did not answer")]
    fn a_silent_host_stops_the_run_with_the_reason() {
        let group = layer_group(2);
        let tensors = group_tensors(&group, REAL_INNER, REAL_HIDDEN);
        let (weights, _dir) = expert_folder("local-llm-gpu-silent", ALL_EXPERTS, &tensors);
        let mut gpu = open_split(&weights);
        let mut work = gpu
            .expert_work(REAL_INNER, REAL_HIDDEN)
            .expect("allocate the expert buffers");
        run_split(&gpu, &mut work, &group, &input());
        gpu.host_mut().expect("the CPU experts started").stop();
        run_split(&gpu, &mut work, &group, &input());
        gpu.check_host_experts();
    }

    #[test]
    fn a_layer_split_between_vram_and_pinned_ram_gives_the_layer_within_the_int8_rounding() {
        let group = layer_group(2);
        let tensors = group_tensors(&group, REAL_INNER, REAL_HIDDEN);
        let (weights, dir) = expert_folder("local-llm-gpu-host-layer", ALL_EXPERTS, &tensors);
        let gate_up = quantize_experts(
            &expert_values(0, ALL_EXPERTS, 2 * REAL_INNER, REAL_HIDDEN),
            ALL_EXPERTS,
        )
        .dequantized;
        let down = quantize_experts(
            &expert_values(1, ALL_EXPERTS, REAL_HIDDEN, REAL_INNER),
            ALL_EXPERTS,
        )
        .dequantized;
        let x = input();
        let chosen = pick_experts(&eight_per_token(), router());
        let mut want_block = vec![0.0f32; REAL_HIDDEN];
        for (number, weight) in chosen {
            let (_, out) = wanted_experts(&gate_up, &down, number, &x, REAL_INNER, REAL_HIDDEN);
            for (sum, value) in want_block.iter_mut().zip(&out) {
                *sum += weight * value;
            }
        }
        let gpu = open_split(&weights);
        let mut work = gpu
            .expert_work(REAL_INNER, REAL_HIDDEN)
            .expect("allocate the expert buffers");
        let got = run_split(&gpu, &mut work, &group, &x);
        let allowed = largest(&want_block) * 0.02;
        for (index, (want, value)) in want_block.iter().zip(&got).enumerate() {
            assert!(
                (want - value).abs() <= allowed,
                "output {index}: want {want}, got {value}, the int8 rounding allows {allowed}"
            );
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn the_cpu_experts_run_inside_a_captured_graph() {
        let group = layer_group(2);
        let tensors = group_tensors(&group, REAL_INNER, REAL_HIDDEN);
        let (weights, dir) = expert_folder("local-llm-gpu-host-graph", ALL_EXPERTS, &tensors);
        let gpu = open_split(&weights);
        assert!(gpu.host().is_none());
        let mut work = gpu
            .expert_work(REAL_INNER, REAL_HIDDEN)
            .expect("allocate the expert buffers");
        let x_a = input();
        let x_b: Vec<f32> = x_a.iter().map(|value| -value).collect();
        let mut x_dev = DeviceBuffer::from_host(&gpu.stream, &x_a).expect("upload x to the GPU");
        let router_dev =
            DeviceBuffer::from_host(&gpu.stream, &router()).expect("upload the router's scores");
        let capture = gpu.begin_capture();
        for _ in 0..RINGS_PER_GRAPH {
            gpu.choose_experts_split(&group, &router_dev, &x_dev, &mut work);
            gpu.multiply_experts(&group, &x_dev, &mut work);
            gpu.merge_host_experts(&mut work);
        }
        let graph = gpu.end_capture(capture).expect("end the capture");
        gpu.launch_graph(&graph);
        gpu.stream
            .synchronize()
            .expect("wait for the graph on input A");
        let graph_a = out_bits(&gpu, &work.out);
        x_dev
            .copy_from_host(&gpu.stream, &x_b)
            .expect("upload input B into the graph's input");
        gpu.launch_graph(&graph);
        gpu.stream
            .synchronize()
            .expect("wait for the graph on input B");
        let graph_b = out_bits(&gpu, &work.out);
        gpu.check_host_experts();
        let host = gpu.host().expect("the CPU experts started in the capture");
        assert_eq!(host.word(BOX_SEQUENCE), RINGS_IN_TWO_LAUNCHES);
        assert_eq!(host.word(BOX_DONE), RINGS_IN_TWO_LAUNCHES);
        let mut eager = gpu
            .expert_work(REAL_INNER, REAL_HIDDEN)
            .expect("allocate the expert buffers");
        run_split(&gpu, &mut eager, &group, &x_a);
        let eager_a = out_bits(&gpu, &eager.out);
        run_split(&gpu, &mut eager, &group, &x_b);
        let eager_b = out_bits(&gpu, &eager.out);
        assert_eq!(graph_a, eager_a);
        assert_eq!(graph_b, eager_b);
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }
}
