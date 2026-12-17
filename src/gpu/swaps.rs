use super::{ExpertLayer, ExpertWork, Gpu, PINNED_HOME, layer_number};
use cuda_core::memory::{memcpy_dtoh_async, memcpy_htod_async};
use cuda_core::{Event, Stream};
use std::sync::Arc;

const DECAY: f32 = 0.85;
const MARGIN: f32 = 1.5;
const MOST_SWAPS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swap {
    pub layer: usize,
    pub outgoing: usize,
    pub incoming: usize,
}

pub struct Usage {
    layers: Vec<Vec<f32>>,
}

impl Usage {
    pub fn new(layers: usize, experts: usize) -> Usage {
        Usage {
            layers: vec![vec![0.0; experts]; layers],
        }
    }

    pub fn add_round(&mut self, picks: &[Vec<u32>]) {
        for (usage, round) in self.layers.iter_mut().zip(picks) {
            for (value, pick) in usage.iter_mut().zip(round) {
                *value = *value * DECAY + *pick as f32;
            }
        }
    }

    pub fn choose(&self, in_vram: &[Vec<bool>], spares: &[usize], most: usize) -> Vec<Swap> {
        let mut found = Vec::new();
        for (layer, usage) in self.layers.iter().enumerate() {
            found.extend(layer_swaps(layer, usage, &in_vram[layer], spares[layer]));
        }
        found.sort_by(|a, b| b.gain.total_cmp(&a.gain));
        found
            .into_iter()
            .take(most)
            .map(|candidate| candidate.swap)
            .collect()
    }
}

struct Found {
    gain: f32,
    swap: Swap,
}

fn layer_swaps(layer: usize, usage: &[f32], in_vram: &[bool], spares: usize) -> Vec<Found> {
    let mut ram: Vec<usize> = (0..usage.len())
        .filter(|&expert| !in_vram[expert])
        .collect();
    let mut vram: Vec<usize> = (0..usage.len()).filter(|&expert| in_vram[expert]).collect();
    ram.sort_by(|&a, &b| usage[b].total_cmp(&usage[a]));
    vram.sort_by(|&a, &b| usage[a].total_cmp(&usage[b]));
    let mut found = Vec::new();
    for (incoming, outgoing) in ram.into_iter().zip(vram).take(spares) {
        if usage[incoming] < usage[outgoing] + MARGIN {
            break;
        }
        found.push(Found {
            gain: usage[incoming] - usage[outgoing],
            swap: Swap {
                layer,
                outgoing,
                incoming,
            },
        });
    }
    found
}

pub struct SwapLayer {
    group: String,
    homes: Vec<u32>,
    spare: Vec<usize>,
    counts: Vec<u32>,
}

impl SwapLayer {
    pub fn new(group: String, homes: Vec<u32>, spare: Vec<usize>) -> SwapLayer {
        let counts = vec![0; homes.len()];
        SwapLayer {
            group,
            homes,
            spare,
            counts,
        }
    }
}

pub struct Swaps {
    copy: Arc<Stream>,
    layers: Vec<SwapLayer>,
    usage: Usage,
    flight: Option<Flight>,
}

struct Flight {
    landings: Vec<Landing>,
    done: Event,
}

struct Landing {
    layer: usize,
    incoming: usize,
    vram_slot: usize,
    pinned_slot: usize,
}

impl Swaps {
    pub fn new(copy: Arc<Stream>) -> Swaps {
        Swaps {
            copy,
            layers: Vec::new(),
            usage: Usage::new(0, 0),
            flight: None,
        }
    }

    pub fn copy_stream(&self) -> Arc<Stream> {
        Arc::clone(&self.copy)
    }

    pub fn add_layer(&mut self, layer: SwapLayer) {
        let experts = layer.homes.len();
        self.layers.push(layer);
        self.layers.sort_by(|a, b| {
            layer_number(&a.group)
                .cmp(&layer_number(&b.group))
                .then(a.group.cmp(&b.group))
        });
        self.usage = Usage::new(self.layers.len(), experts);
    }

    pub fn restart_counts(&mut self) {
        for layer in &mut self.layers {
            layer.counts.fill(0);
        }
    }

    fn take_picks(&mut self, totals: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let mut picks = Vec::new();
        for (layer, total) in self.layers.iter_mut().zip(totals) {
            let round: Vec<u32> = total
                .iter()
                .zip(&layer.counts)
                .map(|(now, before)| now - before)
                .collect();
            layer.counts = total.clone();
            picks.push(round);
        }
        picks
    }
}

fn land(swaps: &mut Swaps) -> bool {
    match swaps.flight.take() {
        Some(flight) => {
            flight
                .done
                .synchronize()
                .expect("wait for the copies of the swaps");
            for landing in flight.landings {
                let layer = &mut swaps.layers[landing.layer];
                layer.homes[landing.incoming] = landing.vram_slot as u32;
                layer.spare.push(landing.pinned_slot);
            }
            true
        }
        None => false,
    }
}

fn slot_of(home: u32) -> usize {
    (home & !PINNED_HOME) as usize
}

fn copy_out_of_vram(card: &ExpertLayer, copy: &Stream, vram_slot: usize, spare: usize) {
    let bytes = card.record_bytes;
    let vram = card.vram.as_ref().expect("a swapped expert is in VRAM");
    let pinned = card.pinned.as_ref().expect("a swap has spare pinned slots");
    unsafe {
        memcpy_dtoh_async(
            pinned.as_ptr().cast_mut().add(spare * bytes),
            vram.cu_deviceptr() + (vram_slot * bytes) as u64,
            bytes,
            copy.cu_stream(),
        )
    }
    .expect("copy an expert out of VRAM");
}

fn copy_into_vram(card: &ExpertLayer, copy: &Stream, pinned_slot: usize, vram_slot: usize) {
    let bytes = card.record_bytes;
    let vram = card.vram.as_ref().expect("a swapped expert is in VRAM");
    let pinned = card.pinned.as_ref().expect("a swapped expert is pinned");
    unsafe {
        memcpy_htod_async(
            vram.cu_deviceptr() + (vram_slot * bytes) as u64,
            pinned.as_ptr().add(pinned_slot * bytes),
            bytes,
            copy.cu_stream(),
        )
    }
    .expect("copy an expert into VRAM");
}

impl Gpu {
    pub fn swap_round(&self, work: &ExpertWork) {
        let mut swaps = self.swaps.borrow_mut();
        let landed = land(&mut swaps);
        let totals = self.read_counts(work);
        let picks = swaps.take_picks(&totals.layers);
        swaps.usage.add_round(&picks);
        let started = if swaps.flight.is_none() {
            self.start_swaps(&mut swaps)
        } else {
            false
        };
        if landed || started {
            self.write_homes(&swaps);
        }
    }

    fn start_swaps(&self, swaps: &mut Swaps) -> bool {
        let in_vram: Vec<Vec<bool>> = swaps
            .layers
            .iter()
            .map(|layer| {
                layer
                    .homes
                    .iter()
                    .map(|home| (home & PINNED_HOME) == 0)
                    .collect()
            })
            .collect();
        let spares: Vec<usize> = swaps.layers.iter().map(|layer| layer.spare.len()).collect();
        let moves = swaps.usage.choose(&in_vram, &spares, MOST_SWAPS);
        if moves.is_empty() {
            return false;
        }
        let mut landings = Vec::new();
        for swap in moves {
            let layer = &mut swaps.layers[swap.layer];
            landings.push(self.start_move(&swaps.copy, layer, swap));
        }
        let done = swaps
            .copy
            .record_event(None)
            .expect("record the copies of the swaps");
        swaps.flight = Some(Flight { landings, done });
        true
    }

    fn start_move(&self, copy: &Stream, layer: &mut SwapLayer, swap: Swap) -> Landing {
        let card = self.expert_layer(&layer.group);
        let vram_slot = slot_of(layer.homes[swap.outgoing]);
        let pinned_slot = slot_of(layer.homes[swap.incoming]);
        let spare = layer.spare.pop().expect("a swap takes a free pinned slot");
        copy_out_of_vram(&card, copy, vram_slot, spare);
        copy.synchronize().expect("wait for the copy out of VRAM");
        layer.homes[swap.outgoing] = PINNED_HOME | spare as u32;
        copy_into_vram(&card, copy, pinned_slot, vram_slot);
        Landing {
            layer: swap.layer,
            incoming: swap.incoming,
            vram_slot,
            pinned_slot,
        }
    }

    fn write_homes(&self, swaps: &Swaps) {
        for layer in &swaps.layers {
            let card = self.expert_layer(&layer.group);
            unsafe {
                memcpy_htod_async(
                    card.homes.cu_deviceptr(),
                    layer.homes.as_ptr(),
                    layer.homes.len() * std::mem::size_of::<u32>(),
                    self.stream.cu_stream(),
                )
            }
            .expect("copy the expert homes to the GPU");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MOST_SWAPS, Swap, Usage};
    use crate::gpu::tests::{
        ALL_EXPERTS, HIDDEN, INNER, RECORD_BYTES, expert_folder, fraction, group_tensors,
        layer_group, run_experts,
    };
    use crate::gpu::{ExpertWork, Gpu, PINNED_HOME, PlacementOptions};
    use crate::weights::WeightSet;

    const IN_VRAM: usize = 8;
    const SPARES: usize = 8;
    const ROUNDS: usize = 4;

    fn close(value: f32, want: f32) -> bool {
        (value - want).abs() < 1e-5
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn pinned_router() -> Vec<f32> {
        let mut router = vec![-1.0f32; ALL_EXPERTS];
        for (rank, number) in (IN_VRAM..ALL_EXPERTS).enumerate() {
            router[number] = 8.0 - rank as f32;
        }
        router
    }

    fn open_with_spares(weights: &WeightSet, spare_slots: usize) -> Gpu {
        let options = PlacementOptions {
            low_reserve: false,
            spare_slots,
            pin_all: false,
            live_slots: 0,
        };
        Gpu::open_with_options(weights, Some(IN_VRAM * RECORD_BYTES), None, None, options)
            .expect("open the GPU")
    }

    fn homes_on_card(gpu: &Gpu, group: &str) -> Vec<u32> {
        gpu.expert_layer(group)
            .homes
            .to_host_vec(&gpu.stream)
            .expect("copy the expert homes back")
    }

    fn rounds_with_swaps(gpu: &Gpu, work: &mut ExpertWork, group: &str, router: &[f32], x: &[f32]) {
        for _ in 0..ROUNDS {
            run_experts(gpu, work, group, router, x);
            gpu.swap_round(work);
        }
    }

    #[test]
    fn usage_decays_by_85_percent_and_adds_the_round() {
        let mut usage = Usage::new(1, 4);
        usage.add_round(&[vec![4, 0, 0, 0]]);
        assert!(close(usage.layers[0][0], 4.0), "{:?}", usage.layers);
        usage.add_round(&[vec![4, 0, 0, 0]]);
        assert!(close(usage.layers[0][0], 7.4), "{:?}", usage.layers);
    }

    #[test]
    fn a_pair_swaps_only_at_a_margin_of_1_5() {
        let in_vram = vec![vec![true, false]];
        let pair = |ram: f32| {
            Usage {
                layers: vec![vec![1.0, ram]],
            }
            .choose(&in_vram, &[1], MOST_SWAPS)
        };
        assert_eq!(
            pair(2.5),
            vec![Swap {
                layer: 0,
                outgoing: 0,
                incoming: 1,
            }]
        );
        assert_eq!(pair(2.4), Vec::new());
        let usage = Usage {
            layers: vec![vec![3.0, 1.0, 5.0, 2.0]],
        };
        let in_vram = vec![vec![true, true, false, false]];
        assert_eq!(
            usage.choose(&in_vram, &[2], MOST_SWAPS),
            vec![Swap {
                layer: 0,
                outgoing: 1,
                incoming: 2,
            }]
        );
    }

    #[test]
    fn at_most_96_pairs_and_never_more_than_the_spares() {
        let usage = Usage {
            layers: vec![
                (0..256)
                    .map(|expert| if expert < 128 { 0.0 } else { 100.0 })
                    .collect(),
            ],
        };
        let in_vram = vec![(0..256).map(|expert| expert < 128).collect::<Vec<bool>>()];
        assert_eq!(usage.choose(&in_vram, &[200], MOST_SWAPS).len(), 96);
        assert_eq!(usage.choose(&in_vram, &[3], MOST_SWAPS).len(), 3);
    }

    #[test]
    fn a_swapped_layer_gives_the_bits_of_the_layer_before() {
        let group = layer_group(2);
        let tensors = group_tensors(&group, INNER, HIDDEN);
        let (weights, dir) = expert_folder("local-llm-gpu-swaps", ALL_EXPERTS, &tensors);
        let gpu = open_with_spares(&weights, SPARES);
        let x: Vec<f32> = (0..HIDDEN).map(|index| 0.3 * fraction(index)).collect();
        let router = pinned_router();
        let mut work = gpu
            .expert_work(INNER, HIDDEN)
            .expect("allocate the expert buffers");
        let homes_before = homes_on_card(&gpu, &group);
        assert!(
            homes_before[IN_VRAM..]
                .iter()
                .all(|home| home & PINNED_HOME != 0),
            "the chosen experts start in pinned RAM"
        );
        let (act_before, out_before, block_before) =
            run_experts(&gpu, &mut work, &group, &router, &x);
        rounds_with_swaps(&gpu, &mut work, &group, &router, &x);
        let (act_after, out_after, block_after) = run_experts(&gpu, &mut work, &group, &router, &x);
        assert_ne!(
            homes_on_card(&gpu, &group),
            homes_before,
            "the chosen experts moved into VRAM"
        );
        assert_eq!(bits(&act_after), bits(&act_before));
        assert_eq!(bits(&out_after), bits(&out_before));
        assert_eq!(bits(&block_after), bits(&block_before));
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn no_spare_slot_means_no_swap() {
        let group = layer_group(2);
        let tensors = group_tensors(&group, INNER, HIDDEN);
        let (weights, dir) = expert_folder("local-llm-gpu-no-spares", ALL_EXPERTS, &tensors);
        let gpu = open_with_spares(&weights, 0);
        let x: Vec<f32> = (0..HIDDEN).map(|index| 0.3 * fraction(index)).collect();
        let router = pinned_router();
        let mut work = gpu
            .expert_work(INNER, HIDDEN)
            .expect("allocate the expert buffers");
        let homes_before = homes_on_card(&gpu, &group);
        let (act_before, out_before, block_before) =
            run_experts(&gpu, &mut work, &group, &router, &x);
        rounds_with_swaps(&gpu, &mut work, &group, &router, &x);
        let (act_after, out_after, block_after) = run_experts(&gpu, &mut work, &group, &router, &x);
        assert_eq!(
            homes_on_card(&gpu, &group),
            homes_before,
            "no spare slot, no swap"
        );
        assert_eq!(bits(&act_after), bits(&act_before));
        assert_eq!(bits(&out_after), bits(&out_before));
        assert_eq!(bits(&block_after), bits(&block_before));
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }
}
