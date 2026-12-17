use super::kernels::{TILE_ROWS, TILE_VALUES};
use super::{
    DOWN_BLOCK_THREADS, DOWN_BLOCKS, ExpertWork, FETCH_BLOCKS, Gpu, MOST_DISTINCT,
    TILE_BLOCK_THREADS, launch_blocks, round_columns,
};
use cuda_core::DeviceBuffer;

pub fn tiles_fit(inner: usize, hidden: usize) -> bool {
    inner.is_multiple_of(TILE_VALUES) && hidden.is_multiple_of(TILE_VALUES)
}

impl Gpu {
    pub fn multiply_expert_tiles(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertWork) {
        let inner = work.act.len() / MOST_DISTINCT;
        let hidden = work.out.len() / MOST_DISTINCT;
        if !tiles_fit(inner, hidden) {
            panic!(
                "the expert tiles need inner and hidden to be multiples of {TILE_VALUES}, got {inner} and {hidden}"
            );
        }
        round_columns("the experts' input", x.len(), hidden);
        self.gate_up_tiles(group, x, work);
        self.down_tiles(group, work);
    }

    fn gate_up_tiles(&self, group: &str, x: &DeviceBuffer<f32>, work: &mut ExpertWork) {
        let mut experts = self.experts.borrow_mut();
        let layer = experts
            .get_mut(group)
            .unwrap_or_else(|| panic!("no experts named {group} on the GPU"));
        let pinned = layer
            .pinned
            .as_ref()
            .map(|records| self.pinned_view(records));
        let pinned_records = pinned.as_ref().unwrap_or(&self.stand_in);
        let record_bytes = layer.record_bytes as u32;
        let tiles = work.act.len() / TILE_ROWS;
        if let Some(vram_records) = layer.vram.as_mut() {
            unsafe {
                self.module.fetch_and_gate_up_tiles(
                    &self.stream,
                    launch_blocks(FETCH_BLOCKS + tiles, TILE_BLOCK_THREADS),
                    pinned_records,
                    x,
                    &work.plan,
                    &work.factors,
                    record_bytes,
                    vram_records,
                    &mut work.act,
                )
            }
            .expect("launch fetch_and_gate_up_tiles");
        }
        if pinned.is_some() {
            unsafe {
                self.module.gate_up_fetched_tiles(
                    &self.stream,
                    launch_blocks(tiles, TILE_BLOCK_THREADS),
                    layer.vram.as_ref().unwrap_or(&self.stand_in),
                    pinned_records,
                    x,
                    &work.plan,
                    &work.factors,
                    record_bytes,
                    &mut work.act,
                )
            }
            .expect("launch gate_up_fetched_tiles");
        }
    }

    fn down_tiles(&self, group: &str, work: &mut ExpertWork) {
        let layer = self.expert_layer(group);
        let pinned = layer
            .pinned
            .as_ref()
            .map(|records| self.pinned_view(records));
        let pinned_records = pinned.as_ref().unwrap_or(&self.stand_in);
        let vram_records = layer.vram.as_ref().unwrap_or(&self.stand_in);
        unsafe {
            self.module.experts_down_tiles(
                &self.stream,
                launch_blocks(DOWN_BLOCKS, DOWN_BLOCK_THREADS),
                vram_records,
                pinned_records,
                &work.act,
                &work.plan,
                &work.factors,
                layer.record_bytes as u32,
                &mut work.out,
            )
        }
        .expect("launch experts_down_tiles");
    }
}

#[cfg(test)]
mod tests {
    use super::tiles_fit;
    use crate::cpu::math::silu;
    use crate::formats::{from_fp4, from_fp8};
    use crate::gpu::expert_use::ExpertUse;
    use crate::gpu::tests::{
        ALL_EXPERTS, CHOSEN_NUMBERS, REAL_HIDDEN, REAL_INNER, expert_folder, expert_values,
        fraction, group_tensors, layer_group, matrix_times, quantize_experts, write_folder,
    };
    use crate::gpu::{
        CHOSEN_EXPERTS, CODES_PER_BYTE, Gpu, MOST_DISTINCT, NVFP4_BLOCK, PINNED_HOME,
        PlacementOptions, ROUND_WIDTH,
    };
    use crate::weights::{Dtype, NewTensor, WeightSet};
    use cuda_core::DeviceBuffer;
    use std::path::PathBuf;

    const ORDER: [usize; CHOSEN_EXPERTS] = [7, 6, 5, 4, 3, 2, 1, 0];
    const SMALL_SHAPE: (usize, usize) = (64, 128);
    const COMBOS: usize = 16 * 254;
    const TWO_TO_MINUS_TEN: f32 = 1.0 / 1024.0;
    const RELATIVE: f32 = 1e-6;

    fn router_of(experts: usize, order: &[usize]) -> Vec<f32> {
        let mut router = vec![-1.0f32; experts];
        for (rank, number) in order.iter().enumerate() {
            router[*number] = 8.0 - rank as f32;
        }
        router
    }

    fn x_of(column: usize, hidden: usize) -> Vec<f32> {
        (0..hidden)
            .map(|index| 0.3 * fraction(column * 4099 + index))
            .collect()
    }

    fn absolute(values: &[f32]) -> Vec<f32> {
        values.iter().map(|value| value.abs()).collect()
    }

    fn bits_of(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn tiles_run(
        gpu: &Gpu,
        group: &str,
        router: &[f32],
        x: &[f32],
        inner: usize,
        hidden: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut work = gpu
            .expert_work(inner, hidden)
            .expect("allocate the expert buffers");
        let x_dev = DeviceBuffer::from_host(&gpu.stream, x).expect("upload x to the GPU");
        let router_dev =
            DeviceBuffer::from_host(&gpu.stream, router).expect("upload the router's scores");
        gpu.choose_experts(group, &router_dev, true, &mut work);
        gpu.multiply_expert_tiles(group, &x_dev, &mut work);
        let act = work.act.to_host_vec(&gpu.stream).expect("copy act back");
        let out = work.out.to_host_vec(&gpu.stream).expect("copy out back");
        (act, out)
    }

    fn combo(index: usize) -> (u8, u8) {
        let code = (index / 254) as u8;
        let scale_index = index % 254;
        let scale = if scale_index < 127 {
            scale_index as u8
        } else {
            (scale_index + 1) as u8
        };
        (code, scale)
    }

    fn combo_rows(rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        for row in 0..rows {
            let (code, scale) = combo(row % COMBOS);
            codes.extend(std::iter::repeat_n(
                code | (code << 4),
                cols / CODES_PER_BYTE,
            ));
            scales.extend(std::iter::repeat_n(scale, cols / NVFP4_BLOCK));
        }
        (codes, scales)
    }

    fn combo_folder(
        dir_name: &str,
        group: &str,
        inner: usize,
        hidden: usize,
    ) -> (WeightSet, PathBuf) {
        let experts = CHOSEN_EXPERTS;
        let mut named = Vec::new();
        let mut data = Vec::new();
        for (name, rows, cols) in group_tensors(group, inner, hidden) {
            let (codes, scales) = combo_rows(rows, cols);
            named.push(NewTensor::new(
                &name,
                Dtype::U8,
                vec![experts, rows, cols / CODES_PER_BYTE],
            ));
            named.push(NewTensor::new(
                &format!("{name}.block_scales"),
                Dtype::F8E4M3,
                vec![experts, rows, cols / NVFP4_BLOCK],
            ));
            named.push(NewTensor::new(
                &format!("{name}.tensor_scales"),
                Dtype::F32,
                vec![experts],
            ));
            for _ in 0..experts {
                data.extend_from_slice(&codes);
            }
            for _ in 0..experts {
                data.extend_from_slice(&scales);
            }
            for _ in 0..experts {
                data.extend_from_slice(&1.0f32.to_le_bytes());
            }
        }
        write_folder(dir_name, "{}", &named, data)
    }

    #[test]
    fn tiles_fit_wants_inner_and_hidden_in_whole_groups_of_64() {
        let cases = [
            (512, 2048, true),
            (64, 128, true),
            (32, 2048, false),
            (512, 2080, false),
        ];
        for (inner, hidden, fits) in cases {
            assert_eq!(
                tiles_fit(inner, hidden),
                fits,
                "inner {inner}, hidden {hidden}"
            );
        }
    }

    #[test]
    fn decoded_f16_weights_equal_fp4_times_fp8_for_every_code_and_scale() {
        let (inner, hidden) = (64, 4096);
        let group = layer_group(2);
        let (weights, dir) = combo_folder("local-llm-gpu-tiles-decode", &group, inner, hidden);
        let gpu = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
        let mut work = gpu
            .expert_work(inner, hidden)
            .expect("allocate the expert buffers");
        let router = DeviceBuffer::from_host(&gpu.stream, &router_of(CHOSEN_EXPERTS, &ORDER))
            .expect("upload the router's scores");
        gpu.choose_experts(&group, &router, true, &mut work);
        let ones = vec![1.0f32; MOST_DISTINCT * inner];
        work.act = DeviceBuffer::from_host(&gpu.stream, &ones).expect("upload ones as act");
        gpu.down_tiles(&group, &mut work);
        let out = work.out.to_host_vec(&gpu.stream).expect("copy out back");
        for slot in 0..CHOSEN_EXPERTS {
            for row in 0..hidden {
                let (code, scale) = combo(row % COMBOS);
                let want = 64.0 * from_fp4(code) * from_fp8(scale);
                assert_eq!(
                    out[slot * hidden + row],
                    want,
                    "row {row} with code {code} and scale byte {scale}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn tile_gate_up_stays_within_the_f16_rounding_of_the_old_kernel() {
        for (inner, hidden) in [(REAL_INNER, REAL_HIDDEN), SMALL_SHAPE] {
            let group = layer_group(2);
            let tensors = group_tensors(&group, inner, hidden);
            let (weights, dir) =
                expert_folder("local-llm-gpu-tiles-gate-up", CHOSEN_EXPERTS, &tensors);
            let gate_up = quantize_experts(
                &expert_values(0, CHOSEN_EXPERTS, 2 * inner, hidden),
                CHOSEN_EXPERTS,
            )
            .dequantized;
            let x = x_of(0, hidden);
            let gpu = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
            let (act, _) = tiles_run(
                &gpu,
                &group,
                &router_of(CHOSEN_EXPERTS, &ORDER),
                &x,
                inner,
                hidden,
            );
            for (rank, number) in ORDER.into_iter().enumerate() {
                let per_expert = 2 * inner * hidden;
                let rows = &gate_up[number * per_expert..(number + 1) * per_expert];
                let both = matrix_times(rows, hidden, &x);
                let sizes = matrix_times(&absolute(rows), hidden, &absolute(&x));
                for row in 0..inner {
                    let want = silu(both[row]) * both[inner + row];
                    let bound = TWO_TO_MINUS_TEN
                        * (1.1 * both[inner + row].abs() * sizes[row]
                            + both[row].abs() * sizes[inner + row])
                        + RELATIVE * want.abs();
                    let got = act[rank * inner + row];
                    assert!(
                        (got - want).abs() <= bound,
                        "row {row} of expert {number}: {got} against {want}, bound {bound}"
                    );
                }
            }
            std::fs::remove_dir_all(&dir).expect("remove the test folder");
        }
    }

    #[test]
    fn tile_down_stays_within_the_f16_rounding_of_the_old_kernel() {
        for (inner, hidden) in [(REAL_INNER, REAL_HIDDEN), SMALL_SHAPE] {
            let group = layer_group(2);
            let tensors = group_tensors(&group, inner, hidden);
            let (weights, dir) =
                expert_folder("local-llm-gpu-tiles-down", CHOSEN_EXPERTS, &tensors);
            let down = quantize_experts(
                &expert_values(1, CHOSEN_EXPERTS, hidden, inner),
                CHOSEN_EXPERTS,
            )
            .dequantized;
            let act: Vec<f32> = (0..MOST_DISTINCT * inner)
                .map(|index| 0.3 * fraction(index * 31 + 5))
                .collect();
            let gpu = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
            let mut work = gpu
                .expert_work(inner, hidden)
                .expect("allocate the expert buffers");
            let router = DeviceBuffer::from_host(&gpu.stream, &router_of(CHOSEN_EXPERTS, &ORDER))
                .expect("upload the router's scores");
            gpu.choose_experts(&group, &router, true, &mut work);
            work.act = DeviceBuffer::from_host(&gpu.stream, &act).expect("upload act");
            gpu.down_tiles(&group, &mut work);
            let out = work.out.to_host_vec(&gpu.stream).expect("copy out back");
            for (rank, number) in ORDER.into_iter().enumerate() {
                let per_expert = hidden * inner;
                let rows = &down[number * per_expert..(number + 1) * per_expert];
                let input = &act[rank * inner..(rank + 1) * inner];
                let want = matrix_times(rows, inner, input);
                let sizes = matrix_times(&absolute(rows), inner, &absolute(input));
                for row in 0..hidden {
                    let got = out[rank * hidden + row];
                    let bound = TWO_TO_MINUS_TEN * sizes[row] + RELATIVE * want[row].abs();
                    assert!(
                        (got - want[row]).abs() <= bound,
                        "row {row} of expert {number}: {got} against {}, bound {bound}",
                        want[row]
                    );
                }
            }
            std::fs::remove_dir_all(&dir).expect("remove the test folder");
        }
    }

    #[test]
    fn tiles_give_the_same_bits_from_vram_and_from_pinned_ram() {
        let (inner, hidden) = SMALL_SHAPE;
        let group = layer_group(2);
        let tensors = group_tensors(&group, inner, hidden);
        let (weights, dir) = expert_folder("local-llm-gpu-tiles-homes", ALL_EXPERTS, &tensors);
        let x = x_of(0, hidden);
        let router = router_of(ALL_EXPERTS, &CHOSEN_NUMBERS);
        let record_bytes = inner * hidden * 27 / 16;
        let mut counts = vec![0; ALL_EXPERTS];
        counts[..CHOSEN_EXPERTS].fill(5);
        let uses = ExpertUse {
            layers: vec![counts],
        };
        let in_vram = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
        let in_pinned = Gpu::open_with_use(&weights, Some(0), None).expect("open the GPU");
        let split = Gpu::open_with_use(&weights, Some(CHOSEN_EXPERTS * record_bytes), Some(&uses))
            .expect("open the GPU");
        assert_eq!(
            split.placement().vram_experts(),
            CHOSEN_EXPERTS,
            "the split keeps the used experts in VRAM"
        );
        let (want_act, want_out) = tiles_run(&in_vram, &group, &router, &x, inner, hidden);
        for gpu in [&in_pinned, &split] {
            let (act, out) = tiles_run(gpu, &group, &router, &x, inner, hidden);
            assert_eq!(bits_of(&act), bits_of(&want_act), "act from the other home");
            assert_eq!(bits_of(&out), bits_of(&want_out), "out from the other home");
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn fetched_experts_stay_on_the_card_and_change_no_bit() {
        let (inner, hidden) = SMALL_SHAPE;
        let group = layer_group(2);
        let tensors = group_tensors(&group, inner, hidden);
        let (weights, dir) = expert_folder("local-llm-gpu-tiles-kept", ALL_EXPERTS, &tensors);
        let in_vram = CHOSEN_EXPERTS + 2;
        let record_bytes = inner * hidden * 27 / 16;
        let options = PlacementOptions {
            low_reserve: false,
            spare_slots: 0,
            pin_all: true,
            live_slots: 4,
        };
        let all = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
        let some =
            Gpu::open_with_options(&weights, Some(in_vram * record_bytes), None, None, options)
                .expect("open the GPU");
        let homes_of = || {
            some.expert_layer(&group)
                .homes
                .to_host_vec(&some.stream)
                .expect("copy the homes back")
        };
        let first_homes = homes_of();
        for round in 0..12 {
            let mut router = Vec::new();
            let mut x = Vec::new();
            for column in 0..1 + round % 3 {
                let order: Vec<usize> = (0..CHOSEN_EXPERTS)
                    .map(|rank| (round * 3 + column + rank) % ALL_EXPERTS)
                    .collect();
                router.extend(router_of(ALL_EXPERTS, &order));
                x.extend(x_of(round + column, hidden));
            }
            let (_, want) = tiles_run(&all, &group, &router, &x, inner, hidden);
            for pass in 0..2 {
                let (_, got) = tiles_run(&some, &group, &router, &x, inner, hidden);
                assert_eq!(bits_of(&got), bits_of(&want), "round {round}, pass {pass}");
            }
            let homes = homes_of();
            let mut slots: Vec<u32> = Vec::new();
            for (number, home) in homes.iter().enumerate() {
                if home & PINNED_HOME == 0 {
                    slots.push(*home);
                } else {
                    assert_eq!(*home, PINNED_HOME | number as u32, "round {round}");
                }
            }
            slots.sort_unstable();
            let every_slot: Vec<u32> = (0..in_vram as u32).collect();
            assert_eq!(slots, every_slot, "round {round}: one expert in each slot");
        }
        assert_ne!(homes_of(), first_homes, "no expert was kept");
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }

    #[test]
    fn a_column_alone_gives_its_bits_in_a_batch_of_eight() {
        let (inner, hidden) = SMALL_SHAPE;
        let group = layer_group(2);
        let tensors = group_tensors(&group, inner, hidden);
        let (weights, dir) = expert_folder("local-llm-gpu-tiles-batch", CHOSEN_EXPERTS, &tensors);
        let gpu = Gpu::open_with_use(&weights, Some(usize::MAX), None).expect("open the GPU");
        let mut router = Vec::new();
        let mut x = Vec::new();
        for column in 0..ROUND_WIDTH {
            let order: Vec<usize> = (0..CHOSEN_EXPERTS)
                .map(|rank| (rank + column) % CHOSEN_EXPERTS)
                .collect();
            router.extend(router_of(CHOSEN_EXPERTS, &order));
            x.extend(x_of(column, hidden));
        }
        let (batch_act, batch_out) = tiles_run(&gpu, &group, &router, &x, inner, hidden);
        for column in 0..ROUND_WIDTH {
            let alone_router = &router[column * CHOSEN_EXPERTS..(column + 1) * CHOSEN_EXPERTS];
            let alone_x = &x[column * hidden..(column + 1) * hidden];
            let (act, out) = tiles_run(&gpu, &group, alone_router, alone_x, inner, hidden);
            for rank in 0..CHOSEN_EXPERTS {
                let slot = column * CHOSEN_EXPERTS + rank;
                assert_eq!(
                    bits_of(&batch_act[slot * inner..(slot + 1) * inner]),
                    bits_of(&act[rank * inner..(rank + 1) * inner]),
                    "act of column {column}, rank {rank}"
                );
                assert_eq!(
                    bits_of(&batch_out[slot * hidden..(slot + 1) * hidden]),
                    bits_of(&out[rank * hidden..(rank + 1) * hidden]),
                    "out of column {column}, rank {rank}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).expect("remove the test folder");
    }
}
