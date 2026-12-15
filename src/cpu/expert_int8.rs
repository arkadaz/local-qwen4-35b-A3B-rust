use crate::cpu::math::silu;
use crate::formats::{from_fp4, from_fp8};
use std::arch::x86_64::{
    _mm_loadu_ps, _mm_loadu_si128, _mm_setr_ps, _mm256_and_si256, _mm256_broadcastsi128_si256,
    _mm256_loadu_si256, _mm256_set1_epi8, _mm256_shuffle_epi8, _mm256_srli_epi16,
    _mm256_unpackhi_epi8, _mm256_unpacklo_epi8, _mm512_abs_epi8, _mm512_castps128_ps512,
    _mm512_castsi256_si512, _mm512_cvtepi32_ps, _mm512_dpbusd_epi32, _mm512_fmadd_ps,
    _mm512_inserti64x4, _mm512_loadu_si512, _mm512_mask_sub_epi8, _mm512_movepi8_mask,
    _mm512_mul_ps, _mm512_permutexvar_ps, _mm512_reduce_add_ps, _mm512_setr_epi32,
    _mm512_setzero_ps, _mm512_setzero_si512, _mm512_shuffle_i64x2,
};

pub const CHUNK_VALUES: usize = 64;
const CHUNK_BYTES: usize = CHUNK_VALUES / 2;
const WEIGHT_BLOCK: usize = 16;
const INT8_BLOCK: usize = 32;

pub struct Int8Vector {
    codes: Vec<i8>,
    scales: Vec<f32>,
}

pub fn vnni_available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
}

pub fn quantize(x: &[f32]) -> Int8Vector {
    let mut codes = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / INT8_BLOCK);
    for block in x.chunks(INT8_BLOCK) {
        let largest = block.iter().map(|value| value.abs()).fold(0.0, f32::max);
        let scale = largest / 127.0;
        scales.push(scale);
        for value in block {
            codes.push(quantize_value(*value, scale));
        }
    }
    Int8Vector { codes, scales }
}

fn quantize_value(value: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        (value / scale).round_ties_even() as i8
    }
}

pub fn expert_forward(
    record: &[u8],
    hidden: usize,
    inner: usize,
    scales: (f32, f32),
    input: &Int8Vector,
) -> Vec<f32> {
    assert!(vnni_available(), "cpu experts need AVX-512 VNNI");
    assert!(
        hidden.is_multiple_of(CHUNK_VALUES) && inner.is_multiple_of(CHUNK_VALUES),
        "cpu experts need hidden and inner to be multiples of {CHUNK_VALUES}, got {hidden} and {inner}"
    );
    let fp4: [i8; 16] = std::array::from_fn(|code| (from_fp4(code as u8) * 2.0) as i8);
    let fp8: [f32; 256] = std::array::from_fn(|byte| from_fp8(byte as u8) * 0.5);
    let (gate_up_codes, rest) = record.split_at(inner * hidden);
    let (gate_up_scales, rest) = rest.split_at(2 * inner * hidden / WEIGHT_BLOCK);
    let (down_codes, down_scales) = rest.split_at(hidden * inner / 2);
    let products: Vec<f32> = gate_up_codes
        .chunks_exact(hidden / 2)
        .zip(gate_up_scales.chunks_exact(hidden / WEIGHT_BLOCK))
        .map(|(codes, block_scales)| unsafe { dot_row(codes, block_scales, input, &fp4, &fp8) })
        .collect();
    let (gate_scale, down_scale) = scales;
    let act: Vec<f32> = (0..inner)
        .map(|row| silu(products[row] * gate_scale) * (products[inner + row] * gate_scale))
        .collect();
    let act_input = quantize(&act);
    down_codes
        .chunks_exact(inner / 2)
        .zip(down_scales.chunks_exact(inner / WEIGHT_BLOCK))
        .map(|(codes, block_scales)| unsafe {
            dot_row(codes, block_scales, &act_input, &fp4, &fp8) * down_scale
        })
        .collect()
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_row(
    codes: &[u8],
    block_scales: &[u8],
    input: &Int8Vector,
    fp4: &[i8; 16],
    fp8: &[f32; 256],
) -> f32 {
    unsafe {
        let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(fp4.as_ptr().cast()));
        let low_nibbles = _mm256_set1_epi8(0x0f);
        let zero = _mm512_setzero_si512();
        let block_lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let group_lanes = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        let mut sums = _mm512_setzero_ps();
        for chunk in 0..codes.len() / CHUNK_BYTES {
            let packed = _mm256_loadu_si256(codes[chunk * CHUNK_BYTES..].as_ptr().cast());
            let low = _mm256_and_si256(packed, low_nibbles);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), low_nibbles);
            let low_values = _mm256_shuffle_epi8(table, low);
            let high_values = _mm256_shuffle_epi8(table, high);
            let first = _mm256_unpacklo_epi8(low_values, high_values);
            let second = _mm256_unpackhi_epi8(low_values, high_values);
            let both = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(first), second);
            let weights = _mm512_shuffle_i64x2::<0xD8>(both, both);
            let activations =
                _mm512_loadu_si512(input.codes[chunk * CHUNK_VALUES..].as_ptr().cast());
            let negative = _mm512_movepi8_mask(weights);
            let signed = _mm512_mask_sub_epi8(activations, negative, zero, activations);
            let products = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(weights), signed);
            let four: [f32; 4] =
                std::array::from_fn(|block| fp8[block_scales[4 * chunk + block] as usize]);
            let weight_scales = _mm512_permutexvar_ps(
                block_lanes,
                _mm512_castps128_ps512(_mm_loadu_ps(four.as_ptr())),
            );
            let two = _mm_setr_ps(
                input.scales[2 * chunk],
                input.scales[2 * chunk + 1],
                0.0,
                0.0,
            );
            let input_scales = _mm512_permutexvar_ps(group_lanes, _mm512_castps128_ps512(two));
            let scales = _mm512_mul_ps(input_scales, weight_scales);
            sums = _mm512_fmadd_ps(scales, _mm512_cvtepi32_ps(products), sums);
        }
        _mm512_reduce_add_ps(sums)
    }
}

#[cfg(test)]
mod tests {
    use super::{expert_forward, quantize};
    use crate::cpu::math::silu;
    use crate::formats::{from_fp4, from_fp8};

    const HIDDEN: usize = 2048;
    const INNER: usize = 512;
    const TENSOR_SCALES: (f32, f32) = (0.002, 0.5);

    fn code_byte(index: usize) -> u8 {
        (index * 131 + 17) as u8
    }

    fn scale_byte(index: usize) -> u8 {
        0x30 + (index % 8) as u8
    }

    fn expert_record() -> Vec<u8> {
        let gate_up_codes = INNER * HIDDEN;
        let gate_up_scales = 2 * INNER * HIDDEN / 16;
        let down_codes = HIDDEN * INNER / 2;
        let down_scales = HIDDEN * INNER / 16;
        let mut record: Vec<u8> = (0..gate_up_codes).map(code_byte).collect();
        record.extend((0..gate_up_scales).map(scale_byte));
        record.extend((0..down_codes).map(code_byte));
        record.extend((0..down_scales).map(scale_byte));
        record
    }

    fn input_values() -> Vec<f32> {
        (0..HIDDEN)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 25.0)
            .collect()
    }

    fn weight(code: u8, scale: u8) -> f32 {
        from_fp4(code & 15) * from_fp8(scale)
    }

    fn row_weights(codes: &[u8], scales: &[u8]) -> Vec<f32> {
        codes
            .iter()
            .flat_map(|byte| [(byte & 15), (byte >> 4)])
            .enumerate()
            .map(|(index, code)| weight(code, scales[index / 16]))
            .collect()
    }

    fn dot(weights: &[f32], x: &[f32]) -> f32 {
        weights.iter().zip(x).map(|(w, v)| w * v).sum()
    }

    #[test]
    fn quantize_gives_the_scale_and_codes_of_the_card() {
        let mut x = vec![0.0f32; 64];
        x[..7].copy_from_slice(&[127.0, 2.5, -2.5, 3.5, -3.5, 0.4, 60.2]);
        let input = quantize(&x);
        assert_eq!(input.scales, vec![1.0, 0.0]);
        let mut want = vec![0i8; 64];
        want[..7].copy_from_slice(&[127, 2, -2, 4, -4, 0, 60]);
        assert_eq!(input.codes, want);
    }

    #[test]
    fn an_int8_expert_stays_within_the_rounding_of_the_f32_expert() {
        let record = expert_record();
        let x = input_values();
        let input = quantize(&x);
        let got = expert_forward(&record, HIDDEN, INNER, TENSOR_SCALES, &input);

        let (gate_up_codes, rest) = record.split_at(INNER * HIDDEN);
        let (gate_up_scales, rest) = rest.split_at(2 * INNER * HIDDEN / 16);
        let (down_codes, down_scales) = rest.split_at(HIDDEN * INNER / 2);
        let x_error = largest(&x) / 254.0;
        let (ts, sd) = TENSOR_SCALES;
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut gate_error = Vec::new();
        let mut up_error = Vec::new();
        for row in 0..2 * INNER {
            let codes = &gate_up_codes[row * HIDDEN / 2..(row + 1) * HIDDEN / 2];
            let scales = &gate_up_scales[row * HIDDEN / 16..(row + 1) * HIDDEN / 16];
            let weights = row_weights(codes, scales);
            let value = dot(&weights, &x);
            let error: f32 = weights.iter().map(|w| w.abs()).sum::<f32>() * x_error;
            if row < INNER {
                gate.push(value);
                gate_error.push(error);
            } else {
                up.push(value);
                up_error.push(error);
            }
        }
        let act: Vec<f32> = (0..INNER)
            .map(|row| silu(gate[row] * ts) * (up[row] * ts))
            .collect();
        let act_error: Vec<f32> = (0..INNER)
            .map(|row| {
                silu(gate[row] * ts).abs() * ts * up_error[row]
                    + (up[row] * ts).abs() * 1.1 * ts * gate_error[row]
            })
            .collect();
        let act_rounding = largest(&act) / 254.0;

        let mut want = Vec::new();
        let mut bound = Vec::new();
        for row in 0..HIDDEN {
            let codes = &down_codes[row * INNER / 2..(row + 1) * INNER / 2];
            let scales = &down_scales[row * INNER / 16..(row + 1) * INNER / 16];
            let weights = row_weights(codes, scales);
            want.push(dot(&weights, &act) * sd);
            let slack: f32 = weights
                .iter()
                .zip(&act_error)
                .map(|(w, error)| w.abs() * (error + act_rounding))
                .sum();
            bound.push(slack * sd);
        }

        assert_eq!(got.len(), HIDDEN);
        for ((want_value, got_value), allowed) in want.iter().zip(&got).zip(&bound) {
            let gap = (want_value - got_value).abs();
            assert!(
                gap <= allowed * 1.001 + 1e-6,
                "want {want_value}, got {got_value}, the rounding allows {allowed}"
            );
        }
    }

    fn largest(values: &[f32]) -> f32 {
        values.iter().map(|value| value.abs()).fold(0.0, f32::max)
    }
}
