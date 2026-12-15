pub const FP8_MAX: f32 = 448.0;
pub const FP4_MAX: f32 = 6.0;
const INT8_MAX: f32 = 127.0;

const FP8_SIGN: u8 = 0b1000_0000;
const FP8_NAN: u8 = 0x7F;
const FP8_MAX_CODE: u8 = 0x7E;
const FP8_BIAS: i32 = 7;
const FP8_SUBNORMAL_STEP: f32 = 1.0 / 512.0;
const FP8_EXPONENT_BITS: u32 = 4;
const FP8_MANTISSA_BITS: u32 = 3;
const FP8_EXPONENT_MASK: u8 = (1 << FP8_EXPONENT_BITS) - 1;
const FP8_MANTISSA_MASK: u8 = (1 << FP8_MANTISSA_BITS) - 1;
const FP8_MANTISSA_VALUES: f32 = (1 << FP8_MANTISSA_BITS) as f32;

const FP4_SIGN: u8 = 0b1000;
const FP4_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const FP4_MAX_CODE: u8 = 7;
const FP4_CODE_BITS: u32 = 4;
const FP4_CODE_MASK: u8 = (1 << FP4_CODE_BITS) - 1;

const NVFP4_MAX: f32 = FP4_MAX * FP8_MAX;
const BF16_BYTES: usize = 2;
const BF16_DROPPED_BITS: u32 = 16;
const BF16_ROUNDING_BIAS: u32 = 0x7FFF;

#[derive(Debug)]
pub struct Nvfp4 {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub tensor_scale: f32,
    pub block: usize,
}

#[derive(Debug)]
pub struct Fp8Rows {
    pub bytes: Vec<u8>,
    pub row_scales: Vec<f32>,
}

#[derive(Debug)]
pub struct Int8Rows {
    pub codes: Vec<i8>,
    pub row_scales: Vec<f32>,
}

pub fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let round_half_to_even = BF16_ROUNDING_BIAS + ((bits >> BF16_DROPPED_BITS) & 1);
    ((bits + round_half_to_even) >> BF16_DROPPED_BITS) as u16
}

pub fn from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << BF16_DROPPED_BITS)
}

pub fn to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    let exp = ((bits >> 23) & 0xFF) as i32 - 112;
    let frac = bits & 0x007F_FFFF;
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let shift = (14 - exp) as u32;
        let mant = frac | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let round = half - 1 + ((mant >> shift) & 1);
        return sign | ((mant + round) >> shift) as u16;
    }
    let rounded = frac + 0x0FFF + ((frac >> 13) & 1);
    let mut h_exp = exp as u32;
    let mut h_frac = rounded >> 13;
    if h_frac >= 0x0400 {
        h_frac = 0;
        h_exp += 1;
    }
    if h_exp >= 31 {
        return sign | 0x7BFF;
    }
    sign | ((h_exp as u16) << 10) | (h_frac as u16)
}

pub fn from_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mut frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 113u32;
        while (frac & 0x0400) == 0 {
            frac <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((frac & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let (pairs, _) = bytes.as_chunks::<BF16_BYTES>();
    let mut values = Vec::with_capacity(pairs.len());
    for pair in pairs {
        values.push(from_bf16(u16::from_le_bytes(*pair)));
    }
    values
}

pub fn to_fp8(value: f32) -> u8 {
    if value.is_nan() {
        return FP8_NAN;
    }
    let sign = if value.is_sign_negative() {
        FP8_SIGN
    } else {
        0
    };
    let magnitude = value.abs().min(FP8_MAX);
    let low = code_at_or_below(magnitude, FP8_MAX_CODE, from_fp8);
    sign | nearer_code(magnitude, low, from_fp8)
}

pub fn from_fp8(byte: u8) -> f32 {
    let is_nan = (byte & !FP8_SIGN) == FP8_NAN;
    if is_nan {
        return f32::NAN;
    }
    let exponent = i32::from((byte >> FP8_MANTISSA_BITS) & FP8_EXPONENT_MASK);
    let mantissa = f32::from(byte & FP8_MANTISSA_MASK);
    let magnitude = if exponent == 0 {
        mantissa * FP8_SUBNORMAL_STEP
    } else {
        2f32.powi(exponent - FP8_BIAS) * (1.0 + mantissa / FP8_MANTISSA_VALUES)
    };
    if (byte & FP8_SIGN) == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub fn to_fp4(value: f32) -> u8 {
    let sign = if value.is_sign_negative() {
        FP4_SIGN
    } else {
        0
    };
    let magnitude = value.abs().min(FP4_MAX);
    let low = code_at_or_below(magnitude, FP4_MAX_CODE, from_fp4);
    sign | nearer_code(magnitude, low, from_fp4)
}

pub fn from_fp4(code: u8) -> f32 {
    let magnitude = FP4_MAGNITUDES[usize::from(code & !FP4_SIGN)];
    if (code & FP4_SIGN) == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn code_at_or_below(magnitude: f32, largest_code: u8, value_of: fn(u8) -> f32) -> u8 {
    let mut low: u8 = 0;
    let mut high: u8 = largest_code - 1;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if value_of(middle) <= magnitude {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

fn nearer_code(magnitude: f32, low: u8, value_of: fn(u8) -> f32) -> u8 {
    let high = low + 1;
    let below = magnitude - value_of(low);
    let above = value_of(high) - magnitude;
    if below < above {
        return low;
    }
    if above < below {
        return high;
    }
    if low.is_multiple_of(2) { low } else { high }
}

pub fn nvfp4_tensor_scale(values: &[f32]) -> f32 {
    largest_magnitude(values) / NVFP4_MAX
}

pub fn quantize_nvfp4(values: &[f32], block: usize, tensor_scale: f32) -> Result<Nvfp4, String> {
    if !values.len().is_multiple_of(block) {
        return Err(format!(
            "{} numbers are not a multiple of the block size {block}",
            values.len()
        ));
    }
    let mut scales = Vec::new();
    let mut codes = Vec::new();
    for chunk in values.chunks(block) {
        let block_amax = largest_magnitude(chunk);
        let scale = to_fp8(block_amax / FP4_MAX / tensor_scale);
        scales.push(scale);
        if scale == 0 {
            codes.extend(std::iter::repeat_n(0, chunk.len()));
            continue;
        }
        let step = from_fp8(scale) * tensor_scale;
        for value in chunk {
            codes.push(to_fp4(value / step));
        }
    }
    Ok(Nvfp4 {
        codes: pack(&codes),
        scales,
        tensor_scale,
        block,
    })
}

pub fn dequantize_nvfp4(packed: &Nvfp4) -> Vec<f32> {
    let codes = unpack(&packed.codes);
    let mut values = Vec::with_capacity(codes.len());
    for (block_index, block_codes) in codes.chunks(packed.block).enumerate() {
        let scale = from_fp8(packed.scales[block_index]);
        for code in block_codes {
            values.push(from_fp4(*code) * scale * packed.tensor_scale);
        }
    }
    values
}

pub fn quantize_fp8_rows(values: &[f32], row_len: usize) -> Fp8Rows {
    let mut bytes = Vec::with_capacity(values.len());
    let mut row_scales = Vec::new();
    for row in values.chunks(row_len) {
        let scale = largest_magnitude(row) / FP8_MAX;
        row_scales.push(scale);
        if scale == 0.0 {
            bytes.extend(std::iter::repeat_n(0, row.len()));
            continue;
        }
        for value in row {
            bytes.push(to_fp8(value / scale));
        }
    }
    Fp8Rows { bytes, row_scales }
}

pub fn quantize_int8_rows(values: &[f32], row_len: usize) -> Int8Rows {
    let mut codes = Vec::with_capacity(values.len());
    let mut row_scales = Vec::new();
    for row in values.chunks(row_len) {
        let scale = largest_magnitude(row) / INT8_MAX;
        row_scales.push(scale);
        if scale == 0.0 {
            codes.extend(std::iter::repeat_n(0, row.len()));
            continue;
        }
        for value in row {
            codes.push((value / scale).round().clamp(-INT8_MAX, INT8_MAX) as i8);
        }
    }
    Int8Rows { codes, row_scales }
}

fn largest_magnitude(values: &[f32]) -> f32 {
    let mut largest: f32 = 0.0;
    for value in values {
        largest = largest.max(value.abs());
    }
    largest
}

fn pack(codes: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(codes.len() / 2);
    for pair in codes.chunks(2) {
        bytes.push(pair[0] | (pair[1] << FP4_CODE_BITS));
    }
    bytes
}

fn unpack(bytes: &[u8]) -> Vec<u8> {
    let mut codes = Vec::with_capacity(bytes.len() * 2);
    for byte in bytes {
        codes.push(byte & FP4_CODE_MASK);
        codes.push(byte >> FP4_CODE_BITS);
    }
    codes
}

#[cfg(test)]
mod tests {
    use super::{
        Nvfp4, bf16_bytes_to_f32, dequantize_nvfp4, from_bf16, from_fp4, from_fp8,
        nvfp4_tensor_scale, quantize_fp8_rows, quantize_int8_rows, quantize_nvfp4, to_bf16, to_fp4,
        to_fp8,
    };

    #[test]
    fn to_bf16_rounds_to_the_nearest_even() {
        let rows = [
            (1.0, 0x3F80),
            (f32::from_bits(0x3F80_8001), 0x3F81),
            (f32::from_bits(0x3F80_8000), 0x3F80),
            (f32::from_bits(0x3F81_8000), 0x3F82),
        ];
        for (value, expected) in rows {
            assert_eq!(to_bf16(value), expected);
        }
    }

    #[test]
    fn from_bf16_puts_the_bits_on_top() {
        let rows: [(u16, f32); 3] = [(0x3F80, 1.0), (0xC040, -3.0), (0x0000, 0.0)];
        for (bits, expected) in rows {
            assert_eq!(from_bf16(bits), expected);
        }
    }

    #[test]
    fn bf16_bytes_to_f32_reads_little_endian_pairs() {
        assert_eq!(
            bf16_bytes_to_f32(&[0x80, 0x3F, 0x40, 0xC0]),
            vec![1.0, -3.0]
        );
    }

    #[test]
    fn from_fp8_gives_every_byte_its_value() {
        let rows: [(u8, f32); 8] = [
            (0x00, 0.0),
            (0x01, 0.001_953_125),
            (0x08, 0.015_625),
            (0x30, 0.5),
            (0x38, 1.0),
            (0x7E, 448.0),
            (0xB8, -1.0),
            (0xFE, -448.0),
        ];
        for (byte, expected) in rows {
            assert_eq!(from_fp8(byte), expected);
        }
        for byte in 0x00..0x7E {
            assert!(from_fp8(byte) < from_fp8(byte + 1));
        }
        for byte in 0x00..0x7F {
            assert_eq!(from_fp8(byte | 0x80), -from_fp8(byte));
        }
        assert!(from_fp8(0x7F).is_nan());
        assert!(from_fp8(0xFF).is_nan());
    }

    #[test]
    fn to_fp8_rounds_to_the_nearest_even_byte() {
        let rows: [(f32, u8); 16] = [
            (0.0, 0x00),
            (-0.0, 0x80),
            (1e-4, 0x00),
            (-1e-4, 0x80),
            (0.000_976_562_5, 0x00),
            (0.001_953_125, 0x01),
            (1.0, 0x38),
            (1.062_5, 0x38),
            (1.187_5, 0x3A),
            (440.0, 0x7E),
            (448.0, 0x7E),
            (1000.0, 0x7E),
            (-1000.0, 0xFE),
            (f32::INFINITY, 0x7E),
            (f32::NEG_INFINITY, 0xFE),
            (f32::NAN, 0x7F),
        ];
        for (value, expected) in rows {
            assert_eq!(to_fp8(value), expected);
        }
        for byte in (0x00..=0x7E).chain(0x80..=0xFE) {
            assert_eq!(to_fp8(from_fp8(byte)), byte);
        }
    }

    #[test]
    fn from_fp4_gives_every_code_its_value() {
        let rows: [(u8, f32); 16] = [
            (0b0000, 0.0),
            (0b0001, 0.5),
            (0b0010, 1.0),
            (0b0011, 1.5),
            (0b0100, 2.0),
            (0b0101, 3.0),
            (0b0110, 4.0),
            (0b0111, 6.0),
            (0b1000, -0.0),
            (0b1001, -0.5),
            (0b1010, -1.0),
            (0b1011, -1.5),
            (0b1100, -2.0),
            (0b1101, -3.0),
            (0b1110, -4.0),
            (0b1111, -6.0),
        ];
        for (code, expected) in rows {
            assert_eq!(from_fp4(code).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn to_fp4_rounds_to_the_nearest_even_code() {
        let rows: [(f32, u8); 16] = [
            (0.0, 0),
            (0.25, 0),
            (0.3, 1),
            (0.75, 2),
            (1.25, 2),
            (2.5, 4),
            (4.9, 6),
            (5.0, 6),
            (6.0, 7),
            (7.0, 7),
            (f32::INFINITY, 7),
            (-0.0, 8),
            (-0.1, 8),
            (-0.5, 9),
            (-3.0, 13),
            (f32::NEG_INFINITY, 15),
        ];
        for (value, expected) in rows {
            assert_eq!(to_fp4(value), expected);
        }
        for code in 0..16 {
            assert_eq!(to_fp4(from_fp4(code)), code);
        }
    }

    #[test]
    fn nvfp4_tensor_scale_is_the_amax_over_2688() {
        let rows: [(&[f32], f32); 2] = [(&[-2688.0, 5.0], 1.0), (&[1344.0], 0.5)];
        for (values, expected) in rows {
            assert_eq!(nvfp4_tensor_scale(values), expected);
        }
    }

    struct QuantizeRow {
        tensor_scale: f32,
        values: Vec<f32>,
        scales: Vec<u8>,
        codes: Vec<u8>,
    }

    #[test]
    fn quantize_nvfp4_scales_each_block_and_packs_two_codes_a_byte() {
        let mut one_block = vec![6.0, 3.0, 0.25, -0.5];
        one_block.extend([0.0; 12]);
        let mut two_blocks = one_block.clone();
        two_blocks.extend([5.0, 2.84375]);
        two_blocks.extend([0.0; 14]);
        let rows = [
            QuantizeRow {
                tensor_scale: 1.0,
                values: two_blocks,
                scales: vec![0x38, 0x35],
                codes: vec![0x57, 0x90, 0, 0, 0, 0, 0, 0, 0x67, 0, 0, 0, 0, 0, 0, 0],
            },
            QuantizeRow {
                tensor_scale: 0.5,
                values: one_block,
                scales: vec![0x40],
                codes: vec![0x57, 0x90, 0, 0, 0, 0, 0, 0],
            },
            QuantizeRow {
                tensor_scale: 1.0,
                values: vec![1e-9; 16],
                scales: vec![0x00],
                codes: vec![0; 8],
            },
        ];
        for row in rows {
            let packed = quantize_nvfp4(&row.values, 16, row.tensor_scale)
                .expect("the values make whole blocks");
            assert_eq!(packed.scales, row.scales);
            assert_eq!(packed.codes, row.codes);
        }
    }

    #[test]
    fn quantize_nvfp4_refuses_a_length_that_is_not_a_multiple_of_the_block() {
        let values = [0.0; 100];
        let reason =
            quantize_nvfp4(&values, 16, 1.0).expect_err("100 numbers do not make whole blocks");
        assert_eq!(
            reason,
            "100 numbers are not a multiple of the block size 16"
        );
    }

    #[test]
    fn quantize_fp8_rows_scales_each_row_by_its_largest_value() {
        let values = [
            448.0, -224.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, -1.0,
        ];
        let quantized = quantize_fp8_rows(&values, 4);
        assert_eq!(
            quantized.bytes,
            [
                0x7E, 0xF6, 0x38, 0x30, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x76, 0x00, 0xF6
            ]
        );
        assert_eq!(quantized.row_scales, [1.0, 0.0, 2.0 / 448.0]);
    }

    #[test]
    fn quantize_int8_rows_scales_each_row_by_its_largest_value() {
        let values = [
            127.0, -63.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.0, -2.0,
        ];
        let quantized = quantize_int8_rows(&values, 4);
        assert_eq!(
            quantized.codes,
            [127, -63, 1, 0, 0, 0, 0, 0, 127, 32, 0, -127]
        );
        assert_eq!(quantized.row_scales, [1.0, 0.0, 2.0 / 127.0]);
    }

    #[test]
    fn dequantize_nvfp4_multiplies_code_scale_and_tensor_scale() {
        let packed = Nvfp4 {
            codes: vec![0x57, 0x19],
            scales: vec![0x38, 0x40],
            tensor_scale: 0.5,
            block: 2,
        };
        assert_eq!(dequantize_nvfp4(&packed), vec![3.0, 1.5, -0.5, 0.5]);
    }
}
