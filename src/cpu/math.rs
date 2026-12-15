use crate::formats::{bf16_bytes_to_f32, from_bf16};
use crate::weights::{Dtype, Tensor, WeightSet};
use rayon::prelude::*;

const BF16_BYTES: usize = 2;

pub fn matvec_bf16(bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .into_par_iter()
        .map(|row| {
            let mut sum: f32 = 0.0;
            for (col, x_value) in x.iter().enumerate() {
                let at = (row * cols + col) * BF16_BYTES;
                let bits = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                sum += from_bf16(bits) * x_value;
            }
            sum
        })
        .collect()
}

pub fn bf16_weight<'a>(weights: &'a WeightSet, name: &str) -> (&'a Tensor, &'a [u8]) {
    let tensor = weights
        .tensor(name)
        .expect("the model reads only weights that its files hold");
    assert!(
        tensor.dtype == Dtype::Bf16,
        "{name} is {}, want BF16",
        tensor.dtype.name()
    );
    let bytes = weights
        .bytes(name)
        .expect("the model reads only weights that its files hold");
    (tensor, bytes)
}

pub fn weight_matvec(weights: &WeightSet, name: &str, x: &[f32]) -> Vec<f32> {
    let (tensor, bytes) = bf16_weight(weights, name);
    matvec_bf16(bytes, tensor.shape[0], tensor.shape[1], x)
}

pub fn weight_vector(weights: &WeightSet, name: &str) -> Vec<f32> {
    let (_, bytes) = bf16_weight(weights, name);
    bf16_bytes_to_f32(bytes)
}

pub fn rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (values, weights) in x.chunks(group).zip(weight.chunks(group)) {
        let square_sum: f32 = values.iter().map(|value| value * value).sum();
        let mean_square = square_sum / values.len() as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        for (value, w) in values.iter().zip(weights) {
            out.push(value * scale * (1.0 + w));
        }
    }
    out
}

pub fn add_scaled(sum: &mut [f32], values: &[f32], scale: f32) {
    for (total, value) in sum.iter_mut().zip(values) {
        *total += scale * value;
    }
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::{matvec_bf16, rms_norm};
    use crate::formats::to_bf16;

    #[test]
    fn matvec_bf16_adds_each_row_times_x() {
        let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bytes: Vec<u8> = weights
            .iter()
            .flat_map(|value| to_bf16(*value).to_le_bytes())
            .collect();
        let got = matvec_bf16(&bytes, 2, 3, &[1.0, 10.0, 100.0]);
        assert_eq!(got, vec![321.0, 654.0]);
    }

    #[test]
    fn rms_norm_scales_each_group_by_its_own_size_and_one_plus_weight() {
        let x = [1.0, 1.0, 2.0, 2.0];
        let weight = [0.0, 1.0, 2.0, 3.0];
        let got = rms_norm(&x, &weight, 2, 0.0);
        assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
    }
}
