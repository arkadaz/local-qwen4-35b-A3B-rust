use local_llm::formats::{Nvfp4, bf16_bytes_to_f32, dequantize_nvfp4};
use local_llm::weights::WeightFile;

const LAYER: usize = 0;
const EXPERT: usize = 0;
const EXPERTS: usize = 256;
const BLOCK: usize = 16;
const WEIGHT_FILES: usize = 33;
const ORIGINAL_DIR: &str = "/home/user/models/qwen4-original";
const OURS_DIR: &str = "/home/user/models/qwen4-ours";
const RADIXARK_FILE: &str = "/home/user/models/radixark/model-00006-of-00011.safetensors";

fn main() {
    println!("layer {LAYER} expert {EXPERT}");
    let original = original_values("gate_up_proj");
    let ours = ours_values("gate_up_proj");
    let half = original.len() / 2;
    print_comparison(
        "gate_proj",
        &original[..half],
        &ours[..half],
        &radixark_values("gate_proj"),
    );
    print_comparison(
        "up_proj",
        &original[half..],
        &ours[half..],
        &radixark_values("up_proj"),
    );
    print_comparison(
        "down_proj",
        &original_values("down_proj"),
        &ours_values("down_proj"),
        &radixark_values("down_proj"),
    );
}

fn tensor_name(part: &str) -> String {
    format!("model.language_model.layers.{LAYER}.mlp.experts.{part}")
}

fn expert_of(bytes: &[u8]) -> &[u8] {
    let size = bytes.len() / EXPERTS;
    &bytes[EXPERT * size..(EXPERT + 1) * size]
}

fn open_with(dir: &str, tensor_name: &str) -> WeightFile {
    for index in 1..=WEIGHT_FILES {
        let path = format!("{dir}/model-{index:05}-of-{WEIGHT_FILES:05}.safetensors");
        let file = WeightFile::open(&path).expect("open a weight file");
        if file.tensors.iter().any(|tensor| tensor.name == tensor_name) {
            return file;
        }
    }
    panic!("no weight file in {dir} holds {tensor_name}");
}

fn original_values(part: &str) -> Vec<f32> {
    let name = tensor_name(part);
    let file = open_with(ORIGINAL_DIR, &name);
    let bytes = file.bytes(&name).expect("read the original tensor");
    bf16_bytes_to_f32(expert_of(bytes))
}

fn ours_values(part: &str) -> Vec<f32> {
    let name = tensor_name(part);
    let file = open_with(OURS_DIR, &name);
    let codes = file.bytes(&name).expect("read our codes");
    let block_scales = file
        .bytes(&format!("{name}.block_scales"))
        .expect("read our block scales");
    let tensor_scales = file
        .bytes(&format!("{name}.tensor_scales"))
        .expect("read our tensor scales");
    let tensor_scale = f32::from_le_bytes(
        expert_of(tensor_scales)
            .try_into()
            .expect("an expert's tensor scale is 4 bytes"),
    );
    dequantized(expert_of(codes), expert_of(block_scales), tensor_scale)
}

fn radixark_values(projection: &str) -> Vec<f32> {
    let file = WeightFile::open(RADIXARK_FILE).expect("open the RadixArk file");
    let name = format!("model.language_model.layers.{LAYER}.mlp.experts.{EXPERT}.{projection}");
    let codes = file
        .bytes(&format!("{name}.weight"))
        .expect("read the RadixArk weight");
    let scales = file
        .bytes(&format!("{name}.weight_scale"))
        .expect("read the RadixArk weight scales");
    let tensor_scale = file
        .bytes(&format!("{name}.weight_scale_2"))
        .expect("read the RadixArk tensor scale");
    let tensor_scale = f32::from_le_bytes(
        tensor_scale
            .try_into()
            .expect("a RadixArk tensor scale is 4 bytes"),
    );
    dequantized(codes, scales, tensor_scale)
}

fn dequantized(codes: &[u8], scales: &[u8], tensor_scale: f32) -> Vec<f32> {
    let packed = Nvfp4 {
        codes: codes.to_vec(),
        scales: scales.to_vec(),
        tensor_scale,
        block: BLOCK,
    };
    dequantize_nvfp4(&packed)
}

fn print_comparison(name: &str, original: &[f32], ours: &[f32], radixark: &[f32]) {
    let our_error = relative_error(original, ours);
    let radixark_error = relative_error(original, radixark);
    println!("{name:<10} ours {our_error:.4}  RadixArk {radixark_error:.4}");
}

fn relative_error(want: &[f32], got: &[f32]) -> f64 {
    assert_eq!(
        want.len(),
        got.len(),
        "the two sets of numbers have different lengths"
    );
    let mut difference_squares = 0.0;
    let mut want_squares = 0.0;
    for (want_value, got_value) in want.iter().zip(got) {
        let want_number = f64::from(*want_value);
        let difference = want_number - f64::from(*got_value);
        difference_squares += difference * difference;
        want_squares += want_number * want_number;
    }
    difference_squares.sqrt() / want_squares.sqrt()
}

#[cfg(test)]
mod tests {
    use super::relative_error;

    #[test]
    fn relative_error_is_the_difference_over_the_original() {
        let rows: [(&[f32], &[f32], f64); 3] = [
            (&[3.0, 4.0], &[3.0, 4.0], 0.0),
            (&[3.0, 4.0], &[0.0, 0.0], 1.0),
            (&[3.0, 4.0], &[3.0, 0.0], 0.8),
        ];
        for (want, got, expected) in rows {
            assert_eq!(relative_error(want, got), expected);
        }
    }
}
