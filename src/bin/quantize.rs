use local_llm::formats::{
    Fp8Rows, bf16_bytes_to_f32, nvfp4_tensor_scale, quantize_fp8_rows, quantize_nvfp4,
};
use local_llm::weights::{Dtype, NewTensor, Tensor, WeightFile, header_bytes};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{self, Write};

const SOURCE_DIR: &str = "/home/user/models/qwen4-original";
const OUTPUT_DIR: &str = "/home/user/models/qwen4-ours";
const WEIGHT_FILES: usize = 33;
const BLOCK: usize = 16;
const CODES_PER_BYTE: usize = 2;
const ROWS_PER_JOB: usize = 1024;
const LAYER_PREFIX: &str = "model.language_model.layers.";
const MTP_LAYER_PREFIX: &str = "mtp.layers.";
const EXPERTS_PART: &str = ".mlp.experts.";
const PLE_PART: &str = ".ple.";
const NGRAM_PART: &str = "ngram_embedding.";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Experts,
    Ngram,
    Copy,
}

#[derive(Debug, PartialEq)]
struct Totals {
    tensors: usize,
    bytes: u64,
}

struct ExpertParts {
    codes: Vec<u8>,
    block_scales: Vec<u8>,
    tensor_scale: f32,
}

fn main() {
    fs::create_dir_all(OUTPUT_DIR).expect("create the output folder");
    fs::copy(
        format!("{SOURCE_DIR}/config.json"),
        format!("{OUTPUT_DIR}/config.json"),
    )
    .expect("copy config.json into the output folder");
    let mut total = Totals {
        tensors: 0,
        bytes: 0,
    };
    for index in 1..=WEIGHT_FILES {
        let name = format!("model-{index:05}-of-{WEIGHT_FILES:05}.safetensors");
        let totals = convert_file(&name, SOURCE_DIR, OUTPUT_DIR);
        total.tensors += totals.tensors;
        total.bytes += totals.bytes;
    }
    println!(
        "total: {WEIGHT_FILES} files, {} tensors, {} bytes",
        total.tensors, total.bytes
    );
}

fn kind_of(name: &str) -> Kind {
    let in_a_layer = name.starts_with(LAYER_PREFIX) || name.starts_with(MTP_LAYER_PREFIX);
    if in_a_layer && name.contains(EXPERTS_PART) {
        return Kind::Experts;
    }
    if name.contains(PLE_PART) && name.contains(NGRAM_PART) {
        return Kind::Ngram;
    }
    Kind::Copy
}

fn planned(tensor: &Tensor) -> Vec<NewTensor> {
    let name = tensor.name.as_str();
    match (kind_of(name), tensor.dtype, tensor.shape.as_slice()) {
        (Kind::Experts, Dtype::Bf16, &[experts, outputs, inputs]) => vec![
            NewTensor::new(
                name,
                Dtype::U8,
                vec![experts, outputs, inputs / CODES_PER_BYTE],
            ),
            NewTensor::new(
                &format!("{name}.block_scales"),
                Dtype::F8E4M3,
                vec![experts, outputs, inputs / BLOCK],
            ),
            NewTensor::new(&format!("{name}.tensor_scales"), Dtype::F32, vec![experts]),
        ],
        (Kind::Experts, _, _) => panic!("tensor {name}: needs BF16 with 3 dims"),
        (Kind::Ngram, Dtype::Bf16, &[rows, columns]) => vec![
            NewTensor::new(name, Dtype::F8E4M3, vec![rows, columns]),
            NewTensor::new(&format!("{name}.row_scales"), Dtype::F32, vec![rows]),
        ],
        (Kind::Ngram, _, _) => panic!("tensor {name}: needs BF16 with 2 dims"),
        (Kind::Copy, _, _) => vec![NewTensor::new(name, tensor.dtype, tensor.shape.clone())],
    }
}

fn converted(tensor: &Tensor, bytes: &[u8]) -> Vec<Vec<u8>> {
    match kind_of(&tensor.name) {
        Kind::Experts => convert_experts(&tensor.name, tensor.shape[0], bytes),
        Kind::Ngram => convert_ngram(bytes, tensor.shape[1]),
        Kind::Copy => vec![bytes.to_vec()],
    }
}

fn convert_experts(name: &str, experts: usize, bytes: &[u8]) -> Vec<Vec<u8>> {
    let expert_bytes = bytes.len() / experts;
    let parts: Vec<ExpertParts> = bytes
        .par_chunks(expert_bytes)
        .enumerate()
        .map(|(expert, expert_data)| quantize_expert(name, expert, expert_data))
        .collect();
    let mut codes = Vec::new();
    let mut block_scales = Vec::new();
    let mut tensor_scales = Vec::new();
    for part in parts {
        codes.extend(part.codes);
        block_scales.extend(part.block_scales);
        tensor_scales.extend(part.tensor_scale.to_le_bytes());
    }
    vec![codes, block_scales, tensor_scales]
}

fn quantize_expert(name: &str, expert: usize, bytes: &[u8]) -> ExpertParts {
    let values = bf16_bytes_to_f32(bytes);
    let tensor_scale = nvfp4_tensor_scale(&values);
    let usable = tensor_scale > 0.0 && tensor_scale.is_finite();
    if !usable {
        panic!("expert {expert} of {name} has the tensor scale {tensor_scale}");
    }
    let packed =
        quantize_nvfp4(&values, BLOCK, tensor_scale).expect("the block size divides the inputs");
    ExpertParts {
        codes: packed.codes,
        block_scales: packed.scales,
        tensor_scale,
    }
}

fn convert_ngram(bytes: &[u8], columns: usize) -> Vec<Vec<u8>> {
    let job_bytes = ROWS_PER_JOB * columns * Dtype::Bf16.size();
    let jobs: Vec<Fp8Rows> = bytes
        .par_chunks(job_bytes)
        .map(|job| quantize_fp8_rows(&bf16_bytes_to_f32(job), columns))
        .collect();
    let mut codes = Vec::new();
    let mut row_scales = Vec::new();
    for job in jobs {
        codes.extend(job.bytes);
        for scale in job.row_scales {
            row_scales.extend(scale.to_le_bytes());
        }
    }
    vec![codes, row_scales]
}

fn convert_file(name: &str, source_dir: &str, output_dir: &str) -> Totals {
    let source_path = format!("{source_dir}/{name}");
    let output_path = format!("{output_dir}/{name}");
    let source = WeightFile::open(&source_path).expect("open the original file");
    let mut new_tensors = Vec::new();
    for tensor in &source.tensors {
        new_tensors.extend(planned(tensor));
    }
    let header = header_bytes(&new_tensors).expect("the header of the converted file");
    let planned_bytes = (header.len() + data_bytes(&new_tensors)) as u64;
    let have_bytes = match fs::metadata(&output_path) {
        Ok(metadata) => Some(metadata.len()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => panic!("{output_path}: cannot read the size: {error}"),
    };
    if have_bytes == Some(planned_bytes) {
        println!("have {name}");
        return totals_of(&output_path);
    }
    let mut output = File::create(&output_path).expect("create the output file");
    output.write_all(&header).expect("write the header");
    for tensor in &source.tensors {
        let bytes = source.bytes(&tensor.name).expect("read the tensor's bytes");
        for buffer in converted(tensor, bytes) {
            output.write_all(&buffer).expect("write the tensor's data");
        }
    }
    let totals = totals_of(&output_path);
    println!(
        "wrote {name}: {} tensors, {} bytes",
        totals.tensors, totals.bytes
    );
    totals
}

fn data_bytes(tensors: &[NewTensor]) -> usize {
    let mut total = 0;
    for tensor in tensors {
        let numbers: usize = tensor.shape.iter().product();
        total += numbers * tensor.dtype.size();
    }
    total
}

fn totals_of(output_path: &str) -> Totals {
    let file = WeightFile::open(output_path).expect("open the converted file");
    let mut totals = Totals {
        tensors: 0,
        bytes: 0,
    };
    for tensor in &file.tensors {
        totals.tensors += 1;
        totals.bytes += (tensor.end - tensor.start) as u64;
    }
    totals
}

#[cfg(test)]
mod tests {
    use super::*;
    use local_llm::formats::to_bf16;
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype as CrateDtype, SafeTensors};
    use std::collections::HashMap;

    const EXPERT: &str = "model.language_model.layers.0.mlp.experts.down_proj";
    const NGRAM: &str =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const OFFSETS: &str = "model.language_model.layers.1.ple.ngram_heads_offsets";
    const SHARED: &str = "model.language_model.layers.5.mlp.shared_expert.down_proj.weight";
    const MTP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
    const FILE: &str = "model-00001-of-00033.safetensors";

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| to_bf16(*value).to_le_bytes())
            .collect()
    }

    fn bf16_tensor(name: &str, shape: Vec<usize>, bytes: &[u8]) -> Tensor {
        Tensor {
            name: name.to_string(),
            dtype: Dtype::Bf16,
            shape,
            start: 0,
            end: bytes.len(),
        }
    }

    fn b3_expert_values() -> Vec<f32> {
        let mut values = vec![2688.0, 1344.0, 672.0, -224.0];
        values.extend([0.0; 12]);
        values.extend([0.0; 16]);
        values.extend([1344.0, -672.0]);
        values.extend([0.0; 14]);
        values.push(336.0);
        values.extend([0.0; 15]);
        values
    }

    fn mtp_bytes() -> Vec<u8> {
        let values: Vec<f32> = (0..64).map(|number| number as f32).collect();
        bf16_bytes(&values)
    }

    fn fresh_folder(label: &str) -> String {
        let path = std::env::temp_dir().join(format!("local-llm-quantize-{label}"));
        if path.exists() {
            fs::remove_dir_all(&path).expect("clear an old test folder");
        }
        fs::create_dir_all(&path).expect("make a test folder");
        path.to_str().expect("a UTF-8 path").to_string()
    }

    fn source_file_bytes() -> Vec<u8> {
        let expert = bf16_bytes(&b3_expert_values());
        let ngram = bf16_bytes(&[
            448.0, -224.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, -1.0,
        ]);
        let offsets: Vec<u8> = [0i64, 1, 2]
            .iter()
            .flat_map(|number| number.to_le_bytes())
            .collect();
        let shared = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mtp = mtp_bytes();
        let views = [
            (
                EXPERT,
                TensorView::new(CrateDtype::BF16, vec![2, 2, 16], &expert).expect("a view"),
            ),
            (
                NGRAM,
                TensorView::new(CrateDtype::BF16, vec![3, 4], &ngram).expect("a view"),
            ),
            (
                OFFSETS,
                TensorView::new(CrateDtype::I64, vec![3], &offsets).expect("a view"),
            ),
            (
                SHARED,
                TensorView::new(CrateDtype::BF16, vec![2, 2], &shared).expect("a view"),
            ),
            (
                MTP,
                TensorView::new(CrateDtype::BF16, vec![2, 2, 16], &mtp).expect("a view"),
            ),
        ];
        safetensors::serialize(views, None::<HashMap<String, String>>)
            .expect("the crate writes the file")
    }

    #[test]
    fn kind_of_follows_the_tensor_name() {
        let rows = [
            (EXPERT, Kind::Experts),
            (
                "model.language_model.layers.39.mlp.experts.gate_up_proj",
                Kind::Experts,
            ),
            (NGRAM, Kind::Ngram),
            (OFFSETS, Kind::Copy),
            (MTP, Kind::Experts),
            ("mtp.layers.0.mlp.experts.down_proj", Kind::Experts),
            ("mtp.layers.0.self_attn.q_proj.weight", Kind::Copy),
            ("mtp.fc_embedding.weight", Kind::Copy),
            (SHARED, Kind::Copy),
            (
                "model.language_model.layers.5.ple.key_proj.weight",
                Kind::Copy,
            ),
            ("model.language_model.layers.5.mlp.gate.weight", Kind::Copy),
        ];
        for (name, expected) in rows {
            assert_eq!(kind_of(name), expected);
        }
    }

    #[test]
    #[should_panic(
        expected = "tensor model.language_model.layers.0.mlp.experts.down_proj: needs BF16 with 3 dims"
    )]
    fn an_expert_that_is_not_bf16_with_3_dims_stops_the_run() {
        let tensor = Tensor {
            name: EXPERT.to_string(),
            dtype: Dtype::F32,
            shape: vec![2, 2, 16],
            start: 0,
            end: 0,
        };
        planned(&tensor);
    }

    #[test]
    #[should_panic(
        expected = "tensor model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight: needs BF16 with 2 dims"
    )]
    fn an_ngram_that_is_not_bf16_with_2_dims_stops_the_run() {
        let tensor = Tensor {
            name: NGRAM.to_string(),
            dtype: Dtype::F32,
            shape: vec![3, 4],
            start: 0,
            end: 0,
        };
        planned(&tensor);
    }

    #[test]
    fn experts_are_quantized_one_expert_at_a_time() {
        let bytes = bf16_bytes(&b3_expert_values());
        let tensor = bf16_tensor(EXPERT, vec![2, 2, 16], &bytes);
        let expected_codes = [
            0x57, 0x93, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xD7, 0, 0, 0, 0, 0, 0, 0, 0x07,
            0, 0, 0, 0, 0, 0, 0,
        ];
        let expected_block_scales = [0x7E, 0x00, 0x7E, 0x6E];
        let expected_tensor_scales: Vec<u8> = [1.0f32, 0.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            converted(&tensor, &bytes),
            vec![
                expected_codes.to_vec(),
                expected_block_scales.to_vec(),
                expected_tensor_scales,
            ]
        );
    }

    #[test]
    #[should_panic(
        expected = "expert 1 of model.language_model.layers.0.mlp.experts.down_proj has the tensor scale 0"
    )]
    fn an_expert_with_no_tensor_scale_stops_the_run() {
        let mut values = vec![1.0; 32];
        values.extend([0.0; 32]);
        let bytes = bf16_bytes(&values);
        let tensor = bf16_tensor(EXPERT, vec![2, 2, 16], &bytes);
        converted(&tensor, &bytes);
    }

    #[test]
    #[should_panic(
        expected = "expert 0 of model.language_model.layers.0.mlp.experts.down_proj has the tensor scale inf"
    )]
    fn an_expert_with_an_infinite_weight_stops_the_run() {
        let mut values = vec![1.0; 64];
        values[5] = f32::INFINITY;
        let bytes = bf16_bytes(&values);
        let tensor = bf16_tensor(EXPERT, vec![2, 2, 16], &bytes);
        converted(&tensor, &bytes);
    }

    #[test]
    fn ngram_rows_keep_their_order_across_jobs() {
        let mut values = [448.0, -224.0].repeat(2049);
        values[3000..3002].fill(0.0);
        let bytes = bf16_bytes(&values);
        let tensor = bf16_tensor(NGRAM, vec![2049, 2], &bytes);
        let mut expected_codes: Vec<u8> = [0x7E, 0xF6].repeat(1500);
        expected_codes.extend([0, 0]);
        expected_codes.extend([0x7E, 0xF6].repeat(548));
        let mut expected_scales = 1.0f32.to_le_bytes().repeat(1500);
        expected_scales.extend(0.0f32.to_le_bytes());
        expected_scales.extend(1.0f32.to_le_bytes().repeat(548));
        assert_eq!(
            converted(&tensor, &bytes),
            vec![expected_codes, expected_scales]
        );
    }

    #[test]
    fn a_converted_file_reads_back_the_same() {
        let source = fresh_folder("readback-source");
        let output = fresh_folder("readback-output");
        fs::write(format!("{source}/{FILE}"), source_file_bytes()).expect("write the source file");
        convert_file(FILE, &source, &output);
        let output_path = format!("{output}/{FILE}");
        let file = WeightFile::open(&output_path).expect("open the converted file");
        let found: Vec<(&str, Dtype, Vec<usize>)> = file
            .tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor.dtype, tensor.shape.clone()))
            .collect();
        let expected = vec![
            (EXPERT, Dtype::U8, vec![2, 2, 8]),
            (
                "model.language_model.layers.0.mlp.experts.down_proj.block_scales",
                Dtype::F8E4M3,
                vec![2, 2, 1],
            ),
            (
                "model.language_model.layers.0.mlp.experts.down_proj.tensor_scales",
                Dtype::F32,
                vec![2],
            ),
            (OFFSETS, Dtype::I64, vec![3]),
            (NGRAM, Dtype::F8E4M3, vec![3, 4]),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight.row_scales",
                Dtype::F32,
                vec![3],
            ),
            (SHARED, Dtype::Bf16, vec![2, 2]),
            (MTP, Dtype::U8, vec![2, 2, 8]),
            (
                "mtp.layers.0.mlp.experts.gate_up_proj.block_scales",
                Dtype::F8E4M3,
                vec![2, 2, 1],
            ),
            (
                "mtp.layers.0.mlp.experts.gate_up_proj.tensor_scales",
                Dtype::F32,
                vec![2],
            ),
        ];
        assert_eq!(found, expected);
        let written = fs::read(&output_path).expect("read the converted file");
        let crate_file = SafeTensors::deserialize(&written).expect("the crate reads the file");
        for tensor in &file.tensors {
            let view = crate_file
                .tensor(&tensor.name)
                .expect("the crate has the tensor");
            assert_eq!(format!("{:?}", view.dtype()), tensor.dtype.name());
            assert_eq!(tensor.shape, view.shape());
            assert_eq!(file.bytes(&tensor.name), Ok(view.data()));
        }
        let mtp_codes = converted(
            &bf16_tensor(MTP, vec![2, 2, 16], &mtp_bytes()),
            &mtp_bytes(),
        );
        assert_eq!(file.bytes(MTP), Ok(mtp_codes[0].as_slice()));
        assert_eq!(
            file.bytes(SHARED),
            Ok(bf16_bytes(&[1.0, 2.0, 3.0, 4.0]).as_slice())
        );
        assert_eq!(
            totals_of(&output_path),
            Totals {
                tensors: 10,
                bytes: 144
            }
        );
        fs::remove_dir_all(&source).expect("remove the test folder");
        fs::remove_dir_all(&output).expect("remove the test folder");
    }

    #[test]
    fn an_output_of_the_planned_size_is_kept_and_any_other_is_written_over() {
        let source = fresh_folder("kept-source");
        let output = fresh_folder("kept-output");
        fs::write(format!("{source}/{FILE}"), source_file_bytes()).expect("write the source file");
        let output_path = format!("{output}/{FILE}");
        convert_file(FILE, &source, &output);
        let first = fs::read(&output_path).expect("read the converted file");
        let last = first.len() - 1;
        let mut changed = first.clone();
        changed[last] ^= 0xFF;
        fs::write(&output_path, &changed).expect("change one data byte");
        convert_file(FILE, &source, &output);
        assert_eq!(fs::read(&output_path).expect("read the file"), changed);
        fs::write(&output_path, &first[..last]).expect("cut one byte");
        convert_file(FILE, &source, &output);
        assert_eq!(fs::read(&output_path).expect("read the file"), first);
        let mut longer = first.clone();
        longer.push(0);
        fs::write(&output_path, &longer).expect("add one byte");
        convert_file(FILE, &source, &output);
        assert_eq!(fs::read(&output_path).expect("read the file"), first);
        fs::remove_dir_all(&source).expect("remove the test folder");
        fs::remove_dir_all(&output).expect("remove the test folder");
    }
}
