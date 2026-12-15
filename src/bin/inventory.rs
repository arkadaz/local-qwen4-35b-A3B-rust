use local_llm::weights::{Tensor, WeightFile};
use serde_json::Value;
use std::fs;

const MODEL_DIR: &str = "/home/user/models/qwen4-original";
const WEIGHT_FILES: usize = 33;
const LAYERS: usize = 40;
const OUTSIDE_ROW: usize = LAYERS;
const LAYER_PREFIX: &str = "model.language_model.layers.";
const NVFP4_BITS_PER_NUMBER: f64 = 4.5;
const BYTES_PER_GB: f64 = 1e9;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    NgramTable,
    NgramParts,
    Mtp,
    Vision,
    Experts,
    SharedAndRouter,
    DeltaNet,
    Attention,
    HyperConnections,
    Embeddings,
}

const GROUPS: [Group; 10] = [
    Group::NgramTable,
    Group::NgramParts,
    Group::Mtp,
    Group::Vision,
    Group::Experts,
    Group::SharedAndRouter,
    Group::DeltaNet,
    Group::Attention,
    Group::HyperConnections,
    Group::Embeddings,
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    Mixer,
    Experts,
    Other,
}

#[derive(Default)]
struct Totals {
    tensors: usize,
    numbers: u64,
    bytes: u64,
}

impl Totals {
    fn add_tensor(&mut self, numbers: u64, bytes: u64) {
        self.tensors += 1;
        self.numbers += numbers;
        self.bytes += bytes;
    }
}

#[derive(Clone, Default)]
struct LayerBytes {
    mixer: u64,
    experts: u64,
    other: u64,
}

impl LayerBytes {
    fn total(&self) -> u64 {
        self.mixer + self.experts + self.other
    }
}

struct Inventory {
    groups: [(Group, Totals); 10],
    total: Totals,
    layers: Vec<LayerBytes>,
}

impl Inventory {
    fn add(&mut self, path: &str, tensor: &Tensor) {
        let group = match group_of(&tensor.name) {
            Some(group) => group,
            None => panic!("{path}: tensor {} is in no group", tensor.name),
        };
        let numbers = tensor.numbers() as u64;
        let bytes = (tensor.end - tensor.start) as u64;
        for (known, totals) in &mut self.groups {
            if *known == group {
                totals.add_tensor(numbers, bytes);
            }
        }
        self.total.add_tensor(numbers, bytes);
        let row = match layer_of(&tensor.name) {
            Some(layer) => layer,
            None => OUTSIDE_ROW,
        };
        match part_of(&tensor.name) {
            Part::Mixer => self.layers[row].mixer += bytes,
            Part::Experts => self.layers[row].experts += bytes,
            Part::Other => self.layers[row].other += bytes,
        }
    }
}

fn read_headers() -> Inventory {
    let mut inventory = Inventory {
        groups: GROUPS.map(|group| (group, Totals::default())),
        total: Totals::default(),
        layers: vec![LayerBytes::default(); OUTSIDE_ROW + 1],
    };
    for index in 1..=WEIGHT_FILES {
        let path = format!("{MODEL_DIR}/headers/model-{index:05}-of-{WEIGHT_FILES:05}.safetensors");
        let file = WeightFile::open(&path).expect("open a header file");
        for tensor in &file.tensors {
            inventory.add(&path, tensor);
        }
    }
    inventory
}

fn main() {
    let inventory = read_headers();
    print_groups(&inventory);
    println!();
    print_layers(&inventory);
    println!();
    let (index_tensors, index_bytes) = read_index();
    match check_against_index(&inventory.total, index_tensors, index_bytes) {
        Ok(verdict) => println!("{verdict}"),
        Err(verdict) => {
            println!("{verdict}");
            std::process::exit(1);
        }
    }
}

fn read_index() -> (usize, u64) {
    let index_path = format!("{MODEL_DIR}/model.safetensors.index.json");
    let index_text = match fs::read_to_string(&index_path) {
        Ok(text) => text,
        Err(error) => panic!("{index_path}: {error}"),
    };
    let index: Value = match serde_json::from_str(&index_text) {
        Ok(index) => index,
        Err(error) => panic!("{index_path}: {error}"),
    };
    let index_tensors = match index["weight_map"].as_object() {
        Some(map) => map.len(),
        None => panic!("{index_path}: weight_map is not an object"),
    };
    let index_bytes = match index["metadata"]["total_size"].as_f64() {
        Some(size) => size as u64,
        None => panic!("{index_path}: metadata.total_size is not a number"),
    };
    (index_tensors, index_bytes)
}

fn print_groups(inventory: &Inventory) {
    println!(
        "{:<12} {:>7} {:>12} {:>14} {:>7} {:>9}",
        "group", "tensors", "numbers", "bytes", "GB", "NVFP4 GB"
    );
    for (group, totals) in &inventory.groups {
        print_group(label(*group), totals);
    }
    print_group("total", &inventory.total);
}

fn print_group(name: &str, totals: &Totals) {
    println!(
        "{name:<12} {:>7} {:>12} {:>14} {:>7.2} {:>9.2}",
        totals.tensors,
        totals.numbers,
        totals.bytes,
        gigabytes(totals.bytes),
        nvfp4_gigabytes(totals.numbers)
    );
}

fn print_layers(inventory: &Inventory) {
    println!(
        "{:<8} {:>9} {:>10} {:>9} {:>9}",
        "layer", "mixer GB", "experts GB", "other GB", "total GB"
    );
    let mut sum = LayerBytes::default();
    for row in &inventory.layers {
        sum.mixer += row.mixer;
        sum.experts += row.experts;
        sum.other += row.other;
    }
    for (layer, row) in inventory.layers[..LAYERS].iter().enumerate() {
        print_layer(&layer.to_string(), row);
    }
    print_layer("outside", &inventory.layers[OUTSIDE_ROW]);
    print_layer("total", &sum);
}

fn print_layer(name: &str, row: &LayerBytes) {
    println!(
        "{name:<8} {:>9.3} {:>10.3} {:>9.3} {:>9.3}",
        gigabytes(row.mixer),
        gigabytes(row.experts),
        gigabytes(row.other),
        gigabytes(row.total())
    );
}

fn label(group: Group) -> &'static str {
    match group {
        Group::NgramTable => "n-gram table",
        Group::NgramParts => "n-gram parts",
        Group::Mtp => "MTP",
        Group::Vision => "vision",
        Group::Experts => "experts",
        Group::SharedAndRouter => "shared+router",
        Group::DeltaNet => "DeltaNet",
        Group::Attention => "attention",
        Group::HyperConnections => "hyper-conn",
        Group::Embeddings => "embeddings",
    }
}

fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / BYTES_PER_GB
}

fn nvfp4_gigabytes(numbers: u64) -> f64 {
    numbers as f64 * NVFP4_BITS_PER_NUMBER / 8.0 / BYTES_PER_GB
}

fn group_of(name: &str) -> Option<Group> {
    if name.contains(".ple.") && name.contains("ngram_embedding.") {
        return Some(Group::NgramTable);
    }
    if name.contains(".ple.") {
        return Some(Group::NgramParts);
    }
    if name.contains("mtp.") {
        return Some(Group::Mtp);
    }
    if name.contains("model.visual.") {
        return Some(Group::Vision);
    }
    if name.contains(".mlp.experts.") {
        return Some(Group::Experts);
    }
    if name.contains(".mlp.gate.") || name.contains(".mlp.shared_expert") {
        return Some(Group::SharedAndRouter);
    }
    if name.contains(".linear_attn.") {
        return Some(Group::DeltaNet);
    }
    if name.contains(".self_attn.") {
        return Some(Group::Attention);
    }
    if name.contains("hyper_connection") {
        return Some(Group::HyperConnections);
    }
    if name.contains("embed_tokens") || name.contains("lm_head") {
        return Some(Group::Embeddings);
    }
    None
}

fn layer_of(name: &str) -> Option<usize> {
    let rest = match name.strip_prefix(LAYER_PREFIX) {
        Some(rest) => rest,
        _ => return None,
    };
    let (number, _) = match rest.split_once('.') {
        Some(parts) => parts,
        _ => return None,
    };
    let layer = match number.parse() {
        Ok(layer) => layer,
        Err(_) => return None,
    };
    Some(layer)
}

fn part_of(name: &str) -> Part {
    if name.contains(".linear_attn.") || name.contains(".self_attn.") {
        return Part::Mixer;
    }
    if name.contains(".mlp.experts.") {
        return Part::Experts;
    }
    Part::Other
}

fn check_against_index(
    found: &Totals,
    index_tensors: usize,
    index_bytes: u64,
) -> Result<String, String> {
    if found.tensors == index_tensors && found.bytes == index_bytes {
        return Ok(format!(
            "matches the index: {} tensors, {} bytes",
            found.tensors, found.bytes
        ));
    }
    Err(format!(
        "does not match the index: the headers have {} tensors and {} bytes, the index has {index_tensors} and {index_bytes}",
        found.tensors, found.bytes
    ))
}

#[cfg(test)]
mod tests {
    use super::{Group, Part, Totals, check_against_index, group_of, layer_of, part_of};

    #[test]
    fn group_of_takes_the_first_rule_that_matches() {
        let rows = [
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                Some(Group::NgramTable),
            ),
            (
                "model.language_model.layers.1.ple.key_proj.weight",
                Some(Group::NgramParts),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                Some(Group::NgramParts),
            ),
            ("mtp.layers.0.mlp.experts.gate_up_proj", Some(Group::Mtp)),
            ("mtp.layers.0.self_attn.q_proj.weight", Some(Group::Mtp)),
            (
                "model.visual.blocks.0.mlp.linear_fc1.weight",
                Some(Group::Vision),
            ),
            (
                "model.language_model.layers.5.mlp.experts.down_proj",
                Some(Group::Experts),
            ),
            (
                "model.language_model.layers.5.mlp.gate.weight",
                Some(Group::SharedAndRouter),
            ),
            (
                "model.language_model.layers.5.mlp.shared_expert_gate.weight",
                Some(Group::SharedAndRouter),
            ),
            (
                "model.language_model.layers.5.linear_attn.in_proj_a.weight",
                Some(Group::DeltaNet),
            ),
            (
                "model.language_model.layers.3.self_attn.q_proj.weight",
                Some(Group::Attention),
            ),
            (
                "model.language_model.layers.5.attn_hyper_connection.hc_norm.weight",
                Some(Group::HyperConnections),
            ),
            (
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
                Some(Group::HyperConnections),
            ),
            (
                "model.language_model.embed_tokens.weight",
                Some(Group::Embeddings),
            ),
            ("lm_head.weight", Some(Group::Embeddings)),
            ("model.norm.weight", None),
        ];
        for (name, want) in rows {
            assert_eq!(group_of(name), want, "{name}");
        }
    }

    #[test]
    fn layer_and_part_come_from_the_name() {
        let rows = [
            (
                "model.language_model.layers.3.self_attn.q_proj.weight",
                (Some(3), Part::Mixer),
            ),
            (
                "model.language_model.layers.7.linear_attn.A_log",
                (Some(7), Part::Mixer),
            ),
            (
                "model.language_model.layers.12.mlp.experts.down_proj",
                (Some(12), Part::Experts),
            ),
            (
                "model.language_model.layers.39.mlp.gate.weight",
                (Some(39), Part::Other),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                (Some(1), Part::Other),
            ),
            (
                "model.language_model.embed_tokens.weight",
                (None, Part::Other),
            ),
            (
                "mtp.layers.0.mlp.experts.gate_up_proj",
                (None, Part::Experts),
            ),
        ];
        for (name, (layer, part)) in rows {
            assert_eq!((layer_of(name), part_of(name)), (layer, part), "{name}");
        }
    }

    #[test]
    fn check_against_index_refuses_other_totals() {
        let rows: [(usize, u64, Result<String, String>); 3] = [
            (
                1466,
                113646523896,
                Ok("matches the index: 1466 tensors, 113646523896 bytes".to_string()),
            ),
            (
                1465,
                113646523896,
                Err("does not match the index: the headers have 1465 tensors and 113646523896 bytes, the index has 1466 and 113646523896".to_string()),
            ),
            (
                1466,
                113646523895,
                Err("does not match the index: the headers have 1466 tensors and 113646523895 bytes, the index has 1466 and 113646523896".to_string()),
            ),
        ];
        for (tensors, bytes, want) in rows {
            let found = Totals {
                tensors,
                numbers: 0,
                bytes,
            };
            assert_eq!(check_against_index(&found, 1466, 113646523896), want);
        }
    }
}
