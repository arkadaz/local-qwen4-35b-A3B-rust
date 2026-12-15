use local_llm::chat::real_prompt_ids;
use local_llm::cpu::check::{REAL_KEY_DIR, check, golden, top_match_and_mean_kl};
use local_llm::cpu::model::{Model, State, logits, run_layers, run_layers_fed};
use local_llm::gpu::model::{GpuModel, GpuState};
use local_llm::weights::WeightFile;

const ORIGINAL_DIR: &str = "/home/user/models/qwen4-original";
const OURS_DIR: &str = "/home/user/models/qwen4-ours";

trait Checkable {
    type State;
    fn start(&self) -> Self::State;
    fn step(&self, state: &mut Self::State, token: u32) -> Vec<f32>;
    fn step_fed(
        &self,
        state: &mut Self::State,
        token: u32,
        key_layers: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<f32>);
    fn drop_pages(&self) -> Result<(), String>;
}

impl Checkable for Model {
    type State = State;

    fn start(&self) -> State {
        State::new(self)
    }

    fn step(&self, state: &mut State, token: u32) -> Vec<f32> {
        let after_layers = run_layers(self, state, token);
        logits(self, after_layers.last().expect("the model has layers"))
    }

    fn step_fed(
        &self,
        state: &mut State,
        token: u32,
        key_layers: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        let after_layers = run_layers_fed(self, state, token, key_layers);
        let scores = logits(self, after_layers.last().expect("the model has layers"));
        (after_layers, scores)
    }

    fn drop_pages(&self) -> Result<(), String> {
        self.forget()
    }
}

impl Checkable for GpuModel {
    type State = GpuState;

    fn start(&self) -> GpuState {
        self.new_state()
    }

    fn step(&self, state: &mut GpuState, token: u32) -> Vec<f32> {
        self.feed(state, token);
        self.scores(state)
    }

    fn step_fed(
        &self,
        state: &mut GpuState,
        token: u32,
        key_layers: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        let after_layers = self.feed_fed(state, token, key_layers);
        let scores = self.scores(state);
        (after_layers, scores)
    }

    fn drop_pages(&self) -> Result<(), String> {
        self.forget()
    }
}

fn main() {
    let gpu = match std::env::args().nth(2).as_deref() {
        None => false,
        Some("gpu") => true,
        Some(_) => usage(),
    };
    match (std::env::args().nth(1).as_deref(), gpu) {
        (Some("original"), false) => check_original(Model::open),
        (Some("original"), true) => check_original(GpuModel::open),
        (Some("ours"), false) => check_ours(Model::open),
        (Some("ours"), true) => check_ours(GpuModel::open),
        _ => usage(),
    }
}

fn usage() -> ! {
    eprintln!("usage: check_model original|ours [gpu]");
    std::process::exit(1);
}

fn check_original<M: Checkable>(open: fn(&str) -> Result<M, String>) {
    let model = open(ORIGINAL_DIR).expect("open the original model");
    let prompts = real_prompt_ids();
    let mut layers = 0;
    for (prompt, ids) in prompts.iter().enumerate() {
        let prompt_number = prompt + 1;
        let key = key_file(prompt);
        let want_layers = key_layers(&key);
        let want_logits = golden(&key, "logits");
        layers = want_layers.len();
        let mut state = model.start();
        for (position, token) in ids.iter().enumerate() {
            let key_rows = key_row_per_layer(&want_layers, position, ids.len());
            let (after_layers, scores) = model.step_fed(&mut state, *token, &key_rows);
            check_layers(prompt_number, position, &want_layers, &after_layers);
            let width = scores.len();
            let want = row_at(&want_logits, position, width);
            let name = format!("prompt {prompt_number} position {position} logits");
            check(&name, want, &scores).expect("the scores match the key");
            model
                .drop_pages()
                .expect("drop the model's pages from memory");
        }
    }
    println!(
        "original: {} prompts, {layers} layers and the scores are within 0.1%",
        prompts.len()
    );
}

fn check_layers(
    prompt_number: usize,
    position: usize,
    want_layers: &[Vec<f32>],
    after_layers: &[Vec<f32>],
) {
    for (layer, got) in after_layers.iter().enumerate() {
        let width = got.len();
        let want = row_at(&want_layers[layer], position, width);
        let name = format!("prompt {prompt_number} position {position} layer {layer}");
        check(&name, want, got).expect("the layer matches the key");
    }
}

fn key_row_per_layer(
    want_layers: &[Vec<f32>],
    position: usize,
    positions_in_prompt: usize,
) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for layer in want_layers {
        let width = layer.len() / positions_in_prompt;
        rows.push(row_at(layer, position, width).to_vec());
    }
    rows
}

fn check_ours<M: Checkable>(open: fn(&str) -> Result<M, String>) {
    let model = open(OURS_DIR).expect("open our model");
    let prompts = real_prompt_ids();
    let mut want_scores = Vec::new();
    let mut got_scores = Vec::new();
    for (prompt, ids) in prompts.iter().enumerate() {
        let key = key_file(prompt);
        let want_logits = golden(&key, "logits");
        let mut state = model.start();
        for (position, token) in ids.iter().enumerate() {
            let scores = model.step(&mut state, *token);
            let width = scores.len();
            want_scores.push(row_at(&want_logits, position, width).to_vec());
            got_scores.push(scores);
            model
                .drop_pages()
                .expect("drop the model's pages from memory");
        }
    }
    let (matched, kl) = top_match_and_mean_kl(&want_scores, &got_scores);
    println!(
        "top token match: {:.1}% of {} positions",
        matched * 100.0,
        want_scores.len()
    );
    println!("mean KL: {kl:.4}");
}

fn key_file(prompt: usize) -> WeightFile {
    let path = format!("{REAL_KEY_DIR}/p{}.safetensors", prompt + 1);
    WeightFile::open(&path).expect("open the key file")
}

fn row_at(values: &[f32], position: usize, width: usize) -> &[f32] {
    &values[position * width..(position + 1) * width]
}

fn key_layers(key: &WeightFile) -> Vec<Vec<f32>> {
    let count = key
        .tensors
        .iter()
        .filter(|tensor| tensor.name.starts_with("layer"))
        .count();
    let mut layers = Vec::new();
    for layer in 0..count {
        layers.push(golden(key, &format!("layer{layer}")));
    }
    layers
}
