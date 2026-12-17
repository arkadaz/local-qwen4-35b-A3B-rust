use local_llm::answer::{Engine, GpuEngine, OURS_DIR, answer};
use local_llm::chat::{Message, Role, Tokenizers, chat_ids, load_tokenizers, real_prompt_ids};
use local_llm::gpu::expert_use::{ExpertUse, USE_FILE, placing_order, share_in_vram};
use local_llm::gpu::model::GpuModel;
use local_llm::gpu::{CHOSEN_EXPERTS, ROUND_WIDTH};

const MAX_TOKENS: usize = 256;
const WINDOW: usize = 2048;
const WINDOWS_PER_FILE: usize = 7;
const PROMPTS: [&str; 24] = [
    "Write a Python function that returns the n-th Fibonacci number, then explain how it works.",
    "What is 17 times 23? Show the steps.",
    "Explain how a transformer language model predicts the next word.",
    "Translate to English: ฉันชอบกินข้าวผัดกับไข่ดาว",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Give me three tips for sleeping better.",
    "What caused the fall of the Roman Empire?",
    "Write a SQL query that finds the five customers with the highest total orders.",
    "Summarize the plot of Romeo and Juliet in four sentences.",
    "Hi! How is your day going? Tell me something interesting.",
    "Solve for x: 3x + 7 = 25, then check the answer.",
    "Write a Rust function that reverses a string and explain each line.",
    "อธิบายว่าฝนตกได้อย่างไร ให้เด็กอายุ 10 ขวบเข้าใจ",
    "เขียนฟังก์ชัน Python ที่รับรายการตัวเลขแล้วคืนค่าเฉลี่ย พร้อมอธิบายทีละบรรทัด",
    "แปลเป็นภาษาอังกฤษ: วันนี้อากาศดีมาก เราไปเดินเล่นที่สวนกันไหม",
    "เล่านิทานสั้น ๆ เกี่ยวกับช้างตัวหนึ่งที่หลงทางในป่า",
    "คำนวณ 25% ของ 840 และอธิบายวิธีคิด",
    "แนะนำวิธีเก็บเงิน 5 ข้อสำหรับนักศึกษาที่มีรายได้น้อย",
    "ประเทศไทยมีกี่ภาค แต่ละภาคมีอะไรเด่น",
    "ช่วยเขียนอีเมลลาป่วยถึงหัวหน้างานอย่างสุภาพ",
    "อธิบายความแตกต่างระหว่าง CPU กับ GPU",
    "วันนี้เหนื่อยมากเลย ช่วยคุยเป็นเพื่อนหน่อย",
    "แต่งกลอนสั้น ๆ เกี่ยวกับฤดูฝน",
    "สูตรผัดกะเพราหมูสับทำอย่างไร",
];

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    let tokenizers = load_tokenizers();
    let model = GpuModel::open(OURS_DIR).expect("open our model");
    let mut profile = record_prompts(&model, &tokenizers);
    for file in &files {
        profile.add(&record_file(&model, &tokenizers, file));
    }
    let path = format!("{OURS_DIR}/{USE_FILE}");
    std::fs::write(&path, profile.text()).expect("write the use file");
    let first_layer: u32 = profile.layers[0].iter().sum();
    let tokens = first_layer as usize / CHOSEN_EXPERTS;
    println!(
        "recorded {} prompts and {} files, {tokens} tokens, wrote {path}",
        PROMPTS.len(),
        files.len()
    );
    report_held_out(&model, &profile);
}

fn empty_use(model: &GpuModel) -> ExpertUse {
    GpuEngine::new(model).expert_use()
}

fn record_prompts(model: &GpuModel, tokenizers: &Tokenizers) -> ExpertUse {
    let mut profile = empty_use(model);
    for text in PROMPTS {
        let messages = [Message {
            role: Role::User,
            parts: vec![text.to_string()],
        }];
        let ids = chat_ids(&tokenizers.plain, &messages);
        let mut engine = GpuEngine::new(model);
        answer(
            &tokenizers.full,
            &ids,
            Some(MAX_TOKENS),
            &mut engine,
            &mut |_| true,
        )
        .expect("the closure never stops the run");
        profile.add(&engine.expert_use());
    }
    profile
}

fn record_file(model: &GpuModel, tokenizers: &Tokenizers, path: &str) -> ExpertUse {
    let text = std::fs::read_to_string(path).expect("read the text file");
    let encoding = tokenizers
        .plain
        .encode(text, false)
        .expect("tokenize the text file");
    let ids = encoding.get_ids();
    let step = (ids.len() / WINDOWS_PER_FILE).max(WINDOW);
    let mut profile = empty_use(model);
    for part in ids.chunks(step).take(WINDOWS_PER_FILE) {
        let mut engine = GpuEngine::new(model);
        for round in part[..part.len().min(WINDOW)].chunks(ROUND_WIDTH) {
            engine.feed_round(round);
        }
        profile.add(&engine.expert_use());
    }
    profile
}

fn held_out_uses(model: &GpuModel) -> Vec<ExpertUse> {
    let mut uses = Vec::new();
    for ids in real_prompt_ids() {
        let mut engine = GpuEngine::new(model);
        for id in ids {
            engine.feed(id);
        }
        uses.push(engine.expert_use());
    }
    uses
}

fn report_held_out(model: &GpuModel, profile: &ExpertUse) {
    let experts_in_layer: Vec<usize> = profile.layers.iter().map(Vec::len).collect();
    let vram_experts = model.placement().vram_experts();
    let by_file = placing_order(Some(profile), &experts_in_layer)
        .expect("the use file has the model's shape");
    let by_layer = placing_order(None, &experts_in_layer).expect("no file has no shape to refuse");
    let uses = held_out_uses(model);
    let mut held_out = empty_use(model);
    for prompt_use in &uses {
        held_out.add(prompt_use);
    }
    let picks: u32 = held_out.layers.iter().flatten().sum();
    println!(
        "held-out: {:.1}% of {picks} picks in VRAM with {vram_experts} experts by use, {:.1}% by layer",
        100.0 * share_in_vram(&by_file, vram_experts, &held_out),
        100.0 * share_in_vram(&by_layer, vram_experts, &held_out),
    );
    for (index, prompt_use) in uses.iter().enumerate() {
        let own_order = placing_order(Some(prompt_use), &experts_in_layer)
            .expect("each prompt has the model's shape");
        println!(
            "prompt {}: {:.1}% by the file, {:.1}% by its own counts",
            index + 1,
            100.0 * share_in_vram(&by_file, vram_experts, prompt_use),
            100.0 * share_in_vram(&own_order, vram_experts, prompt_use),
        );
    }
}
