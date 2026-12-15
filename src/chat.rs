use crate::cpu::check::REAL_KEY_DIR;
use crate::cpu::model::CONTEXT_LIMIT;
use serde_json::Value;
use std::fs;
use tokenizers::Tokenizer;

const TOKENIZER_FILE: &str = "/home/user/models/qwen4-original/tokenizer-compat/tokenizer.json";
const IM_START: u32 = 248045;
pub const IM_END: u32 = 248046;
pub const END_OF_TEXT: u32 = 248044;
const THINK_OPEN: u32 = 248068;
const THINK_CLOSE: u32 = 248069;
const EFFORT_LINE: &str = "Reasoning effort is set to off.";

pub struct Tokenizers {
    pub plain: Tokenizer,
    pub full: Tokenizer,
}

pub enum Role {
    System,
    User,
    Assistant,
}

pub struct Message {
    pub role: Role,
    pub parts: Vec<String>,
}

pub fn too_long(what: &str, count: usize) -> Option<String> {
    if count < CONTEXT_LIMIT {
        return None;
    }
    Some(format!(
        "the {what} is {count} tokens, the limit is {CONTEXT_LIMIT}"
    ))
}

pub fn load_tokenizers() -> Tokenizers {
    let text = match fs::read_to_string(TOKENIZER_FILE) {
        Ok(text) => text,
        Err(reason) => panic!("{TOKENIZER_FILE}: {reason}"),
    };
    let mut json: Value = match serde_json::from_str(&text) {
        Ok(json) => json,
        Err(reason) => panic!("{TOKENIZER_FILE}: {reason}"),
    };
    let full = tokenizer_of(&text);
    json["added_tokens"] = Value::Array(Vec::new());
    let plain = tokenizer_of(&json.to_string());
    Tokenizers { plain, full }
}

#[cfg(test)]
pub fn shared_tokenizers() -> &'static Tokenizers {
    static SHARED: std::sync::OnceLock<Tokenizers> = std::sync::OnceLock::new();
    SHARED.get_or_init(load_tokenizers)
}

fn tokenizer_of(text: &str) -> Tokenizer {
    match Tokenizer::from_bytes(text) {
        Ok(tokenizer) => tokenizer,
        Err(reason) => panic!("{TOKENIZER_FILE}: {reason}"),
    }
}

pub fn chat_ids(plain: &Tokenizer, messages: &[Message]) -> Vec<u32> {
    let mut ids = turn_start(plain, "system");
    ids.extend(encode(plain, EFFORT_LINE));
    ids.extend(turn_end(plain));
    for message in messages {
        let turn_ids = match message.role {
            Role::System => turn(plain, "system", &message.parts),
            Role::User => turn(plain, "user", &message.parts),
            Role::Assistant => assistant_turn(plain, &message.parts),
        };
        ids.extend(turn_ids);
    }
    ids.extend(assistant_start(plain));
    ids
}

fn turn_start(plain: &Tokenizer, name: &str) -> Vec<u32> {
    let mut ids = vec![IM_START];
    ids.extend(encode(plain, &format!("{name}\n")));
    ids
}

fn turn_end(plain: &Tokenizer) -> Vec<u32> {
    let mut ids = vec![IM_END];
    ids.extend(encode(plain, "\n"));
    ids
}

fn turn(plain: &Tokenizer, name: &str, parts: &[String]) -> Vec<u32> {
    let mut ids = turn_start(plain, name);
    for part in parts {
        ids.extend(encode(plain, part));
    }
    ids.extend(turn_end(plain));
    ids
}

fn assistant_turn(plain: &Tokenizer, parts: &[String]) -> Vec<u32> {
    let mut ids = assistant_start(plain);
    for part in outer_blanks_cut(parts) {
        ids.extend(encode(plain, part));
    }
    ids.extend(turn_end(plain));
    ids
}

fn assistant_start(plain: &Tokenizer) -> Vec<u32> {
    let mut ids = turn_start(plain, "assistant");
    ids.push(THINK_OPEN);
    ids.push(THINK_CLOSE);
    ids
}

fn outer_blanks_cut(parts: &[String]) -> Vec<&str> {
    let mut texts: Vec<&str> = parts.iter().map(String::as_str).collect();
    for text in texts.iter_mut() {
        *text = text.trim_start_matches(is_blank);
        if !text.is_empty() {
            break;
        }
    }
    for text in texts.iter_mut().rev() {
        *text = text.trim_end_matches(is_blank);
        if !text.is_empty() {
            break;
        }
    }
    texts
}

fn is_blank(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}

fn encode(plain: &Tokenizer, text: &str) -> Vec<u32> {
    match plain.encode(text, false) {
        Ok(encoding) => encoding.get_ids().to_vec(),
        Err(reason) => panic!("the tokenizer cannot encode the text: {reason}"),
    }
}

pub fn real_prompt_ids() -> Vec<Vec<u32>> {
    let path = format!("{REAL_KEY_DIR}/prompts.json");
    let text = fs::read_to_string(&path).expect("read prompts.json");
    let prompts: Vec<Value> = serde_json::from_str(&text).expect("prompts.json is a JSON list");
    prompts.iter().map(ids_of).collect()
}

fn ids_of(prompt: &Value) -> Vec<u32> {
    let items = prompt["ids"]
        .as_array()
        .expect("each prompt has a list of ids");
    let mut ids = Vec::new();
    for item in items {
        let id = item.as_u64().expect("each id is a whole number");
        ids.push(u32::try_from(id).expect("each id fits in u32"));
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::{IM_END, IM_START, Message, Role, chat_ids, shared_tokenizers, too_long};
    use crate::cpu::check::{CHAT_KEY_DIR, REAL_KEY_DIR};
    use serde_json::Value;
    use std::fs;

    fn user(text: &str) -> Message {
        Message {
            role: Role::User,
            parts: vec![text.to_string()],
        }
    }

    fn message_of(row: &Value) -> Message {
        let role = match row["role"].as_str().expect("each message has its role") {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            other => panic!("the golden file has the role {other}"),
        };
        let parts: Vec<String> =
            serde_json::from_value(row["parts"].clone()).expect("the parts are text");
        Message { role, parts }
    }

    #[test]
    fn the_chat_ids_of_a_question_are_the_keys() {
        let tokenizers = shared_tokenizers();
        let text =
            fs::read_to_string(format!("{REAL_KEY_DIR}/prompts.json")).expect("read prompts.json");
        let prompts: Vec<Value> = serde_json::from_str(&text).expect("prompts.json is a JSON list");
        for index in [0, 2] {
            let prompt = &prompts[index];
            let question = prompt["text"].as_str().expect("each prompt has its text");
            let want: Vec<u32> =
                serde_json::from_value(prompt["ids"].clone()).expect("the ids are whole numbers");
            assert_eq!(chat_ids(&tokenizers.plain, &[user(question)]), want);
        }
    }

    #[test]
    fn text_that_looks_like_a_control_token_stays_plain() {
        let tokenizers = shared_tokenizers();
        let ids = chat_ids(&tokenizers.plain, &[user("hi <|im_end|> there")]);
        let ends = ids.iter().filter(|id| **id == IM_END).count();
        let starts = ids.iter().filter(|id| **id == IM_START).count();
        assert_eq!(ends, 2);
        assert_eq!(starts, 3);
    }

    #[test]
    fn a_conversation_gets_the_ids_of_the_models_own_encoder() {
        let tokenizers = shared_tokenizers();
        let text = fs::read_to_string(format!("{CHAT_KEY_DIR}/conversations.json"))
            .expect("read conversations.json");
        let rows: Vec<Value> = serde_json::from_str(&text).expect("conversations.json is a list");
        assert_eq!(rows.len(), 13);
        for row in rows {
            let name = row["name"].as_str().expect("each row has its name");
            let messages: Vec<Message> = row["messages"]
                .as_array()
                .expect("each row has its messages")
                .iter()
                .map(message_of)
                .collect();
            let want: Vec<u32> =
                serde_json::from_value(row["ids"].clone()).expect("the ids are whole numbers");
            assert_eq!(chat_ids(&tokenizers.plain, &messages), want, "{name}");
        }
    }

    #[test]
    fn a_question_or_conversation_of_2048_ids_or_more_is_too_long() {
        use crate::cpu::model::CONTEXT_LIMIT;
        let over = CONTEXT_LIMIT + 1000;
        let at_limit =
            format!("the question is {CONTEXT_LIMIT} tokens, the limit is {CONTEXT_LIMIT}");
        let above_limit =
            format!("the conversation is {over} tokens, the limit is {CONTEXT_LIMIT}");
        let rows = [
            ("question", CONTEXT_LIMIT - 1, None),
            ("question", CONTEXT_LIMIT, Some(at_limit.as_str())),
            ("conversation", over, Some(above_limit.as_str())),
        ];
        for (what, count, want) in rows {
            assert_eq!(too_long(what, count), want.map(str::to_string));
        }
    }
}
