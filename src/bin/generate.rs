use local_llm::answer::{Finish, GpuEngine, Progress, answer, command_of, open_model};
use local_llm::chat::{Message, Role, chat_ids, load_tokenizers, too_long};
use local_llm::cpu::model::CONTEXT_LIMIT;
use std::io::{self, Write};
use std::time::Instant;
use tokenizers::Tokenizer;

fn prompt_of(words: &[String]) -> Option<String> {
    let prompt = words.join(" ");
    if prompt.trim().is_empty() {
        return None;
    }
    Some(prompt)
}

fn main() {
    let started = Instant::now();
    let words: Vec<String> = std::env::args().skip(1).collect();
    let line = match command_of(&words) {
        Ok(line) => line,
        Err(reason) => stop(&reason),
    };
    let prompt = match prompt_of(line.words) {
        Some(prompt) => prompt,
        None => stop("usage: generate [--draft N] <prompt>"),
    };
    let tokenizers = load_tokenizers();
    let messages = [Message {
        role: Role::User,
        parts: vec![prompt],
    }];
    let ids = chat_ids(&tokenizers.plain, &messages);
    match too_long("question", ids.len()) {
        Some(message) => {
            eprintln!("{message}");
            std::process::exit(1);
        }
        None => answer_on_gpu(&tokenizers.full, &ids, line.drafts, started),
    }
}

fn stop(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

fn answer_on_gpu(full: &Tokenizer, ids: &[u32], drafts: usize, started: Instant) {
    let model = open_model().expect("open our model");
    let mut engine = GpuEngine::with_drafts(&model, drafts);
    let mut out = io::stdout();
    let mut show = |progress: Progress| {
        match progress {
            Progress::Read { done, total } => {
                eprintln!(
                    "reading the question: {done} of {total} tokens, {:.3} s",
                    started.elapsed().as_secs_f64()
                );
            }
            Progress::Token { count } => {
                eprintln!(
                    "answer token {count} at {:.3} s",
                    started.elapsed().as_secs_f64()
                );
            }
            Progress::Piece(piece) => {
                out.write_all(piece.as_bytes()).expect("write the answer");
                out.flush().expect("flush the answer");
            }
        }
        true
    };
    let finished = answer(full, ids, None, &mut engine, &mut show)
        .expect("generate's closure never stops the run");
    println!();
    eprintln!(
        "drafts: {} of {} accepted",
        finished.accepted, finished.drafted
    );
    if finished.finish == Finish::Length {
        eprintln!("the context is full: {CONTEXT_LIMIT} tokens");
    }
}

#[cfg(test)]
mod tests {
    use super::prompt_of;

    #[test]
    fn no_words_or_only_blanks_give_no_question() {
        let rows: [(&[&str], Option<&str>); 5] = [
            (&[], None),
            (&[""], None),
            (&["  ", " "], None),
            (&["what", "is", "2+2"], Some("what is 2+2")),
            (&["  hi  "], Some("  hi  ")),
        ];
        for (words, want) in rows {
            let words: Vec<String> = words.iter().map(|word| word.to_string()).collect();
            assert_eq!(prompt_of(&words).as_deref(), want);
        }
    }
}
