use crate::chat::{END_OF_TEXT, IM_END};
use crate::cpu::check::top_index;
use crate::cpu::model::CONTEXT_LIMIT;
use crate::gpu::expert_use::ExpertUse;
use crate::gpu::model::{GpuModel, GpuState};
use crate::gpu::{PickHomes, ROUND_WIDTH};
use std::path::Path;
use tokenizers::Tokenizer;

pub const OURS_DIR: &str = "/home/user/models/qwen4-ours";
pub const DFLASH_DIR: &str = "/home/user/models/qwen4-dflash2";

pub fn open_model() -> Result<GpuModel, String> {
    let dflash = match Path::new(DFLASH_DIR).join("model.safetensors").exists() {
        true => Some(DFLASH_DIR),
        false => None,
    };
    GpuModel::open_with_dflash(OURS_DIR, None, dflash)
}

pub const MOST_DRAFTS: usize = ROUND_WIDTH - 1;

pub struct CommandLine<'a> {
    pub drafts: usize,
    pub words: &'a [String],
}

fn drafts_of(text: &str) -> Result<usize, String> {
    let refused = format!("--draft must be a whole number from 0 to {MOST_DRAFTS}, got {text:?}");
    match text.parse::<usize>() {
        Ok(drafts) if drafts <= MOST_DRAFTS => Ok(drafts),
        _ => Err(refused),
    }
}

pub fn command_of(words: &[String]) -> Result<CommandLine<'_>, String> {
    match words.first() {
        Some(first) if first == "--draft" => {
            let text = match words.get(1) {
                Some(text) => text.as_str(),
                None => "",
            };
            match drafts_of(text) {
                Ok(drafts) => Ok(CommandLine {
                    drafts,
                    words: &words[2..],
                }),
                Err(reason) => Err(reason),
            }
        }
        _ => Ok(CommandLine {
            drafts: MOST_DRAFTS,
            words,
        }),
    }
}

const STOP_IDS: [u32; 2] = [IM_END, END_OF_TEXT];
const REPLACEMENT: char = '\u{FFFD}';

pub trait Engine {
    fn feed(&mut self, id: u32);
    fn feed_round(&mut self, ids: &[u32]);
    fn scores(&mut self) -> Vec<f32>;
    fn draft_width(&self) -> usize;
    fn draft(&mut self, id: u32) -> Vec<u32>;
    fn check(&mut self, ids: &[u32]) -> Vec<Vec<f32>>;
    fn keep(&mut self, count: usize);
}

pub struct GpuEngine<'a> {
    model: &'a GpuModel,
    state: GpuState,
    drafts: usize,
}

impl<'a> GpuEngine<'a> {
    pub fn new(model: &'a GpuModel) -> GpuEngine<'a> {
        GpuEngine::with_drafts(model, MOST_DRAFTS)
    }

    pub fn with_drafts(model: &'a GpuModel, drafts: usize) -> GpuEngine<'a> {
        GpuEngine {
            model,
            state: model.new_state(),
            drafts,
        }
    }

    pub fn expert_use(&self) -> ExpertUse {
        self.model.expert_use(&self.state)
    }

    pub fn pick_homes(&self) -> PickHomes {
        self.model.pick_homes(&self.state)
    }

    pub fn attention_read_bytes(&self) -> u64 {
        self.model.attention_read_bytes(&self.state)
    }
}

impl Engine for GpuEngine<'_> {
    fn feed(&mut self, id: u32) {
        self.model.feed(&mut self.state, id);
    }

    fn feed_round(&mut self, ids: &[u32]) {
        self.model.feed_round(&mut self.state, ids);
    }

    fn scores(&mut self) -> Vec<f32> {
        self.model.scores(&mut self.state)
    }

    fn draft_width(&self) -> usize {
        match self.drafts {
            0 => 0,
            _ => self.model.draft_width(),
        }
    }

    fn draft(&mut self, id: u32) -> Vec<u32> {
        let mut guesses = match self.model.has_dflash() {
            true => self.model.draft_block(&mut self.state, id),
            false => vec![self.model.draft(&mut self.state, id)],
        };
        guesses.truncate(self.drafts);
        guesses
    }

    fn check(&mut self, ids: &[u32]) -> Vec<Vec<f32>> {
        self.model.check(&mut self.state, ids)
    }

    fn keep(&mut self, count: usize) {
        self.model.keep(&mut self.state, count);
    }
}

#[derive(Debug, PartialEq)]
pub enum Finish {
    Stop,
    Length,
}

#[derive(Debug, PartialEq)]
pub struct Answer {
    pub finish: Finish,
    pub new_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
}

pub enum Progress<'a> {
    Read { done: usize, total: usize },
    Token { count: usize },
    Piece(&'a str),
}

enum Step {
    Go,
    Done(Finish),
    Refused,
}

struct Run {
    chosen: usize,
    held: Vec<u32>,
    printed: usize,
    max_tokens: Option<usize>,
}

impl Run {
    fn choose(
        &mut self,
        full: &Tokenizer,
        on: &mut dyn FnMut(Progress) -> bool,
        token: u32,
        fed: usize,
    ) -> Step {
        if STOP_IDS.contains(&token) {
            return Step::Done(Finish::Stop);
        }
        self.chosen += 1;
        self.held.push(token);
        if !on(Progress::Token { count: self.chosen }) {
            return Step::Refused;
        }
        let decoded = decode(full, &self.held);
        let piece = printable_text(&decoded, self.printed);
        if !send_piece(on, piece) {
            return Step::Refused;
        }
        self.printed += piece.len();
        if !decoded.ends_with(REPLACEMENT) {
            self.held.clear();
            self.printed = 0;
        }
        if self.max_tokens == Some(self.chosen) || fed == CONTEXT_LIMIT {
            return Step::Done(Finish::Length);
        }
        Step::Go
    }

    fn choose_drafts(
        &mut self,
        full: &Tokenizer,
        on: &mut dyn FnMut(Progress) -> bool,
        drafts: &[u32],
        fed: usize,
    ) -> Step {
        for (index, draft) in drafts.iter().enumerate() {
            match self.choose(full, on, *draft, fed + 1 + index) {
                Step::Go => {}
                Step::Done(finish) => return Step::Done(finish),
                Step::Refused => return Step::Refused,
            }
        }
        Step::Go
    }
}

pub fn answer(
    full: &Tokenizer,
    ids: &[u32],
    max_tokens: Option<usize>,
    engine: &mut impl Engine,
    on: &mut dyn FnMut(Progress) -> bool,
) -> Option<Answer> {
    let mut done = 0;
    for round in ids.chunks(ROUND_WIDTH) {
        engine.feed_round(round);
        done += round.len();
        if !on(Progress::Read {
            done,
            total: ids.len(),
        }) {
            return None;
        }
    }
    let mut scores = engine.scores();
    let mut fed = ids.len();
    let mut run = Run {
        chosen: 0,
        held: Vec::new(),
        printed: 0,
        max_tokens,
    };
    let mut drafted = 0;
    let mut accepted = 0;
    let finish = loop {
        let token = argmax(&scores);
        match run.choose(full, on, token, fed) {
            Step::Go => {}
            Step::Done(finish) => break finish,
            Step::Refused => return None,
        }
        let width = engine.draft_width();
        if width == 0 || fed + 1 + width > CONTEXT_LIMIT {
            engine.feed(token);
            scores = engine.scores();
            fed += 1;
            continue;
        }
        let drafts = engine.draft(token);
        let mut checked = vec![token];
        checked.extend_from_slice(&drafts);
        let mut rows = engine.check(&checked);
        drafted += drafts.len();
        let kept = leading_matches(&drafts, &rows);
        engine.keep(kept + 1);
        accepted += kept;
        match run.choose_drafts(full, on, &drafts[..kept], fed) {
            Step::Go => {}
            Step::Done(finish) => break finish,
            Step::Refused => return None,
        }
        fed += kept + 1;
        scores = rows.remove(kept);
    };
    let decoded = decode(full, &run.held);
    if !send_piece(on, &decoded[run.printed..]) {
        return None;
    }
    Some(Answer {
        finish,
        new_tokens: run.chosen,
        drafted,
        accepted,
    })
}

fn send_piece(on: &mut dyn FnMut(Progress) -> bool, piece: &str) -> bool {
    piece.is_empty() || on(Progress::Piece(piece))
}

fn leading_matches(drafts: &[u32], rows: &[Vec<f32>]) -> usize {
    let mut matches = 0;
    for (draft, row) in drafts.iter().zip(rows) {
        if argmax(row) != *draft {
            break;
        }
        matches += 1;
    }
    matches
}

fn argmax(scores: &[f32]) -> u32 {
    u32::try_from(top_index(scores)).expect("a token index fits in u32")
}

fn printable_text(decoded: &str, printed: usize) -> &str {
    let visible = decoded.trim_end_matches(REPLACEMENT);
    &visible[printed..]
}

fn decode(full: &Tokenizer, ids: &[u32]) -> String {
    match full.decode(ids, true) {
        Ok(text) => text,
        Err(reason) => panic!("the tokenizer cannot decode the answer: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{Answer, Engine, Finish, Progress, answer, argmax, command_of, printable_text};
    use crate::chat::{END_OF_TEXT, IM_END, shared_tokenizers};
    use crate::cpu::model::CONTEXT_LIMIT;
    use tokenizers::Tokenizer;

    const QUESTION_ID: u32 = 1;

    #[derive(Default)]
    struct Replies {
        width: usize,
        replies: Vec<u32>,
        guesses: Vec<Vec<u32>>,
        rows: Vec<Vec<u32>>,
        rounds: Vec<Vec<u32>>,
        fed: Vec<u32>,
        calls: Vec<String>,
    }

    impl Engine for Replies {
        fn feed(&mut self, id: u32) {
            self.fed.push(id);
        }

        fn feed_round(&mut self, ids: &[u32]) {
            self.rounds.push(ids.to_vec());
        }

        fn scores(&mut self) -> Vec<f32> {
            let reply = self.replies.remove(0);
            one_hot(reply)
        }

        fn draft_width(&self) -> usize {
            self.width
        }

        fn draft(&mut self, id: u32) -> Vec<u32> {
            self.calls.push(format!("draft {id}"));
            self.guesses.remove(0)
        }

        fn check(&mut self, ids: &[u32]) -> Vec<Vec<f32>> {
            self.calls.push(format!("check {ids:?}"));
            self.rows.remove(0).into_iter().map(one_hot).collect()
        }

        fn keep(&mut self, count: usize) {
            self.calls.push(format!("keep {count}"));
        }
    }

    fn one_hot(reply: u32) -> Vec<f32> {
        let mut scores = vec![0.0; reply as usize + 1];
        scores[reply as usize] = 1.0;
        scores
    }

    struct Case {
        max_tokens: Option<usize>,
        replies: Vec<u32>,
        text: &'static str,
        finish: Finish,
        new_tokens: usize,
        fed: Vec<u32>,
    }

    fn answered(
        full: &Tokenizer,
        mut engine: Replies,
        max_tokens: Option<usize>,
    ) -> (String, Option<Answer>, Replies) {
        let mut text = String::new();
        let mut on = |progress: Progress| {
            match progress {
                Progress::Read { .. } => {}
                Progress::Token { .. } => {}
                Progress::Piece(piece) => text.push_str(piece),
            }
            true
        };
        let finished = answer(full, &[QUESTION_ID], max_tokens, &mut engine, &mut on);
        (text, finished, engine)
    }

    fn token_id(full: &Tokenizer, text: &str) -> u32 {
        full.token_to_id(text)
            .expect("the vocabulary has the token")
    }

    #[test]
    fn argmax_takes_the_first_highest_score() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0, 5.0, 1.0]), 0);
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1);
        assert_eq!(argmax(&[7.0]), 0);
    }

    #[test]
    fn printable_text_holds_back_half_a_character() {
        assert_eq!(printable_text("Paris", 0), "Paris");
        assert_eq!(printable_text("Paris", 3), "is");
        assert_eq!(printable_text("Paris", 5), "");
        assert_eq!(printable_text("ฬ\u{FFFD}", 0), "ฬ");
        assert_eq!(printable_text("ฬ\u{FFFD}", 3), "");
    }

    #[test]
    fn a_character_split_over_three_tokens_is_sent_once_whole() {
        let tokenizers = shared_tokenizers();
        let engine = Replies {
            replies: vec![
                token_id(&tokenizers.full, "à"),
                token_id(&tokenizers.full, "¸"),
                token_id(&tokenizers.full, "¿"),
                IM_END,
            ],
            ..Default::default()
        };
        let (text, finished, _) = answered(&tokenizers.full, engine, None);
        assert_eq!(text, "฿");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 3,
                drafted: 0,
                accepted: 0,
            })
        );
    }

    #[test]
    fn a_chosen_token_is_fed_back_and_an_end_token_stops_the_run() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        for stop in [IM_END, END_OF_TEXT] {
            let engine = Replies {
                replies: vec![a, stop],
                ..Default::default()
            };
            let (text, finished, engine) = answered(&tokenizers.full, engine, None);
            assert_eq!(text, "a");
            assert_eq!(
                finished,
                Some(Answer {
                    finish: Finish::Stop,
                    new_tokens: 1,
                    drafted: 0,
                    accepted: 0,
                })
            );
            assert_eq!(engine.fed, [a]);
        }
    }

    #[test]
    fn a_run_stops_at_the_context_limit_after_printing_the_token_chosen_there() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let engine = Replies {
            replies: vec![a; CONTEXT_LIMIT],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, None);
        assert_eq!(engine.fed.len(), CONTEXT_LIMIT - 1);
        assert_eq!(text, "a".repeat(CONTEXT_LIMIT));
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: CONTEXT_LIMIT,
                drafted: 0,
                accepted: 0,
            })
        );
    }

    #[test]
    fn an_empty_piece_is_not_sent() {
        let tokenizers = shared_tokenizers();
        let first_byte = token_id(&tokenizers.full, "à");
        let mut engine = Replies {
            replies: vec![first_byte, IM_END],
            ..Default::default()
        };
        let mut pieces = Vec::new();
        let mut on = |progress: Progress| {
            match progress {
                Progress::Read { .. } => {}
                Progress::Token { .. } => {}
                Progress::Piece(piece) => pieces.push(piece.to_string()),
            }
            true
        };
        answer(&tokenizers.full, &[QUESTION_ID], None, &mut engine, &mut on);
        assert_eq!(pieces, ["\u{FFFD}"]);
    }

    #[test]
    fn max_tokens_ends_the_run_with_length_and_the_last_token_is_not_fed() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let cases = [
            Case {
                max_tokens: Some(1),
                replies: vec![a, IM_END],
                text: "a",
                finish: Finish::Length,
                new_tokens: 1,
                fed: Vec::new(),
            },
            Case {
                max_tokens: Some(2),
                replies: vec![IM_END],
                text: "",
                finish: Finish::Stop,
                new_tokens: 0,
                fed: Vec::new(),
            },
            Case {
                max_tokens: Some(5),
                replies: vec![a, IM_END],
                text: "a",
                finish: Finish::Stop,
                new_tokens: 1,
                fed: vec![a],
            },
            Case {
                max_tokens: Some(2),
                replies: vec![a, b, IM_END],
                text: "ab",
                finish: Finish::Length,
                new_tokens: 2,
                fed: vec![a],
            },
        ];
        for case in cases {
            let engine = Replies {
                replies: case.replies,
                ..Default::default()
            };
            let (text, finished, engine) = answered(&tokenizers.full, engine, case.max_tokens);
            assert_eq!(text, case.text);
            assert_eq!(
                finished,
                Some(Answer {
                    finish: case.finish,
                    new_tokens: case.new_tokens,
                    drafted: 0,
                    accepted: 0,
                })
            );
            assert_eq!(engine.fed, case.fed);
        }
    }

    #[test]
    fn a_false_from_on_stops_the_run_at_once_with_no_answer() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");

        let mut engine = Replies {
            replies: vec![a, IM_END],
            ..Default::default()
        };
        let mut refuse_read = |progress: Progress| match progress {
            Progress::Read { .. } => false,
            Progress::Token { .. } => true,
            Progress::Piece(_) => true,
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID, QUESTION_ID],
            None,
            &mut engine,
            &mut refuse_read,
        );
        assert_eq!(finished, None);
        assert_eq!(engine.rounds, [[QUESTION_ID, QUESTION_ID]]);
        assert!(engine.fed.is_empty());

        let mut engine = Replies {
            replies: vec![a, b, IM_END],
            ..Default::default()
        };
        let mut refuse_piece = |progress: Progress| match progress {
            Progress::Read { .. } => true,
            Progress::Token { .. } => true,
            Progress::Piece(_) => false,
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID],
            None,
            &mut engine,
            &mut refuse_piece,
        );
        assert_eq!(finished, None);
        assert_eq!(engine.rounds, [[QUESTION_ID]]);
        assert!(engine.fed.is_empty());
    }

    struct ReadCase {
        ids: usize,
        rounds: Vec<usize>,
        reads: Vec<(usize, usize)>,
    }

    #[test]
    fn read_reports_each_round_fed_out_of_the_total() {
        let tokenizers = shared_tokenizers();
        let cases = [
            ReadCase {
                ids: 0,
                rounds: Vec::new(),
                reads: Vec::new(),
            },
            ReadCase {
                ids: 1,
                rounds: vec![1],
                reads: vec![(1, 1)],
            },
            ReadCase {
                ids: 8,
                rounds: vec![8],
                reads: vec![(8, 8)],
            },
            ReadCase {
                ids: 9,
                rounds: vec![8, 1],
                reads: vec![(8, 9), (9, 9)],
            },
            ReadCase {
                ids: 35,
                rounds: vec![8, 8, 8, 8, 3],
                reads: vec![(8, 35), (16, 35), (24, 35), (32, 35), (35, 35)],
            },
        ];
        for case in cases {
            let mut engine = Replies {
                replies: vec![IM_END],
                ..Default::default()
            };
            let mut reads = Vec::new();
            let mut on = |progress: Progress| {
                match progress {
                    Progress::Read { done, total } => reads.push((done, total)),
                    Progress::Token { .. } => {}
                    Progress::Piece(_) => {}
                }
                true
            };
            answer(
                &tokenizers.full,
                &vec![QUESTION_ID; case.ids],
                None,
                &mut engine,
                &mut on,
            );
            let round_sizes: Vec<usize> = engine.rounds.iter().map(Vec::len).collect();
            assert_eq!(round_sizes, case.rounds);
            assert_eq!(reads, case.reads);
        }
    }

    #[test]
    fn a_token_is_reported_before_its_piece() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let mut engine = Replies {
            replies: vec![a, b, IM_END],
            ..Default::default()
        };
        let mut events = Vec::new();
        let mut on = |progress: Progress| {
            match progress {
                Progress::Read { .. } => {}
                Progress::Token { count } => events.push(format!("token {count}")),
                Progress::Piece(piece) => events.push(format!("piece {piece}")),
            }
            true
        };
        answer(&tokenizers.full, &[QUESTION_ID], None, &mut engine, &mut on);
        assert_eq!(events, ["token 1", "piece a", "token 2", "piece b"]);
    }

    #[test]
    fn a_false_from_a_token_stops_the_run() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let mut engine = Replies {
            replies: vec![a, b, IM_END],
            ..Default::default()
        };
        let mut refuse_second_token = |progress: Progress| match progress {
            Progress::Read { .. } | Progress::Piece(_) => true,
            Progress::Token { count } => count != 2,
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID],
            None,
            &mut engine,
            &mut refuse_second_token,
        );
        assert_eq!(finished, None);
        assert_eq!(engine.fed, [a]);
    }

    #[test]
    fn no_drafter_feeds_one_token_at_a_time() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let engine = Replies {
            replies: vec![a, b, IM_END],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, None);
        assert_eq!(text, "ab");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 2,
                drafted: 0,
                accepted: 0,
            })
        );
        assert_eq!(engine.fed, [a, b]);
        assert!(engine.calls.is_empty());
    }

    #[test]
    fn a_rejected_guess_keeps_one_token() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let engine = Replies {
            width: 1,
            replies: vec![a],
            guesses: vec![vec![b]],
            rows: vec![vec![c, a]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(2));
        assert_eq!(text, "ac");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 2,
                drafted: 1,
                accepted: 0,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b]),
                "keep 1".to_string(),
            ]
        );
    }

    #[test]
    fn an_accepted_guess_is_chosen_and_keeps_two() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let mut engine = Replies {
            width: 1,
            replies: vec![a],
            guesses: vec![vec![b]],
            rows: vec![vec![b, c]],
            ..Default::default()
        };
        let mut events = Vec::new();
        let mut on = |progress: Progress| {
            match progress {
                Progress::Read { .. } => {}
                Progress::Token { count } => events.push(format!("token {count}")),
                Progress::Piece(piece) => events.push(format!("piece {piece}")),
            }
            true
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID],
            Some(3),
            &mut engine,
            &mut on,
        );
        assert_eq!(
            events,
            [
                "token 1", "piece a", "token 2", "piece b", "token 3", "piece c"
            ]
        );
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 3,
                drafted: 1,
                accepted: 1,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b]),
                "keep 2".to_string(),
            ]
        );
    }

    #[test]
    fn an_accepted_stop_guess_stops_the_run() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let c = token_id(&tokenizers.full, "c");
        let engine = Replies {
            width: 1,
            replies: vec![a],
            guesses: vec![vec![IM_END]],
            rows: vec![vec![IM_END, c]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, None);
        assert_eq!(text, "a");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 1,
                drafted: 1,
                accepted: 1,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, IM_END]),
                "keep 2".to_string(),
            ]
        );
    }

    #[test]
    fn max_tokens_by_the_token_makes_no_guess() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let engine = Replies {
            width: 1,
            replies: vec![a],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(1));
        assert_eq!(text, "a");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 1,
                drafted: 0,
                accepted: 0,
            })
        );
        assert!(engine.calls.is_empty());
    }

    #[test]
    fn max_tokens_by_the_accepted_guess_ends_after_it() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let engine = Replies {
            width: 1,
            replies: vec![a],
            guesses: vec![vec![b]],
            rows: vec![vec![b, c]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(2));
        assert_eq!(text, "ab");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 2,
                drafted: 1,
                accepted: 1,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b]),
                "keep 2".to_string(),
            ]
        );
    }

    #[test]
    fn no_guess_is_made_without_room_for_two() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let mut on = |_: Progress| true;

        let mut engine = Replies {
            width: 1,
            replies: vec![a, IM_END],
            ..Default::default()
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID; CONTEXT_LIMIT - 1],
            None,
            &mut engine,
            &mut on,
        );
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 1,
                drafted: 0,
                accepted: 0,
            })
        );
        assert_eq!(engine.fed, [a]);
        assert!(engine.calls.is_empty());

        let mut engine = Replies {
            width: 1,
            replies: vec![a],
            guesses: vec![vec![b]],
            rows: vec![vec![b, c]],
            ..Default::default()
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID; CONTEXT_LIMIT - 2],
            None,
            &mut engine,
            &mut on,
        );
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 3,
                drafted: 1,
                accepted: 1,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b]),
                "keep 2".to_string(),
            ]
        );
    }

    #[test]
    fn a_false_from_the_guess_events_stops_the_run() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let mut engine = Replies {
            width: 1,
            replies: vec![a],
            guesses: vec![vec![b]],
            rows: vec![vec![b, c]],
            ..Default::default()
        };
        let mut refuse_guess = |progress: Progress| match progress {
            Progress::Read { .. } | Progress::Piece(_) => true,
            Progress::Token { count } => count != 2,
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID],
            None,
            &mut engine,
            &mut refuse_guess,
        );
        assert_eq!(finished, None);
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b]),
                "keep 2".to_string(),
            ]
        );
    }

    #[test]
    fn a_rejected_first_draft_keeps_one_token() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let d = token_id(&tokenizers.full, "d");
        let engine = Replies {
            width: 3,
            replies: vec![a],
            guesses: vec![vec![b, c, d]],
            rows: vec![vec![c, c, d, d]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(2));
        assert_eq!(text, "ac");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 2,
                drafted: 3,
                accepted: 0,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, c, d]),
                "keep 1".to_string(),
            ]
        );
    }

    #[test]
    fn leading_matches_are_kept_and_the_rest_dropped() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let d = token_id(&tokenizers.full, "d");
        let engine = Replies {
            width: 3,
            replies: vec![a],
            guesses: vec![vec![b, c, d]],
            rows: vec![vec![b, d, c, d]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(3));
        assert_eq!(text, "abd");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 3,
                drafted: 3,
                accepted: 1,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, c, d]),
                "keep 2".to_string(),
            ]
        );
    }

    #[test]
    fn all_drafts_accepted_keep_the_whole_block() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let d = token_id(&tokenizers.full, "d");
        let e = token_id(&tokenizers.full, "e");
        let engine = Replies {
            width: 3,
            replies: vec![a],
            guesses: vec![vec![b, c, d]],
            rows: vec![vec![b, c, d, e]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(5));
        assert_eq!(text, "abcde");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 5,
                drafted: 3,
                accepted: 3,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, c, d]),
                "keep 4".to_string(),
            ]
        );
    }

    #[test]
    fn an_accepted_stop_draft_stops_the_run_and_drops_the_rest() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let d = token_id(&tokenizers.full, "d");
        let e = token_id(&tokenizers.full, "e");
        let engine = Replies {
            width: 3,
            replies: vec![a],
            guesses: vec![vec![b, IM_END, d]],
            rows: vec![vec![b, IM_END, d, e]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, None);
        assert_eq!(text, "ab");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 2,
                drafted: 3,
                accepted: 3,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, IM_END, d]),
                "keep 4".to_string(),
            ]
        );
    }

    #[test]
    fn max_tokens_inside_the_accepted_drafts_ends_after_it() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let d = token_id(&tokenizers.full, "d");
        let e = token_id(&tokenizers.full, "e");
        let engine = Replies {
            width: 3,
            replies: vec![a],
            guesses: vec![vec![b, c, d]],
            rows: vec![vec![b, c, d, e]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(3));
        assert_eq!(text, "abc");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 3,
                drafted: 3,
                accepted: 3,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, c, d]),
                "keep 4".to_string(),
            ]
        );
    }

    #[test]
    fn a_draft_that_fills_the_context_ends_after_it() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let mut engine = Replies {
            width: 7,
            replies: vec![a],
            guesses: vec![vec![b; 7]],
            rows: vec![vec![b; 8]],
            ..Default::default()
        };
        let mut on = |_: Progress| true;
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID; CONTEXT_LIMIT - 8],
            None,
            &mut engine,
            &mut on,
        );
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 9,
                drafted: 7,
                accepted: 7,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, b, b, b, b, b, b]),
                "keep 8".to_string(),
            ]
        );
    }

    #[test]
    fn no_draft_is_made_without_room_for_the_block() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let mut on = |_: Progress| true;

        let mut engine = Replies {
            width: 7,
            replies: vec![a],
            guesses: vec![vec![b; 7]],
            rows: vec![vec![IM_END; 8]],
            ..Default::default()
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID; CONTEXT_LIMIT - 8],
            None,
            &mut engine,
            &mut on,
        );
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 1,
                drafted: 7,
                accepted: 0,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, b, b, b, b, b, b]),
                "keep 1".to_string(),
            ]
        );

        let mut engine = Replies {
            width: 7,
            replies: vec![a, IM_END],
            ..Default::default()
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID; CONTEXT_LIMIT - 7],
            None,
            &mut engine,
            &mut on,
        );
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Stop,
                new_tokens: 1,
                drafted: 0,
                accepted: 0,
            })
        );
        assert_eq!(engine.fed, [a]);
        assert!(engine.calls.is_empty());
    }

    #[test]
    fn a_false_from_the_events_of_an_accepted_draft_stops_the_run() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let d = token_id(&tokenizers.full, "d");
        let e = token_id(&tokenizers.full, "e");
        let mut engine = Replies {
            width: 3,
            replies: vec![a],
            guesses: vec![vec![b, c, d]],
            rows: vec![vec![b, c, d, e]],
            ..Default::default()
        };
        let mut refuse_second_draft = |progress: Progress| match progress {
            Progress::Read { .. } | Progress::Piece(_) => true,
            Progress::Token { count } => count != 3,
        };
        let finished = answer(
            &tokenizers.full,
            &[QUESTION_ID],
            None,
            &mut engine,
            &mut refuse_second_draft,
        );
        assert_eq!(finished, None);
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, c, d]),
                "keep 4".to_string(),
            ]
        );
    }

    #[test]
    fn a_check_counts_only_the_guesses_it_holds() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let c = token_id(&tokenizers.full, "c");
        let d = token_id(&tokenizers.full, "d");
        let engine = Replies {
            width: 7,
            replies: vec![a],
            guesses: vec![vec![b, c, d]],
            rows: vec![vec![b, d, a, a]],
            ..Default::default()
        };
        let (text, finished, engine) = answered(&tokenizers.full, engine, Some(3));
        assert_eq!(text, "abd");
        assert_eq!(
            finished,
            Some(Answer {
                finish: Finish::Length,
                new_tokens: 3,
                drafted: 3,
                accepted: 1,
            })
        );
        assert_eq!(
            engine.calls,
            [
                format!("draft {a}"),
                format!("check {:?}", [a, b, c, d]),
                "keep 2".to_string(),
            ]
        );
    }

    fn strings(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    #[test]
    fn the_draft_flag_is_the_first_two_words_and_its_number_is_checked() {
        let ok_rows: [(&[&str], usize, &[&str]); 8] = [
            (&[], 7, &[]),
            (&["what", "is", "2+2"], 7, &["what", "is", "2+2"]),
            (&["--draft", "3", "what", "is"], 3, &["what", "is"]),
            (&["--draft", "0", "hi"], 0, &["hi"]),
            (&["--draft", "7", "hi"], 7, &["hi"]),
            (&["--draft", "3"], 3, &[]),
            (&["hi", "--draft", "3"], 7, &["hi", "--draft", "3"]),
            (&["--draft=3", "hi"], 7, &["--draft=3", "hi"]),
        ];
        for (words, drafts, rest) in ok_rows {
            let words = strings(words);
            let line = command_of(&words).expect("the words are a valid command");
            assert_eq!(line.drafts, drafts);
            assert_eq!(line.words, strings(rest).as_slice());
        }
        let refused_rows: [(&[&str], &str); 6] = [
            (&["--draft", "8", "hi"], "8"),
            (&["--draft", "-1", "hi"], "-1"),
            (&["--draft", "two", "hi"], "two"),
            (&["--draft", "3.0", "hi"], "3.0"),
            (&["--draft"], ""),
            (&["--draft", "", "hi"], ""),
        ];
        for (words, got) in refused_rows {
            let words = strings(words);
            let reason = command_of(&words).err().expect("the number is refused");
            assert_eq!(
                reason,
                format!("--draft must be a whole number from 0 to 7, got \"{got}\"")
            );
        }
    }
}
