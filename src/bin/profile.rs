use local_llm::answer::{Engine, GpuEngine, Progress, answer, open_model};
use local_llm::chat::{Message, Role, chat_ids, load_tokenizers, too_long};
use local_llm::gpu::PickHomes;
use local_llm::gpu::model::GpuModel;
use local_llm::gpu::timer::{Part, Timings};
use std::io::{self, Write};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

const FROM_TOKEN: usize = 10;
const MS_PER_SECOND: f64 = 1000.0;
const BYTES_PER_MB: f64 = 1_000_000.0;
const BYTES_PER_GB: f64 = 1_000_000_000.0;
const CARD_GB_PER_S: f64 = 896.0;
const PCIE_GB_PER_S: f64 = 63.0;
const HOST_PARTS: [Part; 8] = [
    Part::Stage,
    Part::StageRows,
    Part::Capture,
    Part::Reading,
    Part::Select,
    Part::RollBack,
    Part::Commit,
    Part::Scores,
];

struct Section {
    title: String,
    rounds: usize,
    wall_ms: f64,
    engine_ms: f64,
    timings: Timings,
    picks: PickHomes,
    attention_bytes: u64,
}

struct Row {
    name: &'static str,
    ms: f64,
    traffic: Option<Traffic>,
}

struct Traffic {
    bytes: u64,
    ceiling_ms: f64,
}

struct Profiled<'a> {
    model: &'a GpuModel,
    engine: GpuEngine<'a>,
    question_tokens: usize,
    engine_ms: f64,
    rounds: usize,
    attention_bytes: u64,
    reading: Option<Section>,
    started: Instant,
}

impl<'a> Profiled<'a> {
    fn new(model: &'a GpuModel, question_tokens: usize) -> Profiled<'a> {
        let engine = GpuEngine::new(model);
        Profiled {
            model,
            engine,
            question_tokens,
            engine_ms: 0.0,
            rounds: 0,
            attention_bytes: 0,
            reading: None,
            started: Instant::now(),
        }
    }

    fn timed<T>(&mut self, work: impl FnOnce(&mut GpuEngine<'a>) -> T) -> T {
        let started = Instant::now();
        let value = work(&mut self.engine);
        self.engine_ms += milliseconds(started.elapsed());
        value
    }

    fn reading_section(&self) -> Section {
        Section {
            title: format!("reading the question: {} tokens", self.question_tokens),
            rounds: self.rounds,
            wall_ms: milliseconds(self.started.elapsed()),
            engine_ms: self.engine_ms,
            timings: self.model.take_timings(),
            picks: self.engine.pick_homes(),
            attention_bytes: self.attention_bytes,
        }
    }

    fn into_sections(mut self, new_tokens: usize) -> (Section, Section) {
        let reading = self
            .reading
            .take()
            .expect("the answer reads the question first");
        let answering = Section {
            title: format!("answering: {new_tokens} tokens"),
            rounds: self.rounds - reading.rounds,
            wall_ms: milliseconds(self.started.elapsed()) - reading.wall_ms,
            engine_ms: self.engine_ms - reading.engine_ms,
            timings: self.model.take_timings(),
            picks: self.engine.pick_homes().since(&reading.picks),
            attention_bytes: self.attention_bytes - reading.attention_bytes,
        };
        (reading, answering)
    }
}

impl Engine for Profiled<'_> {
    fn feed(&mut self, id: u32) {
        self.rounds += 1;
        self.timed(|engine| engine.feed(id));
        self.attention_bytes += self.engine.attention_read_bytes();
    }

    fn feed_round(&mut self, ids: &[u32]) {
        self.rounds += 1;
        self.timed(|engine| engine.feed_round(ids));
        self.attention_bytes += self.engine.attention_read_bytes();
    }

    fn scores(&mut self) -> Vec<f32> {
        if self.reading.is_none() {
            self.reading = Some(self.reading_section());
        }
        self.timed(|engine| engine.scores())
    }

    fn draft_width(&self) -> usize {
        self.engine.draft_width()
    }

    fn draft(&mut self, id: u32) -> Vec<u32> {
        self.timed(|engine| engine.draft(id))
    }

    fn check(&mut self, ids: &[u32]) -> &mut [f32] {
        self.rounds += 1;
        self.attention_bytes += self.engine.attention_read_bytes();
        let started = Instant::now();
        let scores = self.engine.check(ids);
        self.engine_ms += milliseconds(started.elapsed());
        scores
    }

    fn keep(&mut self, count: usize) {
        self.timed(|engine| engine.keep(count));
    }

    fn prefill_cached(
        &mut self,
        ids: &[u32],
        static_prefix_len: Option<usize>,
        on: &mut dyn FnMut(Progress) -> bool,
    ) -> Option<usize> {
        let cached = self.timed(|engine| engine.prefill_cached(ids, static_prefix_len, on));
        self.model.start_timer();
        cached
    }
}

fn main() {
    let started = Instant::now();
    let words: Vec<String> = std::env::args().skip(1).collect();
    let question = match prompt_of(&words) {
        Some(question) => question,
        None => usage(),
    };
    let tokenizers = load_tokenizers();
    let messages = [Message {
        role: Role::User,
        parts: vec![question],
    }];
    let ids = chat_ids(&tokenizers.plain, &messages);
    match too_long("question", ids.len()) {
        Some(message) => {
            eprintln!("{message}");
            std::process::exit(1);
        }
        None => profile_on_gpu(&tokenizers.full, &ids, started),
    }
}

fn prompt_of(words: &[String]) -> Option<String> {
    let prompt = words.join(" ");
    if prompt.trim().is_empty() {
        return None;
    }
    Some(prompt)
}

fn usage() -> ! {
    eprintln!("usage: profile <question>");
    std::process::exit(1);
}

fn profile_on_gpu(full: &Tokenizer, ids: &[u32], started: Instant) {
    let model = open_model().expect("open our model");
    let mut profiled = Profiled::new(&model, ids.len());
    let mut out = io::stdout();
    let mut from_token: Option<(usize, f64)> = None;
    let mut last = (0, 0.0);
    let mut show = |progress: Progress| {
        match progress {
            Progress::Read { .. } => {}
            Progress::Token { count } => {
                let seconds = started.elapsed().as_secs_f64();
                if count == FROM_TOKEN {
                    from_token = Some((count, seconds));
                }
                last = (count, seconds);
            }
            Progress::Piece(piece) => {
                out.write_all(piece.as_bytes()).expect("write the answer");
                out.flush().expect("flush the answer");
            }
        }
        true
    };
    let finished = answer(full, ids, None, &mut profiled, &mut show)
        .expect("profile's closure never stops the run");
    println!();
    eprintln!(
        "drafts: {} of {} accepted",
        finished.accepted, finished.drafted
    );
    let (reading, answering) = profiled.into_sections(finished.new_tokens);
    eprintln!("{}", section_table(&reading));
    eprintln!("{}", section_table(&answering));
    let per_token = from_token.and_then(|first| ms_per_token(first, last));
    match per_token {
        Some(ms) => eprintln!("ms per answer token: {ms:.2}"),
        None => eprintln!("ms per answer token: none"),
    }
}

fn section_rows(section: &Section) -> Vec<Row> {
    let timings = &section.timings;
    let launch_ms = timings.ms(Part::LaunchAndWait);
    let spans_ms = card_spans_ms(timings);
    let spans_are_longer = spans_ms > launch_ms;
    let scale = if spans_are_longer {
        launch_ms / spans_ms
    } else {
        1.0
    };
    let mut rows = Vec::new();
    for part in Part::ALL.into_iter().filter(|part| part.is_card()) {
        rows.push(Row {
            name: part.name(),
            ms: timings.ms(part) * scale,
            traffic: Some(traffic_of(section, part)),
        });
    }
    let idle_ms = if spans_are_longer {
        0.0
    } else {
        launch_ms - spans_ms
    };
    rows.push(Row {
        name: "card: launch and idle",
        ms: idle_ms,
        traffic: None,
    });
    let mut host_ms = 0.0;
    for part in HOST_PARTS {
        let ms = timings.ms(part);
        host_ms += ms;
        rows.push(Row {
            name: part.name(),
            ms,
            traffic: Some(traffic_of(section, part)),
        });
    }
    rows.push(Row {
        name: "engine calls: the rest",
        ms: section.engine_ms - launch_ms - host_ms,
        traffic: None,
    });
    rows.push(Row {
        name: "answer loop: argmax, decode, print",
        ms: section.wall_ms - section.engine_ms,
        traffic: None,
    });
    rows.push(Row {
        name: "total",
        ms: section.wall_ms,
        traffic: None,
    });
    rows
}

fn traffic_of(section: &Section, part: Part) -> Traffic {
    match part {
        Part::Experts => experts_traffic(&section.picks),
        Part::AttentionAttend => traffic_at(section.attention_bytes, CARD_GB_PER_S),
        _ => traffic_at(section.timings.bytes(part), CARD_GB_PER_S),
    }
}

fn experts_traffic(picks: &PickHomes) -> Traffic {
    let from_vram = traffic_at(picks.vram_bytes, CARD_GB_PER_S);
    let over_pcie = traffic_at(picks.pinned_bytes, PCIE_GB_PER_S);
    Traffic {
        bytes: picks.vram_bytes + picks.pinned_bytes,
        ceiling_ms: from_vram.ceiling_ms.max(over_pcie.ceiling_ms),
    }
}

fn traffic_at(bytes: u64, gb_per_s: f64) -> Traffic {
    Traffic {
        bytes,
        ceiling_ms: bytes as f64 / (gb_per_s * BYTES_PER_GB) * MS_PER_SECOND,
    }
}

fn card_spans_ms(timings: &Timings) -> f64 {
    Part::ALL
        .into_iter()
        .filter(|part| part.is_card())
        .map(|part| timings.ms(part))
        .sum()
}

fn card_timer_ratio(timings: &Timings) -> f64 {
    let launch_ms = timings.ms(Part::LaunchAndWait);
    if launch_ms <= 0.0 {
        return 0.0;
    }
    card_spans_ms(timings) / launch_ms
}

fn section_table(section: &Section) -> String {
    let mut lines = vec![
        format!(
            "{}, {} rounds, {:.1} ms",
            section.title, section.rounds, section.wall_ms
        ),
        format!(
            "{:<36}{:>10}{:>12}{:>14}{:>12}{:>10}{:>14}",
            "part", "ms", "ms a round", "% of wall", "MB a round", "GB/s", "% of ceiling"
        ),
    ];
    for row in section_rows(section) {
        let percent = row.ms / section.wall_ms * 100.0;
        lines.push(format!(
            "{:<36}{:>10.1}{:>12.2}{:>14.1}{}",
            row.name,
            row.ms,
            a_round(row.ms, section.rounds),
            percent,
            traffic_cells(&row, section.rounds)
        ));
    }
    let picks = &section.picks;
    lines.push(format!(
        "experts picked: {} from VRAM, {} from pinned RAM; read {} from VRAM, {} from pinned RAM, {:.1} MB over PCIe",
        picks.vram,
        picks.pinned,
        picks.reads_vram,
        picks.reads_pinned,
        picks.pinned_bytes as f64 / BYTES_PER_MB
    ));
    lines.push(format!(
        "marks: {} in {} rounds",
        section.timings.marks, section.rounds
    ));
    lines.push(format!(
        "card timer: spans were {:.2} times the launch wall time",
        card_timer_ratio(&section.timings)
    ));
    lines.join("\n")
}

fn traffic_cells(row: &Row, rounds: usize) -> String {
    match &row.traffic {
        None => format!("{:>12}{:>10}{:>14}", "-", "-", "-"),
        Some(traffic) if traffic.bytes == 0 => {
            format!("{:>12}{:>10}{:>14.1}", "-", "-", 0.0)
        }
        Some(traffic) => format!(
            "{:>12.2}{:>10.1}{:>14.1}",
            a_round(traffic.bytes as f64 / BYTES_PER_MB, rounds),
            traffic.bytes as f64 / BYTES_PER_GB / (row.ms / MS_PER_SECOND),
            traffic.ceiling_ms / row.ms * 100.0
        ),
    }
}

fn a_round(amount: f64, rounds: usize) -> f64 {
    if rounds == 0 {
        return 0.0;
    }
    amount / rounds as f64
}

fn ms_per_token(first: (usize, f64), last: (usize, f64)) -> Option<f64> {
    let (first_count, first_seconds) = first;
    let (last_count, last_seconds) = last;
    if last_count <= first_count {
        return None;
    }
    let tokens = last_count - first_count;
    Some((last_seconds - first_seconds) * MS_PER_SECOND / tokens as f64)
}

fn milliseconds(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * MS_PER_SECOND
}

#[cfg(test)]
mod tests {
    use super::{Row, Section, ms_per_token, section_rows, section_table};
    use local_llm::gpu::PickHomes;
    use local_llm::gpu::timer::{Part, Timer, Timings};
    use std::time::Duration;

    fn timings_of(parts: &[(Part, u64)]) -> Timings {
        let mut timer = Timer::default();
        for (part, milliseconds) in parts {
            timer.add_host(*part, Duration::from_millis(*milliseconds));
        }
        timer.take()
    }

    fn sample_section() -> Section {
        Section {
            title: "answering: 130 tokens".to_string(),
            rounds: 10,
            wall_ms: 1000.0,
            engine_ms: 900.0,
            timings: timings_of(&[
                (Part::LaunchAndWait, 700),
                (Part::Ple, 100),
                (Part::Mixes, 50),
                (Part::Experts, 300),
                (Part::Head, 50),
                (Part::Stage, 20),
                (Part::Reading, 10),
                (Part::Commit, 50),
                (Part::Select, 30),
                (Part::RollBack, 5),
            ]),
            picks: PickHomes {
                vram: 3,
                pinned: 2,
                reads_vram: 2,
                reads_pinned: 1,
                pinned_bytes: 1_300_000,
                vram_bytes: 0,
            },
            attention_bytes: 0,
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "{actual} is not {expected}"
        );
    }

    fn row_ms(rows: &[Row], name: &str) -> f64 {
        rows.iter()
            .find(|row| row.name == name)
            .expect("the row is there")
            .ms
    }

    #[test]
    fn section_rows_add_up_to_the_wall_time() {
        let rows = section_rows(&sample_section());
        let sum: f64 = rows
            .iter()
            .filter(|row| row.name != "total")
            .map(|row| row.ms)
            .sum();
        assert_close(sum, 1000.0);
        assert_close(row_ms(&rows, "card: launch and idle"), 200.0);
        assert_close(row_ms(&rows, "engine calls: the rest"), 85.0);
        assert_close(row_ms(&rows, "answer loop: argmax, decode, print"), 100.0);
    }

    #[test]
    fn section_table_prints_the_rows_and_the_total() {
        let table = section_table(&sample_section());
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(
            fields_of(&table, "experts: choose, multiply, combine"),
            ["300.0", "30.00", "30.0", "0.13", "0.0", "0.0"]
        );
        let total = lines
            .iter()
            .position(|line| line.starts_with("total"))
            .expect("the table has a total row");
        assert_eq!(
            fields_of(&table, "total"),
            ["1000.0", "100.00", "100.0", "-", "-", "-"]
        );
        assert_eq!(
            lines[total + 1],
            "experts picked: 3 from VRAM, 2 from pinned RAM; read 2 from VRAM, 1 from pinned RAM, 1.3 MB over PCIe"
        );
    }

    struct CardCase {
        experts_ms: u64,
        head_ms: u64,
        experts_row_ms: f64,
        head_row_ms: f64,
        idle_ms: f64,
        ratio: &'static str,
    }

    fn card_section(experts_ms: u64, head_ms: u64) -> Section {
        Section {
            timings: timings_of(&[
                (Part::LaunchAndWait, 800),
                (Part::Experts, experts_ms),
                (Part::Head, head_ms),
            ]),
            ..sample_section()
        }
    }

    #[test]
    fn section_card_rows_follow_the_launch_wall_time() {
        let cases = [
            CardCase {
                experts_ms: 580,
                head_ms: 300,
                experts_row_ms: 527.2727272727273,
                head_row_ms: 272.7272727272727,
                idle_ms: 0.0,
                ratio: "1.10",
            },
            CardCase {
                experts_ms: 500,
                head_ms: 300,
                experts_row_ms: 500.0,
                head_row_ms: 300.0,
                idle_ms: 0.0,
                ratio: "1.00",
            },
            CardCase {
                experts_ms: 400,
                head_ms: 320,
                experts_row_ms: 400.0,
                head_row_ms: 320.0,
                idle_ms: 80.0,
                ratio: "0.90",
            },
        ];
        for case in cases {
            let section = card_section(case.experts_ms, case.head_ms);
            let rows = section_rows(&section);
            assert_close(row_ms(&rows, Part::Experts.name()), case.experts_row_ms);
            assert_close(row_ms(&rows, Part::Head.name()), case.head_row_ms);
            assert_close(row_ms(&rows, "card: launch and idle"), case.idle_ms);
            let sum: f64 = rows
                .iter()
                .filter(|row| row.name != "total")
                .map(|row| row.ms)
                .sum();
            assert_close(sum, 1000.0);
            let table = section_table(&section);
            let expected = format!(
                "card timer: spans were {} times the launch wall time",
                case.ratio
            );
            assert_eq!(table.lines().last(), Some(expected.as_str()));
        }
    }

    #[test]
    fn ms_per_token_follows_speed_checks_rule() {
        assert_eq!(ms_per_token((10, 5.0), (60, 10.0)), Some(100.0));
        assert_eq!(ms_per_token((10, 5.0), (10, 5.0)), None);
        assert_eq!(ms_per_token((10, 5.0), (9, 4.5)), None);
    }

    fn fields_of<'a>(table: &'a str, name: &str) -> Vec<&'a str> {
        let line = table
            .lines()
            .find(|line| line.len() >= 36 && line[..36].trim_end() == name)
            .expect("the table has the row");
        line[36..].split_whitespace().collect()
    }

    #[test]
    fn rows_with_bytes_show_the_rate_and_the_share_of_the_ceiling() {
        let mut timer = Timer::default();
        timer.add_host(Part::LaunchAndWait, Duration::from_millis(100));
        timer.add_host(Part::Mixes, Duration::from_millis(10));
        timer.add_bytes(Part::Mixes, 4_480_000_000);
        let mixes = Section {
            timings: timer.take(),
            ..sample_section()
        };
        let table = section_table(&mixes);
        assert_eq!(
            fields_of(&table, "mixes: hyper-connections"),
            ["10.0", "1.00", "1.0", "448.00", "448.0", "50.0"]
        );
        let mut timer = Timer::default();
        timer.add_host(Part::LaunchAndWait, Duration::from_millis(100));
        timer.add_host(Part::Experts, Duration::from_millis(4));
        let experts = Section {
            timings: timer.take(),
            picks: PickHomes {
                vram_bytes: 896_000_000,
                pinned_bytes: 126_000_000,
                ..PickHomes::default()
            },
            ..sample_section()
        };
        let table = section_table(&experts);
        assert_eq!(
            fields_of(&table, "experts: choose, multiply, combine"),
            ["4.0", "0.40", "0.4", "102.20", "255.5", "50.0"]
        );
    }

    #[test]
    fn rows_with_no_bytes_show_dashes() {
        let mut timer = Timer::default();
        timer.add_host(Part::LaunchAndWait, Duration::from_millis(100));
        timer.add_host(Part::Stage, Duration::from_millis(20));
        let table = section_table(&Section {
            timings: timer.take(),
            ..sample_section()
        });
        assert_eq!(
            fields_of(&table, "host: stage"),
            ["20.0", "2.00", "2.0", "-", "-", "0.0"]
        );
        assert_eq!(
            fields_of(&table, "card: launch and idle"),
            ["100.0", "10.00", "10.0", "-", "-", "-"]
        );
        assert_eq!(
            fields_of(&table, "total"),
            ["1000.0", "100.00", "100.0", "-", "-", "-"]
        );
    }
}
