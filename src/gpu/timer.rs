use cuda_core::{Event, IntoResult, Stream, sys};
use std::time::{Duration, Instant};

const PART_COUNT: usize = 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Start,
    Ple,
    Mixes,
    DeltaProjection,
    DeltaConvStep,
    DeltaKeep,
    AttentionProjection,
    AttentionAttend,
    Router,
    SharedExpert,
    Experts,
    TapsAndFill,
    Head,
    DraftLayers,
    DraftHead,
    DraftProjection,
    Stage,
    StageRows,
    Capture,
    Reading,
    Copy,
    Select,
    RollBack,
    Commit,
    Scores,
    LaunchAndWait,
}

impl Part {
    pub const ALL: [Part; PART_COUNT] = [
        Part::Start,
        Part::Ple,
        Part::Mixes,
        Part::DeltaProjection,
        Part::DeltaConvStep,
        Part::DeltaKeep,
        Part::AttentionProjection,
        Part::AttentionAttend,
        Part::Router,
        Part::SharedExpert,
        Part::Experts,
        Part::TapsAndFill,
        Part::Head,
        Part::DraftLayers,
        Part::DraftHead,
        Part::DraftProjection,
        Part::Stage,
        Part::StageRows,
        Part::Capture,
        Part::Reading,
        Part::Copy,
        Part::Select,
        Part::RollBack,
        Part::Commit,
        Part::Scores,
        Part::LaunchAndWait,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Part::Start => "start",
            Part::Ple => "ple: per-layer input",
            Part::Mixes => "mixes: hyper-connections",
            Part::DeltaProjection => "delta: input projections",
            Part::DeltaConvStep => "delta: conv and state step",
            Part::DeltaKeep => "delta: keep the saved state",
            Part::AttentionProjection => "attention: projections",
            Part::AttentionAttend => "attention: attend over the cache",
            Part::Router => "router: expert scores",
            Part::SharedExpert => "shared expert",
            Part::Experts => "experts: choose, multiply, combine",
            Part::TapsAndFill => "taps and fill: drafter input",
            Part::Head => "head: logits",
            Part::DraftLayers => "draft: five layers",
            Part::DraftHead => "draft: head logits",
            Part::DraftProjection => "draft: projection",
            Part::Stage => "host: stage",
            Part::StageRows => "host: stage n-gram rows",
            Part::Capture => "host: graph capture",
            Part::Reading => "host: reading the marks",
            Part::Copy => "host: copy scores back",
            Part::Select => "host: selector",
            Part::RollBack => "host: keep's roll back",
            Part::Commit => "host: commit the kept state",
            Part::Scores => "host: scores of one token",
            Part::LaunchAndWait => "host: launch and wait",
        }
    }

    pub fn is_card(self) -> bool {
        matches!(
            self,
            Part::Ple
                | Part::Mixes
                | Part::DeltaProjection
                | Part::DeltaConvStep
                | Part::DeltaKeep
                | Part::AttentionProjection
                | Part::AttentionAttend
                | Part::Router
                | Part::SharedExpert
                | Part::Experts
                | Part::TapsAndFill
                | Part::Head
                | Part::DraftLayers
                | Part::DraftHead
                | Part::DraftProjection
        )
    }
}

#[derive(Default)]
pub struct Timings {
    pub marks: usize,
    milliseconds: [f64; PART_COUNT],
    byte_counts: [u64; PART_COUNT],
}

impl Timings {
    pub fn ms(&self, part: Part) -> f64 {
        self.milliseconds[part as usize]
    }

    pub fn bytes(&self, part: Part) -> u64 {
        self.byte_counts[part as usize]
    }

    fn add(&mut self, part: Part, milliseconds: f64) {
        self.milliseconds[part as usize] += milliseconds;
    }

    fn add_bytes(&mut self, part: Part, bytes: u64) {
        self.byte_counts[part as usize] += bytes;
    }
}

#[derive(Default)]
pub struct Timer {
    events: Vec<Event>,
    plan: Vec<(Part, u64)>,
    pending_bytes: u64,
    timings: Timings,
}

impl Timer {
    pub fn clear_plan(&mut self) {
        self.plan.clear();
        self.pending_bytes = 0;
    }

    pub fn take_plan(&mut self) -> Vec<(Part, u64)> {
        std::mem::take(&mut self.plan)
    }

    pub fn count_reads(&mut self, bytes: u64) {
        self.pending_bytes += bytes;
    }

    pub fn mark(&mut self, stream: &Stream, part: Part) {
        let index = self.plan.len();
        if index == self.events.len() {
            let event = stream
                .context()
                .new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
                .expect("make a timing event");
            self.events.push(event);
        }
        unsafe {
            sys::cuEventRecordWithFlags(
                self.events[index].cu_event(),
                stream.cu_stream(),
                sys::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL,
            )
        }
        .result()
        .expect("record a mark in the graph");
        self.plan.push((part, self.pending_bytes));
        self.pending_bytes = 0;
    }

    pub fn collect(&mut self, marks: &[(Part, u64)], waited: Duration) {
        let reading = Instant::now();
        let pairs = self.events[..marks.len()].windows(2);
        for (pair, (part, bytes)) in pairs.zip(marks.iter().skip(1)) {
            let between = pair[0]
                .elapsed_ms(&pair[1])
                .expect("read the time between two marks");
            self.timings.add(*part, f64::from(between));
            self.timings.add_bytes(*part, *bytes);
        }
        self.timings.marks += marks.len().saturating_sub(1);
        self.timings
            .add(Part::LaunchAndWait, to_milliseconds(waited));
        self.timings
            .add(Part::Reading, to_milliseconds(reading.elapsed()));
    }

    pub fn add_host(&mut self, part: Part, elapsed: Duration) {
        self.timings.add(part, to_milliseconds(elapsed));
    }

    pub fn add_bytes(&mut self, part: Part, bytes: u64) {
        self.timings.add_bytes(part, bytes);
    }

    pub fn take(&mut self) -> Timings {
        std::mem::take(&mut self.timings)
    }
}

fn to_milliseconds(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1000.0
}
