use super::dense::Quantized;
use super::dflash::{Dflash, DflashConfig, DflashFiles, PREDECESSOR, SUCCESSOR};
use super::expert_use::{ExpertUse, read_use};
use super::kv::{DflashCache, HostPage, KV_PAGE_TOKENS, KvFormat, PagePair, PagedAttentionLayer};
use super::selector;
use super::tiles::tiles_fit;
use super::timer::{Part, Timings};
use super::{
    ATTN_SPLIT_STRIDE, BF16_BYTES, BLOCK_THREADS, CHOSEN_EXPERTS, CHUNK_COLUMNS, CONV_STAGES,
    DELTA_COMMIT, DELTA_LOG_COLUMNS, DELTA_SLICES, DELTA_STEP, DELTA_WINDOW, DFLASH_PREFIX,
    ExpertChunkWork, ExpertWork, F32_BYTES, FLOATS_PER_QUAD, Gpu, LIVE_SLOTS, MAX_GQA_GROUP,
    MAX_HEAD_DIM, MIB, MTP_PREFIX, PREFILL_ATTN_MIN_COLS, PREFILL_ATTN_THREADS, PREFILL_CHUNK,
    PREFILL_Q_COLS, PREFILL8_ATTN_THREADS, PREFILL8_Q_COLS, PickHomes, Placement, PlacementOptions,
    RING_SPLIT_STRIDE, RING_SPLITS, ROUND_WIDTH, SPARE_SLOTS_PER_LAYER, STATE_SLICE, TokenGraph,
    UNIT_HEAD_THREADS, WARP_SIZE, attn_splits, launch_blocks,
};
use crate::cpu::check::top_index;
use crate::cpu::config::{Config, LayerKind};
use crate::cpu::hyper::FINAL_MIXER;
use crate::cpu::model::{CONTEXT_LIMIT, EMBEDDING, LM_HEAD, embedding_streams};
use crate::cpu::ngram::{
    NgramTable, ROW_SCALES, new_recent_ids, ple_embeddings, ple_name, ple_rows_of_round,
};
use crate::cpu::router::pick_experts;
use crate::formats::bf16_bytes_to_f32;
use crate::sessions::common_prefix_len;
use crate::weights::{Dtype, Tensor, WeightSet};
use cuda_core::memory::{memcpy_dtod_async, memcpy_dtoh_async, memcpy_htod_async};
use cuda_core::{DeviceBuffer, DeviceCopy, LaunchConfig, PinnedHostBuffer, Stream};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

const NO_DILATION: u32 = 1;
const CHUNK_SCRATCH_RESERVE_BYTES: usize = 640 << 20;
const LENT_ALIGN: usize = 64;
const DENSE_INPUT_VALUES: usize = 8192 * CHUNK_COLUMNS;
const NGRAM_SHARD: &str = "ple_embedding.ngram_embedding.shard_";
const MTP_LAYER: usize = usize::MAX;
const DRAFTER_EXPERTS: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
const MTP_MIXER: &str = "mtp.hyper_connection_mixer";
const STEPS_VARIABLE: &str = "LOCAL_LLM_STEPS";
const KEYS_AND_VALUES: usize = 2;
const READS_AND_WRITES: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps {
    pub stage_rows: bool,
    pub stage_overlap: bool,
    pub attention: bool,
    pub delta: bool,
    pub mix: bool,
    pub dense: bool,
    pub expert_tiles: bool,
    pub swaps: bool,
    pub cpu_experts: bool,
    pub reserve: bool,
}

impl Steps {
    pub const NONE: Steps = Steps {
        stage_rows: false,
        stage_overlap: false,
        attention: false,
        delta: false,
        mix: false,
        dense: false,
        expert_tiles: false,
        swaps: false,
        cpu_experts: false,
        reserve: false,
    };
    pub const ALL: Steps = Steps {
        stage_rows: true,
        stage_overlap: true,
        attention: true,
        delta: true,
        mix: true,
        dense: true,
        expert_tiles: true,
        swaps: true,
        cpu_experts: true,
        reserve: true,
    };

    pub fn from_names(text: &str) -> Result<Steps, String> {
        match text {
            "none" => Ok(Steps::NONE),
            "all" => Ok(Steps::ALL),
            _ => Steps::from_list(text),
        }
    }

    fn from_list(text: &str) -> Result<Steps, String> {
        let mut steps = Steps::NONE;
        for name in text.split(',') {
            match name {
                "stage_rows" => steps.stage_rows = true,
                "stage_overlap" => steps.stage_overlap = true,
                "attention" => steps.attention = true,
                "delta" => steps.delta = true,
                "mix" => steps.mix = true,
                "dense" => steps.dense = true,
                "expert_tiles" => steps.expert_tiles = true,
                "swaps" => steps.swaps = true,
                "cpu_experts" => steps.cpu_experts = true,
                "reserve" => steps.reserve = true,
                "none" | "all" => return Err(unknown_step(text)),
                _ => return Err(unknown_step(name)),
            }
        }
        Ok(steps)
    }

    pub fn from_environment() -> Result<Steps, String> {
        match std::env::var(STEPS_VARIABLE) {
            Ok(text) => Steps::from_names(&text),
            Err(std::env::VarError::NotPresent) => Ok(Steps::ALL),
            Err(std::env::VarError::NotUnicode(raw)) => Err(unknown_step(&raw.to_string_lossy())),
        }
    }

    pub fn swaps_on(&self) -> bool {
        self.swaps && !self.cpu_experts
    }
}

fn unknown_step(bad: &str) -> String {
    format!(
        "{STEPS_VARIABLE}: unknown step \"{bad}\", the steps are stage_rows, stage_overlap, attention, delta, mix, dense, expert_tiles, swaps, cpu_experts, reserve, none, all"
    )
}

pub struct GpuModel {
    config: Config,
    weights: WeightSet,
    ngram_tables: HashMap<usize, NgramTable>,
    gpu: Gpu,
    lent: RefCell<Option<Lent>>,
    small: HashMap<String, DeviceBuffer<f32>>,
    inv_freq: DeviceBuffer<f32>,
    captures: bool,
    drafter: bool,
    dflash: Option<Dflash>,
    pub steps: Steps,
}

pub struct GpuState {
    kept: Kept,
    streams: DeviceBuffer<f32>,
    round: Round,
    rounds: HashMap<usize, Round>,
    checks: HashMap<usize, Round>,
    pending: Option<Pending>,
    logits: DeviceBuffer<f32>,
    block: Option<Block>,
    chunk: Option<ChunkScratch>,
    next_rows: Option<ChunkRows>,
    graphs_generation: u64,
}

struct ChunkRows {
    tokens: Vec<u32>,
    layers: HashMap<usize, LayerRows>,
}

struct LayerRows {
    ids_before: Vec<u32>,
    rows: Vec<f32>,
}

struct Lent {
    space: DeviceBuffer<f32>,
    used: usize,
}

struct ChunkMicro {
    positions: DeviceBuffer<u32>,
    ple_rows: HashMap<usize, DeviceBuffer<f32>>,
    inject_logits: DeviceBuffer<f32>,
    dflash_taps: Option<DeviceBuffer<f32>>,
}

struct ChunkScratch {
    streams: DeviceBuffer<f32>,
    mlp_inputs: DeviceBuffer<f32>,
    router: DeviceBuffer<f32>,
    shared_out: DeviceBuffer<f32>,
    shared_gate_logit: DeviceBuffer<f32>,
    moe_out: DeviceBuffer<f32>,
    work: ExpertChunkWork,
    round: Round,
    tail: Option<Round>,
    micro: Vec<ChunkMicro>,
    tail_micro: Option<ChunkMicro>,
    full_graph: Option<TokenGraph>,
    dflash_graph: Option<TokenGraph>,
}

pub type SharedKvLayer = (usize, Vec<Option<Arc<PagePair>>>);
pub type BytesKvLayer = (usize, Vec<Arc<HostPage>>);

#[derive(Clone)]
pub enum KvSnapshot {
    Shared(Vec<SharedKvLayer>),
    Bytes(Vec<BytesKvLayer>),
}

#[derive(Clone)]
pub struct PrefixCheckpoint {
    pub tokens: Vec<u32>,
    delta_mem: Vec<(usize, Vec<f32>)>,
    delta_hist: Vec<(usize, Vec<f32>)>,
    ple: Vec<(usize, Vec<u32>, Vec<f32>)>,
    dflash_kv: Vec<(Vec<f32>, Vec<f32>)>,
    kv_snapshot: Option<KvSnapshot>,
}

impl PrefixCheckpoint {
    pub fn has_kv(&self) -> bool {
        self.kv_snapshot.is_some()
    }

    pub fn bytes(&self) -> usize {
        let delta = self.delta_mem.iter().chain(&self.delta_hist);
        let floats = delta.map(|(_, values)| values.len()).sum::<usize>()
            + self
                .ple
                .iter()
                .map(|(_, _, history)| history.len())
                .sum::<usize>()
            + self
                .dflash_kv
                .iter()
                .map(|(keys, values)| keys.len() + values.len())
                .sum::<usize>();
        self.kv_bytes() + floats * size_of::<f32>()
    }

    fn kv_bytes(&self) -> usize {
        match &self.kv_snapshot {
            Some(KvSnapshot::Shared(layers)) => layers
                .iter()
                .flat_map(|(_, pages)| pages.iter().flatten())
                .map(|pair| pair.keys.byte_len() + pair.values.byte_len())
                .sum(),
            Some(KvSnapshot::Bytes(layers)) => layers
                .iter()
                .flat_map(|(_, pages)| pages.iter())
                .map(|page| page.0.len() + page.1.len())
                .sum(),
            None => 0,
        }
    }

    #[cfg(test)]
    pub fn dummy_for_test(tokens: Vec<u32>, kv_bytes: usize) -> Self {
        let pages = vec![Arc::new((vec![0; kv_bytes], Vec::new()))];
        Self {
            tokens,
            delta_mem: Vec::new(),
            delta_hist: Vec::new(),
            ple: Vec::new(),
            dflash_kv: Vec::new(),
            kv_snapshot: (kv_bytes > 0).then(|| KvSnapshot::Bytes(vec![(0, pages)])),
        }
    }

    fn write_to(
        &self,
        mut w: &mut impl std::io::Write,
        tag: &str,
        stream: &Stream,
    ) -> Result<(), String> {
        w.write_all(b"LLMCKPT3")
            .map_err(|e| format!("write magic: {e}"))?;
        write_str(&mut w, tag)?;
        write_u32_slice(&mut w, &self.tokens)?;
        write_usize(&mut w, self.delta_mem.len())?;
        for (layer, vals) in &self.delta_mem {
            write_usize(&mut w, *layer)?;
            write_f32_slice(&mut w, vals)?;
        }
        write_usize(&mut w, self.delta_hist.len())?;
        for (layer, vals) in &self.delta_hist {
            write_usize(&mut w, *layer)?;
            write_f32_slice(&mut w, vals)?;
        }
        write_usize(&mut w, self.ple.len())?;
        for (layer, ids, hist) in &self.ple {
            write_usize(&mut w, *layer)?;
            write_u32_slice(&mut w, ids)?;
            write_f32_slice(&mut w, hist)?;
        }
        write_usize(&mut w, self.dflash_kv.len())?;
        for (keys, values) in &self.dflash_kv {
            write_f32_slice(&mut w, keys)?;
            write_f32_slice(&mut w, values)?;
        }
        match &self.kv_snapshot {
            Some(KvSnapshot::Shared(layers)) => {
                w.write_all(&[1u8])
                    .map_err(|e| format!("write kv flag: {e}"))?;
                write_usize(&mut w, layers.len())?;
                for (layer, pages) in layers {
                    write_usize(&mut w, *layer)?;
                    write_usize(&mut w, pages.len())?;
                    for page in pages {
                        match page {
                            Some(pair) => {
                                let kb = pair.keys.read_all(stream);
                                let vb = pair.values.read_all(stream);
                                write_u8_slice(&mut w, &kb)?;
                                write_u8_slice(&mut w, &vb)?;
                            }
                            None => {
                                write_u8_slice(&mut w, &[])?;
                                write_u8_slice(&mut w, &[])?;
                            }
                        }
                    }
                }
            }
            Some(KvSnapshot::Bytes(layers)) => {
                w.write_all(&[1u8])
                    .map_err(|e| format!("write kv flag: {e}"))?;
                write_usize(&mut w, layers.len())?;
                for (layer, pages) in layers {
                    write_usize(&mut w, *layer)?;
                    write_usize(&mut w, pages.len())?;
                    for page in pages {
                        write_u8_slice(&mut w, &page.0)?;
                        write_u8_slice(&mut w, &page.1)?;
                    }
                }
            }
            None => w
                .write_all(&[0u8])
                .map_err(|e| format!("write kv flag: {e}"))?,
        }
        Ok(())
    }

    fn read_from(mut r: &mut impl std::io::Read, expected_tag: &str) -> Result<Self, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read magic: {e}"))?;
        if &magic != b"LLMCKPT3" {
            return Err("prefix cache version mismatch".to_string());
        }
        let tag = read_str(&mut r)?;
        if tag != expected_tag {
            return Err("prefix cache tag mismatch".to_string());
        }
        let tokens = read_u32_vec(&mut r)?;
        let n_dmem = read_usize(&mut r)?;
        let mut delta_mem = Vec::with_capacity(n_dmem);
        for _ in 0..n_dmem {
            delta_mem.push((read_usize(&mut r)?, read_f32_vec(&mut r)?));
        }
        let n_dhist = read_usize(&mut r)?;
        let mut delta_hist = Vec::with_capacity(n_dhist);
        for _ in 0..n_dhist {
            delta_hist.push((read_usize(&mut r)?, read_f32_vec(&mut r)?));
        }
        let n_ple = read_usize(&mut r)?;
        let mut ple = Vec::with_capacity(n_ple);
        for _ in 0..n_ple {
            ple.push((
                read_usize(&mut r)?,
                read_u32_vec(&mut r)?,
                read_f32_vec(&mut r)?,
            ));
        }
        let n_df = read_usize(&mut r)?;
        let mut dflash_kv = Vec::with_capacity(n_df);
        for _ in 0..n_df {
            dflash_kv.push((read_f32_vec(&mut r)?, read_f32_vec(&mut r)?));
        }
        let mut flag = [0u8; 1];
        r.read_exact(&mut flag)
            .map_err(|e| format!("read kv flag: {e}"))?;
        let kv_snapshot = if flag[0] == 1 {
            let n_layers = read_usize(&mut r)?;
            let mut layers = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let layer = read_usize(&mut r)?;
                let n_pages = read_usize(&mut r)?;
                let mut pages = Vec::with_capacity(n_pages);
                for _ in 0..n_pages {
                    pages.push(Arc::new((read_u8_vec(&mut r)?, read_u8_vec(&mut r)?)));
                }
                layers.push((layer, pages));
            }
            Some(KvSnapshot::Bytes(layers))
        } else {
            None
        };
        Ok(Self {
            tokens,
            delta_mem,
            delta_hist,
            ple,
            dflash_kv,
            kv_snapshot,
        })
    }
}

pub fn save_checkpoints(
    path: &std::path::Path,
    checkpoints: &[Arc<PrefixCheckpoint>],
    tag: &str,
    stream: &Stream,
) -> Result<(), String> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create cache dir: {e}"))?;
    }
    let tmp = path.with_extension("ckpt.tmp");
    let file = std::fs::File::create(&tmp).map_err(|e| format!("create {tmp:?}: {e}"))?;
    let mut w = std::io::BufWriter::with_capacity(4 << 20, file);
    for checkpoint in checkpoints {
        checkpoint.write_to(&mut w, tag, stream)?;
    }
    w.flush().map_err(|e| format!("flush cache: {e}"))?;
    drop(w);
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {tmp:?} -> {path:?}: {e}"))
}

pub fn load_checkpoints(
    path: &std::path::Path,
    expected_tag: &str,
) -> Result<Vec<PrefixCheckpoint>, String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
    let mut r = std::io::BufReader::with_capacity(4 << 20, file);
    let mut checkpoints = Vec::new();
    while !r
        .fill_buf()
        .map_err(|e| format!("read {path:?}: {e}"))?
        .is_empty()
    {
        checkpoints.push(PrefixCheckpoint::read_from(&mut r, expected_tag)?);
    }
    Ok(checkpoints)
}

fn write_usize(w: &mut impl std::io::Write, v: usize) -> Result<(), String> {
    w.write_all(&(v as u64).to_le_bytes())
        .map_err(|e| format!("write usize: {e}"))
}

fn read_usize(r: &mut impl std::io::Read) -> Result<usize, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("read usize: {e}"))?;
    Ok(u64::from_le_bytes(b) as usize)
}

fn write_str(w: &mut impl std::io::Write, s: &str) -> Result<(), String> {
    write_usize(w, s.len())?;
    w.write_all(s.as_bytes())
        .map_err(|e| format!("write str: {e}"))
}

fn read_str(r: &mut impl std::io::Read) -> Result<String, String> {
    let len = read_usize(r)?;
    let mut b = vec![0u8; len];
    r.read_exact(&mut b).map_err(|e| format!("read str: {e}"))?;
    String::from_utf8(b).map_err(|e| format!("utf8 str: {e}"))
}

fn write_u8_slice(w: &mut impl std::io::Write, s: &[u8]) -> Result<(), String> {
    write_usize(w, s.len())?;
    w.write_all(s).map_err(|e| format!("write u8s: {e}"))
}

fn read_u8_vec(r: &mut impl std::io::Read) -> Result<Vec<u8>, String> {
    let len = read_usize(r)?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| format!("read u8s: {e}"))?;
    Ok(buf)
}

fn write_u32_slice(w: &mut impl std::io::Write, s: &[u32]) -> Result<(), String> {
    write_usize(w, s.len())?;
    let mut buf = Vec::with_capacity(s.len() * 4);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| format!("write u32s: {e}"))
}

fn read_u32_vec(r: &mut impl std::io::Read) -> Result<Vec<u32>, String> {
    let len = read_usize(r)?;
    let mut buf = vec![0u8; len * 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("read u32s: {e}"))?;
    Ok(buf
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}

fn write_f32_slice(w: &mut impl std::io::Write, s: &[f32]) -> Result<(), String> {
    write_usize(w, s.len())?;
    let mut buf = Vec::with_capacity(s.len() * 4);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| format!("write f32s: {e}"))
}

fn read_f32_vec(r: &mut impl std::io::Read) -> Result<Vec<f32>, String> {
    let len = read_usize(r)?;
    let mut buf = vec![0u8; len * 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("read f32s: {e}"))?;
    Ok(buf
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

struct Pending {
    tokens: Vec<u32>,
    recent_ids: HashMap<usize, Vec<u32>>,
}

struct Kept {
    position: usize,
    fed_tokens: Vec<u32>,
    router_host: PinnedHostBuffer<f32>,
    experts: ExpertWork,
    ple: HashMap<usize, PleState>,
    delta_pool: DeltaPool,
    delta: HashMap<usize, DeltaNetLayer>,
    attention: HashMap<usize, PagedAttentionLayer>,
    dflash: Vec<DflashCache>,
}

struct Block {
    embedding: PinnedHostBuffer<f32>,
    position: PinnedHostBuffer<u32>,
    positions: DeviceBuffer<u32>,
    h: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    dynamic: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    query_raw: DeviceBuffer<f32>,
    query_normed: DeviceBuffer<f32>,
    query: DeviceBuffer<f32>,
    key_raw: DeviceBuffer<f32>,
    key_normed: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    split_work: DeviceBuffer<f32>,
    core: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    norm_out: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    scores: PinnedHostBuffer<f32>,
    projected: DeviceBuffer<f32>,
    ranks: PinnedHostBuffer<f32>,
    quantized: Quantized,
    graph: Option<TokenGraph>,
}

struct PleState {
    recent_ids: Vec<u32>,
    history: DeviceBuffer<f32>,
    saved: Vec<DeviceBuffer<f32>>,
}

struct DeltaPool {
    memory: DeviceBuffer<f32>,
    history: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    heads: DeviceBuffer<f32>,
    shape: DeviceBuffer<u32>,
    sink: DeviceBuffer<f32>,
}

struct DeltaNetLayer {
    index: usize,
    memory: DeviceBuffer<f32>,
    history: DeviceBuffer<f32>,
    saved: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
}

struct DeltaLogs {
    qkv: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    heads: DeviceBuffer<f32>,
}

struct Round {
    columns: usize,
    graph: Option<TokenGraph>,
    tail: Option<TokenGraph>,
    draft_graph: Option<TokenGraph>,
    inputs: Inputs,
    fuse: Option<Fuse>,
    check: Option<Check>,
    streams: DeviceBuffer<f32>,
    spare: DeviceBuffer<f32>,
    mix: Mix,
    ple: HashMap<usize, PleScratch>,
    delta: DeltaNetScratch,
    attention: AttentionScratch,
    moe: MoeScratch,
    dflash: Option<DflashRound>,
}

struct DflashRound {
    taps: DeviceBuffer<f32>,
    context: DeviceBuffer<f32>,
    normed: DeviceBuffer<f32>,
    key_raw: DeviceBuffer<f32>,
    key_normed: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    quantized: Quantized,
}

struct Inputs {
    embedding: PinnedHostBuffer<f32>,
    ple_rows: HashMap<usize, PinnedHostBuffer<f32>>,
    position: PinnedHostBuffer<u32>,
    mtp_position: PinnedHostBuffer<u32>,
}

struct Fuse {
    embedding: DeviceBuffer<f32>,
    hidden: DeviceBuffer<f32>,
    normed_embedding: DeviceBuffer<f32>,
    embedding_fc: DeviceBuffer<f32>,
    normed_hidden: DeviceBuffer<f32>,
    hidden_fc: DeviceBuffer<f32>,
    quantized: Quantized,
}

struct Check {
    logits: DeviceBuffer<f32>,
    scores: PinnedHostBuffer<f32>,
    finals: DeviceBuffer<f32>,
}

struct Mix {
    normed: DeviceBuffer<f32>,
    down: DeviceBuffer<f32>,
    low_rank: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    inject_logits: DeviceBuffer<f32>,
    quantized: Quantized,
    normed_ready: bool,
}

struct PleScratch {
    embeddings: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    key_normed: DeviceBuffer<f32>,
    query_normed: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    conv_input: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    sum: DeviceBuffer<f32>,
    next_history: DeviceBuffer<f32>,
    saves: bool,
}

struct DeltaNetScratch {
    qkv: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    next_history: DeviceBuffer<f32>,
    beta_logits: DeviceBuffer<f32>,
    decay_logits: DeviceBuffer<f32>,
    core: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    normed: DeviceBuffer<f32>,
    block: DeviceBuffer<f32>,
    quantized: Quantized,
    saves: bool,
}

struct AttentionScratch {
    positions: DeviceBuffer<u32>,
    query_gate: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    query_normed: DeviceBuffer<f32>,
    query: DeviceBuffer<f32>,
    key_raw: DeviceBuffer<f32>,
    key_normed: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    core: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    block: DeviceBuffer<f32>,
    split_work: DeviceBuffer<f32>,
    quantized: Quantized,
}

struct MoeScratch {
    router: DeviceBuffer<f32>,
    gate_up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    down: DeviceBuffer<f32>,
    shared_gate: DeviceBuffer<f32>,
    shared_up: DeviceBuffer<f32>,
    shared_act: DeviceBuffer<f32>,
    shared_gate_logit: DeviceBuffer<f32>,
    block: DeviceBuffer<f32>,
    quantized: Quantized,
}

impl GpuModel {
    pub fn open(dir: &str) -> Result<GpuModel, String> {
        GpuModel::open_with_budget(dir, None)
    }

    pub fn open_with_budget(dir: &str, budget: Option<usize>) -> Result<GpuModel, String> {
        GpuModel::open_with_dflash(dir, budget, None)
    }

    pub fn open_with_dflash(
        dir: &str,
        budget: Option<usize>,
        dflash_dir: Option<&str>,
    ) -> Result<GpuModel, String> {
        let steps = match Steps::from_environment() {
            Ok(steps) => steps,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        let weights = match WeightSet::open_dir(dir) {
            Ok(weights) => weights,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        let config = match Config::from_json(&weights.config_json) {
            Ok(config) => config,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        match check_kernel_limits(&config) {
            Ok(()) => {}
            Err(reason) => return Err(format!("{dir}: {reason}")),
        }
        let four_bit_experts = weights.tensors().into_iter().find(|tensor| {
            tensor.dtype == Dtype::U8 && tensor.name.ends_with(".experts.gate_up_proj")
        });
        match check_expert_limits(&config, four_bit_experts) {
            Ok(()) => {}
            Err(reason) => return Err(format!("{dir}: {reason}")),
        }
        let dflash_files = match dflash_dir {
            Some(dflash_dir) => match DflashFiles::open(dflash_dir, &config) {
                Ok(files) => Some(files),
                Err(reason) => return Err(format!("{dflash_dir}: {reason}")),
            },
            None => None,
        };
        let captures = four_bit_experts.is_some();
        let drafter = dflash_files.is_none()
            && captures
            && weights
                .tensors()
                .into_iter()
                .any(|tensor| tensor.dtype == Dtype::U8 && tensor.name == DRAFTER_EXPERTS);
        match advise_random_reads(&weights) {
            Ok(()) => {}
            Err(reason) => return Err(format!("{dir}: {reason}")),
        }
        let uses = match four_bit_experts {
            Some(_) => match read_use(dir) {
                Ok(uses) => uses,
                Err(reason) => return Err(format!("{dir}: {reason}")),
            },
            None => None,
        };
        let dflash_weights = dflash_files.as_ref().map(|files| &files.weights);
        let options = PlacementOptions {
            low_reserve: steps.reserve,
            spare_slots: if steps.swaps_on() {
                SPARE_SLOTS_PER_LAYER
            } else {
                0
            },
            pin_all: !steps.swaps_on(),
            live_slots: if steps.expert_tiles && !steps.swaps_on() {
                LIVE_SLOTS
            } else {
                0
            },
        };
        let gpu = match Gpu::open_with_options(
            &weights,
            budget,
            uses.as_ref(),
            dflash_weights,
            options,
        ) {
            Ok(gpu) => gpu,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        report_placement(gpu.placement(), uses.as_ref());
        let small = match small_weights(&gpu.stream, &weights) {
            Ok(small) => small,
            Err(reason) => return Err(format!("{dir}: {reason}")),
        };
        let frequencies = inverse_frequencies(config.rotary_dims, config.rope_theta);
        let inv_freq = match DeviceBuffer::from_host(&gpu.stream, &frequencies) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("{dir}: upload the rotary table: {error:?}")),
        };
        let dflash = match dflash_files {
            Some(files) => match Dflash::upload(files, &gpu.stream) {
                Ok(dflash) => Some(dflash),
                Err(reason) => return Err(format!("{dir}: {reason}")),
            },
            None => None,
        };
        match read_warm_tables(&weights, dflash.as_ref()) {
            Ok(()) => {}
            Err(reason) => return Err(format!("{dir}: {reason}")),
        }
        let ngram_tables = config
            .ple_layers
            .iter()
            .map(|layer| (*layer, NgramTable::open(&weights, *layer)))
            .collect();
        Ok(GpuModel {
            config,
            weights,
            ngram_tables,
            gpu,
            lent: RefCell::new(None),
            small,
            inv_freq,
            captures,
            drafter,
            dflash,
            steps,
        })
    }

    pub fn new_state(&self) -> GpuState {
        GpuState {
            kept: self.kept(),
            streams: self.zeroed(self.streams_len()),
            round: self.new_round(1, false),
            rounds: HashMap::new(),
            checks: HashMap::new(),
            pending: None,
            logits: self.zeroed(self.config.vocab_size),
            block: None,
            chunk: None,
            next_rows: None,
            graphs_generation: 0,
        }
    }

    pub fn fed_tokens<'a>(&self, state: &'a GpuState) -> &'a [u32] {
        &state.kept.fed_tokens
    }

    pub fn reset_state(&self, state: &mut GpuState) {
        self.gpu
            .stream
            .synchronize()
            .expect("sync before reset_state");
        state.kept.position = 0;
        state.kept.fed_tokens.clear();
        state.pending = None;
        for ple_state in state.kept.ple.values_mut() {
            ple_state.recent_ids = new_recent_ids(&self.config);
            let zeros = vec![0.0f32; ple_state.history.len()];
            ple_state
                .history
                .copy_from_host(&self.gpu.stream, &zeros)
                .expect("zero PLE history");
        }
        for delta_layer in state.kept.delta.values_mut() {
            let zeros_mem = vec![0.0f32; delta_layer.memory.len()];
            delta_layer
                .memory
                .copy_from_host(&self.gpu.stream, &zeros_mem)
                .expect("zero DeltaNet memory");
            let zeros_hist = vec![0.0f32; delta_layer.history.len()];
            delta_layer
                .history
                .copy_from_host(&self.gpu.stream, &zeros_hist)
                .expect("zero DeltaNet history");
        }
        for cache in &mut state.kept.dflash {
            let zeros_k = vec![0.0f32; cache.keys.len()];
            let zeros_v = vec![0.0f32; cache.values.len()];
            cache
                .keys
                .copy_from_host(&self.gpu.stream, &zeros_k)
                .expect("zero DFlash keys");
            cache
                .values
                .copy_from_host(&self.gpu.stream, &zeros_v)
                .expect("zero DFlash values");
        }
        for cache in state.kept.attention.values_mut() {
            cache.clear_pages(&self.gpu.stream);
        }
        self.gpu
            .stream
            .synchronize()
            .expect("sync after clearing KV pages");
    }

    pub fn checkpoint_stream(&self) -> Result<Arc<Stream>, String> {
        self.gpu
            .stream
            .context()
            .new_stream()
            .map_err(|e| format!("create checkpoint stream: {e:?}"))
    }

    pub fn cache_tag(&self) -> String {
        format!(
            "ctx={}|page={}|df={}|h={}|l={}|v={}|attn={}|delta={}|dflash={}",
            CONTEXT_LIMIT,
            crate::gpu::KV_PAGE_TOKENS,
            crate::gpu::kv::DFLASH_RING_SLOTS,
            self.config.hidden_size,
            self.config.layer_kinds.len(),
            self.config.vocab_size,
            self.steps.attention,
            self.steps.delta,
            self.has_dflash(),
        )
    }

    pub fn checkpoint(&self, state: &GpuState, save_kv: bool) -> PrefixCheckpoint {
        self.gpu
            .stream
            .synchronize()
            .expect("sync before saving prefix checkpoint");
        let token_count = state.kept.fed_tokens.len();
        let mut delta_mem = Vec::with_capacity(state.kept.delta.len());
        let mut delta_hist = Vec::with_capacity(state.kept.delta.len());
        for (&layer, dl) in &state.kept.delta {
            delta_mem.push((
                layer,
                dl.memory
                    .to_host_vec(&self.gpu.stream)
                    .expect("copy DeltaNet memory"),
            ));
            delta_hist.push((
                layer,
                dl.history
                    .to_host_vec(&self.gpu.stream)
                    .expect("copy DeltaNet history"),
            ));
        }
        let mut ple = Vec::with_capacity(state.kept.ple.len());
        for (&layer, ps) in &state.kept.ple {
            ple.push((
                layer,
                ps.recent_ids.clone(),
                ps.history
                    .to_host_vec(&self.gpu.stream)
                    .expect("copy PLE history"),
            ));
        }
        let mut dflash_kv = Vec::with_capacity(state.kept.dflash.len());
        for cache in &state.kept.dflash {
            dflash_kv.push((
                cache
                    .keys
                    .to_host_vec(&self.gpu.stream)
                    .expect("copy DFlash keys"),
                cache
                    .values
                    .to_host_vec(&self.gpu.stream)
                    .expect("copy DFlash values"),
            ));
        }
        let kv_snapshot = if save_kv && token_count > 0 {
            let mut layers = Vec::with_capacity(state.kept.attention.len());
            for (&layer, cache) in &state.kept.attention {
                layers.push((
                    layer,
                    cache.snapshot_shared_up_to(&self.gpu.stream, token_count),
                ));
            }
            Some(KvSnapshot::Shared(layers))
        } else {
            None
        };
        PrefixCheckpoint {
            tokens: state.kept.fed_tokens.clone(),
            delta_mem,
            delta_hist,
            ple,
            dflash_kv,
            kv_snapshot,
        }
    }

    pub fn parked_checkpoint(
        &self,
        state: &GpuState,
        known: Option<&PrefixCheckpoint>,
    ) -> PrefixCheckpoint {
        let mut ckpt = self.checkpoint(state, false);
        let known_layers = match known.map(|known| (known, &known.kv_snapshot)) {
            Some((known, Some(KvSnapshot::Bytes(layers)))) => {
                let pages = common_prefix_len(&known.tokens, &ckpt.tokens) / KV_PAGE_TOKENS;
                layers
                    .iter()
                    .map(|(layer, saved)| (*layer, &saved[..pages]))
                    .collect()
            }
            _ => HashMap::new(),
        };
        let layers = state.kept.attention.iter().map(|(layer, cache)| {
            let known = known_layers.get(layer).copied().unwrap_or(&[]);
            let pages = cache.snapshot_bytes_up_to(&self.gpu.stream, ckpt.tokens.len(), known);
            (*layer, pages)
        });
        ckpt.kv_snapshot = Some(KvSnapshot::Bytes(layers.collect()));
        ckpt
    }

    pub fn restore_checkpoint(
        &self,
        state: &mut GpuState,
        ckpt: &PrefixCheckpoint,
        kv: Option<&PrefixCheckpoint>,
    ) {
        self.gpu
            .stream
            .synchronize()
            .expect("sync before restoring prefix checkpoint");
        state.pending = None;
        state.kept.position = ckpt.tokens.len();
        state.kept.fed_tokens = ckpt.tokens.clone();
        for (layer, mem) in &ckpt.delta_mem {
            if let Some(dl) = state.kept.delta.get_mut(layer) {
                dl.memory
                    .copy_from_host(&self.gpu.stream, mem)
                    .expect("restore DeltaNet memory");
            }
        }
        for (layer, hist) in &ckpt.delta_hist {
            if let Some(dl) = state.kept.delta.get_mut(layer) {
                dl.history
                    .copy_from_host(&self.gpu.stream, hist)
                    .expect("restore DeltaNet history");
            }
        }
        for (layer, recent_ids, hist) in &ckpt.ple {
            if let Some(ps) = state.kept.ple.get_mut(layer) {
                ps.recent_ids = recent_ids.clone();
                ps.history
                    .copy_from_host(&self.gpu.stream, hist)
                    .expect("restore PLE history");
            }
        }
        for (cache, (keys, values)) in state.kept.dflash.iter_mut().zip(&ckpt.dflash_kv) {
            cache
                .keys
                .copy_from_host(&self.gpu.stream, keys)
                .expect("restore DFlash keys");
            cache
                .values
                .copy_from_host(&self.gpu.stream, values)
                .expect("restore DFlash values");
        }
        let kv = match kv {
            Some(kv) => kv,
            None => return,
        };
        let pages = ckpt.tokens.len().div_ceil(KV_PAGE_TOKENS);
        for cache in state.kept.attention.values_mut() {
            cache.clear_pages(&self.gpu.stream);
        }
        match &kv.kv_snapshot {
            Some(KvSnapshot::Shared(layers)) => {
                for (layer, shared) in layers {
                    if let Some(cache) = state.kept.attention.get_mut(layer) {
                        cache.restore_shared_pages(&self.gpu.stream, &shared[..pages]);
                    }
                }
            }
            Some(KvSnapshot::Bytes(layers)) => {
                self.gpu
                    .make_room_for_kv(self.kv_bytes_for_tokens(ckpt.tokens.len()));
                for (layer, saved) in layers {
                    if let Some(cache) = state.kept.attention.get_mut(layer) {
                        cache.restore_bytes_pages(&self.gpu.stream, &saved[..pages]);
                    }
                }
            }
            None => panic!("a KV restore needs a checkpoint with a KV snapshot"),
        }
    }

    /// Free the chunk prefill scratch (idle after prefill) and use the freed VRAM
    /// to move any host-spilled KV pages back onto the card before decode starts.
    pub fn release_chunk_and_promote(&self, state: &mut GpuState) -> usize {
        let host_pages: usize = state
            .kept
            .attention
            .values()
            .map(|cache| cache.host_pages())
            .sum();
        if host_pages == 0 {
            self.gpu.restore_expert_vram();
            return 0;
        }
        if state.chunk.is_some() {
            self.gpu
                .stream
                .synchronize()
                .expect("sync before releasing chunk scratch");
            state.chunk = None;
            self.gpu
                .stream
                .synchronize()
                .expect("sync after releasing chunk scratch");
        }
        let mut promoted = 0usize;
        for cache in state.kept.attention.values_mut() {
            promoted += cache.promote_host_pages(&self.gpu.stream);
        }
        if promoted > 0 {
            self.gpu
                .stream
                .synchronize()
                .expect("sync after promoting KV pages");
            let left: usize = state
                .kept
                .attention
                .values()
                .map(|cache| cache.host_pages())
                .sum();
            eprintln!(
                "promoted {promoted} KV pages from pinned host to VRAM ({left} host pages left)"
            );
        }
        self.gpu.restore_expert_vram();
        promoted
    }

    pub fn expert_use(&self, state: &GpuState) -> ExpertUse {
        self.gpu.read_counts(&state.kept.experts)
    }

    pub fn pick_homes(&self, state: &GpuState) -> PickHomes {
        self.gpu.read_pick_homes(&state.kept.experts)
    }

    pub fn attention_read_bytes(&self, state: &GpuState) -> u64 {
        let layers = self
            .config
            .layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::Attention)
            .count();
        let width = key_value_width(&self.config);
        (layers * state.kept.position * width * KEYS_AND_VALUES * BF16_BYTES) as u64
    }

    pub fn start_timer(&self) {
        self.gpu.start_timer();
    }

    pub fn take_timings(&self) -> Timings {
        self.gpu.take_timings()
    }

    pub fn placement(&self) -> &Placement {
        self.gpu.placement()
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn draft_width(&self) -> usize {
        match (self.captures, &self.dflash, self.drafter) {
            (false, _, _) => 0,
            (true, Some(drafter), _) => drafter.config.block_size - 1,
            (true, None, true) => 1,
            (true, None, false) => 0,
        }
    }

    fn streams_len(&self) -> usize {
        self.config.hc_count * self.config.hidden_size
    }

    fn experts_count(&self) -> usize {
        self.tensor(&mlp_name(0, "gate.weight")).shape[0]
    }

    fn ple_history_len(&self) -> usize {
        (self.config.ple_conv_kernel_size - 1) * self.config.ngram_size
    }

    fn kept(&self) -> Kept {
        let context = self.gpu.stream.context();
        let mut ple = HashMap::new();
        for &layer in &self.config.ple_layers {
            let history = self.zeroed(self.streams_len() * self.ple_history_len());
            ple.insert(
                layer,
                PleState {
                    recent_ids: new_recent_ids(&self.config),
                    history,
                    saved: Vec::new(),
                },
            );
        }
        let delta_pool = self.delta_pool();
        Kept {
            position: 0,
            fed_tokens: Vec::new(),
            router_host: PinnedHostBuffer::zeroed(context, self.experts_count())
                .expect("pin the router's scores"),
            experts: self
                .gpu
                .expert_work(self.config.moe_intermediate_size, self.config.hidden_size)
                .expect("allocate the expert buffers"),
            ple,
            delta: self.delta_layers(&delta_pool),
            delta_pool,
            attention: self.attention_layers(),
            dflash: self.dflash_layers(),
        }
    }

    fn ensure_saved(&self, kept: &mut Kept, count: usize) {
        if !self.steps.delta {
            for layer in kept.delta.values_mut() {
                for _ in layer.saved.len()..count {
                    let memory = self.zeroed(layer.memory.len());
                    let history = self.zeroed(layer.history.len());
                    layer.saved.push((memory, history));
                }
            }
        }
        for state in kept.ple.values_mut() {
            for _ in state.saved.len()..count {
                let history = self.zeroed(state.history.len());
                state.saved.push(history);
            }
        }
    }

    fn new_round(&self, columns: usize, check: bool) -> Round {
        let context = self.gpu.stream.context();
        let hidden = self.config.hidden_size;
        let streams = self.streams_len() * columns;
        let rank = self
            .tensor(&format!("{FINAL_MIXER}.input_mix_weight_down.weight"))
            .shape[0];
        let mut ple = HashMap::new();
        let mut ple_rows = HashMap::new();
        for &layer in &self.config.ple_layers {
            let scratch = self.ple_scratch(layer, columns, check);
            let rows = PinnedHostBuffer::zeroed(context, scratch.embeddings.len())
                .expect("pin a PLE layer's rows");
            ple_rows.insert(layer, rows);
            ple.insert(layer, scratch);
        }
        Round {
            columns,
            graph: None,
            tail: None,
            draft_graph: None,
            inputs: Inputs {
                embedding: PinnedHostBuffer::zeroed(context, streams).expect("pin the embedding"),
                ple_rows,
                position: PinnedHostBuffer::zeroed(context, columns).expect("pin the position"),
                mtp_position: PinnedHostBuffer::zeroed(context, columns)
                    .expect("pin the MTP position"),
            },
            fuse: if self.drafter {
                Some(self.new_fuse(columns))
            } else {
                None
            },
            check: if check {
                Some(self.new_check(columns))
            } else {
                None
            },
            streams: self.zeroed(streams),
            spare: self.zeroed(streams),
            mix: Mix {
                normed: self.zeroed(streams),
                down: self.zeroed(rank * columns),
                low_rank: self.zeroed(rank * columns),
                up: self.zeroed(streams),
                mixed: self.zeroed(hidden * columns),
                inject_logits: self.zeroed(self.config.hc_count * columns),
                quantized: self.gpu.quantized(streams),
                normed_ready: false,
            },
            ple,
            delta: self.delta_scratch(columns, check),
            attention: self.attention_scratch(columns),
            moe: self.moe_scratch(columns),
            dflash: self
                .dflash
                .as_ref()
                .map(|drafter| self.new_dflash_round(&drafter.config, columns)),
        }
    }

    fn new_dflash_round(&self, config: &DflashConfig, columns: usize) -> DflashRound {
        let tap_width = config.tap_layers.len() * config.hidden;
        let key_width = dflash_key_value_width(config);
        DflashRound {
            taps: self.zeroed(tap_width * columns),
            context: self.zeroed(config.hidden * columns),
            normed: self.zeroed(config.hidden * columns),
            key_raw: self.zeroed(key_width * columns),
            key_normed: self.zeroed(key_width * columns),
            key: self.zeroed(key_width * columns),
            value: self.zeroed(key_width * columns),
            quantized: self.gpu.quantized(tap_width * columns),
        }
    }

    fn new_fuse(&self, columns: usize) -> Fuse {
        let streams = self.streams_len() * columns;
        Fuse {
            embedding: self.zeroed(streams),
            hidden: self.zeroed(streams),
            normed_embedding: self.zeroed(streams),
            embedding_fc: self.zeroed(streams),
            normed_hidden: self.zeroed(streams),
            hidden_fc: self.zeroed(streams),
            quantized: self.gpu.quantized(self.streams_len()),
        }
    }

    fn new_check(&self, columns: usize) -> Check {
        Check {
            logits: self.zeroed(columns * self.config.vocab_size),
            scores: PinnedHostBuffer::zeroed(
                self.gpu.stream.context(),
                columns * self.config.vocab_size,
            )
            .expect("pin the checked scores"),
            finals: self.zeroed(columns * self.streams_len()),
        }
    }

    fn quantized_input<'a>(
        &self,
        x: &DeviceBuffer<f32>,
        quantized: &'a mut Quantized,
    ) -> Option<&'a Quantized> {
        if !self.steps.dense {
            return None;
        }
        self.gpu.quantize(x, quantized);
        Some(&*quantized)
    }

    fn moe_scratch(&self, columns: usize) -> MoeScratch {
        let config = &self.config;
        let experts = self.experts_count();
        let shared = self
            .tensor(&mlp_name(0, "shared_expert.gate_proj.weight"))
            .shape[0];
        MoeScratch {
            router: self.zeroed(experts * columns),
            gate_up: self.zeroed(2 * config.moe_intermediate_size * columns),
            act: self.zeroed(config.moe_intermediate_size * columns),
            down: self.zeroed(config.hidden_size * columns),
            shared_gate: self.zeroed(shared * columns),
            shared_up: self.zeroed(shared * columns),
            shared_act: self.zeroed(shared * columns),
            shared_gate_logit: self.zeroed(columns),
            block: self.zeroed(config.hidden_size * columns),
            quantized: self.gpu.quantized(DENSE_INPUT_VALUES),
        }
    }

    fn delta_pool(&self) -> DeltaPool {
        let config = &self.config;
        let layers = self.delta_layer_indices();
        let heads_len = self.delta_heads_len();
        let heads = self.zeroed(layers.len() * heads_len);
        for (index, layer) in layers.iter().enumerate() {
            let first = index * heads_len;
            let value_heads = config.linear_num_value_heads;
            let mut a_log = self.gpu.view_of(&heads, first, value_heads);
            self.copy_back(&self.small[&delta_name(*layer, "A_log")], &mut a_log);
            let mut dt_bias = self.gpu.view_of(&heads, first + value_heads, value_heads);
            self.copy_back(&self.small[&delta_name(*layer, "dt_bias")], &mut dt_bias);
        }
        let logs = layers.len() * DELTA_LOG_COLUMNS * self.delta_channels();
        DeltaPool {
            memory: self.zeroed(layers.len() * self.delta_memory_len()),
            history: self.zeroed(layers.len() * self.delta_history_len()),
            qkv: self.zeroed(logs),
            conv: self.zeroed(logs),
            heads,
            shape: DeviceBuffer::from_host(
                &self.gpu.stream,
                &[
                    config.linear_num_value_heads as u32,
                    config.linear_num_key_heads as u32,
                    config.linear_key_head_dim as u32,
                    config.linear_value_head_dim as u32,
                ],
            )
            .expect("upload the DeltaNet shape"),
            sink: self.zeroed(1),
        }
    }

    fn delta_layer_indices(&self) -> Vec<usize> {
        (0..self.config.layer_kinds.len())
            .filter(|layer| self.layer_kind(*layer) == LayerKind::DeltaNet)
            .collect()
    }

    fn delta_layers(&self, pool: &DeltaPool) -> HashMap<usize, DeltaNetLayer> {
        let memory_len = self.delta_memory_len();
        let history_len = self.delta_history_len();
        let mut layers = HashMap::new();
        for (index, layer) in self.delta_layer_indices().into_iter().enumerate() {
            layers.insert(
                layer,
                DeltaNetLayer {
                    index,
                    memory: self
                        .gpu
                        .view_of(&pool.memory, index * memory_len, memory_len),
                    history: self
                        .gpu
                        .view_of(&pool.history, index * history_len, history_len),
                    saved: Vec::new(),
                },
            );
        }
        layers
    }

    fn delta_memory_len(&self) -> usize {
        let config = &self.config;
        config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim
    }

    fn delta_history_len(&self) -> usize {
        self.delta_channels() * (self.config.linear_conv_kernel_dim - 1)
    }

    fn delta_heads_len(&self) -> usize {
        let heads = self.config.linear_num_value_heads;
        2 * heads + 2 * CHUNK_COLUMNS * heads
    }

    fn delta_scratch(&self, columns: usize, saves: bool) -> DeltaNetScratch {
        let config = &self.config;
        let channels = self.delta_channels();
        let heads = config.linear_num_value_heads;
        let values = heads * config.linear_value_head_dim;
        DeltaNetScratch {
            qkv: self.zeroed(channels * columns),
            conv: self.zeroed(channels * columns),
            next_history: self.zeroed(channels * (config.linear_conv_kernel_dim - 1)),
            beta_logits: self.zeroed(heads * columns),
            decay_logits: self.zeroed(heads * columns),
            core: self.zeroed(values * columns),
            gate: self.zeroed(values * columns),
            normed: self.zeroed(values * columns),
            block: self.zeroed(config.hidden_size * columns),
            quantized: self.gpu.quantized(DENSE_INPUT_VALUES),
            saves,
        }
    }

    fn delta_channels(&self) -> usize {
        let key_size = self.config.linear_num_key_heads * self.config.linear_key_head_dim;
        let value_size = self.config.linear_num_value_heads * self.config.linear_value_head_dim;
        2 * key_size + value_size
    }

    fn attention_layers(&self) -> HashMap<usize, PagedAttentionLayer> {
        let width = key_value_width(&self.config);
        let mut layers = HashMap::new();
        for (layer, kind) in self.config.layer_kinds.iter().enumerate() {
            match kind {
                LayerKind::Attention => {
                    layers.insert(layer, self.attention_layer(width));
                }
                LayerKind::DeltaNet => (),
            }
        }
        if self.drafter {
            layers.insert(MTP_LAYER, self.attention_layer(width));
        }
        layers
    }

    fn dflash_layers(&self) -> Vec<DflashCache> {
        let config = match self.dflash.as_ref() {
            Some(drafter) => &drafter.config,
            None => return Vec::new(),
        };
        let width = dflash_key_value_width(config);
        let mut layers = Vec::new();
        for _ in 0..config.layers {
            layers.push(DflashCache::new(&self.gpu.stream, width));
        }
        layers
    }

    fn layer_kind(&self, layer: usize) -> LayerKind {
        match layer {
            MTP_LAYER => LayerKind::Attention,
            _ => self.config.layer_kinds[layer],
        }
    }

    fn kv_format(&self) -> KvFormat {
        let head_dim = self.config.head_dim;
        let kv_width = key_value_width(&self.config);
        let heads_per_kv = self.config.num_attention_heads / self.config.num_key_value_heads;
        if self.captures
            && head_dim == MAX_HEAD_DIM
            && heads_per_kv <= MAX_GQA_GROUP
            && kv_width.is_multiple_of(4)
        {
            KvFormat::Fp8
        } else {
            KvFormat::Fp16
        }
    }

    pub fn kv_bytes_for_tokens(&self, tokens: usize) -> usize {
        let layers = self
            .config
            .layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::Attention)
            .count();
        let width = key_value_width(&self.config);
        let slab = self.kv_format().slab_bytes(width, self.config.head_dim);
        layers * tokens.div_ceil(KV_PAGE_TOKENS) * 2 * slab
    }

    fn sync_graph_generation(&self, state: &mut GpuState) {
        let generation = self.gpu.expert_vram_generation();
        if state.graphs_generation == generation {
            return;
        }
        state.graphs_generation = generation;
        state.round.graph = None;
        state.round.tail = None;
        state.round.draft_graph = None;
        for round in state.rounds.values_mut() {
            round.graph = None;
            round.tail = None;
            round.draft_graph = None;
        }
        for round in state.checks.values_mut() {
            round.graph = None;
            round.tail = None;
            round.draft_graph = None;
        }
        if let Some(block) = state.block.as_mut() {
            block.graph = None;
        }
        if let Some(chunk) = state.chunk.as_mut() {
            chunk.full_graph = None;
            chunk.dflash_graph = None;
            if chunk.work.stage.is_some() {
                chunk.work.stage = None;
                chunk.work.stage = Some(self.gpu.expert_stage());
            }
            chunk.round.graph = None;
            chunk.round.tail = None;
            chunk.round.draft_graph = None;
        }
    }

    fn restage_moved_experts(&self, state: &mut GpuState) {
        if !self.gpu.take_homes_moved() {
            return;
        }
        if let Some(chunk) = state.chunk.as_mut() {
            chunk.full_graph = None;
            chunk.dflash_graph = None;
            if chunk.work.stage.take().is_some() {
                chunk.work.stage = Some(self.gpu.expert_stage());
            }
        }
    }

    fn attention_layer(&self, width: usize) -> PagedAttentionLayer {
        PagedAttentionLayer::with_format(
            &self.gpu.stream,
            width,
            self.config.head_dim,
            self.kv_format(),
        )
    }

    fn ensure_kv_pages(&self, kept: &mut Kept, count: usize) {
        if count == 0 {
            return;
        }
        let first_pos = kept.position;
        let needed = self.kv_bytes_for_tokens(count + KV_PAGE_TOKENS);
        self.gpu.make_room_for_kv(needed);
        let positions: Vec<u32> = (first_pos..first_pos + count).map(|p| p as u32).collect();
        for cache in kept.attention.values_mut() {
            cache.ensure_positions(&self.gpu.stream, &positions);
        }
    }

    fn attention_scratch(&self, columns: usize) -> AttentionScratch {
        let query = query_width(&self.config) * columns;
        let key_value = key_value_width(&self.config) * columns;
        AttentionScratch {
            positions: DeviceBuffer::<u32>::zeroed(&self.gpu.stream, columns)
                .expect("allocate the positions on the GPU"),
            query_gate: self.zeroed(2 * query),
            gate: self.zeroed(query),
            query_normed: self.zeroed(query),
            query: self.zeroed(query),
            key_raw: self.zeroed(key_value),
            key_normed: self.zeroed(key_value),
            key: self.zeroed(key_value),
            value: self.zeroed(key_value),
            core: self.zeroed(query),
            gated: self.zeroed(query),
            block: self.zeroed(self.config.hidden_size * columns),
            split_work: self.zeroed(
                columns
                    * self.config.num_attention_heads
                    * attn_splits(columns)
                    * ATTN_SPLIT_STRIDE,
            ),
            quantized: self.gpu.quantized(DENSE_INPUT_VALUES),
        }
    }

    fn ple_scratch(&self, layer: usize, columns: usize, saves: bool) -> PleScratch {
        let key_proj = self.tensor(&ple_name(layer, "key_proj.weight"));
        let value_proj = self.tensor(&ple_name(layer, "value_proj.weight"));
        let streams = self.streams_len() * columns;
        PleScratch {
            embeddings: self.zeroed(key_proj.shape[1] * columns),
            key: self.zeroed(key_proj.shape[0] * columns),
            value: self.zeroed(value_proj.shape[0] * columns),
            key_normed: self.zeroed(streams),
            query_normed: self.zeroed(streams),
            gated: self.zeroed(streams),
            conv_input: self.zeroed(streams),
            conv: self.zeroed(streams),
            sum: self.zeroed(streams),
            next_history: self.zeroed(self.streams_len() * self.ple_history_len()),
            saves,
        }
    }

    fn tensor(&self, name: &str) -> &Tensor {
        self.weights
            .tensor(name)
            .expect("the model reads only weights that its files hold")
    }

    fn zeroed(&self, len: usize) -> DeviceBuffer<f32> {
        match self.lent_buffer(len) {
            Some(buffer) => buffer,
            None => DeviceBuffer::<f32>::zeroed(&self.gpu.stream, len)
                .expect("allocate a buffer on the GPU"),
        }
    }

    fn lent_buffer(&self, len: usize) -> Option<DeviceBuffer<f32>> {
        match self.lent.borrow_mut().as_mut() {
            Some(lent) if lent.used + len <= lent.space.len() => {
                let buffer = self.gpu.view_of(&lent.space, lent.used, len);
                lent.used = (lent.used + len).next_multiple_of(LENT_ALIGN);
                Some(buffer)
            }
            _ => None,
        }
    }

    fn new_batch_round(&self, work: &ExpertChunkWork, columns: usize) -> Round {
        let space = self.gpu.view_of(&work.space, 0, work.space.len());
        *self.lent.borrow_mut() = Some(Lent { space, used: 0 });
        let round = self.new_round(columns, false);
        *self.lent.borrow_mut() = None;
        round
    }

    fn column<T: DeviceCopy>(
        &self,
        buffer: &DeviceBuffer<T>,
        index: usize,
        columns: usize,
    ) -> DeviceBuffer<T> {
        let len = buffer.len() / columns;
        self.gpu.view_of(buffer, index * len, len)
    }

    fn ple(
        &self,
        layer: usize,
        state: &mut PleState,
        scratch: &mut PleScratch,
        columns: usize,
        x: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) {
        self.ple_gated(layer, x, scratch, columns);
        self.ple_conv(layer, state, scratch, columns);
        self.add(&scratch.gated, &scratch.conv, &mut scratch.sum);
        self.add(x, &scratch.sum, out);
    }

    fn ple_gated(
        &self,
        layer: usize,
        x: &DeviceBuffer<f32>,
        scratch: &mut PleScratch,
        columns: usize,
    ) {
        self.gpu.multiply(
            &ple_name(layer, "key_proj.weight"),
            &scratch.embeddings,
            &mut scratch.key,
        );
        self.gpu.multiply(
            &ple_name(layer, "value_proj.weight"),
            &scratch.embeddings,
            &mut scratch.value,
        );
        self.rms_norm(
            &scratch.key,
            &ple_name(layer, "norm_key.weight"),
            self.config.hidden_size,
            &mut scratch.key_normed,
        );
        self.rms_norm(
            x,
            &ple_name(layer, "norm_query.weight"),
            self.config.hidden_size,
            &mut scratch.query_normed,
        );
        unsafe {
            self.gpu.module.ple_gated_value(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(scratch.gated.len() as u32),
                &scratch.key_normed,
                &scratch.query_normed,
                &scratch.value,
                columns as u32,
                &mut scratch.gated,
            )
        }
        .expect("launch ple_gated_value");
    }

    fn ple_conv(
        &self,
        layer: usize,
        state: &mut PleState,
        scratch: &mut PleScratch,
        columns: usize,
    ) {
        self.rms_norm(
            &scratch.gated,
            &ple_name(layer, "norm_conv.weight"),
            self.config.hidden_size,
            &mut scratch.conv_input,
        );
        let taps = &self.small[&ple_name(layer, "conv1d.weight")];
        if !scratch.saves {
            self.ple_conv_at_once(taps, state, scratch, columns);
            return;
        }
        for index in 0..columns {
            let conv_input = self.column(&scratch.conv_input, index, columns);
            let mut conv = self.column(&scratch.conv, index, columns);
            unsafe {
                self.gpu.module.conv_silu(
                    &self.gpu.stream,
                    LaunchConfig::for_num_elems(conv.len() as u32),
                    &conv_input,
                    taps,
                    self.config.ple_conv_kernel_size as u32,
                    self.config.ngram_size as u32,
                    &state.history,
                    &mut conv,
                )
            }
            .expect("launch conv_silu");
            unsafe {
                self.gpu.module.shift_history(
                    &self.gpu.stream,
                    LaunchConfig::for_num_elems(scratch.next_history.len() as u32),
                    &conv_input,
                    &state.history,
                    &mut scratch.next_history,
                )
            }
            .expect("launch shift_history");
            self.copy_back(&scratch.next_history, &mut state.history);
            if index + 1 < columns {
                self.copy_back(&state.history, &mut state.saved[index]);
            }
        }
    }

    fn ple_conv_at_once(
        &self,
        taps: &DeviceBuffer<f32>,
        state: &mut PleState,
        scratch: &mut PleScratch,
        columns: usize,
    ) {
        let channels = self.streams_len();
        unsafe {
            self.gpu.module.conv_silu_columns(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(scratch.conv.len() as u32),
                &scratch.conv_input,
                taps,
                self.config.ple_conv_kernel_size as u32,
                self.config.ngram_size as u32,
                &state.history,
                columns as u32,
                &mut scratch.conv,
            )
        }
        .expect("launch conv_silu_columns");
        unsafe {
            self.gpu.module.history_commit(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(channels as u32),
                &scratch.conv_input,
                self.ple_history_len() as u32,
                channels as u32,
                columns as u32,
                1,
                &mut state.history,
            )
        }
        .expect("launch history_commit");
    }

    fn rms_norm(
        &self,
        x: &DeviceBuffer<f32>,
        weight: &str,
        group: usize,
        out: &mut DeviceBuffer<f32>,
    ) {
        self.rms_norm_with(x, &self.small[weight], group, out);
    }

    fn rms_norm_with(
        &self,
        x: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        group: usize,
        out: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.rms_norm_groups(
                &self.gpu.stream,
                launch_blocks(x.len() / group, BLOCK_THREADS),
                x,
                weight,
                group as u32,
                self.config.rms_norm_eps,
                out,
            )
        }
        .expect("launch rms_norm_groups");
    }

    fn add(&self, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>) {
        unsafe {
            self.gpu.module.add(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                a,
                b,
                out,
            )
        }
        .expect("launch add");
    }

    fn hyper_mix(
        &self,
        mix: &mut Mix,
        columns: usize,
        layer: usize,
        name: &str,
        x: &DeviceBuffer<f32>,
    ) {
        let prefix = format!("{}.{name}", layer_prefix(layer));
        let down = format!("{prefix}.input_mix_weight_down.weight");
        let inject = format!("{prefix}.block_inject_weight.weight");
        if self.steps.dense
            && !mix.normed_ready
            && self.config.hidden_size.is_multiple_of(32)
            && self.gpu.is_dense(&down)
            && self.gpu.is_dense(&inject)
        {
            mix.normed_ready = false;
            self.gpu.rms_norm_quantize(
                x,
                &self.small[&format!("{prefix}.hc_norm.weight")],
                self.config.hidden_size,
                self.config.rms_norm_eps,
                &mut mix.normed,
                &mut mix.quantized,
            );
            self.gpu.multiply_dense_pair(
                &down,
                &inject,
                &mix.quantized,
                &mut mix.down,
                &mut mix.inject_logits,
            );
        } else {
            self.read_normed(mix, &prefix, x);
            match self.when_dense(&mix.quantized) {
                Some(q) if self.gpu.is_dense(&down) && self.gpu.is_dense(&inject) => {
                    self.gpu.multiply_dense_pair(
                        &down,
                        &inject,
                        q,
                        &mut mix.down,
                        &mut mix.inject_logits,
                    );
                }
                _ if self.steps.mix => {
                    self.gpu.multiply_pair(
                        &down,
                        &inject,
                        &mix.normed,
                        &mut mix.down,
                        &mut mix.inject_logits,
                    );
                }
                _ => {
                    self.gpu.multiply(&down, &mix.normed, &mut mix.down);
                    self.gpu
                        .multiply(&inject, &mix.normed, &mut mix.inject_logits);
                }
            }
        }
        self.finish_mix(mix, columns, &prefix);
    }

    fn final_mix(&self, state: &mut GpuState) {
        self.mix(&mut state.round.mix, 1, FINAL_MIXER, &state.streams);
    }

    pub fn scores(&self, state: &mut GpuState) -> Vec<f32> {
        self.gpu.host_time(Part::Scores, || {
            self.final_mix(state);
            self.lm_head(&state.round.mix, &mut state.logits);
            state
                .logits
                .to_host_vec(&self.gpu.stream)
                .expect("copy the scores back from the GPU")
        })
    }

    fn lm_head(&self, mix: &Mix, logits: &mut DeviceBuffer<f32>) {
        self.gpu
            .multiply_read(LM_HEAD, &mix.mixed, self.when_dense(&mix.quantized), logits);
    }

    fn mix(&self, mix: &mut Mix, columns: usize, prefix: &str, x: &DeviceBuffer<f32>) {
        let down_name = format!("{prefix}.input_mix_weight_down.weight");
        let use_fused = self.steps.dense
            && !mix.normed_ready
            && self.config.hidden_size.is_multiple_of(32)
            && self.gpu.is_dense_for(&down_name, columns);
        if use_fused {
            mix.normed_ready = false;
            self.gpu.rms_norm_quantize(
                x,
                &self.small[&format!("{prefix}.hc_norm.weight")],
                self.config.hidden_size,
                self.config.rms_norm_eps,
                &mut mix.normed,
                &mut mix.quantized,
            );
            self.gpu
                .multiply_dense(&down_name, &mix.quantized, &mut mix.down);
        } else {
            self.read_normed(mix, prefix, x);
            let quantized = self.when_dense(&mix.quantized);
            self.gpu
                .multiply_read(&down_name, &mix.normed, quantized, &mut mix.down);
        }
        self.finish_mix(mix, columns, prefix);
    }

    fn read_normed(&self, mix: &mut Mix, prefix: &str, x: &DeviceBuffer<f32>) {
        let ready = mix.normed_ready;
        mix.normed_ready = false;
        if !ready {
            self.rms_norm(
                x,
                &format!("{prefix}.hc_norm.weight"),
                self.config.hidden_size,
                &mut mix.normed,
            );
            self.quantized_input(&mix.normed, &mut mix.quantized);
        }
    }

    fn finish_mix(&self, mix: &mut Mix, columns: usize, prefix: &str) {
        let hc_count = self.config.hc_count as f32;
        let up_name = format!("{prefix}.input_mix_weight_up.weight");
        let use_fused = self.steps.dense
            && mix.down.len().is_multiple_of(32)
            && self.gpu.is_dense_for(&up_name, columns);
        if use_fused {
            self.gpu
                .scaled_silu_quantize(&mix.down, hc_count, &mut mix.quantized);
            self.gpu
                .multiply_dense(&up_name, &mix.quantized, &mut mix.up);
        } else {
            unsafe {
                self.gpu.module.scaled_silu(
                    &self.gpu.stream,
                    LaunchConfig::for_num_elems(mix.down.len() as u32),
                    &mix.down,
                    hc_count,
                    &mut mix.low_rank,
                )
            }
            .expect("launch scaled_silu");
            let quantized = if self.steps.dense
                && mix.low_rank.len().is_multiple_of(32)
                && self.gpu.is_dense_tiles(&up_name)
            {
                self.quantized_input(&mix.low_rank, &mut mix.quantized)
            } else {
                None
            };
            match quantized {
                Some(q) => self.gpu.multiply_dense(&up_name, q, &mut mix.up),
                None => self.gpu.multiply(&up_name, &mix.low_rank, &mut mix.up),
            }
        }
        unsafe {
            self.gpu.module.hyper_mix_sum(
                &self.gpu.stream,
                LaunchConfig::for_num_elems((mix.mixed.len() / FLOATS_PER_QUAD) as u32),
                &mix.up,
                &mix.normed,
                hc_count,
                columns as u32,
                &mut mix.mixed,
                mix.quantized.words_mut(),
            )
        }
        .expect("launch hyper_mix_sum");
    }

    fn when_dense<'a>(&self, quantized: &'a Quantized) -> Option<&'a Quantized> {
        if self.steps.dense {
            Some(quantized)
        } else {
            None
        }
    }

    fn inject(
        &self,
        x: &DeviceBuffer<f32>,
        block: &DeviceBuffer<f32>,
        logits: &DeviceBuffer<f32>,
        columns: usize,
        out: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.hyper_inject(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                x,
                block,
                logits,
                self.config.hc_count as f32,
                columns as u32,
                out,
            )
        }
        .expect("launch hyper_inject");
    }

    fn run_layer(&self, kept: &mut Kept, round: &mut Round, layer: usize) {
        let columns = round.columns;
        let next_read = self.next_read_norm(layer, round.check.as_ref());
        let Round {
            streams,
            spare,
            mix,
            ple,
            delta,
            attention,
            moe,
            dflash,
            ..
        } = round;
        if self.config.ple_layers.contains(&layer) {
            let state = kept
                .ple
                .get_mut(&layer)
                .expect("a PLE layer has a PLE state");
            let scratch = ple.get_mut(&layer).expect("a PLE layer has PLE scratch");
            self.ple(layer, state, scratch, columns, streams, spare);
            self.copy_back(spare, streams);
            self.gpu.mark(Part::Ple);
        }
        self.hyper_mix(mix, columns, layer, "attn_hyper_connection", streams);
        self.gpu.mark(Part::Mixes);
        self.save_tap(dflash, layer, columns, &mix.mixed);
        let quantized = self.when_dense(&mix.quantized);
        let block = self.block_output(
            layer, kept, delta, attention, columns, &mix.mixed, quantized,
        );
        if self.steps.mix {
            let mlp_read = format!(
                "{}.mlp_hyper_connection.hc_norm.weight",
                layer_prefix(layer)
            );
            self.inject_norm(mix, streams, block, spare, &mlp_read);
        } else {
            self.inject(streams, block, &mix.inject_logits, columns, spare);
        }
        self.hyper_mix(mix, columns, layer, "mlp_hyper_connection", spare);
        self.gpu.mark(Part::Mixes);
        self.moe(
            kept,
            moe,
            layer,
            &mix.mixed,
            self.when_dense(&mix.quantized),
        );
        match next_read {
            Some(norm) if self.steps.mix => {
                self.inject_norm(mix, spare, &moe.block, streams, &norm)
            }
            _ => self.inject(spare, &moe.block, &mix.inject_logits, columns, streams),
        }
        self.gpu.mark(Part::Mixes);
    }

    fn inject_norm(
        &self,
        mix: &mut Mix,
        x: &DeviceBuffer<f32>,
        block: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        norm: &str,
    ) {
        unsafe {
            self.gpu.module.hyper_inject_norm(
                &self.gpu.stream,
                launch_blocks(mix.inject_logits.len(), BLOCK_THREADS),
                x,
                block,
                &mix.inject_logits,
                &self.small[norm],
                self.config.rms_norm_eps,
                out,
                &mut mix.normed,
                mix.quantized.words_mut(),
            )
        }
        .expect("launch hyper_inject_norm");
        mix.normed_ready = true;
    }

    fn next_read_norm(&self, layer: usize, check: Option<&Check>) -> Option<String> {
        let layers = self.config.layer_kinds.len();
        let next = layer.saturating_add(1);
        if next == layers {
            return check.map(|_| format!("{FINAL_MIXER}.hc_norm.weight"));
        }
        if next >= layers || self.config.ple_layers.contains(&next) {
            return None;
        }
        Some(format!(
            "{}.attn_hyper_connection.hc_norm.weight",
            layer_prefix(next)
        ))
    }

    fn save_tap(
        &self,
        dflash: &mut Option<DflashRound>,
        layer: usize,
        columns: usize,
        mixed: &DeviceBuffer<f32>,
    ) {
        let round = match dflash.as_mut() {
            Some(round) => round,
            None => return,
        };
        let config = &self
            .dflash
            .as_ref()
            .expect("a round with DFlash taps has a DFlash drafter")
            .config;
        let hidden = config.hidden;
        let row_width = config.tap_layers.len() * hidden;
        for (slot, tap) in config.tap_layers.iter().enumerate() {
            if *tap != layer {
                continue;
            }
            for index in 0..columns {
                let source = self.column(mixed, index, columns);
                let first = index * row_width + slot * hidden;
                let mut target = self.gpu.view_of(&round.taps, first, hidden);
                self.copy_back(&source, &mut target);
            }
            self.gpu.mark(Part::TapsAndFill);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn block_output<'a>(
        &self,
        layer: usize,
        kept: &mut Kept,
        delta: &'a mut DeltaNetScratch,
        attention: &'a mut AttentionScratch,
        columns: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) -> &'a DeviceBuffer<f32> {
        match self.layer_kind(layer) {
            LayerKind::DeltaNet => {
                let state = kept
                    .delta
                    .get_mut(&layer)
                    .expect("the model has a DeltaNet state for this layer");
                if self.steps.delta {
                    self.delta_net_pooled(
                        layer,
                        state,
                        &kept.delta_pool,
                        delta,
                        columns,
                        x,
                        quantized,
                    );
                } else {
                    self.delta_net(layer, state, delta, columns, x, quantized);
                }
                &delta.block
            }
            LayerKind::Attention => {
                let cache = kept
                    .attention
                    .get_mut(&layer)
                    .expect("the model has an attention cache for this layer");
                self.attention(layer, cache, attention, columns, x, quantized);
                &attention.block
            }
        }
    }

    fn delta_net(
        &self,
        layer: usize,
        state: &mut DeltaNetLayer,
        delta: &mut DeltaNetScratch,
        columns: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        self.gpu.multiply_read_pair(
            &delta_name(layer, "in_proj_qkv.weight"),
            &delta_name(layer, "in_proj_z.weight"),
            x,
            quantized,
            &mut delta.qkv,
            &mut delta.gate,
        );
        self.gpu.multiply_read_pair(
            &delta_name(layer, "in_proj_b.weight"),
            &delta_name(layer, "in_proj_a.weight"),
            x,
            quantized,
            &mut delta.beta_logits,
            &mut delta.decay_logits,
        );
        self.gpu.mark(Part::DeltaProjection);
        self.delta_conv(layer, state, delta, columns);
        self.delta_step(layer, state, delta, columns);
        let out_name = delta_name(layer, "out_proj.weight");
        let norm_weight = &self.small[&delta_name(layer, "norm.weight")];
        if self.steps.dense
            && norm_weight.len().is_multiple_of(32)
            && self.gpu.is_dense_for(&out_name, columns)
        {
            self.gpu.gated_rms_norm_quantize(
                &delta.core,
                &delta.gate,
                norm_weight,
                self.config.rms_norm_eps,
                &mut delta.quantized,
            );
            self.gpu.mark(Part::DeltaConvStep);
            self.gpu
                .multiply_dense(&out_name, &delta.quantized, &mut delta.block);
        } else {
            self.delta_gated_norm(layer, delta);
            self.gpu.mark(Part::DeltaConvStep);
            let quantized = self.quantized_input(&delta.normed, &mut delta.quantized);
            self.gpu
                .multiply_read(&out_name, &delta.normed, quantized, &mut delta.block);
        }
        self.gpu.mark(Part::DeltaProjection);
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_net_pooled(
        &self,
        layer: usize,
        state: &mut DeltaNetLayer,
        pool: &DeltaPool,
        delta: &mut DeltaNetScratch,
        columns: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        let mut logs = self.delta_logs(pool, delta, state.index, columns);
        self.gpu.multiply_read_pair(
            &delta_name(layer, "in_proj_qkv.weight"),
            &delta_name(layer, "in_proj_z.weight"),
            x,
            quantized,
            &mut logs.qkv,
            &mut delta.gate,
        );
        let value_heads = self.config.linear_num_value_heads;
        let mut beta = self
            .gpu
            .view_of(&logs.heads, 2 * value_heads, columns * value_heads);
        let mut decay = self.gpu.view_of(
            &logs.heads,
            2 * value_heads + CHUNK_COLUMNS * value_heads,
            columns * value_heads,
        );
        self.gpu.multiply_read_pair(
            &delta_name(layer, "in_proj_b.weight"),
            &delta_name(layer, "in_proj_a.weight"),
            x,
            quantized,
            &mut beta,
            &mut decay,
        );
        self.gpu.mark(Part::DeltaProjection);
        self.delta_conv_pooled(layer, state, pool, &mut logs, delta, columns);
        self.delta_step_pooled(state, pool, &logs, delta, columns);
        let out_name = delta_name(layer, "out_proj.weight");
        let norm_weight = &self.small[&delta_name(layer, "norm.weight")];
        if self.steps.dense
            && norm_weight.len().is_multiple_of(32)
            && self.gpu.is_dense_for(&out_name, columns)
        {
            self.gpu.gated_rms_norm_quantize(
                &delta.core,
                &delta.gate,
                norm_weight,
                self.config.rms_norm_eps,
                &mut delta.quantized,
            );
            self.gpu.mark(Part::DeltaConvStep);
            self.gpu
                .multiply_dense(&out_name, &delta.quantized, &mut delta.block);
        } else {
            self.delta_gated_norm(layer, delta);
            self.gpu.mark(Part::DeltaConvStep);
            let quantized = self.quantized_input(&delta.normed, &mut delta.quantized);
            self.gpu
                .multiply_read(&out_name, &delta.normed, quantized, &mut delta.block);
        }
        self.gpu.mark(Part::DeltaProjection);
    }

    fn delta_logs(
        &self,
        pool: &DeltaPool,
        delta: &DeltaNetScratch,
        index: usize,
        columns: usize,
    ) -> DeltaLogs {
        let len = columns * self.delta_channels();
        let heads_len = self.delta_heads_len();
        let heads = self.gpu.view_of(&pool.heads, index * heads_len, heads_len);
        if columns > DELTA_LOG_COLUMNS {
            return DeltaLogs {
                qkv: self.gpu.view_of(&delta.qkv, 0, len),
                conv: self.gpu.view_of(&delta.conv, 0, len),
                heads,
            };
        }
        let first = index * DELTA_LOG_COLUMNS * self.delta_channels();
        DeltaLogs {
            qkv: self.gpu.view_of(&pool.qkv, first, len),
            conv: self.gpu.view_of(&pool.conv, first, len),
            heads,
        }
    }

    fn delta_conv_pooled(
        &self,
        layer: usize,
        state: &mut DeltaNetLayer,
        pool: &DeltaPool,
        logs: &mut DeltaLogs,
        delta: &DeltaNetScratch,
        columns: usize,
    ) {
        let taps = &self.small[&delta_name(layer, "conv1d.weight")];
        let kernel_size = self.config.linear_conv_kernel_dim as u32;
        let channels = self.delta_channels();
        unsafe {
            self.gpu.module.conv_silu_columns(
                &self.gpu.stream,
                LaunchConfig::for_num_elems((columns * channels) as u32),
                &logs.qkv,
                taps,
                kernel_size,
                NO_DILATION,
                &state.history,
                columns as u32,
                &mut logs.conv,
            )
        }
        .expect("launch conv_silu_columns");
        unsafe {
            self.gpu.module.delta_unit_heads(
                &self.gpu.stream,
                launch_blocks(
                    columns * 2 * self.config.linear_num_key_heads,
                    UNIT_HEAD_THREADS,
                ),
                &pool.shape,
                columns as u32,
                &mut logs.conv,
            )
        }
        .expect("launch delta_unit_heads");
        self.gpu.mark(Part::DeltaConvStep);
        if !delta.saves {
            unsafe {
                self.gpu.module.history_commit(
                    &self.gpu.stream,
                    LaunchConfig::for_num_elems(channels as u32),
                    &logs.qkv,
                    kernel_size - 1,
                    channels as u32,
                    columns as u32,
                    1,
                    &mut state.history,
                )
            }
            .expect("launch history_commit");
        }
    }

    fn delta_step_pooled(
        &self,
        state: &mut DeltaNetLayer,
        pool: &DeltaPool,
        logs: &DeltaLogs,
        delta: &mut DeltaNetScratch,
        columns: usize,
    ) {
        let state_values = state.memory.len() + state.history.len();
        self.gpu
            .count_reads(READS_AND_WRITES * state_values * F32_BYTES);
        let mode = if delta.saves {
            DELTA_WINDOW
        } else {
            DELTA_STEP
        };
        let value_heads = self.config.linear_num_value_heads;
        unsafe {
            self.gpu.module.delta_net_columns(
                &self.gpu.stream,
                launch_blocks(value_heads * DELTA_SLICES, BLOCK_THREADS),
                &logs.conv,
                &logs.heads,
                &pool.shape,
                columns as u32,
                mode,
                &mut state.memory,
                &mut delta.core,
            )
        }
        .expect("launch delta_net_columns");
        self.gpu.mark(Part::DeltaConvStep);
    }

    fn delta_conv(
        &self,
        layer: usize,
        state: &mut DeltaNetLayer,
        delta: &mut DeltaNetScratch,
        columns: usize,
    ) {
        let taps = &self.small[&delta_name(layer, "conv1d.weight")];
        let kernel_size = self.config.linear_conv_kernel_dim as u32;
        for index in 0..columns {
            let qkv = self.column(&delta.qkv, index, columns);
            let mut conv = self.column(&delta.conv, index, columns);
            unsafe {
                self.gpu.module.conv_silu(
                    &self.gpu.stream,
                    LaunchConfig::for_num_elems(conv.len() as u32),
                    &qkv,
                    taps,
                    kernel_size,
                    NO_DILATION,
                    &state.history,
                    &mut conv,
                )
            }
            .expect("launch conv_silu");
            unsafe {
                self.gpu.module.shift_history(
                    &self.gpu.stream,
                    LaunchConfig::for_num_elems(delta.next_history.len() as u32),
                    &qkv,
                    &state.history,
                    &mut delta.next_history,
                )
            }
            .expect("launch shift_history");
            self.copy_back(&delta.next_history, &mut state.history);
            if delta.saves && index + 1 < columns {
                self.gpu.mark(Part::DeltaConvStep);
                self.copy_back(&state.history, &mut state.saved[index].1);
                self.gpu.mark(Part::DeltaKeep);
            }
        }
        self.gpu.mark(Part::DeltaConvStep);
    }

    fn delta_step(
        &self,
        layer: usize,
        state: &mut DeltaNetLayer,
        delta: &mut DeltaNetScratch,
        columns: usize,
    ) {
        let a_log = &self.small[&delta_name(layer, "A_log")];
        let dt_bias = &self.small[&delta_name(layer, "dt_bias")];
        let state_values = state.memory.len() + state.history.len();
        self.gpu
            .count_reads(READS_AND_WRITES * state_values * F32_BYTES);
        for index in 0..columns {
            let conv = self.column(&delta.conv, index, columns);
            let beta = self.column(&delta.beta_logits, index, columns);
            let decay = self.column(&delta.decay_logits, index, columns);
            let mut core = self.column(&delta.core, index, columns);
            unsafe {
                self.gpu.module.delta_net_step(
                    &self.gpu.stream,
                    launch_blocks(beta.len() * DELTA_SLICES, BLOCK_THREADS),
                    &conv,
                    &beta,
                    &decay,
                    a_log,
                    dt_bias,
                    &mut state.memory,
                    &mut core,
                )
            }
            .expect("launch delta_net_step");
            if delta.saves && index + 1 < columns {
                self.gpu.mark(Part::DeltaConvStep);
                self.copy_back(&state.memory, &mut state.saved[index].0);
                self.gpu.mark(Part::DeltaKeep);
            }
        }
        self.gpu.mark(Part::DeltaConvStep);
    }

    fn delta_gated_norm(&self, layer: usize, delta: &mut DeltaNetScratch) {
        let weight = &self.small[&delta_name(layer, "norm.weight")];
        unsafe {
            self.gpu.module.gated_rms_norm(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(delta.normed.len() as u32),
                &delta.core,
                &delta.gate,
                weight,
                self.config.rms_norm_eps,
                &mut delta.normed,
            )
        }
        .expect("launch gated_rms_norm");
    }

    fn attention(
        &self,
        layer: usize,
        cache: &mut PagedAttentionLayer,
        scratch: &mut AttentionScratch,
        columns: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        self.gpu.multiply_read(
            &attention_name(layer, "q_proj.weight"),
            x,
            quantized,
            &mut scratch.query_gate,
        );
        self.split_query_gate_rms_norm(&attention_name(layer, "q_norm.weight"), scratch);
        self.gpu.multiply_read_pair(
            &attention_name(layer, "k_proj.weight"),
            &attention_name(layer, "v_proj.weight"),
            x,
            quantized,
            &mut scratch.key_raw,
            &mut scratch.value,
        );
        self.rms_norm(
            &scratch.key_raw,
            &attention_name(layer, "k_norm.weight"),
            self.config.head_dim,
            &mut scratch.key_normed,
        );
        self.gpu.mark(Part::AttentionProjection);
        if self.steps.attention && layer != MTP_LAYER {
            self.attention_columns(cache, scratch);
        } else {
            for index in 0..columns {
                self.attention_column(cache, scratch, index, columns);
            }
        }
        self.mul_sigmoid(scratch);
        self.gpu.mark(Part::AttentionAttend);
        let quantized = self.quantized_input(&scratch.gated, &mut scratch.quantized);
        self.gpu.multiply_read(
            &attention_name(layer, "o_proj.weight"),
            &scratch.gated,
            quantized,
            &mut scratch.block,
        );
        self.gpu.mark(Part::AttentionProjection);
    }

    fn attention_column(
        &self,
        cache: &mut PagedAttentionLayer,
        scratch: &mut AttentionScratch,
        index: usize,
        columns: usize,
    ) {
        let position = self.column(&scratch.positions, index, columns);
        let query_normed = self.column(&scratch.query_normed, index, columns);
        let mut query = self.column(&scratch.query, index, columns);
        let key_normed = self.column(&scratch.key_normed, index, columns);
        let mut key = self.column(&scratch.key, index, columns);
        self.rotary_qk_columns(
            &query_normed,
            &key_normed,
            self.config.head_dim,
            &position,
            &mut query,
            &mut key,
        );
        let value = self.column(&scratch.value, index, columns);
        if cache.format() == KvFormat::Fp8 {
            self.kv_append_paged_fp8_pair(&key, &value, &position, cache);
        } else {
            self.kv_append_paged(&key, &position, &cache.keys_ptrs);
            self.kv_append_paged(&value, &position, &cache.values_ptrs);
        }
        let mut core = self.column(&scratch.core, index, columns);
        let mut split = self.gpu.view_of(
            &scratch.split_work,
            0,
            self.config.num_attention_heads * attn_splits(1) * ATTN_SPLIT_STRIDE,
        );
        self.attend_paged(&query, cache, &position, &mut core, &mut split);
    }

    fn attention_columns(&self, cache: &mut PagedAttentionLayer, scratch: &mut AttentionScratch) {
        let head_dim = self.config.head_dim;
        self.rotary_qk_columns(
            &scratch.query_normed,
            &scratch.key_normed,
            head_dim,
            &scratch.positions,
            &mut scratch.query,
            &mut scratch.key,
        );
        if cache.format() == KvFormat::Fp8 {
            self.kv_append_paged_fp8_pair(&scratch.key, &scratch.value, &scratch.positions, cache);
        } else {
            self.kv_append_paged_columns(&scratch.key, &scratch.positions, &cache.keys_ptrs);
            self.kv_append_paged_columns(&scratch.value, &scratch.positions, &cache.values_ptrs);
        }
        self.attend_paged_columns(
            &scratch.query,
            cache,
            &scratch.positions,
            scratch.positions.len(),
            &mut scratch.core,
            &mut scratch.split_work,
        );
    }

    fn split_query_gate_rms_norm(&self, weight_name: &str, scratch: &mut AttentionScratch) {
        let weight = &self.small[weight_name];
        let total_heads = scratch.query_normed.len() / self.config.head_dim;
        unsafe {
            self.gpu.module.split_query_gate_rms_norm(
                &self.gpu.stream,
                launch_blocks(total_heads, 32),
                &scratch.query_gate,
                weight,
                self.config.rms_norm_eps,
                &mut scratch.query_normed,
                &mut scratch.gate,
            )
        }
        .expect("launch split_query_gate_rms_norm");
    }

    fn rotary_qk_columns(
        &self,
        q_in: &DeviceBuffer<f32>,
        k_in: &DeviceBuffer<f32>,
        head_dim: usize,
        positions: &DeviceBuffer<u32>,
        q_out: &mut DeviceBuffer<f32>,
        k_out: &mut DeviceBuffer<f32>,
    ) {
        let total = (q_out.len() + k_out.len()) as u32;
        unsafe {
            self.gpu.module.rotary_qk_columns(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(total),
                q_in,
                k_in,
                &self.inv_freq,
                positions,
                head_dim as u32,
                q_out,
                k_out,
            )
        }
        .expect("launch rotary_qk_columns");
    }

    fn rotary_with(
        &self,
        values: &DeviceBuffer<f32>,
        inv_freq: &DeviceBuffer<f32>,
        head_dim: usize,
        position: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.rotary(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                values,
                inv_freq,
                position,
                head_dim as u32,
                out,
            )
        }
        .expect("launch rotary");
    }

    fn kv_append_paged(
        &self,
        src: &DeviceBuffer<f32>,
        position: &DeviceBuffer<u32>,
        ptrs: &DeviceBuffer<u64>,
    ) {
        unsafe {
            self.gpu.module.kv_append_paged(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(src.len() as u32),
                src,
                position,
                ptrs,
            )
        }
        .expect("launch kv_append_paged");
    }

    fn kv_append_paged_fp8_pair(
        &self,
        keys: &DeviceBuffer<f32>,
        values: &DeviceBuffer<f32>,
        positions: &DeviceBuffer<u32>,
        cache: &PagedAttentionLayer,
    ) {
        let kv_heads = self.config.num_key_value_heads;
        let blocks = positions.len() * kv_heads * 2;
        unsafe {
            self.gpu.module.kv_append_paged_fp8_columns(
                &self.gpu.stream,
                launch_blocks(blocks, 32),
                keys,
                values,
                positions,
                &cache.keys_ptrs,
                &cache.values_ptrs,
                self.config.head_dim as u32,
            )
        }
        .expect("launch kv_append_paged_fp8_columns");
    }

    fn kv_append_paged_columns(
        &self,
        src: &DeviceBuffer<f32>,
        positions: &DeviceBuffer<u32>,
        ptrs: &DeviceBuffer<u64>,
    ) {
        unsafe {
            self.gpu.module.kv_append_paged_columns(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(src.len() as u32),
                src,
                positions,
                ptrs,
            )
        }
        .expect("launch kv_append_paged_columns");
    }

    fn attend_paged_gqa(
        &self,
        query: &DeviceBuffer<f32>,
        cache: &PagedAttentionLayer,
        positions: &DeviceBuffer<u32>,
        columns: usize,
        core: &mut DeviceBuffer<f32>,
        split_work: &mut DeviceBuffer<f32>,
    ) -> bool {
        let head_dim = self.config.head_dim;
        let kv_width = key_value_width(&self.config);
        let q_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let heads_per_kv = q_heads / kv_heads;
        let splits = attn_splits(columns);
        if head_dim != MAX_HEAD_DIM || heads_per_kv > MAX_GQA_GROUP || !kv_width.is_multiple_of(2) {
            return false;
        }
        if cache.format() == KvFormat::Fp8 {
            unsafe {
                self.gpu.module.attend_paged_gqa_prefill_split_fp8(
                    &self.gpu.stream,
                    launch_blocks(
                        columns.div_ceil(PREFILL8_Q_COLS) * kv_heads * splits,
                        PREFILL8_ATTN_THREADS,
                    ),
                    query,
                    &cache.keys_ptrs,
                    &cache.values_ptrs,
                    kv_width as u32,
                    positions,
                    splits as u32,
                    split_work,
                )
            }
            .expect("launch attend_paged_gqa_prefill_split_fp8");
        } else if columns >= PREFILL_ATTN_MIN_COLS {
            unsafe {
                self.gpu.module.attend_paged_gqa_prefill_split(
                    &self.gpu.stream,
                    launch_blocks(
                        columns.div_ceil(PREFILL_Q_COLS) * kv_heads * splits,
                        PREFILL_ATTN_THREADS,
                    ),
                    query,
                    &cache.keys_ptrs,
                    &cache.values_ptrs,
                    kv_width as u32,
                    positions,
                    splits as u32,
                    split_work,
                )
            }
            .expect("launch attend_paged_gqa_prefill_split");
        } else {
            unsafe {
                self.gpu.module.attend_paged_gqa_split(
                    &self.gpu.stream,
                    launch_blocks(columns * kv_heads * splits, head_dim),
                    query,
                    &cache.keys_ptrs,
                    &cache.values_ptrs,
                    kv_width as u32,
                    positions,
                    splits as u32,
                    split_work,
                )
            }
            .expect("launch attend_paged_gqa_split");
        }
        unsafe {
            self.gpu.module.attend_paged_gqa_reduce(
                &self.gpu.stream,
                launch_blocks(columns * q_heads, head_dim),
                split_work,
                positions,
                splits as u32,
                core,
            )
        }
        .expect("launch attend_paged_gqa_reduce");
        true
    }

    fn attend_paged(
        &self,
        query: &DeviceBuffer<f32>,
        cache: &PagedAttentionLayer,
        position: &DeviceBuffer<u32>,
        core: &mut DeviceBuffer<f32>,
        split_work: &mut DeviceBuffer<f32>,
    ) {
        if self.attend_paged_gqa(query, cache, position, 1, core, split_work) {
            return;
        }
        let head_dim = self.config.head_dim;
        unsafe {
            self.gpu.module.attend_paged(
                &self.gpu.stream,
                launch_blocks(core.len() / head_dim, head_dim),
                query,
                &cache.keys_ptrs,
                &cache.values_ptrs,
                head_dim as u32,
                key_value_width(&self.config) as u32,
                position,
                core,
            )
        }
        .expect("launch attend_paged");
    }

    fn attend_paged_columns(
        &self,
        query: &DeviceBuffer<f32>,
        cache: &PagedAttentionLayer,
        positions: &DeviceBuffer<u32>,
        columns: usize,
        core: &mut DeviceBuffer<f32>,
        split_work: &mut DeviceBuffer<f32>,
    ) {
        if self.attend_paged_gqa(query, cache, positions, columns, core, split_work) {
            return;
        }
        let head_dim = self.config.head_dim;
        unsafe {
            self.gpu.module.attend_paged_columns(
                &self.gpu.stream,
                launch_blocks(core.len() / head_dim, head_dim),
                query,
                &cache.keys_ptrs,
                &cache.values_ptrs,
                head_dim as u32,
                key_value_width(&self.config) as u32,
                positions,
                core,
            )
        }
        .expect("launch attend_paged_columns");
    }

    fn kv_append_ring(
        &self,
        src: &DeviceBuffer<f32>,
        position: &DeviceBuffer<u32>,
        cache: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.kv_append_ring(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(src.len() as u32),
                src,
                position,
                cache,
            )
        }
        .expect("launch kv_append_ring");
    }

    fn attend_ring(&self, config: &DflashConfig, cache: &DflashCache, block: &mut Block) {
        unsafe {
            self.gpu.module.attend_ring_split(
                &self.gpu.stream,
                launch_blocks(config.heads * RING_SPLITS, ROUND_WIDTH * WARP_SIZE),
                &block.query,
                &cache.keys,
                &cache.values,
                config.head_dim as u32,
                cache.width as u32,
                &block.positions,
                &mut block.split_work,
            )
        }
        .expect("launch attend_ring_split");
        unsafe {
            self.gpu.module.join_ring_splits(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(block.core.len() as u32),
                &block.split_work,
                config.head_dim as u32,
                &mut block.core,
            )
        }
        .expect("launch join_ring_splits");
    }

    fn rotary_columns(
        &self,
        values: &DeviceBuffer<f32>,
        inv_freq: &DeviceBuffer<f32>,
        head_dim: usize,
        positions: &DeviceBuffer<u32>,
        out: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.rotary_columns(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                values,
                inv_freq,
                positions,
                head_dim as u32,
                out,
            )
        }
        .expect("launch rotary_columns");
    }

    fn kv_append_ring_columns(
        &self,
        src: &DeviceBuffer<f32>,
        positions: &DeviceBuffer<u32>,
        cache: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.kv_append_ring_columns(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(src.len() as u32),
                src,
                positions,
                cache,
            )
        }
        .expect("launch kv_append_ring_columns");
    }

    fn mul_sigmoid(&self, scratch: &mut AttentionScratch) {
        unsafe {
            self.gpu.module.mul_sigmoid(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(scratch.gated.len() as u32),
                &scratch.core,
                &scratch.gate,
                &mut scratch.gated,
            )
        }
        .expect("launch mul_sigmoid");
    }

    fn moe(
        &self,
        kept: &mut Kept,
        scratch: &mut MoeScratch,
        layer: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        self.router(scratch, layer, x, quantized);
        match self.tensor(&mlp_name(layer, "experts.gate_up_proj")).dtype {
            Dtype::U8 => {
                self.gpu.mark(Part::Router);
                self.shared_expert(scratch, layer, x, quantized);
                self.gpu.mark(Part::SharedExpert);
                self.moe_batched(&mut kept.experts, scratch, layer, x);
            }
            Dtype::Bf16 => {
                self.read_router(&mut kept.router_host, &scratch.router);
                let chosen = pick_experts(&self.config, kept.router_host.to_vec());
                self.moe_one_by_one(scratch, layer, &chosen, x, quantized);
            }
            other => panic!("experts are {}, want BF16 or U8", other.name()),
        }
    }

    fn copy_to_host(&self, from: &DeviceBuffer<f32>, host: &mut PinnedHostBuffer<f32>) {
        assert_eq!(
            from.len(),
            host.len(),
            "a copy to the host keeps its length"
        );
        unsafe {
            memcpy_dtoh_async(
                host.as_mut_ptr(),
                from.cu_deviceptr(),
                host.len() * F32_BYTES,
                self.gpu.stream.cu_stream(),
            )
        }
        .expect("copy values back to the host");
    }

    fn read_router(&self, host: &mut PinnedHostBuffer<f32>, router: &DeviceBuffer<f32>) {
        self.copy_to_host(router, host);
        self.gpu
            .stream
            .synchronize()
            .expect("wait for the router's scores");
    }

    fn moe_batched(
        &self,
        experts: &mut ExpertWork,
        scratch: &mut MoeScratch,
        layer: usize,
        x: &DeviceBuffer<f32>,
    ) {
        let group = mlp_name(layer, "experts");
        let on_host =
            self.steps.cpu_experts && !group.starts_with(MTP_PREFIX) && self.gpu.host_fits(experts);
        let tiles = self.steps.expert_tiles
            && layer != MTP_LAYER
            && tiles_fit(self.config.moe_intermediate_size, self.config.hidden_size);
        if on_host {
            self.gpu
                .choose_experts_split(&group, &scratch.router, x, experts);
        } else {
            self.gpu
                .choose_experts(&group, &scratch.router, tiles, experts);
        }
        if tiles {
            self.gpu.multiply_expert_tiles(&group, x, experts);
        } else {
            self.gpu.multiply_experts(&group, x, experts);
        }
        if on_host {
            self.gpu.merge_host_experts(experts);
        }
        self.gpu.combine_experts(
            experts,
            &scratch.down,
            &scratch.shared_gate_logit,
            &mut scratch.block,
        );
        self.gpu.mark(Part::Experts);
    }

    fn moe_one_by_one(
        &self,
        scratch: &mut MoeScratch,
        layer: usize,
        chosen: &[(usize, f32)],
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        scratch
            .block
            .zero_async(&self.gpu.stream)
            .expect("zero the MoE block");
        for &(number, weight) in chosen {
            self.routed_expert(scratch, layer, number, x);
            self.add_scaled(&scratch.down, weight, &mut scratch.block);
        }
        self.shared_expert(scratch, layer, x, quantized);
        self.add_sigmoid_scaled(
            &scratch.down,
            &scratch.shared_gate_logit,
            &mut scratch.block,
        );
    }

    fn routed_expert(
        &self,
        scratch: &mut MoeScratch,
        layer: usize,
        number: usize,
        x: &DeviceBuffer<f32>,
    ) {
        let inner = self.config.moe_intermediate_size;
        self.expert_multiply(
            &mlp_name(layer, "experts.gate_up_proj"),
            number,
            x,
            &mut scratch.gate_up,
        );
        self.swiglu(&scratch.gate_up, &scratch.gate_up, inner, &mut scratch.act);
        self.expert_multiply(
            &mlp_name(layer, "experts.down_proj"),
            number,
            &scratch.act,
            &mut scratch.down,
        );
    }

    fn router(
        &self,
        scratch: &mut MoeScratch,
        layer: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        self.gpu.multiply_read_pair(
            &mlp_name(layer, "gate.weight"),
            &mlp_name(layer, "shared_expert_gate.weight"),
            x,
            quantized,
            &mut scratch.router,
            &mut scratch.shared_gate_logit,
        );
    }

    fn shared_expert(
        &self,
        scratch: &mut MoeScratch,
        layer: usize,
        x: &DeviceBuffer<f32>,
        quantized: Option<&Quantized>,
    ) {
        self.gpu.multiply_read_pair(
            &mlp_name(layer, "shared_expert.gate_proj.weight"),
            &mlp_name(layer, "shared_expert.up_proj.weight"),
            x,
            quantized,
            &mut scratch.shared_gate,
            &mut scratch.shared_up,
        );
        let down_name = mlp_name(layer, "shared_expert.down_proj.weight");
        let shared_cols = scratch.down.len() / self.config.hidden_size;
        if self.steps.dense
            && scratch.shared_act.len().is_multiple_of(32)
            && self.gpu.is_dense_for(&down_name, shared_cols)
        {
            self.gpu.swiglu_quantize(
                &scratch.shared_gate,
                &scratch.shared_up,
                &mut scratch.shared_act,
                &mut scratch.quantized,
            );
            self.gpu
                .multiply_dense(&down_name, &scratch.quantized, &mut scratch.down);
        } else {
            self.swiglu(
                &scratch.shared_gate,
                &scratch.shared_up,
                0,
                &mut scratch.shared_act,
            );
            let quantized = self.quantized_input(&scratch.shared_act, &mut scratch.quantized);
            self.gpu.multiply_read(
                &down_name,
                &scratch.shared_act,
                quantized,
                &mut scratch.down,
            );
        }
    }

    fn expert_multiply(
        &self,
        name: &str,
        number: usize,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) {
        let tensor = self.tensor(name);
        match tensor.dtype {
            Dtype::Bf16 => {
                let rows = tensor.shape[1];
                let cols = tensor.shape[2];
                let expert_len = rows * cols * BF16_BYTES;
                let bytes = self
                    .weights
                    .bytes(name)
                    .expect("the set holds the bytes of each of its tensors");
                let from = number * expert_len;
                self.gpu
                    .multiply_bf16_expert(&bytes[from..from + expert_len], rows, cols, x, y);
            }
            other => panic!("{name} is {}, want BF16", other.name()),
        }
    }

    fn swiglu(
        &self,
        gate: &DeviceBuffer<f32>,
        up: &DeviceBuffer<f32>,
        up_offset: usize,
        act: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.swiglu(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(act.len() as u32),
                gate,
                up,
                up_offset as u32,
                act,
            )
        }
        .expect("launch swiglu");
    }

    fn add_scaled(&self, y: &DeviceBuffer<f32>, scale: f32, out: &mut DeviceBuffer<f32>) {
        unsafe {
            self.gpu.module.add_scaled(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                y,
                scale,
                out,
            )
        }
        .expect("launch add_scaled");
    }

    fn add_sigmoid_scaled(
        &self,
        y: &DeviceBuffer<f32>,
        gate_logit: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) {
        unsafe {
            self.gpu.module.add_sigmoid_scaled(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                y,
                gate_logit,
                out,
            )
        }
        .expect("launch add_sigmoid_scaled");
    }

    fn stage_round(&self, kept: &mut Kept, round: &mut Round, tokens: &[u32]) {
        self.stage_head(kept.position, &mut round.inputs, tokens);
        self.stage_ple_rows(kept, &mut round.inputs, tokens);
    }

    fn stage_head(&self, position: usize, inputs: &mut Inputs, tokens: &[u32]) {
        let streams = self.streams_len();
        for (index, &token) in tokens.iter().enumerate() {
            inputs.embedding[index * streams..(index + 1) * streams]
                .copy_from_slice(&embedding_streams(&self.config, &self.weights, token));
            inputs.position[index] = (position + index) as u32;
            inputs.mtp_position[index] = (position + index).saturating_sub(1) as u32;
        }
    }

    fn stage_ple_rows(&self, kept: &mut Kept, inputs: &mut Inputs, tokens: &[u32]) {
        if self.steps.stage_rows {
            self.gpu.host_time(Part::StageRows, || {
                self.stage_rows_at_once(kept, inputs, tokens)
            });
        } else {
            self.gpu.host_time(Part::Stage, || {
                self.stage_rows_per_token(kept, inputs, tokens)
            });
        }
    }

    fn stage_rows_at_once(&self, kept: &mut Kept, inputs: &mut Inputs, tokens: &[u32]) {
        for (layer, state) in kept.ple.iter_mut() {
            let rows = ple_rows_of_round(
                &self.config,
                &self.weights,
                &self.ngram_tables[layer],
                &mut state.recent_ids,
                tokens,
            );
            let pinned = inputs
                .ple_rows
                .get_mut(layer)
                .expect("a PLE layer has pinned rows");
            pinned[..rows.len()].copy_from_slice(&rows);
        }
    }

    fn stage_rows_per_token(&self, kept: &mut Kept, inputs: &mut Inputs, tokens: &[u32]) {
        for (index, &token) in tokens.iter().enumerate() {
            for (layer, state) in kept.ple.iter_mut() {
                let rows = ple_embeddings(
                    &self.config,
                    &self.weights,
                    *layer,
                    &mut state.recent_ids,
                    token,
                );
                let row = rows.len();
                inputs
                    .ple_rows
                    .get_mut(layer)
                    .expect("a PLE layer has pinned rows")[index * row..(index + 1) * row]
                    .copy_from_slice(&rows);
            }
        }
    }

    fn upload_inputs(&self, round: &mut Round) {
        self.upload_head(round);
        self.upload_ple_rows(round);
    }

    fn upload_head(&self, round: &mut Round) {
        self.upload(&round.inputs.embedding, &mut round.streams);
        self.upload_fuse_embedding(round);
        self.upload(&round.inputs.position, &mut round.attention.positions);
    }

    fn upload_ple_rows(&self, round: &mut Round) {
        for (layer, rows) in &round.inputs.ple_rows {
            let scratch = round
                .ple
                .get_mut(layer)
                .expect("a PLE layer has PLE scratch");
            self.upload(rows, &mut scratch.embeddings);
        }
    }

    fn upload_fuse_embedding(&self, round: &mut Round) {
        let fuse = match round.fuse.as_mut() {
            Some(fuse) => fuse,
            None => return,
        };
        self.upload(&round.inputs.embedding, &mut fuse.embedding);
    }

    fn copy_back<T: DeviceCopy>(&self, source: &DeviceBuffer<T>, target: &mut DeviceBuffer<T>) {
        assert_eq!(
            source.len(),
            target.len(),
            "a device copy's buffers differ in length"
        );
        unsafe {
            memcpy_dtod_async(
                target.cu_deviceptr(),
                source.cu_deviceptr(),
                target.len() * std::mem::size_of::<T>(),
                self.gpu.stream.cu_stream(),
            )
        }
        .expect("copy a buffer back on the GPU");
    }

    fn upload<T: DeviceCopy>(&self, host: &PinnedHostBuffer<T>, device: &mut DeviceBuffer<T>) {
        assert_eq!(
            host.len(),
            device.len(),
            "a pinned input and its device buffer differ in length"
        );
        unsafe {
            memcpy_htod_async(
                device.cu_deviceptr(),
                host.as_ptr(),
                host.len() * std::mem::size_of::<T>(),
                self.gpu.stream.cu_stream(),
            )
        }
        .expect("upload an input to the GPU");
    }

    fn run_round(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>) {
        self.run_layers(kept, round, 0..self.config.layer_kinds.len());
        self.run_after_layers(kept, round, out);
    }

    fn run_layers(&self, kept: &mut Kept, round: &mut Round, layers: Range<usize>) {
        for layer in layers {
            self.run_layer(kept, round, layer);
        }
    }

    fn run_after_layers(&self, kept: &mut Kept, round: &mut Round, out: &mut DeviceBuffer<f32>) {
        self.run_dflash_fill(kept, round);
        self.run_check(round);
        self.gather_hidden(round, out);
        let last = self.column(&round.streams, round.columns - 1, round.columns);
        self.copy_back(&last, out);
        self.run_mtp(kept, round);
    }

    fn fill_context(&self, drafter: &Dflash, fill: &mut DflashRound) {
        let quantized = self.quantized_input(&fill.taps, &mut fill.quantized);
        self.gpu.multiply_read(
            &format!("{DFLASH_PREFIX}fc.weight"),
            &fill.taps,
            quantized,
            &mut fill.context,
        );
        self.rms_norm_with(
            &fill.context,
            &drafter.small[&format!("{DFLASH_PREFIX}hidden_norm.weight")],
            drafter.config.hidden,
            &mut fill.normed,
        );
    }

    fn run_dflash_fill(&self, kept: &mut Kept, round: &mut Round) {
        let drafter = match self.dflash.as_ref() {
            Some(drafter) => drafter,
            None => return,
        };
        let columns = round.columns;
        let fill = match round.dflash.as_mut() {
            Some(fill) => fill,
            None => return,
        };
        let positions = &round.attention.positions;
        let config = &drafter.config;
        self.fill_context(drafter, fill);
        let quantized = self.quantized_input(&fill.normed, &mut fill.quantized);
        for (layer, cache) in kept.dflash.iter_mut().enumerate() {
            self.gpu.multiply_read(
                &dflash_layer_name(layer, "self_attn.k_proj.weight"),
                &fill.normed,
                quantized,
                &mut fill.key_raw,
            );
            self.rms_norm_with(
                &fill.key_raw,
                &drafter.small[&dflash_layer_name(layer, "self_attn.k_norm.weight")],
                config.head_dim,
                &mut fill.key_normed,
            );
            self.gpu.multiply_read(
                &dflash_layer_name(layer, "self_attn.v_proj.weight"),
                &fill.normed,
                quantized,
                &mut fill.value,
            );
            if self.steps.attention {
                self.rotary_columns(
                    &fill.key_normed,
                    &drafter.inv_freq,
                    config.head_dim,
                    positions,
                    &mut fill.key,
                );
                self.kv_append_ring_columns(&fill.key, positions, &mut cache.keys);
                self.kv_append_ring_columns(&fill.value, positions, &mut cache.values);
            } else {
                for index in 0..columns {
                    let position = self.column(positions, index, columns);
                    let normed = self.column(&fill.key_normed, index, columns);
                    let mut key = self.column(&fill.key, index, columns);
                    self.rotary_with(
                        &normed,
                        &drafter.inv_freq,
                        config.head_dim,
                        &position,
                        &mut key,
                    );
                    self.kv_append_ring(&key, &position, &mut cache.keys);
                    let value = self.column(&fill.value, index, columns);
                    self.kv_append_ring(&value, &position, &mut cache.values);
                }
            }
        }
        self.gpu.mark(Part::TapsAndFill);
    }

    fn run_check(&self, round: &mut Round) {
        let check = match round.check.as_mut() {
            Some(check) => check,
            None => return,
        };
        self.copy_back(&round.streams, &mut check.finals);
        self.mix(&mut round.mix, round.columns, FINAL_MIXER, &round.streams);
        self.lm_head(&round.mix, &mut check.logits);
        self.copy_to_host(&check.logits, &mut check.scores);
        self.gpu.mark(Part::Head);
    }

    fn gather_hidden(&self, round: &mut Round, previous: &DeviceBuffer<f32>) {
        let fuse = match round.fuse.as_mut() {
            Some(fuse) => fuse,
            None => return,
        };
        let streams = self.streams_len();
        let columns = round.columns;
        let mut first = self.column(&fuse.hidden, 0, columns);
        self.copy_back(previous, &mut first);
        if columns > 1 {
            let before = self.gpu.view_of(&round.streams, 0, streams * (columns - 1));
            let mut rest = self
                .gpu
                .view_of(&fuse.hidden, streams, streams * (columns - 1));
            self.copy_back(&before, &mut rest);
        }
    }

    fn fuse(&self, round: &mut Round) {
        let fuse = match round.fuse.as_mut() {
            Some(fuse) => fuse,
            None => return,
        };
        let columns = round.columns;
        self.rms_norm(
            &fuse.embedding,
            "mtp.pre_fc_norm_embedding.weight",
            self.config.hidden_size,
            &mut fuse.normed_embedding,
        );
        self.rms_norm(
            &fuse.hidden,
            "mtp.pre_fc_norm_hidden.weight",
            self.streams_len(),
            &mut fuse.normed_hidden,
        );
        for index in 0..columns {
            let normed = self.column(&fuse.normed_embedding, index, columns);
            let quantized = self.quantized_input(&normed, &mut fuse.quantized);
            let mut embedding = self.column(&fuse.embedding_fc, index, columns);
            self.gpu.multiply_read(
                "mtp.fc_embedding.weight",
                &normed,
                quantized,
                &mut embedding,
            );
            let normed = self.column(&fuse.normed_hidden, index, columns);
            let quantized = self.quantized_input(&normed, &mut fuse.quantized);
            let mut hidden = self.column(&fuse.hidden_fc, index, columns);
            self.gpu
                .multiply_read("mtp.fc_hidden.weight", &normed, quantized, &mut hidden);
        }
        self.add(&fuse.hidden_fc, &fuse.embedding_fc, &mut round.streams);
    }

    fn run_mtp(&self, kept: &mut Kept, round: &mut Round) {
        if round.fuse.is_none() {
            return;
        }
        self.upload(&round.inputs.mtp_position, &mut round.attention.positions);
        self.fuse(round);
        self.run_layer(kept, round, MTP_LAYER);
    }

    fn capture_round(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        out: &mut DeviceBuffer<f32>,
    ) -> TokenGraph {
        let capture = self.gpu.begin_capture();
        self.upload_inputs(round);
        self.run_round(kept, round, out);
        self.gpu
            .end_capture(capture)
            .expect("capture the round's graph")
    }

    fn capture_head(&self, kept: &mut Kept, round: &mut Round, split: usize) -> TokenGraph {
        let capture = self.gpu.begin_capture();
        self.upload_head(round);
        self.run_layers(kept, round, 0..split);
        self.gpu
            .end_capture(capture)
            .expect("capture the round's head graph")
    }

    fn capture_tail(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        out: &mut DeviceBuffer<f32>,
        split: usize,
    ) -> TokenGraph {
        let capture = self.gpu.begin_capture();
        self.upload_ple_rows(round);
        self.run_layers(kept, round, split..self.config.layer_kinds.len());
        self.run_after_layers(kept, round, out);
        self.gpu
            .end_capture(capture)
            .expect("capture the round's tail graph")
    }

    fn feed_lane(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        out: &mut DeviceBuffer<f32>,
        tokens: &[u32],
        capture: bool,
    ) {
        let position = kept.position;
        self.gpu.host_time(Part::Stage, || {
            self.stage_head(position, &mut round.inputs, tokens)
        });
        let split = if capture && self.steps.stage_overlap {
            self.config.ple_layers.iter().copied().min()
        } else {
            None
        };
        match split {
            Some(split) => self.feed_overlapped(kept, round, out, tokens, split),
            None => self.feed_whole(kept, round, out, tokens, capture),
        }
        self.finish_round(kept, tokens.len());
    }

    fn feed_whole(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        out: &mut DeviceBuffer<f32>,
        tokens: &[u32],
        capture: bool,
    ) {
        self.stage_ple_rows(kept, &mut round.inputs, tokens);
        if capture {
            if round.graph.is_none() {
                round.graph = Some(
                    self.gpu
                        .host_time(Part::Capture, || self.capture_round(kept, round, out)),
                );
            }
            let graph = round.graph.as_ref().expect("the round's graph is captured");
            self.gpu.launch_graph(graph);
        } else {
            self.upload_inputs(round);
            self.run_round(kept, round, out);
        }
    }

    fn feed_overlapped(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        out: &mut DeviceBuffer<f32>,
        tokens: &[u32],
        split: usize,
    ) {
        if round.graph.is_none() {
            let head = self
                .gpu
                .host_time(Part::Capture, || self.capture_head(kept, round, split));
            let tail = self
                .gpu
                .host_time(Part::Capture, || self.capture_tail(kept, round, out, split));
            round.graph = Some(head);
            round.tail = Some(tail);
        }
        let head = round
            .graph
            .as_ref()
            .expect("the round's head graph is captured");
        self.gpu.launch_graph(head);
        self.stage_ple_rows(kept, &mut round.inputs, tokens);
        let tail = round
            .tail
            .as_ref()
            .expect("the round's tail graph is captured");
        self.gpu.launch_graph(tail);
    }

    fn finish_round(&self, kept: &mut Kept, columns: usize) {
        self.gpu.stream.synchronize().expect("wait for the GPU");
        self.gpu.check_host_experts();
        if self.steps.swaps_on() {
            self.gpu.swap_round(&kept.experts);
        }
        self.gpu.note_homes_moved();
        kept.position += columns;
    }

    fn feed_in_round(&self, state: &mut GpuState, tokens: &[u32], capture: bool) {
        if tokens.len() == 1 {
            self.feed_lane(
                &mut state.kept,
                &mut state.round,
                &mut state.streams,
                tokens,
                capture,
            );
            return;
        }
        let columns = tokens.len();
        let mut round = state
            .rounds
            .remove(&columns)
            .unwrap_or_else(|| self.new_round(columns, false));
        self.feed_lane(
            &mut state.kept,
            &mut round,
            &mut state.streams,
            tokens,
            capture,
        );
        state.rounds.insert(columns, round);
    }

    fn feed_round_with(&self, state: &mut GpuState, tokens: &[u32], capture: bool) {
        assert!(
            (1..=ROUND_WIDTH).contains(&tokens.len()),
            "a round holds 1 to {ROUND_WIDTH} tokens, got {}",
            tokens.len()
        );
        check_round_limit(state.kept.position, tokens.len());
        self.settle(state);
        self.ensure_kv_pages(&mut state.kept, tokens.len());
        self.sync_graph_generation(state);
        state.kept.fed_tokens.extend_from_slice(tokens);
        if self.captures {
            self.feed_in_round(state, tokens, capture);
        } else {
            for token in tokens {
                self.feed_in_round(state, std::slice::from_ref(token), false);
            }
        }
    }

    pub fn feed(&self, state: &mut GpuState, token: u32) {
        self.feed_round(state, &[token]);
    }

    pub fn feed_round(&self, state: &mut GpuState, tokens: &[u32]) {
        self.feed_round_with(state, tokens, self.captures);
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_layer(&self, work: &ExpertChunkWork, layer: usize) {
        if let Some(stage) = work.stage.as_ref() {
            self.gpu.start_stage(stage, &mlp_name(layer, "experts"));
        }
    }

    fn run_chunk_layers(
        &self,
        state: &mut GpuState,
        chunk: &mut ChunkScratch,
        round_tail: &mut Option<Round>,
        tokens_len: usize,
        run_dflash: bool,
        profile: bool,
    ) {
        let streams_len = self.streams_len();
        let hidden = self.config.hidden_size;
        let experts = self.experts_count();
        let mut dense_ms = 0.0f64;
        let mut ple_ms = 0.0f64;
        let mut mix_ms = 0.0f64;
        let mut block_ms = 0.0f64;
        let mut delta_ms = 0.0f64;
        let mut attn_ms = 0.0f64;
        let mut moe_ms = 0.0f64;
        let mut experts_ms = 0.0f64;
        let mut choose_ms = 0.0f64;
        let mut multiply_ms = 0.0f64;
        let mut post_ms = 0.0f64;
        let chunk_started = std::time::Instant::now();
        let batch_count = tokens_len.div_ceil(CHUNK_COLUMNS);
        let layers = self.config.layer_kinds.len();
        self.stage_layer(&chunk.work, 0);
        for layer in 0..layers {
            let mut tok_off = 0usize;
            let dense_started = std::time::Instant::now();
            for m in 0..batch_count {
                let w_m = if (m + 1) * CHUNK_COLUMNS <= tokens_len {
                    CHUNK_COLUMNS
                } else {
                    tokens_len - m * CHUNK_COLUMNS
                };
                let (r, micro_m) = if w_m == CHUNK_COLUMNS {
                    (&mut chunk.round, &mut chunk.micro[m])
                } else {
                    (
                        round_tail.as_mut().expect("tail round"),
                        chunk.tail_micro.as_mut().expect("tail micro"),
                    )
                };
                let mut s_view =
                    self.gpu
                        .view_of(&chunk.streams, tok_off * streams_len, w_m * streams_len);
                let ple_started = std::time::Instant::now();
                if self.config.ple_layers.contains(&layer) {
                    let ple_state = state
                        .kept
                        .ple
                        .get_mut(&layer)
                        .expect("a PLE layer has a PLE state");
                    let scratch = r.ple.get_mut(&layer).expect("a PLE layer has PLE scratch");
                    let src_ple = &micro_m.ple_rows[&layer];
                    self.copy_back(src_ple, &mut scratch.embeddings);
                    self.ple(layer, ple_state, scratch, w_m, &s_view, &mut r.spare);
                    self.copy_back(&r.spare, &mut s_view);
                }
                if profile {
                    self.gpu.stream.synchronize().expect("profile sync");
                    ple_ms += ple_started.elapsed().as_secs_f64() * 1000.0;
                }
                let mix_started = std::time::Instant::now();
                self.hyper_mix(&mut r.mix, w_m, layer, "attn_hyper_connection", &s_view);
                if run_dflash
                    && let (Some(df), Some(saved_taps)) =
                        (r.dflash.as_mut(), micro_m.dflash_taps.as_mut())
                {
                    std::mem::swap(&mut df.taps, saved_taps);
                    self.save_tap(&mut r.dflash, layer, w_m, &r.mix.mixed);
                    let df2 = match r.dflash.as_mut() {
                        Some(df2) => df2,
                        None => unreachable!(),
                    };
                    std::mem::swap(&mut df2.taps, saved_taps);
                }
                if profile {
                    self.gpu.stream.synchronize().expect("profile sync");
                    mix_ms += mix_started.elapsed().as_secs_f64() * 1000.0;
                }
                let block_started = std::time::Instant::now();
                self.copy_back(&micro_m.positions, &mut r.attention.positions);
                let block = self.block_output(
                    layer,
                    &mut state.kept,
                    &mut r.delta,
                    &mut r.attention,
                    w_m,
                    &r.mix.mixed,
                    self.when_dense(&r.mix.quantized),
                );
                if profile {
                    self.gpu.stream.synchronize().expect("profile sync");
                    let elapsed = block_started.elapsed().as_secs_f64() * 1000.0;
                    block_ms += elapsed;
                    match self.config.layer_kinds[layer] {
                        LayerKind::DeltaNet => delta_ms += elapsed,
                        LayerKind::Attention => attn_ms += elapsed,
                    }
                }
                let mix_started = std::time::Instant::now();
                if self.steps.mix {
                    let mlp_read = format!(
                        "{}.mlp_hyper_connection.hc_norm.weight",
                        layer_prefix(layer)
                    );
                    self.inject_norm(&mut r.mix, &s_view, block, &mut r.spare, &mlp_read);
                } else {
                    self.inject(&s_view, block, &r.mix.inject_logits, w_m, &mut r.spare);
                }
                self.hyper_mix(&mut r.mix, w_m, layer, "mlp_hyper_connection", &r.spare);
                self.copy_back(&r.spare, &mut s_view);
                self.copy_back(&r.mix.inject_logits, &mut micro_m.inject_logits);
                if profile {
                    self.gpu.stream.synchronize().expect("profile sync");
                    mix_ms += mix_started.elapsed().as_secs_f64() * 1000.0;
                }
                let moe_started = std::time::Instant::now();
                let mut mlp_view =
                    self.gpu
                        .view_of(&chunk.mlp_inputs, tok_off * hidden, w_m * hidden);
                self.copy_back(&r.mix.mixed, &mut mlp_view);
                let quantized = self.when_dense(&r.mix.quantized);
                self.router(&mut r.moe, layer, &r.mix.mixed, quantized);
                let mut router_view =
                    self.gpu
                        .view_of(&chunk.router, tok_off * experts, w_m * experts);
                self.copy_back(&r.moe.router, &mut router_view);
                self.shared_expert(&mut r.moe, layer, &r.mix.mixed, quantized);
                let mut shared_view =
                    self.gpu
                        .view_of(&chunk.shared_out, tok_off * hidden, w_m * hidden);
                self.copy_back(&r.moe.down, &mut shared_view);
                let mut gate_view = self.gpu.view_of(&chunk.shared_gate_logit, tok_off, w_m);
                self.copy_back(&r.moe.shared_gate_logit, &mut gate_view);
                if profile {
                    self.gpu.stream.synchronize().expect("profile sync");
                    moe_ms += moe_started.elapsed().as_secs_f64() * 1000.0;
                }
                tok_off += w_m;
            }
            if profile {
                self.gpu.stream.synchronize().expect("profile sync");
                dense_ms += dense_started.elapsed().as_secs_f64() * 1000.0;
            }
            let experts_started = std::time::Instant::now();
            let group = mlp_name(layer, "experts");
            let router_view = self.gpu.view_of(&chunk.router, 0, tokens_len * experts);
            let mlp_in_view = self.gpu.view_of(&chunk.mlp_inputs, 0, tokens_len * hidden);
            let shared_view = self.gpu.view_of(&chunk.shared_out, 0, tokens_len * hidden);
            let gate_view = self.gpu.view_of(&chunk.shared_gate_logit, 0, tokens_len);
            let mut moe_out_view = self.gpu.view_of(&chunk.moe_out, 0, tokens_len * hidden);
            self.gpu
                .choose_experts_chunk(&group, &router_view, tokens_len, &mut chunk.work);
            if profile {
                self.gpu.stream.synchronize().expect("profile sync");
                choose_ms += experts_started.elapsed().as_secs_f64() * 1000.0;
            }
            let multiply_started = std::time::Instant::now();
            if self.chunk_tiles() {
                self.gpu
                    .multiply_experts_chunk_tiles(&group, &mlp_in_view, &mut chunk.work);
            } else {
                self.gpu
                    .multiply_experts_chunk(&group, &mlp_in_view, &mut chunk.work);
            }
            if profile {
                self.gpu.stream.synchronize().expect("profile sync");
                multiply_ms += multiply_started.elapsed().as_secs_f64() * 1000.0;
            }
            self.gpu.combine_experts_chunk(
                &chunk.work,
                &shared_view,
                &gate_view,
                &mut moe_out_view,
            );
            if profile {
                self.gpu.stream.synchronize().expect("profile sync");
                experts_ms += experts_started.elapsed().as_secs_f64() * 1000.0;
            }
            if layer + 1 < layers {
                self.stage_layer(&chunk.work, layer + 1);
            }
            let post_started = std::time::Instant::now();
            let mut tok_off = 0usize;
            for m in 0..batch_count {
                let w_m = if (m + 1) * CHUNK_COLUMNS <= tokens_len {
                    CHUNK_COLUMNS
                } else {
                    tokens_len - m * CHUNK_COLUMNS
                };
                let (r, micro_m) = if w_m == CHUNK_COLUMNS {
                    (&mut chunk.round, &chunk.micro[m])
                } else {
                    (
                        round_tail.as_mut().expect("tail round"),
                        chunk.tail_micro.as_ref().expect("tail micro"),
                    )
                };
                let mut s_view =
                    self.gpu
                        .view_of(&chunk.streams, tok_off * streams_len, w_m * streams_len);
                let moe_view = self
                    .gpu
                    .view_of(&chunk.moe_out, tok_off * hidden, w_m * hidden);
                self.inject(
                    &s_view,
                    &moe_view,
                    &micro_m.inject_logits,
                    w_m,
                    &mut r.spare,
                );
                self.copy_back(&r.spare, &mut s_view);
                tok_off += w_m;
            }
            if profile {
                self.gpu.stream.synchronize().expect("profile sync");
                post_ms += post_started.elapsed().as_secs_f64() * 1000.0;
            }
        }
        let last_view =
            self.gpu
                .view_of(&chunk.streams, (tokens_len - 1) * streams_len, streams_len);
        self.copy_back(&last_view, &mut state.streams);
        if profile {
            self.gpu.stream.synchronize().expect("profile sync");
            let total_ms = chunk_started.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "chunk profile: tokens={} total={:.1}ms dense={:.1}ms ple={:.1}ms mix={:.1}ms block={:.1}ms delta={:.1}ms attn={:.1}ms moe_dense={:.1}ms experts={:.1}ms (choose={:.1}ms multiply={:.1}ms) post={:.1}ms other={:.1}ms",
                tokens_len,
                total_ms,
                dense_ms,
                ple_ms,
                mix_ms,
                block_ms,
                delta_ms,
                attn_ms,
                moe_ms,
                experts_ms,
                choose_ms,
                multiply_ms,
                post_ms,
                total_ms - dense_ms - experts_ms - post_ms
            );
        }
    }

    fn chunk_rows(&self, kept: &Kept, tokens: &[u32]) -> ChunkRows {
        let mut layers = HashMap::new();
        for (layer, ple) in &kept.ple {
            let ids_before = ple.recent_ids.clone();
            let mut recent_ids = ids_before.clone();
            let rows = ple_rows_of_round(
                &self.config,
                &self.weights,
                &self.ngram_tables[layer],
                &mut recent_ids,
                tokens,
            );
            layers.insert(*layer, LayerRows { ids_before, rows });
        }
        ChunkRows {
            tokens: tokens.to_vec(),
            layers,
        }
    }

    fn rows_fit(rows: &ChunkRows, kept: &Kept, tokens: &[u32]) -> bool {
        rows.tokens.starts_with(tokens)
            && kept
                .ple
                .iter()
                .all(|(layer, ple)| rows.layers[layer].ids_before == ple.recent_ids)
    }

    pub fn feed_chunk(
        &self,
        state: &mut GpuState,
        tokens: &[u32],
        next: &[u32],
        need_logits: bool,
        run_dflash: bool,
    ) {
        if tokens.is_empty() {
            return;
        }
        assert!(
            tokens.len() <= PREFILL_CHUNK,
            "a chunk holds 1 to {PREFILL_CHUNK} tokens, got {}",
            tokens.len()
        );
        if tokens.len() <= ROUND_WIDTH
            || !self.captures
            || self.drafter
            || self.steps.cpu_experts
            || self.steps.swaps_on()
        {
            for sub in tokens.chunks(ROUND_WIDTH) {
                self.feed_round_with(state, sub, self.captures);
            }
            return;
        }
        check_round_limit(state.kept.position, tokens.len());
        self.settle(state);
        self.ensure_kv_pages(&mut state.kept, tokens.len());
        if state.chunk.is_none() {
            self.gpu.make_room_for_kv(CHUNK_SCRATCH_RESERVE_BYTES);
        }
        self.sync_graph_generation(state);
        self.restage_moved_experts(state);
        let mut chunk = match state.chunk.take() {
            Some(c) => c,
            None => self.new_chunk_scratch(),
        };
        let rem = tokens.len() % CHUNK_COLUMNS;
        let mut round_tail = if rem != 0 {
            match chunk.tail.take() {
                Some(round) if round.columns == rem => Some(round),
                _ => Some(self.new_batch_round(&chunk.work, rem)),
            }
        } else {
            None
        };
        let rows = match state.next_rows.take() {
            Some(rows) if Self::rows_fit(&rows, &state.kept, tokens) => rows,
            _ => self.chunk_rows(&state.kept, tokens),
        };
        for ple in state.kept.ple.values_mut() {
            let kept_ids = ple.recent_ids.len();
            ple.recent_ids.extend_from_slice(tokens);
            let oldest = ple.recent_ids.len() - kept_ids;
            ple.recent_ids.drain(..oldest);
        }
        let streams_len = self.streams_len();
        let profile = std::env::var_os("LOCAL_LLM_PROFILE_CHUNK").is_some();
        let mut pos_cursor = state.kept.position;
        let mut tok_off = 0usize;
        for (m, sub) in tokens.chunks(CHUNK_COLUMNS).enumerate() {
            let w_m = sub.len();
            let (r, micro_m) = if w_m == CHUNK_COLUMNS {
                (&mut chunk.round, &mut chunk.micro[m])
            } else {
                let need_new = match chunk.tail_micro.as_ref() {
                    Some(tm) => tm.positions.len() != w_m,
                    None => true,
                };
                if need_new {
                    chunk.tail_micro = Some(self.new_chunk_micro(w_m));
                }
                (
                    round_tail.as_mut().expect("tail round"),
                    chunk.tail_micro.as_mut().expect("tail micro"),
                )
            };
            self.stage_head(pos_cursor, &mut r.inputs, sub);
            for (layer, pinned) in r.inputs.ple_rows.iter_mut() {
                let first = tok_off * (pinned.len() / w_m);
                let layer_rows = &rows.layers[layer].rows[first..first + pinned.len()];
                pinned.copy_from_slice(layer_rows);
            }
            self.upload(&r.inputs.position, &mut micro_m.positions);
            let mut s_view =
                self.gpu
                    .view_of(&chunk.streams, tok_off * streams_len, w_m * streams_len);
            self.upload(&r.inputs.embedding, &mut s_view);
            for (&layer, rows) in &r.inputs.ple_rows {
                let dst = match micro_m.ple_rows.get_mut(&layer) {
                    Some(dst) => dst,
                    None => panic!("chunk micro missing PLE buffer for layer {layer}"),
                };
                self.upload(rows, dst);
            }
            self.gpu
                .stream
                .synchronize()
                .expect("wait for the uploads before the next batch reuses their pinned buffers");
            pos_cursor += w_m;
            tok_off += w_m;
        }
        if tokens.len() == PREFILL_CHUNK && !profile {
            let need_capture = if run_dflash {
                chunk.dflash_graph.is_none()
            } else {
                chunk.full_graph.is_none()
            };
            if need_capture {
                let capture = self.gpu.begin_capture();
                self.run_chunk_layers(
                    state,
                    &mut chunk,
                    &mut round_tail,
                    tokens.len(),
                    run_dflash,
                    false,
                );
                let captured = self
                    .gpu
                    .end_capture(capture)
                    .expect("capture chunk prefill graph");
                if run_dflash {
                    chunk.dflash_graph = Some(captured);
                } else {
                    chunk.full_graph = Some(captured);
                }
            }
            let graph = if run_dflash {
                chunk.dflash_graph.as_ref().expect("dflash chunk graph")
            } else {
                chunk.full_graph.as_ref().expect("chunk prefill graph")
            };
            self.gpu.launch_graph(graph);
        } else {
            self.run_chunk_layers(
                state,
                &mut chunk,
                &mut round_tail,
                tokens.len(),
                run_dflash,
                profile,
            );
        }
        if run_dflash && self.has_dflash() {
            for (m, sub) in tokens.chunks(CHUNK_COLUMNS).enumerate() {
                let w_m = sub.len();
                let (r, micro_m) = if w_m == CHUNK_COLUMNS {
                    (&mut chunk.round, &mut chunk.micro[m])
                } else {
                    (
                        round_tail.as_mut().expect("tail round"),
                        chunk.tail_micro.as_mut().expect("tail micro"),
                    )
                };
                self.copy_back(&micro_m.positions, &mut r.attention.positions);
                if let (Some(df), Some(saved_taps)) =
                    (r.dflash.as_mut(), micro_m.dflash_taps.as_mut())
                {
                    std::mem::swap(&mut df.taps, saved_taps);
                    self.run_dflash_fill(&mut state.kept, r);
                    let df2 = match r.dflash.as_mut() {
                        Some(df2) => df2,
                        None => unreachable!(),
                    };
                    std::mem::swap(&mut df2.taps, saved_taps);
                }
            }
        }
        let next = &next[..next.len().min(PREFILL_CHUNK)];
        if next.len() > ROUND_WIDTH {
            state.next_rows = Some(self.chunk_rows(&state.kept, next));
        }
        self.gpu
            .stream
            .synchronize()
            .expect("wait for chunk prefill");
        state.kept.position += tokens.len();
        state.kept.fed_tokens.extend_from_slice(tokens);
        chunk.tail = round_tail;
        state.chunk = Some(chunk);
        if need_logits {
            self.final_mix(state);
        }
    }

    fn chunk_tiles(&self) -> bool {
        self.steps.expert_tiles
            && tiles_fit(self.config.moe_intermediate_size, self.config.hidden_size)
    }

    fn new_chunk_scratch(&self) -> ChunkScratch {
        let streams_len = self.streams_len();
        let hidden = self.config.hidden_size;
        let experts = self.experts_count();
        let mut work = self
            .gpu
            .expert_chunk_work(self.config.moe_intermediate_size, hidden)
            .expect("allocate chunk expert work");
        if self.chunk_tiles() {
            work.stage = Some(self.gpu.expert_stage());
        }
        let round = self.new_batch_round(&work, CHUNK_COLUMNS);
        let full_batches = PREFILL_CHUNK / CHUNK_COLUMNS;
        let mut micro = Vec::with_capacity(full_batches);
        for _ in 0..full_batches {
            micro.push(self.new_chunk_micro(CHUNK_COLUMNS));
        }
        ChunkScratch {
            streams: self.zeroed(PREFILL_CHUNK * streams_len),
            mlp_inputs: self.zeroed(PREFILL_CHUNK * hidden),
            router: self.zeroed(PREFILL_CHUNK * experts),
            shared_out: self.zeroed(PREFILL_CHUNK * hidden),
            shared_gate_logit: self.zeroed(PREFILL_CHUNK),
            moe_out: self.zeroed(PREFILL_CHUNK * hidden),
            work,
            round,
            tail: None,
            micro,
            tail_micro: None,
            full_graph: None,
            dflash_graph: None,
        }
    }

    fn new_chunk_micro(&self, columns: usize) -> ChunkMicro {
        let mut ple_rows = HashMap::new();
        for &layer in &self.config.ple_layers {
            let key_proj = self.tensor(&ple_name(layer, "key_proj.weight"));
            ple_rows.insert(layer, self.zeroed(key_proj.shape[1] * columns));
        }
        let dflash_taps = self.dflash.as_ref().map(|drafter| {
            self.zeroed(columns * drafter.config.tap_layers.len() * drafter.config.hidden)
        });
        ChunkMicro {
            positions: DeviceBuffer::<u32>::zeroed(&self.gpu.stream, columns)
                .expect("allocate chunk micro positions"),
            ple_rows,
            inject_logits: self.zeroed(self.config.hc_count * columns),
            dflash_taps,
        }
    }

    #[cfg(test)]
    fn feed_round_eager(&self, state: &mut GpuState, tokens: &[u32]) {
        self.feed_round_with(state, tokens, false);
    }

    pub fn check_scores<'a>(&self, state: &'a mut GpuState, tokens: &[u32]) -> &'a mut [f32] {
        self.check_with(state, tokens, true)
    }

    #[cfg(test)]
    fn check(&self, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.score_rows(self.check_with(state, tokens, true))
    }

    #[cfg(test)]
    fn check_eager(&self, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.score_rows(self.check_with(state, tokens, false))
    }

    #[cfg(test)]
    fn score_rows(&self, scores: &[f32]) -> Vec<Vec<f32>> {
        scores
            .chunks(self.config.vocab_size)
            .map(|row| row.to_vec())
            .collect()
    }

    fn check_with<'a>(
        &self,
        state: &'a mut GpuState,
        tokens: &[u32],
        capture: bool,
    ) -> &'a mut [f32] {
        assert!(self.captures, "a check needs 4-bit experts");
        assert!(
            (2..=ROUND_WIDTH).contains(&tokens.len()),
            "a check holds 2 to {ROUND_WIDTH} tokens, got {}",
            tokens.len()
        );
        check_round_limit(state.kept.position, tokens.len());
        self.settle(state);
        self.ensure_kv_pages(&mut state.kept, tokens.len());
        self.sync_graph_generation(state);
        let columns = tokens.len();
        let mut round = state
            .checks
            .remove(&columns)
            .unwrap_or_else(|| self.new_round(columns, true));
        self.ensure_saved(&mut state.kept, columns - 1);
        let recent_ids: HashMap<usize, Vec<u32>> = state
            .kept
            .ple
            .iter()
            .map(|(layer, ple)| (*layer, ple.recent_ids.clone()))
            .collect();
        self.feed_lane(
            &mut state.kept,
            &mut round,
            &mut state.streams,
            tokens,
            capture,
        );
        state.pending = Some(Pending {
            tokens: tokens.to_vec(),
            recent_ids,
        });
        let round = state.checks.entry(columns).insert_entry(round).into_mut();
        let check = round
            .check
            .as_mut()
            .expect("a check round holds its scores");
        &mut check.scores
    }

    fn settle(&self, state: &mut GpuState) {
        let pending = match state.pending.take() {
            Some(pending) => pending,
            None => return,
        };
        let checked = pending.tokens.len();
        state.kept.fed_tokens.extend_from_slice(&pending.tokens);
        if self.steps.delta {
            self.commit_delta(&mut state.kept, checked);
        }
    }

    fn commit_delta(&self, kept: &mut Kept, count: usize) {
        let layers = kept.delta.len();
        let value_heads = self.config.linear_num_value_heads;
        let channels = self.delta_channels();
        let kernel_size = self.config.linear_conv_kernel_dim as u32;
        let pool = &mut kept.delta_pool;
        unsafe {
            self.gpu.module.delta_net_columns(
                &self.gpu.stream,
                launch_blocks(layers * value_heads * DELTA_SLICES, BLOCK_THREADS),
                &pool.conv,
                &pool.heads,
                &pool.shape,
                count as u32,
                DELTA_COMMIT,
                &mut pool.memory,
                &mut pool.sink,
            )
        }
        .expect("launch the state commit");
        unsafe {
            self.gpu.module.history_commit(
                &self.gpu.stream,
                LaunchConfig::for_num_elems((layers * channels) as u32),
                &pool.qkv,
                kernel_size - 1,
                channels as u32,
                count as u32,
                layers as u32,
                &mut pool.history,
            )
        }
        .expect("launch the history commit");
        if self.gpu.timer_on() {
            self.gpu.stream.synchronize().expect("wait for the commit");
        }
    }

    pub fn keep(&self, state: &mut GpuState, count: usize) {
        let checked = match &state.pending {
            Some(pending) => pending.tokens.len(),
            None => panic!("keep needs a check, with no feed since it"),
        };
        assert!(
            (1..=checked).contains(&count),
            "keep takes 1 to {checked} of the checked tokens, got {count}"
        );
        let pending = state
            .pending
            .take()
            .expect("the check's pending state is there");
        state
            .kept
            .fed_tokens
            .extend_from_slice(&pending.tokens[..count]);
        if self.steps.delta {
            self.gpu
                .host_time(Part::Commit, || self.commit_delta(&mut state.kept, count));
        }
        if count < checked {
            self.gpu
                .host_time(Part::RollBack, || self.roll_back(state, &pending, count));
        }
    }

    fn roll_back(&self, state: &mut GpuState, pending: &Pending, count: usize) {
        let GpuState {
            kept,
            streams,
            checks,
            ..
        } = state;
        if !self.steps.delta {
            for layer in kept.delta.values_mut() {
                let (memory, history) = &layer.saved[count - 1];
                self.copy_back(memory, &mut layer.memory);
                self.copy_back(history, &mut layer.history);
            }
        }
        for (layer, ple) in kept.ple.iter_mut() {
            self.copy_back(&ple.saved[count - 1], &mut ple.history);
            let mut recent_ids = pending.recent_ids[layer].clone();
            for token in &pending.tokens[..count] {
                recent_ids.push(*token);
                recent_ids.remove(0);
            }
            ple.recent_ids = recent_ids;
        }
        let columns = pending.tokens.len();
        let round = &checks[&columns];
        let check = round
            .check
            .as_ref()
            .expect("a check round holds its logits");
        let last = self.column(&check.finals, count - 1, columns);
        self.copy_back(&last, streams);
        kept.position -= columns - count;
        if self.gpu.timer_on() {
            self.gpu
                .stream
                .synchronize()
                .expect("wait for the roll back");
        }
    }

    fn stage_draft(&self, kept: &Kept, round: &mut Round, token: u32) {
        let streams = self.streams_len();
        round.inputs.embedding[..streams].copy_from_slice(&embedding_streams(
            &self.config,
            &self.weights,
            token,
        ));
        round.inputs.mtp_position[0] = kept.position.saturating_sub(1) as u32;
    }

    fn run_draft(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        previous: &DeviceBuffer<f32>,
        logits: &mut DeviceBuffer<f32>,
    ) {
        self.upload_fuse_embedding(round);
        self.gather_hidden(round, previous);
        self.run_mtp(kept, round);
        self.mix(&mut round.mix, 1, MTP_MIXER, &round.streams);
        self.lm_head(&round.mix, logits);
    }

    fn capture_draft(
        &self,
        kept: &mut Kept,
        round: &mut Round,
        previous: &DeviceBuffer<f32>,
        logits: &mut DeviceBuffer<f32>,
    ) -> TokenGraph {
        let capture = self.gpu.begin_capture();
        self.run_draft(kept, round, previous, logits);
        self.gpu
            .end_capture(capture)
            .expect("capture the draft's graph")
    }

    fn draft_with(&self, state: &mut GpuState, token: u32, capture: bool) -> u32 {
        assert!(self.has_drafter(), "the model has no drafter");
        self.ensure_kv_pages(&mut state.kept, 1);
        self.sync_graph_generation(state);
        let GpuState {
            kept,
            streams,
            round,
            logits,
            ..
        } = state;
        self.stage_draft(kept, round, token);
        if capture {
            if round.draft_graph.is_none() {
                round.draft_graph = Some(self.gpu.host_time(Part::Capture, || {
                    self.capture_draft(kept, round, streams, logits)
                }));
            }
            let graph = round
                .draft_graph
                .as_ref()
                .expect("the draft's graph is captured");
            self.gpu.launch_graph(graph);
        } else {
            self.run_draft(kept, round, streams, logits);
        }
        self.gpu.stream.synchronize().expect("wait for the GPU");
        let scores = logits
            .to_host_vec(&self.gpu.stream)
            .expect("copy the guess's scores back from the GPU");
        top_index(&scores) as u32
    }

    pub fn draft(&self, state: &mut GpuState, token: u32) -> u32 {
        self.draft_with(state, token, true)
    }

    #[cfg(test)]
    fn draft_eager(&self, state: &mut GpuState, token: u32) -> u32 {
        self.draft_with(state, token, false)
    }

    fn new_block(&self, drafter: &Dflash) -> Block {
        let config = &drafter.config;
        let context = self.gpu.stream.context();
        let rows = ROUND_WIDTH;
        let hidden = config.hidden;
        let query_width = config.heads * config.head_dim;
        let key_width = dflash_key_value_width(config);
        let groups = hidden / config.group_size;
        let widest = hidden.max(query_width).max(config.intermediate);
        Block {
            embedding: PinnedHostBuffer::zeroed(context, rows * hidden)
                .expect("pin the block's embedding"),
            position: PinnedHostBuffer::zeroed(context, rows).expect("pin the block's positions"),
            positions: DeviceBuffer::<u32>::zeroed(&self.gpu.stream, rows)
                .expect("allocate the block's positions"),
            h: self.zeroed(rows * hidden),
            a: self.zeroed(rows * hidden),
            dynamic: self.zeroed(rows * config.conv_kernel * CONV_STAGES * groups),
            conv: self.zeroed(rows * hidden),
            query_raw: self.zeroed(rows * query_width),
            query_normed: self.zeroed(rows * query_width),
            query: self.zeroed(rows * query_width),
            key_raw: self.zeroed(rows * key_width),
            key_normed: self.zeroed(rows * key_width),
            key: self.zeroed(rows * key_width),
            value: self.zeroed(rows * key_width),
            split_work: self.zeroed(rows * config.heads * RING_SPLITS * RING_SPLIT_STRIDE),
            core: self.zeroed(rows * query_width),
            o: self.zeroed(rows * hidden),
            gate: self.zeroed(rows * config.intermediate),
            up: self.zeroed(rows * config.intermediate),
            act: self.zeroed(rows * config.intermediate),
            norm_out: self.zeroed(rows * hidden),
            logits: self.zeroed((rows - 1) * self.config.vocab_size),
            scores: PinnedHostBuffer::zeroed(context, (rows - 1) * self.config.vocab_size)
                .expect("pin the block's scores"),
            projected: self.zeroed((rows - 1) * config.rank),
            ranks: PinnedHostBuffer::zeroed(context, (rows - 1) * config.rank)
                .expect("pin the block's projections"),
            quantized: self.gpu.quantized(rows * widest),
            graph: None,
        }
    }

    fn stage_block(&self, drafter: &Dflash, kept: &Kept, block: &mut Block, token: u32) {
        assert!(
            kept.position + ROUND_WIDTH <= CONTEXT_LIMIT,
            "a draft block passes the context"
        );
        let hidden = drafter.config.hidden;
        for index in 0..ROUND_WIDTH {
            let id = if index == 0 {
                token
            } else {
                drafter.config.mask_token_id
            };
            let row = embedding_streams(&self.config, &self.weights, id);
            block.embedding[index * hidden..(index + 1) * hidden].copy_from_slice(&row[..hidden]);
            block.position[index] = (kept.position + index) as u32;
        }
    }

    fn grouped_conv(
        &self,
        x: &DeviceBuffer<f32>,
        dynamic: &DeviceBuffer<f32>,
        base: &DeviceBuffer<f32>,
        stage: u32,
        out: &mut DeviceBuffer<f32>,
    ) {
        let config = &self
            .dflash
            .as_ref()
            .expect("the model has no DFlash drafter")
            .config;
        unsafe {
            self.gpu.module.grouped_conv(
                &self.gpu.stream,
                LaunchConfig::for_num_elems(out.len() as u32),
                x,
                dynamic,
                base,
                stage,
                config.group_size as u32,
                config.hidden as u32,
                out,
            )
        }
        .expect("launch grouped_conv");
    }

    fn block_columns(&self, drafter: &Dflash, cache: &mut DflashCache, block: &mut Block) {
        let config = &drafter.config;
        self.rotary_columns(
            &block.query_normed,
            &drafter.inv_freq,
            config.head_dim,
            &block.positions,
            &mut block.query,
        );
        self.rotary_columns(
            &block.key_normed,
            &drafter.inv_freq,
            config.head_dim,
            &block.positions,
            &mut block.key,
        );
        self.kv_append_ring_columns(&block.key, &block.positions, &mut cache.keys);
        self.kv_append_ring_columns(&block.value, &block.positions, &mut cache.values);
        self.attend_ring(config, cache, block);
    }

    fn block_attention(
        &self,
        drafter: &Dflash,
        layer: usize,
        cache: &mut DflashCache,
        block: &mut Block,
    ) {
        let config = &drafter.config;
        let name = |part: &str| dflash_layer_name(layer, part);
        self.rms_norm_with(
            &block.h,
            &drafter.small[&name("input_layernorm.weight")],
            config.hidden,
            &mut block.a,
        );
        let quantized = self.quantized_input(&block.a, &mut block.quantized);
        self.gpu.multiply_read(
            &name("attention_conv.kernel_projection.weight"),
            &block.a,
            quantized,
            &mut block.dynamic,
        );
        self.grouped_conv(
            &block.a,
            &block.dynamic,
            &drafter.small[&name("attention_conv.base_kernel")],
            0,
            &mut block.conv,
        );
        let quantized = self.quantized_input(&block.conv, &mut block.quantized);
        self.gpu.multiply_read(
            &name("self_attn.q_proj.weight"),
            &block.conv,
            quantized,
            &mut block.query_raw,
        );
        self.rms_norm_with(
            &block.query_raw,
            &drafter.small[&name("self_attn.q_norm.weight")],
            config.head_dim,
            &mut block.query_normed,
        );
        self.gpu.multiply_read(
            &name("self_attn.k_proj.weight"),
            &block.conv,
            quantized,
            &mut block.key_raw,
        );
        self.rms_norm_with(
            &block.key_raw,
            &drafter.small[&name("self_attn.k_norm.weight")],
            config.head_dim,
            &mut block.key_normed,
        );
        self.gpu.multiply_read(
            &name("self_attn.v_proj.weight"),
            &block.conv,
            quantized,
            &mut block.value,
        );
        self.block_columns(drafter, cache, block);
        let quantized = self.quantized_input(&block.core, &mut block.quantized);
        self.gpu.multiply_read(
            &name("self_attn.o_proj.weight"),
            &block.core,
            quantized,
            &mut block.o,
        );
        self.grouped_conv(
            &block.o,
            &block.dynamic,
            &drafter.small[&name("attention_conv.base_kernel")],
            1,
            &mut block.conv,
        );
        self.add_scaled(&block.conv, 1.0, &mut block.h);
    }

    fn block_mlp(&self, drafter: &Dflash, layer: usize, block: &mut Block) {
        let config = &drafter.config;
        let name = |part: &str| dflash_layer_name(layer, part);
        self.rms_norm_with(
            &block.h,
            &drafter.small[&name("post_attention_layernorm.weight")],
            config.hidden,
            &mut block.a,
        );
        let quantized = self.quantized_input(&block.a, &mut block.quantized);
        self.gpu.multiply_read(
            &name("mlp_conv.kernel_projection.weight"),
            &block.a,
            quantized,
            &mut block.dynamic,
        );
        self.grouped_conv(
            &block.a,
            &block.dynamic,
            &drafter.small[&name("mlp_conv.base_kernel")],
            0,
            &mut block.conv,
        );
        let quantized = self.quantized_input(&block.conv, &mut block.quantized);
        self.gpu.multiply_read(
            &name("mlp.gate_proj.weight"),
            &block.conv,
            quantized,
            &mut block.gate,
        );
        self.gpu.multiply_read(
            &name("mlp.up_proj.weight"),
            &block.conv,
            quantized,
            &mut block.up,
        );
        self.swiglu(&block.gate, &block.up, 0, &mut block.act);
        let quantized = self.quantized_input(&block.act, &mut block.quantized);
        self.gpu.multiply_read(
            &name("mlp.down_proj.weight"),
            &block.act,
            quantized,
            &mut block.o,
        );
        self.grouped_conv(
            &block.o,
            &block.dynamic,
            &drafter.small[&name("mlp_conv.base_kernel")],
            1,
            &mut block.conv,
        );
        self.add_scaled(&block.conv, 1.0, &mut block.h);
    }

    fn block_scores(&self, drafter: &Dflash, block: &mut Block) {
        let hidden = drafter.config.hidden;
        let vocab = self.config.vocab_size;
        let x = self
            .gpu
            .view_of(&block.norm_out, hidden, (ROUND_WIDTH - 1) * hidden);
        let mut y = self
            .gpu
            .view_of(&block.logits, 0, (ROUND_WIDTH - 1) * vocab);
        let quantized = self.quantized_input(&x, &mut block.quantized);
        self.gpu.multiply_read(LM_HEAD, &x, quantized, &mut y);
        self.copy_to_host(&block.logits, &mut block.scores);
        self.gpu.mark(Part::DraftHead);
        self.gpu.multiply_read(
            &format!("{DFLASH_PREFIX}candidate_selector.hidden_projection.weight"),
            &x,
            quantized,
            &mut block.projected,
        );
        self.copy_to_host(&block.projected, &mut block.ranks);
        self.gpu.mark(Part::DraftProjection);
    }

    fn run_block(&self, drafter: &Dflash, kept: &mut Kept, block: &mut Block) {
        self.upload(&block.embedding, &mut block.h);
        self.upload(&block.position, &mut block.positions);
        for (layer, cache) in kept.dflash.iter_mut().enumerate() {
            self.block_attention(drafter, layer, cache, block);
            self.block_mlp(drafter, layer, block);
        }
        self.gpu.mark(Part::DraftLayers);
        self.rms_norm_with(
            &block.h,
            &drafter.small[&format!("{DFLASH_PREFIX}norm.weight")],
            drafter.config.hidden,
            &mut block.norm_out,
        );
        self.block_scores(drafter, block);
    }

    fn capture_block(&self, drafter: &Dflash, kept: &mut Kept, block: &mut Block) -> TokenGraph {
        let capture = self.gpu.begin_capture();
        self.run_block(drafter, kept, block);
        self.gpu
            .end_capture(capture)
            .expect("capture the block's graph")
    }

    fn pick_block(&self, drafter: &Dflash, token: u32, block: &Block, adaptive: bool) -> Vec<u32> {
        let scores: Vec<&[f32]> = block.scores.chunks(self.config.vocab_size).collect();
        let ranks: Vec<&[f32]> = block.ranks.chunks(drafter.config.rank).collect();
        let predecessor = drafter
            .weights
            .bytes(PREDECESSOR)
            .expect("the drafter holds its predecessor codebook");
        let successor = drafter
            .weights
            .bytes(SUCCESSOR)
            .expect("the drafter holds its successor codebook");
        self.gpu.host_time(Part::Select, || {
            if adaptive {
                selector::select_adaptive(
                    token,
                    &scores,
                    &ranks,
                    drafter.config.top_k,
                    predecessor,
                    successor,
                )
            } else {
                selector::select(
                    token,
                    &scores,
                    &ranks,
                    drafter.config.top_k,
                    predecessor,
                    successor,
                )
            }
        })
    }

    fn draft_block_with(
        &self,
        state: &mut GpuState,
        token: u32,
        capture: bool,
        adaptive: bool,
    ) -> Vec<u32> {
        let drafter = self
            .dflash
            .as_ref()
            .expect("the model has no DFlash drafter");
        self.sync_graph_generation(state);
        let GpuState { kept, block, .. } = state;
        let block = block.get_or_insert_with(|| self.new_block(drafter));
        self.gpu.host_time(Part::Stage, || {
            self.stage_block(drafter, kept, block, token)
        });
        if capture {
            if block.graph.is_none() {
                block.graph = Some(
                    self.gpu
                        .host_time(Part::Capture, || self.capture_block(drafter, kept, block)),
                );
            }
            let graph = block.graph.as_ref().expect("the block's graph is captured");
            self.gpu.launch_graph(graph);
        } else {
            self.run_block(drafter, kept, block);
        }
        self.gpu.stream.synchronize().expect("wait for the GPU");
        self.pick_block(drafter, token, block, adaptive)
    }

    pub fn draft_block(&self, state: &mut GpuState, token: u32) -> Vec<u32> {
        self.draft_block_with(state, token, true, false)
    }

    pub fn draft_block_adaptive(&self, state: &mut GpuState, token: u32) -> Vec<u32> {
        self.draft_block_with(state, token, true, true)
    }

    #[cfg(test)]
    fn draft_block_eager(&self, state: &mut GpuState, token: u32) -> Vec<u32> {
        self.draft_block_with(state, token, false, false)
    }

    pub fn feed_fed(
        &self,
        state: &mut GpuState,
        token: u32,
        key_layers: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        check_round_limit(state.kept.position, 1);
        self.settle(state);
        self.ensure_kv_pages(&mut state.kept, 1);
        self.sync_graph_generation(state);
        self.stage_round(&mut state.kept, &mut state.round, &[token]);
        self.upload_inputs(&mut state.round);
        let mut after_each_layer = Vec::new();
        for layer in 0..self.config.layer_kinds.len() {
            if layer > 0 {
                state.round.mix.normed_ready = false;
                state
                    .round
                    .streams
                    .copy_from_host(&self.gpu.stream, &key_layers[layer - 1])
                    .expect("upload the fed input");
            }
            self.run_layer(&mut state.kept, &mut state.round, layer);
            after_each_layer.push(
                state
                    .round
                    .streams
                    .to_host_vec(&self.gpu.stream)
                    .expect("copy the layer's output back"),
            );
        }
        self.copy_back(&state.round.streams, &mut state.streams);
        state.kept.position += 1;
        after_each_layer
    }

    pub fn forget(&self) -> Result<(), String> {
        self.weights.forget()
    }
}

fn report_placement(placement: &Placement, uses: Option<&ExpertUse>) {
    if placement.layers.is_empty() {
        return;
    }
    let by = match uses {
        Some(_) => "by the use file",
        None => "by layer",
    };
    eprintln!(
        "experts: {} in VRAM ({} MiB), {} in pinned RAM ({} MiB), {by}",
        placement.vram_experts(),
        placement.vram_bytes / MIB,
        placement.pinned_experts(),
        placement.pinned_bytes / MIB,
    );
}

fn layer_prefix(layer: usize) -> String {
    match layer {
        MTP_LAYER => "mtp.layers.0".to_string(),
        _ => format!("model.language_model.layers.{layer}"),
    }
}

fn mlp_name(layer: usize, part: &str) -> String {
    format!("{}.mlp.{part}", layer_prefix(layer))
}

fn delta_name(layer: usize, part: &str) -> String {
    format!("{}.linear_attn.{part}", layer_prefix(layer))
}

fn attention_name(layer: usize, part: &str) -> String {
    format!("{}.self_attn.{part}", layer_prefix(layer))
}

fn dflash_layer_name(layer: usize, part: &str) -> String {
    format!("{DFLASH_PREFIX}layers.{layer}.{part}")
}

fn check_round_limit(position: usize, columns: usize) {
    assert!(
        position + columns <= CONTEXT_LIMIT,
        "the context holds {CONTEXT_LIMIT} tokens"
    );
}

fn check_kernel_limits(config: &Config) -> Result<(), String> {
    let head_fits = (1..=MAX_HEAD_DIM).contains(&config.head_dim);
    let value_dim = config.linear_value_head_dim;
    let width = value_dim / DELTA_SLICES;
    let slices_fit = value_dim.is_multiple_of(DELTA_SLICES) && BLOCK_THREADS.is_multiple_of(width);
    let state_fits = config.linear_key_head_dim * width <= STATE_SLICE;
    if head_fits && slices_fit && state_fits {
        return Ok(());
    }
    Err(format!(
        "head_dim {} and linear_value_head_dim {} do not fit the kernels: head_dim must be 1 to {MAX_HEAD_DIM}, linear_value_head_dim must be a multiple of {DELTA_SLICES} and its width {width} must divide {BLOCK_THREADS}, and linear_key_head_dim {} times the width must be at most {STATE_SLICE}",
        config.head_dim, value_dim, config.linear_key_head_dim
    ))
}

fn check_expert_limits(config: &Config, four_bit_experts: Option<&Tensor>) -> Result<(), String> {
    let tensor = match four_bit_experts {
        Some(tensor) => tensor,
        None => return Ok(()),
    };
    let experts = tensor.shape[0];
    if experts <= BLOCK_THREADS && config.num_experts_per_tok == CHOSEN_EXPERTS {
        return Ok(());
    }
    Err(format!(
        "{experts} experts and {} per token do not fit the 4-bit kernels: at most {BLOCK_THREADS} experts, {CHOSEN_EXPERTS} per token",
        config.num_experts_per_tok
    ))
}

fn query_width(config: &Config) -> usize {
    config.num_attention_heads * config.head_dim
}

fn key_value_width(config: &Config) -> usize {
    config.num_key_value_heads * config.head_dim
}

fn dflash_key_value_width(config: &DflashConfig) -> usize {
    config.kv_heads * config.head_dim
}

pub(super) fn inverse_frequencies(rotary_dims: usize, rope_theta: f32) -> Vec<f32> {
    let half = rotary_dims / 2;
    let mut frequencies = Vec::with_capacity(half);
    for pair in 0..half {
        let exponent = -2.0 * pair as f32 / rotary_dims as f32;
        frequencies.push(rope_theta.powf(exponent));
    }
    frequencies
}

fn small_weights(
    stream: &Stream,
    weights: &WeightSet,
) -> Result<HashMap<String, DeviceBuffer<f32>>, String> {
    let mut small = HashMap::new();
    for tensor in weights.tensors() {
        if !is_small_weight(tensor) {
            continue;
        }
        let bytes = weights
            .bytes(&tensor.name)
            .expect("the set holds the bytes of each of its tensors");
        let values = bf16_bytes_to_f32(bytes);
        let buffer = match DeviceBuffer::from_host(stream, &values) {
            Ok(buffer) => buffer,
            Err(error) => return Err(format!("upload {}: {error:?}", tensor.name)),
        };
        small.insert(tensor.name.clone(), buffer);
    }
    Ok(small)
}

pub(super) fn is_small_weight(tensor: &Tensor) -> bool {
    tensor.dtype == Dtype::Bf16
        && (tensor.shape.len() == 1 || tensor.shape.len() == 3)
        && !tensor.name.contains(".experts.")
        && !tensor.name.starts_with("model.visual.")
}

fn advise_random_reads(weights: &WeightSet) -> Result<(), String> {
    for tensor in weights.tensors() {
        if !is_random_read(tensor) {
            continue;
        }
        match weights.advise_random(&tensor.name) {
            Ok(()) => {}
            Err(reason) => return Err(reason),
        }
    }
    Ok(())
}

fn is_random_read(tensor: &Tensor) -> bool {
    tensor.name == EMBEDDING || tensor.name.contains(NGRAM_SHARD)
}

fn read_warm_tables(weights: &WeightSet, dflash: Option<&Dflash>) -> Result<(), String> {
    for tensor in weights.tensors() {
        if !is_warm_table(tensor) {
            continue;
        }
        match weights.read_through(&tensor.name) {
            Ok(()) => {}
            Err(reason) => return Err(reason),
        }
    }
    match dflash {
        Some(drafter) => read_codebooks(drafter),
        None => Ok(()),
    }
}

fn read_codebooks(drafter: &Dflash) -> Result<(), String> {
    for name in [PREDECESSOR, SUCCESSOR] {
        match drafter.weights.read_through(name) {
            Ok(()) => {}
            Err(reason) => return Err(reason),
        }
    }
    Ok(())
}

fn is_warm_table(tensor: &Tensor) -> bool {
    tensor.name == EMBEDDING
        || (tensor.name.contains(NGRAM_SHARD) && tensor.name.ends_with(ROW_SCALES))
}

#[cfg(test)]
mod tests {
    use super::{
        BLOCK_THREADS, CHOSEN_EXPERTS, CONTEXT_LIMIT, GpuModel, GpuState, MAX_HEAD_DIM, MTP_LAYER,
        ROUND_WIDTH, Round, Steps, attention_name, check_expert_limits, check_kernel_limits,
        dflash_key_value_width, inverse_frequencies, is_random_read, is_warm_table, layer_prefix,
        mlp_name,
    };
    use super::{load_checkpoints, save_checkpoints};
    use crate::cpu::check::{TINY_KEY_DIR, check, golden, token_ids};
    use crate::cpu::config::{Config, LayerKind};
    use crate::cpu::math::{rms_norm, silu};
    use crate::cpu::model::{EMBEDDING, LM_HEAD, embedding_streams};
    use crate::formats::{bf16_bytes_to_f32, quantize_int8_rows, to_bf16};
    use crate::gpu::dflash::{DflashConfig, PREDECESSOR, SUCCESSOR};
    use crate::gpu::expert_use::ExpertUse;
    use crate::gpu::selector;
    use crate::gpu::tests::{quantize_experts, write_folder};
    use crate::gpu::timer::Part;
    use crate::gpu::{CODES_PER_BYTE, NVFP4_BLOCK, Weights, matrix_bytes};
    use crate::weights::{Dtype, NewTensor, Tensor, WeightFile, WeightSet};
    use cuda_core::DeviceBuffer;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;

    fn open_tiny() -> GpuModel {
        GpuModel::open(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens on the GPU")
    }

    #[test]
    fn only_the_sizes_the_kernels_hold_pass_the_limits() {
        let json = std::fs::read_to_string(format!("{TINY_KEY_DIR}/model/config.json"))
            .expect("the tiny config is there");
        let mut config = Config::from_json(&json).expect("the tiny config reads");
        let rows = [
            (MAX_HEAD_DIM, BLOCK_THREADS, true),
            (128, 128, true),
            (0, 128, false),
            (MAX_HEAD_DIM + 1, 128, false),
            (MAX_HEAD_DIM, 96, false),
            (MAX_HEAD_DIM, 0, false),
            (MAX_HEAD_DIM, 2, false),
            (MAX_HEAD_DIM, 12, false),
        ];
        for (head_dim, value_dim, accepted) in rows {
            config.head_dim = head_dim;
            config.linear_value_head_dim = value_dim;
            assert_eq!(
                check_kernel_limits(&config).is_ok(),
                accepted,
                "head_dim {head_dim}, linear_value_head_dim {value_dim}"
            );
        }
    }

    #[test]
    fn a_key_slice_too_big_for_the_shared_memory_is_refused() {
        let json = std::fs::read_to_string(format!("{TINY_KEY_DIR}/model/config.json"))
            .expect("the tiny config is there");
        let mut config = Config::from_json(&json).expect("the tiny config reads");
        config.head_dim = 128;
        config.linear_value_head_dim = 128;
        config.linear_key_head_dim = 128;
        assert!(
            check_kernel_limits(&config).is_ok(),
            "a key of 128 by a slice of 32 is 4,096 floats, the shared memory of a slice"
        );
        config.linear_key_head_dim = 256;
        assert!(
            check_kernel_limits(&config).is_err(),
            "a key of 256 by a slice of 32 is 8,192 floats, over the shared memory of a slice"
        );
    }

    #[test]
    fn only_the_expert_counts_the_card_holds_pass_the_limits() {
        let json = std::fs::read_to_string(format!("{TINY_KEY_DIR}/model/config.json"))
            .expect("the tiny config is there");
        let mut config = Config::from_json(&json).expect("the tiny config reads");
        let rows = [
            (BLOCK_THREADS, CHOSEN_EXPERTS, true),
            (CHOSEN_EXPERTS, CHOSEN_EXPERTS, true),
            (BLOCK_THREADS + 1, CHOSEN_EXPERTS, false),
            (BLOCK_THREADS, CHOSEN_EXPERTS - 4, false),
            (BLOCK_THREADS, CHOSEN_EXPERTS + 1, false),
        ];
        for (experts, per_token, accepted) in rows {
            config.num_experts_per_tok = per_token;
            let tensor = Tensor {
                name: String::new(),
                dtype: Dtype::U8,
                shape: vec![experts, 1, 1],
                start: 0,
                end: 0,
            };
            assert_eq!(
                check_expert_limits(&config, Some(&tensor)).is_ok(),
                accepted,
                "{experts} experts, {per_token} per token"
            );
        }
    }

    fn named_tensor(name: &str) -> Tensor {
        Tensor {
            name: name.to_string(),
            dtype: Dtype::Bf16,
            shape: vec![1],
            start: 0,
            end: 2,
        }
    }

    #[test]
    fn random_reads_are_the_embedding_and_the_ngram_shards() {
        let tensor = named_tensor;
        let shard =
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_3.weight";
        let row_scales = format!("{shard}.row_scales");
        assert!(is_random_read(&tensor(EMBEDDING)));
        assert!(is_random_read(&tensor(shard)));
        assert!(is_random_read(&tensor(&row_scales)));
        assert!(!is_random_read(&tensor(
            "model.language_model.layers.0.mlp.experts.gate_up_proj"
        )));
    }

    #[test]
    fn warm_tables_are_the_embedding_and_the_row_scales() {
        let shard =
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_3.weight";
        let row_scales = format!("{shard}.row_scales");
        assert!(is_warm_table(&named_tensor(EMBEDDING)));
        assert!(is_warm_table(&named_tensor(&row_scales)));
        assert!(!is_warm_table(&named_tensor(shard)));
        assert!(!is_warm_table(&named_tensor(
            "model.language_model.layers.0.mlp.experts.gate_up_proj"
        )));
    }

    fn tiny_steps() -> WeightFile {
        WeightFile::open(&format!("{TINY_KEY_DIR}/steps.safetensors")).expect("the tiny steps open")
    }

    fn on_card(model: &GpuModel, values: &[f32]) -> DeviceBuffer<f32> {
        DeviceBuffer::from_host(&model.gpu.stream, values).expect("upload to the GPU")
    }

    fn set_position(model: &GpuModel, state: &mut GpuState, position: usize) {
        state.kept.position = position;
        state
            .round
            .attention
            .positions
            .copy_from_host(&model.gpu.stream, &[position as u32])
            .expect("upload the position");
    }

    fn feed_eager(model: &GpuModel, state: &mut GpuState, token: u32) {
        model.feed_round_eager(state, &[token]);
    }

    #[test]
    fn hyper_connections_on_the_gpu_match_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        let streams = model.config.hc_count * hidden;
        for layer in 0..model.config.layer_kinds.len() {
            for (name, part, block_key, next_key) in [
                ("attn_hyper_connection", "attn_hc", "block", "mlp_hc.in"),
                ("mlp_hyper_connection", "mlp_hc", "moe", "out"),
            ] {
                let input = golden(&steps, &format!("L{layer}.{part}.in"));
                let want_mixed = golden(&steps, &format!("L{layer}.{part}.mixed"));
                let blocks = golden(&steps, &format!("L{layer}.{block_key}"));
                let want_next = golden(&steps, &format!("L{layer}.{next_key}"));
                let positions = input
                    .chunks(streams)
                    .zip(want_mixed.chunks(hidden))
                    .zip(blocks.chunks(hidden))
                    .zip(want_next.chunks(streams));
                for (position, (((x, want_mixed), block), want_next)) in positions.enumerate() {
                    let x_dev = on_card(&model, x);
                    model.hyper_mix(&mut state.round.mix, 1, layer, name, &x_dev);
                    let mixed = state
                        .round
                        .mix
                        .mixed
                        .to_host_vec(&model.gpu.stream)
                        .expect("copy the mix back");
                    check(
                        &format!("{part} mixed layer {layer} position {position}"),
                        want_mixed,
                        &mixed,
                    )
                    .expect("the mixed input matches the key");
                    let block_dev = on_card(&model, block);
                    let mut out = DeviceBuffer::<f32>::zeroed(&model.gpu.stream, streams)
                        .expect("allocate out");
                    model.inject(
                        &x_dev,
                        &block_dev,
                        &state.round.mix.inject_logits,
                        1,
                        &mut out,
                    );
                    let got = out
                        .to_host_vec(&model.gpu.stream)
                        .expect("copy the injected streams back");
                    check(
                        &format!("hyper_inject {part} layer {layer} position {position}"),
                        want_next,
                        &got,
                    )
                    .expect("the injected streams match the key");
                }
            }
        }
    }

    #[test]
    fn the_scores_on_the_gpu_match_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let last = model.config.layer_kinds.len() - 1;
        let streams = model.config.hc_count * model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let outs = golden(&steps, &format!("L{last}.out"));
        let want = golden(&steps, "logits");
        for (position, (out, want)) in outs.chunks(streams).zip(want.chunks(vocab)).enumerate() {
            state
                .streams
                .copy_from_host(&model.gpu.stream, out)
                .expect("upload the streams");
            let got = model.scores(&mut state);
            check(&format!("logits position {position}"), want, &got)
                .expect("the scores match the key");
        }
    }

    #[test]
    fn ple_on_the_gpu_matches_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let streams = model.config.hc_count * model.config.hidden_size;
        let input = golden(&steps, "L0.in");
        let added = golden(&steps, "L0.ple");
        let tokens = token_ids(&steps);
        let positions = input.chunks(streams).zip(added.chunks(streams)).zip(tokens);
        for (position, ((x, added), token)) in positions.enumerate() {
            model.stage_round(&mut state.kept, &mut state.round, &[token]);
            model.upload_inputs(&mut state.round);
            let x_dev = on_card(&model, x);
            let mut out =
                DeviceBuffer::<f32>::zeroed(&model.gpu.stream, streams).expect("allocate out");
            model.ple(
                0,
                state.kept.ple.get_mut(&0).expect("layer 0 has a PLE state"),
                state
                    .round
                    .ple
                    .get_mut(&0)
                    .expect("layer 0 has PLE scratch"),
                1,
                &x_dev,
                &mut out,
            );
            let got = out
                .to_host_vec(&model.gpu.stream)
                .expect("copy the streams back");
            let want: Vec<f32> = x.iter().zip(added).map(|(x, added)| x + added).collect();
            check(&format!("ple position {position}"), &want, &got)
                .expect("the streams with the PLE match the key");
        }
    }

    #[test]
    fn delta_net_on_the_gpu_matches_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        let inputs = golden(&steps, "L0.attn_hc.mixed");
        let blocks = golden(&steps, "L0.block");
        for (position, (x, want)) in inputs.chunks(hidden).zip(blocks.chunks(hidden)).enumerate() {
            let x_dev = on_card(&model, x);
            model.delta_net(
                0,
                state
                    .kept
                    .delta
                    .get_mut(&0)
                    .expect("layer 0 has a DeltaNet state"),
                &mut state.round.delta,
                1,
                &x_dev,
                None,
            );
            let got = state
                .round
                .delta
                .block
                .to_host_vec(&model.gpu.stream)
                .expect("copy the block back");
            check(&format!("delta_net position {position}"), want, &got)
                .expect("the DeltaNet block matches the key");
        }
    }

    #[test]
    fn attention_on_the_gpu_matches_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        let inputs = golden(&steps, "L1.attn_hc.mixed");
        let blocks = golden(&steps, "L1.block");
        for (position, (x, want)) in inputs.chunks(hidden).zip(blocks.chunks(hidden)).enumerate() {
            set_position(&model, &mut state, position);
            let x_dev = on_card(&model, x);
            let layer_cache = state
                .kept
                .attention
                .get_mut(&1)
                .expect("layer 1 has a cache");
            layer_cache.ensure_positions(&model.gpu.stream, &[position as u32]);
            model.attention(1, layer_cache, &mut state.round.attention, 1, &x_dev, None);
            let got = state
                .round
                .attention
                .block
                .to_host_vec(&model.gpu.stream)
                .expect("copy the block back");
            check(&format!("attention position {position}"), want, &got)
                .expect("the attention block matches the key");
        }
    }

    #[test]
    fn attention_at_the_last_position_of_the_cache_is_in_range() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        let inputs = golden(&steps, "L1.attn_hc.mixed");
        let x_dev = on_card(&model, &inputs[..hidden]);
        set_position(&model, &mut state, CONTEXT_LIMIT - 1);
        let layer_cache = state
            .kept
            .attention
            .get_mut(&1)
            .expect("layer 1 has a cache");
        layer_cache.ensure_positions(&model.gpu.stream, &[(CONTEXT_LIMIT - 1) as u32]);
        model.attention(1, layer_cache, &mut state.round.attention, 1, &x_dev, None);
        let last = state.kept.attention[&1].read_keys_at(&model.gpu.stream, CONTEXT_LIMIT - 1);
        assert_eq!(
            state.kept.attention[&1].allocated_pages(),
            1,
            "only the page containing the last position should be allocated"
        );
        let zero_before =
            state.kept.attention[&1].read_keys_at(&model.gpu.stream, CONTEXT_LIMIT - 2);
        assert!(
            zero_before.iter().all(|value| *value == 0.0),
            "a key before the last position was written"
        );
        assert!(
            last.iter().any(|value| *value != 0.0),
            "the key of the last position was not written"
        );
    }

    fn key_layers_at(want_outs: &[Vec<f32>], position: usize, streams: usize) -> Vec<Vec<f32>> {
        let rows = position * streams..(position + 1) * streams;
        want_outs[..want_outs.len() - 1]
            .iter()
            .map(|out| out[rows.clone()].to_vec())
            .collect()
    }

    fn run_tokens(model: &GpuModel, state: &mut GpuState, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut scores = Vec::new();
        for token in tokens {
            model.feed(state, *token);
            scores.push(model.scores(state));
        }
        scores
    }

    #[test]
    fn moe_on_the_gpu_matches_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        for layer in 0..model.config.layer_kinds.len() {
            let inputs = golden(&steps, &format!("L{layer}.mlp_hc.mixed"));
            let blocks = golden(&steps, &format!("L{layer}.moe"));
            let positions = inputs.chunks(hidden).zip(blocks.chunks(hidden));
            for (position, (x, want)) in positions.enumerate() {
                let x_dev = on_card(&model, x);
                model.moe(&mut state.kept, &mut state.round.moe, layer, &x_dev, None);
                let got = state
                    .round
                    .moe
                    .block
                    .to_host_vec(&model.gpu.stream)
                    .expect("copy the MoE block back");
                check(
                    &format!("moe layer {layer} position {position}"),
                    want,
                    &got,
                )
                .expect("the MoE block matches the key");
            }
        }
    }

    #[test]
    fn tiny_model_on_the_gpu_matches_the_key_layer_by_layer() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let layers = model.config.layer_kinds.len();
        let streams = model.config.hc_count * model.config.hidden_size;
        let want_outs: Vec<Vec<f32>> = (0..layers)
            .map(|layer| golden(&steps, &format!("L{layer}.out")))
            .collect();
        for (position, token) in token_ids(&steps).into_iter().enumerate() {
            let rows = position * streams..(position + 1) * streams;
            let key_layers = key_layers_at(&want_outs, position, streams);
            let got = model.feed_fed(&mut state, token, &key_layers);
            for (layer, want_out) in want_outs.iter().enumerate() {
                let want = &want_out[rows.clone()];
                check(
                    &format!("L{layer}.out position {position}"),
                    want,
                    &got[layer],
                )
                .expect("the layer matches the key");
            }
        }
    }

    #[test]
    fn scores_after_feeding_the_key_layers_match_the_key() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let layers = model.config.layer_kinds.len();
        let streams = model.config.hc_count * model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let want_outs: Vec<Vec<f32>> = (0..layers)
            .map(|layer| golden(&steps, &format!("L{layer}.out")))
            .collect();
        let want_logits = golden(&steps, "logits");
        for (position, token) in token_ids(&steps).into_iter().enumerate() {
            let key_layers = key_layers_at(&want_outs, position, streams);
            model.feed_fed(&mut state, token, &key_layers);
            let got = model.scores(&mut state);
            let want = &want_logits[position * vocab..(position + 1) * vocab];
            check(&format!("logits position {position}"), want, &got)
                .expect("the scores after the key's layers match the key");
        }
    }

    #[test]
    fn tiny_model_on_the_gpu_gives_the_key_scores() {
        let model = open_tiny();
        let steps = tiny_steps();
        let mut state = model.new_state();
        let vocab = model.config.vocab_size;
        let want = golden(&steps, "logits");
        let positions = token_ids(&steps).into_iter().zip(want.chunks(vocab));
        for (position, (token, want)) in positions.enumerate() {
            model.feed(&mut state, token);
            let got = model.scores(&mut state);
            check(&format!("logits position {position}"), want, &got)
                .expect("the scores match the key");
        }
    }

    #[test]
    fn a_new_state_starts_the_answer_again() {
        let model = open_tiny();
        let tokens = token_ids(&tiny_steps());
        let first = run_tokens(&model, &mut model.new_state(), &tokens);
        let second = run_tokens(&model, &mut model.new_state(), &tokens);
        assert_eq!(first, second);
    }

    #[test]
    #[should_panic(expected = "the context holds 1048576 tokens")]
    fn the_2049th_token_stops_the_model_on_the_gpu() {
        let model = open_tiny();
        let mut state = model.new_state();
        state.kept.position = CONTEXT_LIMIT;
        model.feed(&mut state, 0);
    }

    fn four_bit_config() -> String {
        let json = std::fs::read_to_string(format!("{TINY_KEY_DIR}/model/config.json"))
            .expect("the tiny config is there");
        let mut config: serde_json::Value =
            serde_json::from_str(&json).expect("the tiny config reads as JSON");
        config["text_config"]["num_experts_per_tok"] = serde_json::json!(CHOSEN_EXPERTS);
        config.to_string()
    }

    fn four_bit_tiny_folder(dir_name: &str) -> String {
        tiny_folder(dir_name, false)
    }

    fn drafter_tiny_folder(dir_name: &str) -> String {
        tiny_folder(dir_name, true)
    }

    fn tiny_folder(dir_name: &str, with_mtp: bool) -> String {
        let source =
            WeightSet::open_dir(&format!("{TINY_KEY_DIR}/model")).expect("the tiny model opens");
        let mut named = Vec::new();
        let mut data = Vec::new();
        for tensor in source.tensors() {
            let bytes = source_bytes(&source, &tensor.name);
            push_tensor(
                &mut named,
                &mut data,
                &tensor.name,
                tensor.dtype,
                &tensor.shape,
                bytes,
            );
        }
        if with_mtp {
            add_drafter(&source, &mut named, &mut data);
        }
        let (_, dir) = write_folder(dir_name, &four_bit_config(), &named, data);
        dir.to_str().expect("a UTF-8 path").to_string()
    }

    fn source_bytes<'a>(source: &'a WeightSet, name: &str) -> &'a [u8] {
        source
            .bytes(name)
            .expect("the set holds the bytes of each of its tensors")
    }

    fn push_tensor(
        named: &mut Vec<NewTensor>,
        data: &mut Vec<u8>,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        bytes: &[u8],
    ) {
        if !name.contains(".experts.") {
            named.push(NewTensor::new(name, dtype, shape.to_vec()));
            data.extend_from_slice(bytes);
            return;
        }
        let experts = shape[0];
        let rows = shape[1];
        let cols = shape[2];
        let quantized = quantize_experts(&bf16_bytes_to_f32(bytes), experts);
        named.push(NewTensor::new(
            name,
            Dtype::U8,
            vec![experts, rows, cols / CODES_PER_BYTE],
        ));
        named.push(NewTensor::new(
            &format!("{name}.block_scales"),
            Dtype::F8E4M3,
            vec![experts, rows, cols / NVFP4_BLOCK],
        ));
        named.push(NewTensor::new(
            &format!("{name}.tensor_scales"),
            Dtype::F32,
            vec![experts],
        ));
        data.extend(quantized.codes);
        data.extend(quantized.block_scales);
        data.extend(quantized.tensor_scales);
    }

    fn add_drafter(source: &WeightSet, named: &mut Vec<NewTensor>, data: &mut Vec<u8>) {
        for tensor in source.tensors() {
            let bytes = source_bytes(source, &tensor.name);
            let name = match drafter_name(&tensor.name) {
                Some(name) => name,
                None => continue,
            };
            push_tensor(named, data, &name, tensor.dtype, &tensor.shape, bytes);
        }
        let hidden_norm = source_bytes(
            source,
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        );
        let o_proj = source_bytes(
            source,
            "model.language_model.layers.1.self_attn.o_proj.weight",
        );
        let out_proj = source_bytes(
            source,
            "model.language_model.layers.0.linear_attn.out_proj.weight",
        );
        push_tensor(
            named,
            data,
            "mtp.fc_embedding.weight",
            Dtype::Bf16,
            &[64, 64],
            o_proj,
        );
        push_tensor(
            named,
            data,
            "mtp.fc_hidden.weight",
            Dtype::Bf16,
            &[64, 64],
            out_proj,
        );
        push_tensor(
            named,
            data,
            "mtp.pre_fc_norm_embedding.weight",
            Dtype::Bf16,
            &[64],
            &hidden_norm[..128],
        );
        push_tensor(
            named,
            data,
            "mtp.pre_fc_norm_hidden.weight",
            Dtype::Bf16,
            &[256],
            hidden_norm,
        );
    }

    fn drafter_name(name: &str) -> Option<String> {
        match (
            name.strip_prefix("model.language_model.layers.1."),
            name.strip_prefix("model.language_model.hyper_connection_mixer."),
        ) {
            (Some(part), _) => Some(format!("mtp.layers.0.{part}")),
            (None, Some(part)) => Some(format!("mtp.hyper_connection_mixer.{part}")),
            (None, None) => None,
        }
    }

    fn scores_by_feed(
        model: &GpuModel,
        tokens: &[u32],
        feed: fn(&GpuModel, &mut GpuState, u32),
    ) -> Vec<Vec<f32>> {
        let mut state = model.new_state();
        let mut scores = Vec::new();
        for token in tokens {
            feed(model, &mut state, *token);
            scores.push(model.scores(&mut state));
        }
        scores
    }

    fn bits(scores: &[Vec<f32>]) -> Vec<Vec<u32>> {
        scores
            .iter()
            .map(|row| row.iter().map(|value| value.to_bits()).collect())
            .collect()
    }

    fn is_int8(model: &GpuModel, name: &str) -> bool {
        match &model.gpu.matrix(name).weights {
            Weights::Int8 { .. } => true,
            Weights::Bf16 { .. } => false,
        }
    }

    #[test]
    fn a_four_bit_model_holds_int8_matrices_and_a_bf16_model_holds_bf16() {
        let folder = four_bit_tiny_folder("local-llm-gpu-int8-held");
        let four_bit = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let bf16 = open_tiny();
        let shared = mlp_name(0, "shared_expert.gate_proj.weight");
        for name in [LM_HEAD, shared.as_str()] {
            assert!(
                is_int8(&four_bit, name),
                "{name} is BF16 in the 4-bit model"
            );
            assert!(!is_int8(&bf16, name), "{name} is 8 bits in the BF16 model");
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn the_graph_gives_the_bits_of_the_launches_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-gpu-graph-bits");
        let tokens = token_ids(&tiny_steps());
        for budget in [usize::MAX, 0] {
            let model =
                GpuModel::open_with_budget(&folder, Some(budget)).expect("the 4-bit model opens");
            let graphed = scores_by_feed(&model, &tokens, GpuModel::feed);
            let one_by_one = scores_by_feed(&model, &tokens, feed_eager);
            let second = scores_by_feed(&model, &tokens, GpuModel::feed);
            assert_eq!(
                bits(&graphed),
                bits(&one_by_one),
                "budget {budget}: the graph gives other bits than the launches one by one"
            );
            assert_eq!(
                bits(&second),
                bits(&graphed),
                "budget {budget}: a new state gives other bits"
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_state_reports_the_experts_it_picked() {
        let folder = four_bit_tiny_folder("local-llm-gpu-expert-use");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut state = model.new_state();
        for token in [0, 1, 2] {
            model.feed(&mut state, token);
        }
        assert_eq!(
            model.expert_use(&state),
            ExpertUse {
                layers: vec![vec![3; CHOSEN_EXPERTS], vec![3; CHOSEN_EXPERTS]]
            }
        );
        for token in [3, 4] {
            model.feed(&mut state, token);
        }
        assert_eq!(
            model.expert_use(&state),
            ExpertUse {
                layers: vec![vec![5; CHOSEN_EXPERTS], vec![5; CHOSEN_EXPERTS]]
            }
        );
        let fresh = model.new_state();
        assert_eq!(
            model.expert_use(&fresh),
            ExpertUse {
                layers: vec![vec![0; CHOSEN_EXPERTS], vec![0; CHOSEN_EXPERTS]]
            }
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_use_file_beside_a_model_places_by_use() {
        let folder = four_bit_tiny_folder("local-llm-gpu-use-places");
        std::fs::write(
            format!("{folder}/expert-use.txt"),
            "1 2 3 4 5 6 7 8\n8 7 6 5 4 3 2 1\n",
        )
        .expect("write the use file");
        let all =
            GpuModel::open_with_budget(&folder, Some(usize::MAX)).expect("the 4-bit model opens");
        let half = all.placement().vram_bytes / 2;
        let placed =
            GpuModel::open_with_budget(&folder, Some(half)).expect("the 4-bit model opens");
        assert_eq!(placed.placement().vram_experts(), 8);
        let in_vram: Vec<usize> = placed
            .placement()
            .layers
            .iter()
            .map(|layer| layer.in_vram)
            .collect();
        assert_eq!(in_vram, vec![4, 4], "the picks of each layer decide");
        let tokens = token_ids(&tiny_steps());
        assert_eq!(
            bits(&scores_by_feed(&placed, &tokens, GpuModel::feed)),
            bits(&scores_by_feed(&all, &tokens, GpuModel::feed)),
            "the placement changed the bits"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_bad_use_file_stops_the_open() {
        let folder = four_bit_tiny_folder("local-llm-gpu-use-bad");
        let rows = [
            (
                "0 1 2 3 4 5 6 7\n",
                format!(
                    "{folder}: expert-use.txt has 1 lines, the model has 2 layers with experts"
                ),
            ),
            (
                "0 1 2 3 4 5 6 7\n0 1 2 3 4 5 6 x\n",
                format!("{folder}: expert-use.txt line 2: \"x\" is not a whole number"),
            ),
            (
                "0 1 2 3 4 5 6\n0 1 2 3 4 5 6 7\n",
                format!("{folder}: expert-use.txt line 1: 7 numbers, the layer has 8 experts"),
            ),
        ];
        for (text, want) in rows {
            std::fs::write(format!("{folder}/expert-use.txt"), text).expect("write the use file");
            let reason = GpuModel::open_with_budget(&folder, Some(0))
                .err()
                .expect("a bad use file stops the open");
            assert_eq!(reason, want);
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_token_past_the_context_is_refused_before_the_capture() {
        let folder = four_bit_tiny_folder("local-llm-gpu-graph-context");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut state = model.new_state();
        state.kept.position = CONTEXT_LIMIT;
        let refused = catch_unwind(AssertUnwindSafe(|| model.feed(&mut state, 0)));
        assert!(refused.is_err(), "the 2,049th token was fed");
        assert!(
            state.round.graph.is_none(),
            "a graph was captured for the refused token"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_panic_inside_the_capture_ends_it() {
        let folder = four_bit_tiny_folder("local-llm-gpu-graph-panic");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut broken = model.new_state();
        broken.kept.ple.clear();
        let refused = catch_unwind(AssertUnwindSafe(|| model.feed(&mut broken, 0)));
        assert!(refused.is_err(), "the state without its PLE layer was fed");
        let mut next = model.new_state();
        feed_eager(&model, &mut next, 0);
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    fn round_tokens(count: usize) -> Vec<u32> {
        token_ids(&tiny_steps())
            .into_iter()
            .cycle()
            .take(count)
            .collect()
    }

    fn assert_bits(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(bits(&[got.to_vec()]), bits(&[want.to_vec()]), "{what}");
    }

    fn scores_by_round(
        model: &GpuModel,
        tokens: &[u32],
        width: usize,
        feed: fn(&GpuModel, &mut GpuState, &[u32]),
    ) -> Vec<Vec<f32>> {
        let mut state = model.new_state();
        let mut scores = Vec::new();
        for round in tokens.chunks(width) {
            feed(model, &mut state, round);
            scores.push(model.scores(&mut state));
        }
        scores
    }

    #[test]
    fn a_round_gives_the_bits_of_feeding_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-gpu-round-bits");
        let tokens = round_tokens(12);
        for budget in [usize::MAX, 0] {
            let model =
                GpuModel::open_with_budget(&folder, Some(budget)).expect("the 4-bit model opens");
            let one_by_one = scores_by_feed(&model, &tokens, GpuModel::feed);
            for width in 2..=ROUND_WIDTH {
                let mut state = model.new_state();
                model.feed_round(&mut state, &tokens[..width]);
                let after_round = model.scores(&mut state);
                model.feed(&mut state, tokens[width]);
                let after_next = model.scores(&mut state);
                model.feed(&mut state, tokens[width + 1]);
                let after_last = model.scores(&mut state);
                let want = &one_by_one[width - 1..=width + 1];
                let what = format!("budget {budget}, round of {width}");
                assert_bits(&after_round, &want[0], &what);
                assert_bits(&after_next, &want[1], &what);
                assert_bits(&after_last, &want[2], &what);
            }
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_round_reads_each_expert_once() {
        let folder = four_bit_tiny_folder("local-llm-gpu-round-reads");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut one = model.new_state();
        model.feed(&mut one, 0);
        let one_token = model.pick_homes(&one);
        assert_eq!(
            one_token.reads_pinned, 16,
            "one token reads each of 8 experts in 2 layers"
        );
        let record_bytes = one_token.pinned_bytes / one_token.reads_pinned;
        let mut state = model.new_state();
        model.feed_round(&mut state, &round_tokens(3));
        let uses = model.expert_use(&state);
        assert_eq!(
            uses.layers,
            vec![vec![3; 8]; 2],
            "each expert picked by all 3 columns"
        );
        let round = model.pick_homes(&state);
        assert_eq!(round.reads_vram, 0, "no read from VRAM");
        assert_eq!(
            round.reads_pinned, 16,
            "each expert read once in each layer"
        );
        assert_eq!(round.pinned, 48, "3 columns pick 8 experts in 2 layers");
        assert_eq!(
            round.pinned_bytes,
            16 * record_bytes,
            "the round reads each record once"
        );
        let mut before = round;
        for token in [3, 4] {
            model.feed(&mut state, token);
            let now = model.pick_homes(&state);
            let step = now.since(&before);
            assert_eq!(
                step.reads_pinned, 16,
                "one token after the round reads 16 records"
            );
            assert_eq!(
                step.pinned, 16,
                "one token after the round picks 16 experts"
            );
            before = now;
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_round_after_a_round_gives_the_bits_of_feeding_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-gpu-round-twice");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(12);
        let one_by_one = scores_by_feed(&model, &tokens, GpuModel::feed);
        let mut state = model.new_state();
        model.feed_round(&mut state, &tokens[..4]);
        assert_bits(
            &model.scores(&mut state),
            &one_by_one[3],
            "after a round of 4",
        );
        model.feed_round(&mut state, &tokens[4..7]);
        assert_bits(
            &model.scores(&mut state),
            &one_by_one[6],
            "after a round of 3",
        );
        model.feed_round(&mut state, &tokens[7..11]);
        assert_bits(
            &model.scores(&mut state),
            &one_by_one[10],
            "after a second round of 4",
        );
        model.feed(&mut state, tokens[11]);
        assert_bits(&model.scores(&mut state), &one_by_one[11], "after one feed");
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_round_attention_gives_the_bits_of_each_column_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-gpu-round-attention");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(8);
        let hidden = model.config.hidden_size;
        let mut round = model.new_state();
        model.feed_round(&mut round, &tokens);
        let rounded = round.rounds[&8]
            .attention
            .block
            .to_host_vec(&model.gpu.stream)
            .expect("copy the round's attention back");
        let mut one_by_one = model.new_state();
        for (column, token) in tokens.iter().enumerate() {
            model.feed(&mut one_by_one, *token);
            let fed = one_by_one
                .round
                .attention
                .block
                .to_host_vec(&model.gpu.stream)
                .expect("copy the attention back");
            assert_bits(
                &rounded[column * hidden..(column + 1) * hidden],
                &fed,
                &format!("the attention of column {column}"),
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_round_graph_gives_the_bits_of_the_launches_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-gpu-round-graph");
        let tokens = round_tokens(12);
        for budget in [usize::MAX, 0] {
            let model =
                GpuModel::open_with_budget(&folder, Some(budget)).expect("the 4-bit model opens");
            for width in [3, ROUND_WIDTH] {
                let graphed = scores_by_round(&model, &tokens, width, GpuModel::feed_round);
                let one_by_one =
                    scores_by_round(&model, &tokens, width, GpuModel::feed_round_eager);
                assert_eq!(
                    bits(&graphed),
                    bits(&one_by_one),
                    "budget {budget}, width {width}: the graph gives other bits than the launches one by one"
                );
            }
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_round_on_a_bf16_model_is_k_feeds() {
        let model = open_tiny();
        let tokens = round_tokens(3);
        let mut round = model.new_state();
        model.feed_round(&mut round, &tokens);
        let mut fed = model.new_state();
        for token in &tokens {
            model.feed(&mut fed, *token);
        }
        assert_bits(
            &model.scores(&mut round),
            &model.scores(&mut fed),
            "a round of 3 on BF16",
        );
    }

    #[test]
    fn a_round_past_the_context_is_refused_before_the_capture() {
        let folder = four_bit_tiny_folder("local-llm-gpu-round-context");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(9);
        let mut last = model.new_state();
        set_position(&model, &mut last, CONTEXT_LIMIT - 3);
        model.feed_round(&mut last, &tokens[..3]);
        assert_eq!(last.kept.position, CONTEXT_LIMIT);
        let mut state = model.new_state();
        set_position(&model, &mut state, CONTEXT_LIMIT - 2);
        for count in [0, 3, 9] {
            let refused = catch_unwind(AssertUnwindSafe(|| {
                model.feed_round(&mut state, &tokens[..count])
            }));
            assert!(refused.is_err(), "a round of {count} at 2,046 was fed");
            assert!(state.rounds.is_empty(), "a round of {count} made a round");
            assert_eq!(state.kept.position, CONTEXT_LIMIT - 2);
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_weights_are_on_the_card() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-card");
        for budget in [usize::MAX, 0] {
            let model =
                GpuModel::open_with_budget(&folder, Some(budget)).expect("the drafter model opens");
            for name in [
                "mtp.fc_embedding.weight",
                "mtp.fc_hidden.weight",
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            ] {
                assert!(
                    is_int8(&model, name),
                    "budget {budget}: {name} is not 8 bits on the card"
                );
            }
            assert!(
                !model
                    .gpu
                    .matrices
                    .contains_key("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"),
                "budget {budget}: the indexer is on the card"
            );
            for name in [
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.layers.0.self_attn.q_norm.weight",
                "mtp.hyper_connection_mixer.hc_norm.weight",
            ] {
                assert!(
                    model.small.contains_key(name),
                    "budget {budget}: {name} is not a small weight on the card"
                );
            }
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_experts_are_whole_in_vram_and_outside_the_placement() {
        const TINY_EXPERTS: u32 = 8;
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-experts");
        let plain_folder = four_bit_tiny_folder("local-llm-gpu-drafter-experts-plain");
        for budget in [usize::MAX, 0] {
            let model =
                GpuModel::open_with_budget(&folder, Some(budget)).expect("the drafter model opens");
            let plain = GpuModel::open_with_budget(&plain_folder, Some(budget))
                .expect("the 4-bit model opens");
            let experts = model.gpu.experts.borrow();
            let drafter = experts
                .get("mtp.layers.0.mlp.experts")
                .expect("the drafter experts are on the card");
            assert!(
                drafter.pinned.is_none(),
                "budget {budget}: a drafter expert is pinned"
            );
            let homes = drafter
                .homes
                .to_host_vec(&model.gpu.stream)
                .expect("read the homes");
            drop(experts);
            assert_eq!(
                homes,
                (0..TINY_EXPERTS).collect::<Vec<u32>>(),
                "budget {budget}: not every drafter expert is in VRAM"
            );
            assert_eq!(model.placement().layers, plain.placement().layers);
            assert_eq!(model.placement().vram_bytes, plain.placement().vram_bytes);
            assert_eq!(
                model.placement().pinned_bytes,
                plain.placement().pinned_bytes
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&plain_folder).expect("remove the test folder");
    }

    #[test]
    fn the_use_of_a_drafter_model_has_the_main_layers_only() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-use");
        std::fs::write(
            format!("{folder}/expert-use.txt"),
            "1 2 3 4 5 6 7 8\n8 7 6 5 4 3 2 1\n",
        )
        .expect("write the use file");
        let model = GpuModel::open_with_budget(&folder, Some(0))
            .expect("the drafter model opens with its use file");
        let state = model.new_state();
        assert_eq!(model.expert_use(&state).layers.len(), 2);
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn only_a_four_bit_model_with_mtp_experts_has_a_drafter() {
        let plain_folder = four_bit_tiny_folder("local-llm-gpu-drafter-flag-plain");
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-flag");
        assert!(!open_tiny().has_drafter(), "the BF16 model has a drafter");
        let plain =
            GpuModel::open_with_budget(&plain_folder, Some(0)).expect("the 4-bit model opens");
        assert!(
            !plain.has_drafter(),
            "a 4-bit model without MTP has a drafter"
        );
        let drafter =
            GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        assert!(drafter.has_drafter(), "the drafter model has no drafter");
        std::fs::remove_dir_all(&plain_folder).expect("remove the test folder");
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn dflash_draft_width_follows_the_model() {
        let plain = four_bit_tiny_folder("local-llm-dflash-width-plain");
        let drafter = drafter_tiny_folder("local-llm-dflash-width-drafter");
        let dflash = tiny_drafter_folder("local-llm-dflash-width-folder", Change::Nothing);
        let plain_model =
            GpuModel::open_with_budget(&plain, Some(0)).expect("the 4-bit model opens");
        assert_eq!(
            plain_model.draft_width(),
            0,
            "a 4-bit model with no drafter"
        );
        let drafter_model =
            GpuModel::open_with_budget(&drafter, Some(0)).expect("the drafter model opens");
        assert_eq!(drafter_model.draft_width(), 1, "the MTP drafter");
        let dflash_model = GpuModel::open_with_dflash(&plain, Some(0), Some(&dflash))
            .expect("the 4-bit model with DFlash opens");
        assert_eq!(dflash_model.draft_width(), 7, "the DFlash drafter");
        let bf16 =
            GpuModel::open_with_dflash(&format!("{TINY_KEY_DIR}/model"), None, Some(&dflash))
                .expect("the BF16 model with DFlash opens");
        assert_eq!(bf16.draft_width(), 0, "a BF16 model cannot check");
        std::fs::remove_dir_all(&plain).expect("remove the test folder");
        std::fs::remove_dir_all(&drafter).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn an_engine_hands_on_no_more_guesses_than_its_limit() {
        use crate::answer::{Engine, GpuEngine};
        let dflash = tiny_drafter_folder("local-llm-engine-limit-dflash", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-engine-limit-model");
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(6);
        for limit in [7, 3, 1] {
            let mut engine = GpuEngine::with_drafts(&model, limit);
            let mut second = model.new_state();
            let mut third = model.new_state();
            for token in &tokens[..5] {
                engine.feed(*token);
                model.feed(&mut second, *token);
                model.feed(&mut third, *token);
            }
            let guesses = engine.draft(tokens[5]);
            let block = model.draft_block(&mut second, tokens[5]);
            let adaptive = model.draft_block_adaptive(&mut third, tokens[5]);
            let want_len = limit.min(adaptive.len());
            assert!(guesses.len() <= limit && !guesses.is_empty());
            assert_eq!(
                guesses,
                block[..guesses.len()],
                "the guesses match the block prefix"
            );
            assert_eq!(
                guesses,
                adaptive[..want_len],
                "the adaptive guesses up to limit"
            );
            assert_eq!(engine.draft_width(), 7, "the DFlash block is 7 wide");
        }
        assert_eq!(GpuEngine::new(&model).draft_width(), 7);
        assert_eq!(GpuEngine::with_drafts(&model, 0).draft_width(), 0);
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
        let drafter = drafter_tiny_folder("local-llm-engine-limit-drafter");
        let mtp = GpuModel::open_with_budget(&drafter, Some(0)).expect("the drafter model opens");
        let mut engine = GpuEngine::with_drafts(&mtp, 5);
        let mut second = mtp.new_state();
        for token in &tokens[..5] {
            engine.feed(*token);
            mtp.feed(&mut second, *token);
        }
        let guesses = engine.draft(tokens[5]);
        assert_eq!(engine.draft_width(), 1, "the MTP drafter guesses one");
        assert_eq!(guesses, [mtp.draft(&mut second, tokens[5])]);
        std::fs::remove_dir_all(&drafter).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_names_are_built_from_the_layer_prefix() {
        assert_eq!(layer_prefix(3), "model.language_model.layers.3");
        assert_eq!(layer_prefix(MTP_LAYER), "mtp.layers.0");
        assert_eq!(
            attention_name(MTP_LAYER, "q_proj.weight"),
            "mtp.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(mlp_name(MTP_LAYER, "experts"), "mtp.layers.0.mlp.experts");
        assert_eq!(
            mlp_name(5, "gate.weight"),
            "model.language_model.layers.5.mlp.gate.weight"
        );
    }

    fn mtp_slot(model: &GpuModel, state: &GpuState, slot: usize) -> Vec<f32> {
        let cache = &state.kept.attention[&MTP_LAYER];
        let mut pair = cache.read_keys_at(&model.gpu.stream, slot);
        pair.extend(cache.read_values_at(&model.gpu.stream, slot));
        pair
    }

    fn logits_of(model: &GpuModel, state: &GpuState) -> Vec<f32> {
        state
            .logits
            .to_host_vec(&model.gpu.stream)
            .expect("copy the scores back")
    }

    fn is_all_zero(values: &[f32]) -> bool {
        values.iter().all(|value| *value == 0.0)
    }

    fn bf16_values(model: &GpuModel, name: &str) -> Vec<f32> {
        let bytes = model
            .weights
            .bytes(name)
            .expect("the drafter model holds the tensor");
        bf16_bytes_to_f32(bytes)
    }

    fn int8_matvec(weight: &[f32], row_len: usize, x: &[f32]) -> Vec<f32> {
        let rows = quantize_int8_rows(weight, row_len);
        let mut y = Vec::new();
        for (row, scale) in rows.row_scales.iter().enumerate() {
            let codes = &rows.codes[row * row_len..(row + 1) * row_len];
            let sum: f32 = codes
                .iter()
                .zip(x)
                .map(|(code, value)| f32::from(*code) * value)
                .sum();
            y.push(sum * scale);
        }
        y
    }

    fn per_stream(weight: &[f32], row_len: usize, x: &[f32]) -> Vec<f32> {
        let mut y = Vec::new();
        for stream in x.chunks(row_len) {
            y.extend(int8_matvec(weight, row_len, stream));
        }
        y
    }

    fn fused_on_host(model: &GpuModel, token: u32, streams: &[f32]) -> Vec<f32> {
        let hidden = model.config.hidden_size;
        let eps = model.config.rms_norm_eps;
        let embedding = embedding_streams(&model.config, &model.weights, token);
        let embedding_norm = bf16_values(model, "mtp.pre_fc_norm_embedding.weight");
        let normed_embedding = rms_norm(
            &embedding,
            &embedding_norm.repeat(model.config.hc_count),
            hidden,
            eps,
        );
        let hidden_norm = bf16_values(model, "mtp.pre_fc_norm_hidden.weight");
        let normed_hidden = rms_norm(streams, &hidden_norm, streams.len(), eps);
        let fc_embedding = bf16_values(model, "mtp.fc_embedding.weight");
        let fc_hidden = bf16_values(model, "mtp.fc_hidden.weight");
        let embedding_fc = per_stream(&fc_embedding, hidden, &normed_embedding);
        let hidden_fc = per_stream(&fc_hidden, hidden, &normed_hidden);
        hidden_fc
            .iter()
            .zip(&embedding_fc)
            .map(|(hidden, embedding)| hidden + embedding)
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: the lengths differ");
        let largest = want
            .iter()
            .fold(0.0f32, |largest, value| largest.max(value.abs()));
        for (index, (got_value, want_value)) in got.iter().zip(want).enumerate() {
            assert!(
                (got_value - want_value).abs() <= 1e-3 * largest,
                "{what}: value {index} is {got_value}, the host has {want_value}"
            );
        }
    }

    #[test]
    fn a_drafter_changes_no_bit_of_the_scores() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-bits");
        let plain_folder = four_bit_tiny_folder("local-llm-gpu-drafter-bits-plain");
        let tokens = round_tokens(12);
        for budget in [usize::MAX, 0] {
            let model =
                GpuModel::open_with_budget(&folder, Some(budget)).expect("the drafter model opens");
            let plain = GpuModel::open_with_budget(&plain_folder, Some(budget))
                .expect("the 4-bit model opens");
            assert_eq!(
                bits(&scores_by_feed(&model, &tokens, GpuModel::feed)),
                bits(&scores_by_feed(&plain, &tokens, GpuModel::feed)),
                "budget {budget}: the drafter changes the scores of one feed at a time"
            );
            for width in [3, ROUND_WIDTH] {
                assert_eq!(
                    bits(&scores_by_round(
                        &model,
                        &tokens,
                        width,
                        GpuModel::feed_round
                    )),
                    bits(&scores_by_round(
                        &plain,
                        &tokens,
                        width,
                        GpuModel::feed_round
                    )),
                    "budget {budget}, width {width}: the drafter changes the scores of a round"
                );
            }
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&plain_folder).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_cache_is_the_same_after_a_round_and_after_feeds() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-cache");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        let tokens = round_tokens(8);
        let mut rounded = model.new_state();
        model.feed_round(&mut rounded, &tokens[..3]);
        model.feed_round(&mut rounded, &tokens[3..7]);
        let mut fed = model.new_state();
        for token in &tokens[..7] {
            model.feed(&mut fed, *token);
        }
        for slot in 0..6 {
            assert_bits(
                &mtp_slot(&model, &rounded, slot),
                &mtp_slot(&model, &fed, slot),
                &format!("MTP slot {slot} after a round"),
            );
        }
        let guess_rounded = model.draft(&mut rounded, tokens[7]);
        let guess_fed = model.draft(&mut fed, tokens[7]);
        assert_eq!(guess_rounded, guess_fed, "the drafts differ");
        assert_bits(
            &logits_of(&model, &rounded),
            &logits_of(&model, &fed),
            "the draft's scores after a round",
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_writes_slot_p_minus_one_and_not_slot_p() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-slots");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        let tokens = round_tokens(3);
        let mut state = model.new_state();
        model.feed(&mut state, tokens[0]);
        let junk = mtp_slot(&model, &state, 0);
        assert!(!is_all_zero(&junk), "feeding token 0 left slot 0 zero");
        assert!(
            is_all_zero(&mtp_slot(&model, &state, 1)),
            "feeding token 0 wrote slot 1"
        );
        model.feed(&mut state, tokens[1]);
        assert_ne!(
            mtp_slot(&model, &state, 0),
            junk,
            "feeding token 1 left slot 0 as it was"
        );
        assert!(
            is_all_zero(&mtp_slot(&model, &state, 1)),
            "feeding token 1 wrote slot 1"
        );
        model.feed(&mut state, tokens[2]);
        assert!(
            !is_all_zero(&mtp_slot(&model, &state, 1)),
            "feeding token 2 left slot 1 zero"
        );
        assert!(
            is_all_zero(&mtp_slot(&model, &state, 2)),
            "feeding token 2 wrote slot 2"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_input_matches_the_host() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-input");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        let tokens = round_tokens(4);
        let mut state = model.new_state();
        for token in &tokens[..3] {
            model.feed(&mut state, *token);
        }
        let streams = state
            .streams
            .to_host_vec(&model.gpu.stream)
            .expect("copy the streams back");
        model.stage_draft(&state.kept, &mut state.round, tokens[3]);
        model.upload_fuse_embedding(&mut state.round);
        model.gather_hidden(&mut state.round, &state.streams);
        model.fuse(&mut state.round);
        let fused = state
            .round
            .streams
            .to_host_vec(&model.gpu.stream)
            .expect("copy the MTP input back");
        assert_close(
            &fused,
            &fused_on_host(&model, tokens[3], &streams),
            "the MTP input",
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_draft_changes_no_score() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-no-score");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        let tokens = round_tokens(6);
        let mut drafted = model.new_state();
        let mut plain = model.new_state();
        for token in &tokens[..5] {
            model.feed(&mut drafted, *token);
            model.feed(&mut plain, *token);
        }
        let first = model.draft(&mut drafted, tokens[5]);
        let first_scores = logits_of(&model, &drafted);
        let second = model.draft(&mut drafted, tokens[5]);
        assert_eq!(first, second, "a second draft gave another token");
        assert_bits(
            &logits_of(&model, &drafted),
            &first_scores,
            "a second draft gave other scores",
        );
        model.feed(&mut drafted, tokens[5]);
        model.feed(&mut plain, tokens[5]);
        assert_bits(
            &model.scores(&mut drafted),
            &model.scores(&mut plain),
            "the draft changed a score",
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_draft_needs_a_drafter() {
        let folder = four_bit_tiny_folder("local-llm-gpu-drafter-refused");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut state = model.new_state();
        let panic = catch_unwind(AssertUnwindSafe(|| model.draft(&mut state, 0)))
            .expect_err("a model without a drafter drafted");
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"the model has no drafter")
        );
        assert!(
            state.round.draft_graph.is_none(),
            "a graph was captured for a refused draft"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn the_drafter_graphs_give_the_bits_of_the_launches_one_by_one() {
        let folder = drafter_tiny_folder("local-llm-gpu-drafter-graph");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        let tokens = round_tokens(4);
        let mut graphed = model.new_state();
        model.feed_round(&mut graphed, &tokens[..3]);
        let mut eager = model.new_state();
        model.feed_round_eager(&mut eager, &tokens[..3]);
        for slot in 0..3 {
            assert_bits(
                &mtp_slot(&model, &graphed, slot),
                &mtp_slot(&model, &eager, slot),
                &format!("MTP slot {slot} of a round"),
            );
        }
        let guess = model.draft(&mut graphed, tokens[3]);
        let guess_eager = model.draft_eager(&mut eager, tokens[3]);
        assert_eq!(guess, guess_eager, "the drafts differ");
        assert_bits(
            &logits_of(&model, &graphed),
            &logits_of(&model, &eager),
            "the draft's graph gives other bits than the launches one by one",
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
        match panic.downcast_ref::<&str>() {
            Some(text) => text.to_string(),
            None => panic
                .downcast_ref::<String>()
                .expect("the panic carries its message")
                .clone(),
        }
    }

    #[test]
    fn a_check_gives_the_scores_of_feeding_one_by_one() {
        let plain = four_bit_tiny_folder("local-llm-gpu-check-scores");
        let drafter = drafter_tiny_folder("local-llm-gpu-check-scores-drafter");
        let tokens = round_tokens(12);
        for folder in [&plain, &drafter] {
            for budget in [usize::MAX, 0] {
                let model =
                    GpuModel::open_with_budget(folder, Some(budget)).expect("the model opens");
                let one_by_one = scores_by_feed(&model, &tokens, GpuModel::feed);
                for width in 2..=ROUND_WIDTH {
                    let mut state = model.new_state();
                    let rows = model.check(&mut state, &tokens[..width]);
                    assert_eq!(
                        bits(&rows),
                        bits(&one_by_one[..width]),
                        "{folder}, budget {budget}: a check of {width} gives other bits than feeding one by one"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&plain).expect("remove the test folder");
        std::fs::remove_dir_all(&drafter).expect("remove the test folder");
    }

    #[test]
    fn a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens() {
        let plain = four_bit_tiny_folder("local-llm-gpu-check-keep");
        let drafter = drafter_tiny_folder("local-llm-gpu-check-keep-drafter");
        let tokens = round_tokens(12);
        for folder in [&plain, &drafter] {
            for budget in [usize::MAX, 0] {
                let model =
                    GpuModel::open_with_budget(folder, Some(budget)).expect("the model opens");
                for width in [2, 3, ROUND_WIDTH] {
                    for count in 1..=width {
                        let what = format!("budget {budget}, a check of {width}, keep {count}");
                        let mut kept = model.new_state();
                        model.check(&mut kept, &tokens[..width]);
                        model.keep(&mut kept, count);
                        let mut fed = model.new_state();
                        for token in &tokens[..count] {
                            model.feed(&mut fed, *token);
                        }
                        assert_bits(&model.scores(&mut kept), &model.scores(&mut fed), &what);
                        for token in &tokens[count..count + 2] {
                            model.feed(&mut kept, *token);
                            model.feed(&mut fed, *token);
                            assert_bits(&model.scores(&mut kept), &model.scores(&mut fed), &what);
                        }
                    }
                }
            }
        }
        std::fs::remove_dir_all(&plain).expect("remove the test folder");
        std::fs::remove_dir_all(&drafter).expect("remove the test folder");
    }

    #[test]
    fn a_check_then_keep_drafts_as_feeding_does() {
        let folder = drafter_tiny_folder("local-llm-gpu-check-draft");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        let tokens = round_tokens(12);
        for width in [2, 3, ROUND_WIDTH] {
            for count in 1..=width {
                let what = format!("a check of {width}, keep {count}");
                let mut kept = model.new_state();
                model.check(&mut kept, &tokens[..width]);
                model.keep(&mut kept, count);
                let mut fed = model.new_state();
                for token in &tokens[..count] {
                    model.feed(&mut fed, *token);
                }
                for slot in 0..count - 1 {
                    assert_bits(
                        &mtp_slot(&model, &kept, slot),
                        &mtp_slot(&model, &fed, slot),
                        &format!("{what}: MTP slot {slot}"),
                    );
                }
                let guess_kept = model.draft(&mut kept, tokens[count]);
                let guess_fed = model.draft(&mut fed, tokens[count]);
                assert_eq!(guess_kept, guess_fed, "{what}: the drafts differ");
                assert_bits(
                    &logits_of(&model, &kept),
                    &logits_of(&model, &fed),
                    &format!("{what}: the draft's scores"),
                );
            }
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_check_after_a_check_keeps_the_state_right() {
        let folder = four_bit_tiny_folder("local-llm-gpu-check-twice");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(8);
        let one_by_one = scores_by_feed(&model, &tokens, GpuModel::feed);
        let mut state = model.new_state();
        model.check(&mut state, &tokens[0..2]);
        model.keep(&mut state, 1);
        assert_bits(&model.scores(&mut state), &one_by_one[0], "after keep 1");
        model.check(&mut state, &tokens[1..3]);
        model.keep(&mut state, 2);
        assert_bits(&model.scores(&mut state), &one_by_one[2], "after keep 2");
        model.feed_round(&mut state, &tokens[3..6]);
        assert_bits(&model.scores(&mut state), &one_by_one[5], "after a round");
        model.check(&mut state, &tokens[6..8]);
        model.keep(&mut state, 1);
        assert_bits(
            &model.scores(&mut state),
            &one_by_one[6],
            "after a last keep",
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_check_graph_gives_the_bits_of_the_launches_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-gpu-check-graph");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(8);
        for width in [2, ROUND_WIDTH] {
            let mut graphed = model.new_state();
            let mut eager = model.new_state();
            let graph_rows = model.check(&mut graphed, &tokens[..width]);
            let eager_rows = model.check_eager(&mut eager, &tokens[..width]);
            assert_eq!(
                bits(&graph_rows),
                bits(&eager_rows),
                "width {width}: the graph gives other bits than the launches one by one"
            );
            model.keep(&mut graphed, 1);
            model.keep(&mut eager, 1);
            assert_bits(
                &model.scores(&mut graphed),
                &model.scores(&mut eager),
                &format!("width {width}, after keep 1"),
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_check_is_refused_before_any_change() {
        let folder = four_bit_tiny_folder("local-llm-gpu-check-refused");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(ROUND_WIDTH + 1);
        for (count, message) in [
            (0, "a check holds 2 to 8 tokens, got 0"),
            (1, "a check holds 2 to 8 tokens, got 1"),
            (ROUND_WIDTH + 1, "a check holds 2 to 8 tokens, got 9"),
        ] {
            let mut state = model.new_state();
            let refused = catch_unwind(AssertUnwindSafe(|| {
                model.check(&mut state, &tokens[..count])
            }));
            let panic = refused.expect_err("a check of the wrong size was run");
            assert_eq!(panic_text(&*panic), message);
            assert!(state.checks.is_empty(), "a check of {count} made a round");
            assert_eq!(state.kept.position, 0);
        }
        let mut late = model.new_state();
        set_position(&model, &mut late, CONTEXT_LIMIT - 1);
        let refused = catch_unwind(AssertUnwindSafe(|| model.check(&mut late, &tokens[..2])));
        let panic = refused.expect_err("a check past the context was run");
        assert_eq!(
            panic_text(&*panic),
            format!("the context holds {CONTEXT_LIMIT} tokens")
        );
        assert!(
            late.checks.is_empty(),
            "a check past the context made a round"
        );
        assert_eq!(late.kept.position, CONTEXT_LIMIT - 1);
        let bf16 = open_tiny();
        let mut plain = bf16.new_state();
        let refused = catch_unwind(AssertUnwindSafe(|| bf16.check(&mut plain, &tokens[..2])));
        let panic = refused.expect_err("a BF16 model was checked");
        assert_eq!(panic_text(&*panic), "a check needs 4-bit experts");
        assert!(plain.checks.is_empty(), "a BF16 check made a round");
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_check_keep_is_refused_without_a_matching_check() {
        let folder = four_bit_tiny_folder("local-llm-gpu-check-keep-refused");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let tokens = round_tokens(4);
        let mut state = model.new_state();
        let refused = catch_unwind(AssertUnwindSafe(|| model.keep(&mut state, 1)));
        let panic = refused.expect_err("a keep with no check was run");
        assert_eq!(
            panic_text(&*panic),
            "keep needs a check, with no feed since it"
        );
        model.check(&mut state, &tokens[..2]);
        for (count, message) in [
            (0, "keep takes 1 to 2 of the checked tokens, got 0"),
            (3, "keep takes 1 to 2 of the checked tokens, got 3"),
        ] {
            let refused = catch_unwind(AssertUnwindSafe(|| model.keep(&mut state, count)));
            let panic = refused.expect_err("a keep of the wrong size was run");
            assert_eq!(panic_text(&*panic), message);
            assert_eq!(
                state.kept.position, 2,
                "a refused keep {count} moved the position"
            );
        }
        model.keep(&mut state, 1);
        assert_eq!(state.kept.position, 1);
        model.check(&mut state, &tokens[1..3]);
        model.feed(&mut state, tokens[3]);
        let refused = catch_unwind(AssertUnwindSafe(|| model.keep(&mut state, 1)));
        let panic = refused.expect_err("a keep after a feed was run");
        assert_eq!(
            panic_text(&*panic),
            "keep needs a check, with no feed since it"
        );
        assert_eq!(state.kept.position, 4);
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    enum Change {
        Nothing,
        Without(&'static str),
        Shape(&'static str, Vec<usize>),
        Field(&'static str, serde_json::Value),
    }

    fn tiny_drafter_tensors() -> Vec<(String, Vec<usize>)> {
        let mut tensors = vec![
            ("fc.weight".to_string(), vec![64, 128]),
            ("hidden_norm.weight".to_string(), vec![64]),
            ("norm.weight".to_string(), vec![64]),
            (
                "candidate_selector.hidden_projection.weight".to_string(),
                vec![16, 64],
            ),
            (
                "candidate_selector.predecessor_codebook".to_string(),
                vec![300, 16],
            ),
            (
                "candidate_selector.successor_codebook".to_string(),
                vec![300, 16],
            ),
        ];
        for layer in 0..2 {
            let parts = [
                ("input_layernorm.weight", vec![64]),
                ("post_attention_layernorm.weight", vec![64]),
                ("self_attn.q_proj.weight", vec![64, 64]),
                ("self_attn.k_proj.weight", vec![32, 64]),
                ("self_attn.v_proj.weight", vec![32, 64]),
                ("self_attn.o_proj.weight", vec![64, 64]),
                ("self_attn.q_norm.weight", vec![32]),
                ("self_attn.k_norm.weight", vec![32]),
                ("mlp.gate_proj.weight", vec![128, 64]),
                ("mlp.up_proj.weight", vec![128, 64]),
                ("mlp.down_proj.weight", vec![64, 128]),
                ("attention_conv.base_kernel", vec![2, 2, 64]),
                ("attention_conv.kernel_projection.weight", vec![16, 64]),
                ("mlp_conv.base_kernel", vec![2, 2, 64]),
                ("mlp_conv.kernel_projection.weight", vec![16, 64]),
            ];
            for (part, shape) in parts {
                tensors.push((format!("layers.{layer}.{part}"), shape));
            }
        }
        tensors
    }

    fn tiny_value(seed: usize, index: usize) -> f32 {
        let step = (index * 7919 + seed * 104729) % 2000;
        (step as f32 + 0.5) / 1000.0 - 1.0
    }

    fn tiny_drafter_values(name: &str, shape: &[usize], seed: usize) -> Vec<f32> {
        let (offset, scale) = if shape.len() == 1 {
            (1.0, 0.1)
        } else if name.ends_with("codebook") {
            (0.0, 0.5)
        } else {
            (0.0, 0.2)
        };
        let count: usize = shape.iter().product();
        (0..count)
            .map(|index| offset + scale * tiny_value(seed, index))
            .collect()
    }

    fn tiny_drafter_folder(dir_name: &str, change: Change) -> String {
        let mut tensors = tiny_drafter_tensors();
        match &change {
            Change::Without(name) => tensors.retain(|(tensor, _)| tensor.as_str() != *name),
            Change::Shape(name, shape) => {
                for (tensor, tensor_shape) in tensors.iter_mut() {
                    if tensor.as_str() == *name {
                        *tensor_shape = shape.clone();
                    }
                }
            }
            Change::Nothing | Change::Field(..) => {}
        }
        let mut config = serde_json::json!({
            "rope_theta": 10000000,
            "dflash_config": {
                "target_layer_ids": [0, 0],
                "mask_token_id": 299,
                "block_size": 8,
                "conv_group_size": 16,
                "selector_top_k": 4
            }
        });
        match &change {
            Change::Field(key, value) => config["dflash_config"][*key] = value.clone(),
            Change::Nothing | Change::Without(_) | Change::Shape(..) => {}
        }
        let mut named = Vec::new();
        let mut data = Vec::new();
        for (seed, (name, shape)) in tensors.iter().enumerate() {
            let values = tiny_drafter_values(name, shape, seed);
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| to_bf16(*value).to_le_bytes())
                .collect();
            push_tensor(&mut named, &mut data, name, Dtype::Bf16, shape, &bytes);
        }
        let (_, dir) = write_folder(dir_name, &config.to_string(), &named, data);
        dir.to_str().expect("a UTF-8 path").to_string()
    }

    fn dflash_values(folder: &str, name: &str) -> Vec<f32> {
        let weights = WeightSet::open_dir(folder).expect("the DFlash folder opens");
        bf16_bytes_to_f32(weights.bytes(name).expect("the folder holds the tensor"))
    }

    fn dflash_on_card(model: &GpuModel, name: &str) -> Vec<f32> {
        let dflash = model
            .dflash
            .as_ref()
            .expect("the model holds its DFlash folder");
        let buffer = dflash
            .small
            .get(name)
            .expect("the DFlash weight is on the card");
        buffer
            .to_host_vec(&model.gpu.stream)
            .expect("copy the DFlash weight back")
    }

    #[test]
    fn dflash_open_puts_the_weights_on_the_card() {
        let dflash = tiny_drafter_folder("local-llm-dflash-on-card", Change::Nothing);
        let plain = four_bit_tiny_folder("local-llm-dflash-on-card-plain");
        let with_mtp = drafter_tiny_folder("local-llm-dflash-on-card-mtp");
        for folder in [&plain, &with_mtp] {
            for budget in [usize::MAX, 0] {
                let model = GpuModel::open_with_dflash(folder, Some(budget), Some(&dflash))
                    .expect("the model with its DFlash folder opens");
                for name in [
                    "dflash.fc.weight",
                    "dflash.layers.0.self_attn.q_proj.weight",
                    "dflash.layers.1.mlp.down_proj.weight",
                    "dflash.layers.0.attention_conv.kernel_projection.weight",
                    "dflash.candidate_selector.hidden_projection.weight",
                ] {
                    assert!(
                        is_int8(&model, name),
                        "{name} is not 8 bits, budget {budget}"
                    );
                }
                for name in [
                    "dflash.candidate_selector.predecessor_codebook",
                    "dflash.candidate_selector.successor_codebook",
                ] {
                    assert!(
                        !model.gpu.matrices.contains_key(name),
                        "{name} is on the card"
                    );
                }
                let norm = dflash_on_card(&model, "dflash.norm.weight");
                let want: Vec<f32> = dflash_values(&dflash, "norm.weight")
                    .iter()
                    .map(|value| value - 1.0)
                    .collect();
                assert_bits(&norm, &want, "the norm is not w - 1");
                let base = dflash_on_card(&model, "dflash.layers.0.attention_conv.base_kernel");
                let want = dflash_values(&dflash, "layers.0.attention_conv.base_kernel");
                assert_bits(&base, &want, "the base kernel is not its BF16 values");
                let config = &model.dflash.as_ref().expect("the DFlash config").config;
                assert_eq!(config.layers, 2);
                assert_eq!(config.head_dim, 32);
                assert_eq!(config.tap_layers, vec![1, 1]);
            }
        }
        std::fs::remove_dir_all(&plain).expect("remove the test folder");
        std::fs::remove_dir_all(&with_mtp).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_open_loads_no_mtp() {
        let folder = drafter_tiny_folder("local-llm-dflash-no-mtp");
        let dflash = tiny_drafter_folder("local-llm-dflash-no-mtp-folder", Change::Nothing);
        let with = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the model with its DFlash folder opens");
        assert!(!with.has_drafter(), "the MTP drafter is loaded");
        assert!(with.has_dflash(), "the DFlash folder is not loaded");
        for name in with.gpu.matrices.keys() {
            assert!(
                !name.starts_with(crate::gpu::MTP_PREFIX),
                "{name} is on the card"
            );
        }
        for name in with.gpu.experts.borrow().keys() {
            assert!(
                !name.starts_with(crate::gpu::MTP_PREFIX),
                "{name} is in the experts"
            );
        }
        let without = GpuModel::open_with_budget(&folder, Some(0)).expect("the model opens");
        assert!(without.has_drafter(), "the MTP drafter is not loaded");
        assert!(!without.has_dflash());
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_open_changes_no_score() {
        let folder = four_bit_tiny_folder("local-llm-dflash-no-score");
        let dflash = tiny_drafter_folder("local-llm-dflash-no-score-folder", Change::Nothing);
        let plain = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let with = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the model with its DFlash folder opens");
        let tokens = round_tokens(6);
        assert_eq!(
            bits(&scores_by_feed(&with, &tokens, GpuModel::feed)),
            bits(&scores_by_feed(&plain, &tokens, GpuModel::feed)),
            "the DFlash folder changed the scores"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_open_refuses_a_folder_that_does_not_fit() {
        let folder = four_bit_tiny_folder("local-llm-dflash-refused");
        let rows: [(Change, &str); 7] = [
            (Change::Without("fc.weight"), "fc.weight"),
            (
                Change::Field("target_layer_ids", serde_json::json!([1, 1])),
                "tap layer",
            ),
            (
                Change::Field("mask_token_id", serde_json::json!(300)),
                "mask_token_id",
            ),
            (
                Change::Field("block_size", serde_json::json!(4)),
                "block_size",
            ),
            (
                Change::Field("selector_top_k", serde_json::json!(301)),
                "selector_top_k",
            ),
            (
                Change::Shape("candidate_selector.predecessor_codebook", vec![299, 16]),
                "codebook",
            ),
            (Change::Shape("fc.weight", vec![32, 64]), "hidden"),
        ];
        for (row, (change, word)) in rows.into_iter().enumerate() {
            let dflash = tiny_drafter_folder(&format!("local-llm-dflash-refused-{row}"), change);
            let reason = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
                .err()
                .expect("the folder that does not fit is refused");
            assert!(reason.contains(word), "row {row}: {reason}");
            std::fs::remove_dir_all(&dflash).expect("remove the test folder");
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    fn dflash_width(model: &GpuModel) -> usize {
        let config = &model
            .dflash
            .as_ref()
            .expect("the model holds its DFlash folder")
            .config;
        dflash_key_value_width(config)
    }

    fn dflash_caches(model: &GpuModel, state: &GpuState) -> Vec<(Vec<f32>, Vec<f32>)> {
        let mut caches = Vec::new();
        for cache in &state.kept.dflash {
            let keys = cache
                .keys
                .to_host_vec(&model.gpu.stream)
                .expect("copy the DFlash keys back");
            let values = cache
                .values
                .to_host_vec(&model.gpu.stream)
                .expect("copy the DFlash values back");
            caches.push((keys, values));
        }
        caches
    }

    fn dflash_slots(model: &GpuModel, state: &GpuState, slots: usize) -> Vec<f32> {
        let width = dflash_width(model);
        let mut values = Vec::new();
        for (keys, stored) in dflash_caches(model, state) {
            values.extend_from_slice(&keys[..slots * width]);
            values.extend_from_slice(&stored[..slots * width]);
        }
        values
    }

    fn dflash_norm(folder: &str, name: &str) -> Vec<f32> {
        dflash_values(folder, name)
            .iter()
            .map(|value| value - 1.0)
            .collect()
    }

    fn rotate_host(values: &[f32], head_dim: usize, position: usize, rope_theta: f32) -> Vec<f32> {
        let frequencies = inverse_frequencies(head_dim, rope_theta);
        let half = head_dim / 2;
        let mut out = values.to_vec();
        for first in (0..values.len()).step_by(head_dim) {
            for pair in 0..half {
                let (sin, cos) = (position as f32 * frequencies[pair]).sin_cos();
                let low = values[first + pair];
                let high = values[first + pair + half];
                out[first + pair] = low * cos - high * sin;
                out[first + pair + half] = high * cos + low * sin;
            }
        }
        out
    }

    fn fill_host(
        model: &GpuModel,
        folder: &str,
        tap: &[f32],
        position: usize,
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let config = &model
            .dflash
            .as_ref()
            .expect("the model holds its DFlash folder")
            .config;
        let eps = model.config.rms_norm_eps;
        let taps = tap.repeat(config.tap_layers.len());
        let fc = dflash_values(folder, "fc.weight");
        let context = int8_matvec(&fc, taps.len(), &taps);
        let hidden_norm = dflash_norm(folder, "hidden_norm.weight");
        let normed = rms_norm(&context, &hidden_norm, context.len(), eps);
        let mut layers = Vec::new();
        for layer in 0..config.layers {
            let k_proj = dflash_values(folder, &format!("layers.{layer}.self_attn.k_proj.weight"));
            let key_raw = int8_matvec(&k_proj, normed.len(), &normed);
            let k_norm = dflash_norm(folder, &format!("layers.{layer}.self_attn.k_norm.weight"));
            let key_normed = rms_norm(&key_raw, &k_norm, config.head_dim, eps);
            let key = rotate_host(&key_normed, config.head_dim, position, config.rope_theta);
            let v_proj = dflash_values(folder, &format!("layers.{layer}.self_attn.v_proj.weight"));
            let value = int8_matvec(&v_proj, normed.len(), &normed);
            layers.push((key, value));
        }
        layers
    }

    #[test]
    fn dflash_fill_taps_match_the_key() {
        let folder = tiny_drafter_folder("local-llm-dflash-fill-taps", Change::Nothing);
        let model =
            GpuModel::open_with_dflash(&format!("{TINY_KEY_DIR}/model"), None, Some(&folder))
                .expect("the tiny model with its DFlash folder opens");
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        let rows = golden(&steps, "L1.attn_hc.mixed");
        for (position, token) in token_ids(&steps).into_iter().enumerate() {
            model.feed(&mut state, token);
            let taps = state
                .round
                .dflash
                .as_ref()
                .expect("the round holds its DFlash taps")
                .taps
                .to_host_vec(&model.gpu.stream)
                .expect("copy the taps back");
            let want = &rows[position * hidden..(position + 1) * hidden];
            assert_close(&taps[..hidden], want, &format!("first tap at {position}"));
            assert_close(&taps[hidden..], want, &format!("second tap at {position}"));
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn dflash_fill_cache_matches_the_host() {
        let folder = tiny_drafter_folder("local-llm-dflash-fill-host", Change::Nothing);
        let model =
            GpuModel::open_with_dflash(&format!("{TINY_KEY_DIR}/model"), None, Some(&folder))
                .expect("the tiny model with its DFlash folder opens");
        let steps = tiny_steps();
        let mut state = model.new_state();
        let hidden = model.config.hidden_size;
        let rows = golden(&steps, "L1.attn_hc.mixed");
        let tokens: Vec<u32> = token_ids(&steps).into_iter().take(5).collect();
        for token in &tokens {
            model.feed(&mut state, *token);
        }
        let width = dflash_width(&model);
        let caches = dflash_caches(&model, &state);
        for position in 0..tokens.len() {
            let tap = &rows[position * hidden..(position + 1) * hidden];
            let host = fill_host(&model, &folder, tap, position);
            for (layer, (want_key, want_value)) in host.iter().enumerate() {
                let (keys, values) = &caches[layer];
                let slot = position * width..(position + 1) * width;
                let what = format!("layer {layer} at slot {position}");
                assert_close(&keys[slot.clone()], want_key, &format!("key, {what}"));
                assert_close(&values[slot], want_value, &format!("value, {what}"));
            }
        }
        let unfed = tokens.len() * width..(tokens.len() + 1) * width;
        for (keys, values) in &caches {
            assert!(
                is_all_zero(&keys[unfed.clone()]),
                "a key past the fed tokens"
            );
            assert!(
                is_all_zero(&values[unfed.clone()]),
                "a value past the fed tokens"
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn dflash_fill_rounds_give_the_bits_of_feeding_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-dflash-fill-rounds");
        let dflash = tiny_drafter_folder("local-llm-dflash-fill-rounds-folder", Change::Nothing);
        let tokens = round_tokens(8);
        for budget in [usize::MAX, 0] {
            let model = GpuModel::open_with_dflash(&folder, Some(budget), Some(&dflash))
                .expect("the 4-bit model with its DFlash folder opens");
            let mut one_by_one = model.new_state();
            for token in &tokens {
                model.feed(&mut one_by_one, *token);
            }
            let mut rounds = model.new_state();
            model.feed_round(&mut rounds, &tokens[..3]);
            model.feed_round(&mut rounds, &tokens[3..7]);
            assert_bits(
                &dflash_slots(&model, &rounds, 7),
                &dflash_slots(&model, &one_by_one, 7),
                &format!("rounds of 3 and 4, budget {budget}"),
            );
            let mut block = model.new_state();
            model.feed_round(&mut block, &tokens);
            assert_bits(
                &dflash_slots(&model, &block, 8),
                &dflash_slots(&model, &one_by_one, 8),
                &format!("a round of 8, budget {budget}"),
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_fill_after_a_check_keeps_the_slots_of_the_kept_tokens() {
        let folder = four_bit_tiny_folder("local-llm-dflash-fill-check");
        let dflash = tiny_drafter_folder("local-llm-dflash-fill-check-folder", Change::Nothing);
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(ROUND_WIDTH + 1);
        for kept in 1..=ROUND_WIDTH {
            let mut checked = model.new_state();
            model.check(&mut checked, &tokens[..ROUND_WIDTH]);
            model.keep(&mut checked, kept);
            let mut fed = model.new_state();
            for token in &tokens[..kept] {
                model.feed(&mut fed, *token);
            }
            let what = format!("keeping {kept} of a check of {ROUND_WIDTH}");
            assert_bits(
                &dflash_slots(&model, &checked, kept),
                &dflash_slots(&model, &fed, kept),
                &what,
            );
            model.feed(&mut checked, tokens[kept]);
            model.feed(&mut fed, tokens[kept]);
            assert_bits(
                &dflash_slots(&model, &checked, kept + 1),
                &dflash_slots(&model, &fed, kept + 1),
                &format!("the next token after {what}"),
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_fill_changes_no_score() {
        let folder = four_bit_tiny_folder("local-llm-dflash-fill-scores");
        let dflash = tiny_drafter_folder("local-llm-dflash-fill-scores-folder", Change::Nothing);
        let plain = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let with = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(12);
        assert_eq!(
            bits(&scores_by_feed(&plain, &tokens, GpuModel::feed)),
            bits(&scores_by_feed(&with, &tokens, GpuModel::feed)),
            "one token at a time"
        );
        for width in [3, ROUND_WIDTH] {
            assert_eq!(
                bits(&scores_by_round(
                    &plain,
                    &tokens,
                    width,
                    GpuModel::feed_round
                )),
                bits(&scores_by_round(
                    &with,
                    &tokens,
                    width,
                    GpuModel::feed_round
                )),
                "rounds of {width}"
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_fill_graph_gives_the_bits_of_the_launches_one_by_one() {
        let folder = four_bit_tiny_folder("local-llm-dflash-fill-graph");
        let dflash = tiny_drafter_folder("local-llm-dflash-fill-graph-folder", Change::Nothing);
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(3);
        let mut graph = model.new_state();
        model.feed_round(&mut graph, &tokens);
        let mut eager = model.new_state();
        model.feed_round_eager(&mut eager, &tokens);
        assert_bits(
            &dflash_slots(&model, &graph, 3),
            &dflash_slots(&model, &eager, 3),
            "a round of 3, graph against launches",
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    fn block_logits(model: &GpuModel, state: &GpuState) -> Vec<f32> {
        let block = state.block.as_ref().expect("the state drafted a block");
        block
            .logits
            .to_host_vec(&model.gpu.stream)
            .expect("copy the block's scores back")
    }

    fn normed_rows(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
        rms_norm(x, &weight.repeat(x.len() / group), group, eps)
    }

    fn add_rows(first: &[f32], second: &[f32]) -> Vec<f32> {
        first.iter().zip(second).map(|(a, b)| a + b).collect()
    }

    fn rotate_columns(config: &DflashConfig, values: &[f32], position: usize) -> Vec<f32> {
        let width = values.len() / ROUND_WIDTH;
        let mut out = Vec::new();
        for (column, row) in values.chunks(width).enumerate() {
            out.extend(rotate_host(
                row,
                config.head_dim,
                position + column,
                config.rope_theta,
            ));
        }
        out
    }

    fn conv_on_host(
        config: &DflashConfig,
        x: &[f32],
        dynamic: &[f32],
        base: &[f32],
        stage: usize,
    ) -> Vec<f32> {
        let channels = config.hidden;
        let groups = channels / config.group_size;
        let kernel = config.conv_kernel;
        let per_column = 2 * kernel * groups;
        let mut out = Vec::with_capacity(x.len());
        for column in 0..x.len() / channels {
            for channel in 0..channels {
                let group = channel / config.group_size;
                let mut sum = 0.0f32;
                for offset in 0..kernel.min(column + 1) {
                    let at = (column - offset) * channels + channel;
                    let weight = base[(stage * kernel + offset) * channels + channel];
                    let scale =
                        dynamic[column * per_column + (stage * kernel + offset) * groups + group];
                    sum += weight * x[at] + scale * x[at];
                }
                out.push(sum);
            }
        }
        out
    }

    fn attend_on_host(
        config: &DflashConfig,
        query: &[f32],
        keys: &[&[f32]],
        values: &[&[f32]],
    ) -> Vec<f32> {
        let head_dim = config.head_dim;
        let heads_per_key = config.heads / config.kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut core = Vec::new();
        for head in 0..config.heads {
            let first = head / heads_per_key * head_dim;
            let own = &query[head * head_dim..(head + 1) * head_dim];
            let scores: Vec<f32> = keys
                .iter()
                .map(|key| {
                    own.iter()
                        .zip(&key[first..first + head_dim])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let largest = scores
                .iter()
                .fold(f32::NEG_INFINITY, |largest, score| largest.max(*score));
            let weights: Vec<f32> = scores.iter().map(|score| (score - largest).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..head_dim {
                let weighted: f32 = weights
                    .iter()
                    .zip(values)
                    .map(|(weight, value)| weight * value[first + d])
                    .sum();
                core.push(weighted / total);
            }
        }
        core
    }

    fn attend_columns_on_host(
        config: &DflashConfig,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        past: (&[f32], &[f32]),
        position: usize,
    ) -> Vec<f32> {
        let width = dflash_key_value_width(config);
        let (past_keys, past_values) = past;
        let past_keys: Vec<&[f32]> = past_keys[..position * width].chunks(width).collect();
        let past_values: Vec<&[f32]> = past_values[..position * width].chunks(width).collect();
        let keys: Vec<&[f32]> = key.chunks(width).collect();
        let values: Vec<&[f32]> = value.chunks(width).collect();
        let query_width = query.len() / ROUND_WIDTH;
        let mut core = Vec::new();
        for column in 0..ROUND_WIDTH {
            let mut column_keys = past_keys.clone();
            column_keys.extend_from_slice(&keys[..=column]);
            let mut column_values = past_values.clone();
            column_values.extend_from_slice(&values[..=column]);
            let own = &query[column * query_width..(column + 1) * query_width];
            core.extend(attend_on_host(config, own, &column_keys, &column_values));
        }
        core
    }

    fn block_layer_on_host(
        model: &GpuModel,
        folder: &str,
        config: &DflashConfig,
        layer: usize,
        past: (&[f32], &[f32]),
        position: usize,
        rows: &[f32],
    ) -> Vec<f32> {
        let eps = model.config.rms_norm_eps;
        let hidden = config.hidden;
        let part = |name: &str| dflash_values(folder, &format!("layers.{layer}.{name}"));
        let norm = |name: &str| dflash_norm(folder, &format!("layers.{layer}.{name}"));
        let a = normed_rows(rows, &norm("input_layernorm.weight"), hidden, eps);
        let dynamic = per_stream(&part("attention_conv.kernel_projection.weight"), hidden, &a);
        let base = part("attention_conv.base_kernel");
        let conv = conv_on_host(config, &a, &dynamic, &base, 0);
        let query = per_stream(&part("self_attn.q_proj.weight"), hidden, &conv);
        let query = normed_rows(
            &query,
            &norm("self_attn.q_norm.weight"),
            config.head_dim,
            eps,
        );
        let key = per_stream(&part("self_attn.k_proj.weight"), hidden, &conv);
        let key = normed_rows(&key, &norm("self_attn.k_norm.weight"), config.head_dim, eps);
        let value = per_stream(&part("self_attn.v_proj.weight"), hidden, &conv);
        let query = rotate_columns(config, &query, position);
        let key = rotate_columns(config, &key, position);
        let core = attend_columns_on_host(config, &query, &key, &value, past, position);
        let o = per_stream(
            &part("self_attn.o_proj.weight"),
            config.heads * config.head_dim,
            &core,
        );
        let o_conv = conv_on_host(config, &o, &dynamic, &base, 1);
        let after_attention = add_rows(rows, &o_conv);
        let a2 = normed_rows(
            &after_attention,
            &norm("post_attention_layernorm.weight"),
            hidden,
            eps,
        );
        let dynamic2 = per_stream(&part("mlp_conv.kernel_projection.weight"), hidden, &a2);
        let mlp_base = part("mlp_conv.base_kernel");
        let c2 = conv_on_host(config, &a2, &dynamic2, &mlp_base, 0);
        let gate = per_stream(&part("mlp.gate_proj.weight"), hidden, &c2);
        let up = per_stream(&part("mlp.up_proj.weight"), hidden, &c2);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| silu(*gate) * up)
            .collect();
        let down = per_stream(&part("mlp.down_proj.weight"), config.intermediate, &act);
        let m = conv_on_host(config, &down, &dynamic2, &mlp_base, 1);
        add_rows(&after_attention, &m)
    }

    fn block_on_host(model: &GpuModel, folder: &str, state: &GpuState, token: u32) -> Vec<f32> {
        let config = &model
            .dflash
            .as_ref()
            .expect("the model holds its DFlash folder")
            .config;
        let mut rows = Vec::new();
        for index in 0..ROUND_WIDTH {
            let id = if index == 0 {
                token
            } else {
                config.mask_token_id
            };
            let row = embedding_streams(&model.config, &model.weights, id);
            rows.extend_from_slice(&row[..config.hidden]);
        }
        for (layer, (keys, values)) in dflash_caches(model, state).iter().enumerate() {
            rows = block_layer_on_host(
                model,
                folder,
                config,
                layer,
                (keys.as_slice(), values.as_slice()),
                state.kept.position,
                &rows,
            );
        }
        normed_rows(
            &rows,
            &dflash_norm(folder, "norm.weight"),
            config.hidden,
            model.config.rms_norm_eps,
        )
    }

    #[test]
    fn dflash_block_matches_the_host() {
        let dflash = tiny_drafter_folder("local-llm-dflash-block-host", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-dflash-block-host-model");
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(6);
        let mut state = model.new_state();
        for token in &tokens[..5] {
            model.feed(&mut state, *token);
        }
        let want_rows = block_on_host(&model, &dflash, &state, tokens[5]);
        let drafts = model.draft_block(&mut state, tokens[5]);
        let block = state.block.as_ref().expect("the draft made the block");
        let rows = block
            .norm_out
            .to_host_vec(&model.gpu.stream)
            .expect("copy the block's rows back");
        assert_close(&rows, &want_rows, "the block's final rows");
        let logits = block_logits(&model, &state);
        let vocab = model.config.vocab_size;
        let hidden = rows.len() / ROUND_WIDTH;
        for index in 0..ROUND_WIDTH - 1 {
            let norm_row = &rows[(index + 1) * hidden..(index + 2) * hidden];
            let want = model.gpu.matvec(LM_HEAD, norm_row);
            assert_bits(
                &logits[index * vocab..(index + 1) * vocab],
                &want,
                "a score of the block differs from its single multiply",
            );
        }
        let projected = block
            .projected
            .to_host_vec(&model.gpu.stream)
            .expect("copy the block's projections back");
        let drafter = model.dflash.as_ref().expect("a DFlash model");
        let scores: Vec<&[f32]> = logits.chunks(model.config.vocab_size).collect();
        let ranks: Vec<&[f32]> = projected.chunks(drafter.config.rank).collect();
        let want_drafts = selector::select(
            tokens[5],
            &scores,
            &ranks,
            drafter.config.top_k,
            drafter
                .weights
                .bytes(PREDECESSOR)
                .expect("the predecessor codebook"),
            drafter
                .weights
                .bytes(SUCCESSOR)
                .expect("the successor codebook"),
        );
        assert_eq!(
            drafts, want_drafts,
            "the drafts are not the selector's of the rows"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_block_changes_no_score_and_no_slot_below_p() {
        let dflash = tiny_drafter_folder("local-llm-dflash-block-bits", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-dflash-block-bits-model");
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(6);
        let mut drafted = model.new_state();
        let mut plain = model.new_state();
        for token in &tokens[..5] {
            model.feed(&mut drafted, *token);
            model.feed(&mut plain, *token);
        }
        let before = dflash_slots(&model, &drafted, 5);
        let first = model.draft_block(&mut drafted, tokens[5]);
        let second = model.draft_block(&mut drafted, tokens[5]);
        assert_eq!(first, second, "two drafts of one state differ");
        assert_bits(
            &dflash_slots(&model, &drafted, 5),
            &before,
            "a draft changed a slot below p",
        );
        assert_bits(
            &logits_of(&model, &drafted),
            &logits_of(&model, &plain),
            "a draft changed a score",
        );
        model.feed(&mut drafted, tokens[5]);
        model.feed(&mut plain, tokens[5]);
        assert_bits(
            &dflash_slots(&model, &drafted, 6),
            &dflash_slots(&model, &plain, 6),
            "the slots after the feed",
        );
        assert_bits(
            &logits_of(&model, &drafted),
            &logits_of(&model, &plain),
            "the scores after the feed",
        );
        assert_eq!(
            model.draft_block(&mut drafted, tokens[0]),
            model.draft_block(&mut plain, tokens[0]),
            "a draft after a draft differs from one without it"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_block_graph_gives_the_bits_of_the_launches_one_by_one() {
        let dflash = tiny_drafter_folder("local-llm-dflash-block-graph", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-dflash-block-graph-model");
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let tokens = round_tokens(6);
        let mut graphed = model.new_state();
        let mut eager = model.new_state();
        for token in &tokens[..5] {
            model.feed(&mut graphed, *token);
            model.feed(&mut eager, *token);
        }
        for _ in 0..2 {
            let graphed_drafts = model.draft_block(&mut graphed, tokens[5]);
            let eager_drafts = model.draft_block_eager(&mut eager, tokens[5]);
            assert_eq!(
                graphed_drafts, eager_drafts,
                "the graph and the launches drafted other tokens"
            );
            assert_bits(
                &block_logits(&model, &graphed),
                &block_logits(&model, &eager),
                "the block's graph gives other bits than the launches one by one",
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn dflash_block_needs_dflash() {
        let folder = four_bit_tiny_folder("local-llm-dflash-block-needs");
        let model = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut state = model.new_state();
        let panic = catch_unwind(AssertUnwindSafe(|| model.draft_block(&mut state, 0)))
            .expect_err("a model without DFlash drafted a block");
        assert_eq!(panic_text(&*panic), "the model has no DFlash drafter");
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn dflash_block_refuses_a_block_past_the_context() {
        let dflash = tiny_drafter_folder("local-llm-dflash-block-context", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-dflash-block-context-model");
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let mut state = model.new_state();
        set_position(&model, &mut state, CONTEXT_LIMIT - ROUND_WIDTH + 1);
        let panic = catch_unwind(AssertUnwindSafe(|| model.draft_block(&mut state, 0)))
            .expect_err("a block past the context was drafted");
        assert_eq!(panic_text(&*panic), "a draft block passes the context");
        set_position(&model, &mut state, CONTEXT_LIMIT - ROUND_WIDTH);
        assert_eq!(model.draft_block(&mut state, 0).len(), ROUND_WIDTH - 1);
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    fn timer_flow(model: &GpuModel, state: &mut GpuState, tokens: &[u32]) -> (Vec<f32>, Vec<u32>) {
        for token in &tokens[..5] {
            model.feed(state, *token);
        }
        let drafts = model.draft_block(state, tokens[5]);
        let mut checked = vec![tokens[5]];
        checked.extend(&drafts);
        model.check(state, &checked);
        model.keep(state, 3);
        (model.scores(state), drafts)
    }

    fn timer_run(model: &GpuModel, tokens: &[u32]) -> (Vec<Vec<f32>>, Vec<u32>) {
        let mut state = model.new_state();
        let (scores, drafts) = timer_flow(model, &mut state, tokens);
        let mut all = vec![scores];
        all.extend(scores_by_round(model, tokens, 3, GpuModel::feed_round));
        all.extend(scores_by_round(model, tokens, 8, GpuModel::feed_round));
        (all, drafts)
    }

    fn marks_of(round: &Round) -> Vec<(Part, u64)> {
        round
            .graph
            .iter()
            .chain(round.tail.iter())
            .flat_map(|graph| graph.marks.iter().copied())
            .collect()
    }

    fn assert_marks(marks: &[(Part, u64)], want: &[(Part, usize)]) {
        for (part, count) in want {
            let got = marks.iter().filter(|(mark, _)| mark == part).count();
            assert_eq!(got, *count, "{part:?} marks");
        }
    }

    fn total_picks(uses: &ExpertUse) -> u64 {
        uses.layers
            .iter()
            .flatten()
            .map(|count| u64::from(*count))
            .sum()
    }

    #[test]
    fn timer_marks_change_no_score() {
        let dflash = tiny_drafter_folder("local-llm-timer-change-dflash", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-timer-change-model");
        let plain = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let timed = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        timed.start_timer();
        let tokens = round_tokens(8);
        let want = timer_run(&plain, &tokens);
        for (label, model) in [("without the timer", &plain), ("with the timer", &timed)] {
            for run in 0..2 {
                let got = timer_run(model, &tokens);
                assert_eq!(
                    bits(&got.0),
                    bits(&want.0),
                    "{label}, run {run}: the scores"
                );
                assert_eq!(got.1, want.1, "{label}, run {run}: the drafts");
            }
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn timer_marks_follow_the_layers_without_steps() {
        marks_follow_the_layers("local-llm-timer-follow-none", Steps::NONE, 17, 14);
    }

    #[test]
    fn timer_marks_follow_the_layers_with_all_steps() {
        marks_follow_the_layers("local-llm-timer-follow-all", Steps::ALL, 3, 0);
    }

    fn marks_follow_the_layers(name: &str, steps: Steps, check_conv: usize, check_keep: usize) {
        let starts = if steps.stage_overlap { 2 } else { 1 };
        let dflash = tiny_drafter_folder(&format!("{name}-dflash"), Change::Nothing);
        let folder = four_bit_tiny_folder(&format!("{name}-model"));
        let mut model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        model.steps = steps;
        model.start_timer();
        let kinds = &model.config.layer_kinds;
        let layers = kinds.len();
        let deltas = kinds
            .iter()
            .filter(|kind| **kind == LayerKind::DeltaNet)
            .count();
        let attentions = kinds
            .iter()
            .filter(|kind| **kind == LayerKind::Attention)
            .count();
        let ples = model.config.ple_layers.len();
        let taps = model
            .dflash
            .as_ref()
            .expect("a DFlash model")
            .config
            .tap_layers
            .len();
        let mut state = model.new_state();
        model.feed_round(&mut state, &round_tokens(3));
        let round_marks = marks_of(&state.rounds[&3]);
        assert_marks(
            &round_marks,
            &[
                (Part::Start, starts),
                (Part::Ple, ples),
                (Part::Mixes, 3 * layers),
                (Part::DeltaProjection, 2 * deltas),
                (Part::DeltaConvStep, 3 * deltas),
                (Part::DeltaKeep, 0),
                (Part::AttentionProjection, 2 * attentions),
                (Part::AttentionAttend, attentions),
                (Part::Router, layers),
                (Part::SharedExpert, layers),
                (Part::Experts, layers),
                (Part::TapsAndFill, taps + 1),
                (Part::Head, 0),
            ],
        );
        model.check(&mut state, &round_tokens(8));
        let check_marks = marks_of(&state.checks[&8]);
        assert_marks(
            &check_marks,
            &[
                (Part::Start, starts),
                (Part::Ple, ples),
                (Part::Mixes, 3 * layers),
                (Part::DeltaProjection, 2 * deltas),
                (Part::DeltaConvStep, check_conv * deltas),
                (Part::DeltaKeep, check_keep * deltas),
                (Part::AttentionProjection, 2 * attentions),
                (Part::AttentionAttend, attentions),
                (Part::Router, layers),
                (Part::SharedExpert, layers),
                (Part::Experts, layers),
                (Part::TapsAndFill, taps + 1),
                (Part::Head, 1),
            ],
        );
        model.draft_block(&mut state, 0);
        let block_marks = &state
            .block
            .as_ref()
            .expect("the draft made the block")
            .graph
            .as_ref()
            .expect("the block's graph")
            .marks;
        assert_marks(
            block_marks,
            &[
                (Part::Start, 1),
                (Part::DraftLayers, 1),
                (Part::DraftHead, 1),
                (Part::DraftProjection, 1),
            ],
        );
        assert_eq!(block_marks.len(), 4, "the block's graph holds nothing else");
        model.feed(&mut state, 0);
        let one_column = marks_of(&state.round);
        let mut want_bytes = 0;
        for (layer, kind) in kinds.iter().enumerate() {
            match kind {
                LayerKind::Attention => {
                    for part in [
                        "q_proj.weight",
                        "k_proj.weight",
                        "v_proj.weight",
                        "o_proj.weight",
                    ] {
                        let matrix = model.gpu.matrix(&attention_name(layer, part));
                        want_bytes += matrix_bytes(matrix) as u64;
                    }
                }
                LayerKind::DeltaNet => {}
            }
        }
        let got_bytes: u64 = one_column
            .iter()
            .filter(|(part, _)| *part == Part::AttentionProjection)
            .map(|(_, bytes)| *bytes)
            .sum();
        assert_eq!(
            got_bytes, want_bytes,
            "the attention projections' bytes of a one-column round"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn timer_marks_time_the_host_parts() {
        let dflash = tiny_drafter_folder("local-llm-timer-time-dflash", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-timer-time-model");
        let model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with its DFlash folder opens");
        let kinds = &model.config.layer_kinds;
        assert!(
            kinds.contains(&LayerKind::DeltaNet)
                && kinds.contains(&LayerKind::Attention)
                && !model.config.ple_layers.is_empty(),
            "the tiny model runs DeltaNet, attention and PLE layers"
        );
        model.start_timer();
        let tokens = round_tokens(8);
        let mut state = model.new_state();
        timer_flow(&model, &mut state, &tokens);
        let first = model.take_timings();
        let must_take_time = [
            Part::Ple,
            Part::Mixes,
            Part::DeltaProjection,
            Part::DeltaConvStep,
            Part::Commit,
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
            Part::Capture,
            Part::LaunchAndWait,
            Part::Reading,
            Part::Select,
            Part::RollBack,
            Part::Scores,
        ];
        for part in must_take_time {
            assert!(first.ms(part) > 0.0, "{part:?} took no time");
        }
        let card: f64 = Part::ALL
            .iter()
            .filter(|part| part.is_card())
            .map(|part| first.ms(*part))
            .sum();
        assert!(
            card <= 1.5 * first.ms(Part::LaunchAndWait),
            "the card parts take {card} ms, more than 1.5 times the {} ms the graphs wait",
            first.ms(Part::LaunchAndWait)
        );
        timer_flow(&model, &mut state, &tokens);
        let second = model.take_timings();
        assert_eq!(
            second.ms(Part::Capture),
            0.0,
            "a graph captured before is captured again"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn timer_picks_are_counted_by_home() {
        let folder = four_bit_tiny_folder("local-llm-timer-picks");
        let in_vram =
            GpuModel::open_with_budget(&folder, Some(usize::MAX)).expect("the 4-bit model opens");
        let pinned = GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        let mut in_vram_state = in_vram.new_state();
        let mut pinned_state = pinned.new_state();
        for token in [0, 1, 2] {
            in_vram.feed(&mut in_vram_state, token);
            pinned.feed(&mut pinned_state, token);
        }
        let vram_picks = total_picks(&in_vram.expert_use(&in_vram_state));
        let vram_homes = in_vram.pick_homes(&in_vram_state);
        assert_eq!(
            (vram_homes.vram, vram_homes.pinned, vram_homes.pinned_bytes),
            (vram_picks, 0, 0),
            "every expert in VRAM"
        );
        let before = pinned.pick_homes(&pinned_state);
        let before_picks = total_picks(&pinned.expert_use(&pinned_state));
        assert_eq!(before.vram, 0, "no expert in VRAM");
        assert_eq!(before.pinned, before_picks, "every expert pinned");
        assert!(before.pinned_bytes > 0, "a pinned pick reads a record");
        for token in [3, 4] {
            pinned.feed(&mut pinned_state, token);
        }
        let two = pinned.pick_homes(&pinned_state).since(&before);
        let after = total_picks(&pinned.expert_use(&pinned_state));
        assert_eq!(two.vram, 0, "the two tokens' picks in VRAM");
        assert_eq!(
            two.pinned,
            after - before_picks,
            "the two tokens' picks pinned"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn steps_from_names_follow_the_rule() {
        let list = "the steps are stage_rows, stage_overlap, attention, delta, mix, dense, expert_tiles, swaps, cpu_experts, reserve, none, all";
        let cases = [
            ("none", Ok(Steps::NONE)),
            ("all", Ok(Steps::ALL)),
            (
                "dense",
                Ok(Steps {
                    dense: true,
                    ..Steps::NONE
                }),
            ),
            (
                "expert_tiles",
                Ok(Steps {
                    expert_tiles: true,
                    ..Steps::NONE
                }),
            ),
            (
                "swaps",
                Ok(Steps {
                    swaps: true,
                    ..Steps::NONE
                }),
            ),
            (
                "cpu_experts",
                Ok(Steps {
                    cpu_experts: true,
                    ..Steps::NONE
                }),
            ),
            (
                "reserve",
                Ok(Steps {
                    reserve: true,
                    ..Steps::NONE
                }),
            ),
            (
                "swaps,cpu_experts",
                Ok(Steps {
                    swaps: true,
                    cpu_experts: true,
                    ..Steps::NONE
                }),
            ),
            (
                "delta",
                Ok(Steps {
                    delta: true,
                    ..Steps::NONE
                }),
            ),
            (
                "stage_rows,attention",
                Ok(Steps {
                    stage_rows: true,
                    attention: true,
                    ..Steps::NONE
                }),
            ),
            (
                "attention,attention",
                Ok(Steps {
                    attention: true,
                    ..Steps::NONE
                }),
            ),
            (
                "",
                Err(format!("LOCAL_LLM_STEPS: unknown step \"\", {list}")),
            ),
            (
                "deltas",
                Err(format!("LOCAL_LLM_STEPS: unknown step \"deltas\", {list}")),
            ),
            (
                "all,delta",
                Err(format!(
                    "LOCAL_LLM_STEPS: unknown step \"all,delta\", {list}"
                )),
            ),
            (
                "none,delta",
                Err(format!(
                    "LOCAL_LLM_STEPS: unknown step \"none,delta\", {list}"
                )),
            ),
            (
                " delta",
                Err(format!("LOCAL_LLM_STEPS: unknown step \" delta\", {list}")),
            ),
        ];
        for (text, want) in cases {
            assert_eq!(Steps::from_names(text), want, "steps {text:?}");
        }
    }

    #[test]
    fn steps_swaps_stand_down_when_cpu_experts_is_on() {
        let cases = [
            (
                Steps {
                    swaps: false,
                    cpu_experts: false,
                    ..Steps::NONE
                },
                false,
            ),
            (
                Steps {
                    swaps: true,
                    cpu_experts: false,
                    ..Steps::NONE
                },
                true,
            ),
            (
                Steps {
                    swaps: true,
                    cpu_experts: true,
                    ..Steps::NONE
                },
                false,
            ),
            (
                Steps {
                    swaps: false,
                    cpu_experts: true,
                    ..Steps::NONE
                },
                false,
            ),
        ];
        for (steps, want) in cases {
            assert_eq!(steps.swaps_on(), want, "{steps:?}");
        }
    }

    fn bits_of_script(model: &GpuModel) -> Vec<u32> {
        let tokens = round_tokens(32);
        let mut state = model.new_state();
        let mut all = Vec::new();
        model.feed_round(&mut state, &tokens[..1]);
        model.feed_round(&mut state, &tokens[1..4]);
        model.feed_round(&mut state, &tokens[4..12]);
        all.extend(bits(&model.check(&mut state, &tokens[12..17])).concat());
        model.keep(&mut state, 3);
        model.feed_round(&mut state, &tokens[15..17]);
        all.extend(bits(&model.check(&mut state, &tokens[17..25])).concat());
        model.keep(&mut state, 8);
        all.extend(bits(&model.check(&mut state, &tokens[25..29])).concat());
        all.extend(bits(&model.check(&mut state, &tokens[29..32])).concat());
        model.keep(&mut state, 3);
        all.extend(bits(&[model.scores(&mut state)]).concat());
        let streams = state
            .streams
            .to_host_vec(&model.gpu.stream)
            .expect("copy the streams back");
        all.extend(bits(&[streams]).concat());
        for layer in &state.kept.dflash {
            let keys = layer
                .keys
                .to_host_vec(&model.gpu.stream)
                .expect("copy the drafter's keys back");
            let values = layer
                .values
                .to_host_vec(&model.gpu.stream)
                .expect("copy the drafter's values back");
            all.extend(bits(&[keys, values]).concat());
        }
        all
    }

    #[test]
    fn the_mtp_layer_keeps_one_column_at_a_time_at_position_zero() {
        let folder = drafter_tiny_folder("local-llm-gpu-mtp-columns");
        let tokens = round_tokens(3);
        let mut plain =
            GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        plain.steps = Steps::NONE;
        let mut batched =
            GpuModel::open_with_budget(&folder, Some(0)).expect("the drafter model opens");
        batched.steps = Steps {
            attention: true,
            ..Steps::NONE
        };
        let mut plain_state = plain.new_state();
        let mut batched_state = batched.new_state();
        plain.feed_round(&mut plain_state, &tokens);
        batched.feed_round(&mut batched_state, &tokens);
        assert_eq!(
            bits(&[plain.scores(&mut plain_state)]),
            bits(&[batched.scores(&mut batched_state)]),
            "the scores of a round with the attention step"
        );
        for slot in 0..tokens.len() {
            assert_eq!(
                bits(&[mtp_slot(&plain, &plain_state, slot)]),
                bits(&[mtp_slot(&batched, &batched_state, slot)]),
                "the MTP cache of slot {slot}"
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_check_then_a_feed_commits_the_whole_check() {
        let folder = four_bit_tiny_folder("local-llm-delta-check-feed");
        let tokens = round_tokens(5);
        let mut plain =
            GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        plain.steps = Steps::NONE;
        let mut stepped =
            GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        stepped.steps = Steps {
            delta: true,
            ..Steps::NONE
        };
        let mut plain_state = plain.new_state();
        for token in &tokens {
            plain.feed(&mut plain_state, *token);
        }
        let want = bits(&[plain.scores(&mut plain_state)]);
        let mut state = stepped.new_state();
        stepped.check(&mut state, &tokens[..4]);
        stepped.feed(&mut state, tokens[4]);
        assert_eq!(
            bits(&[stepped.scores(&mut state)]),
            want,
            "a check of 4, then one feed"
        );
        let mut state = stepped.new_state();
        stepped.check(&mut state, &tokens[..4]);
        stepped.keep(&mut state, 2);
        stepped.check(&mut state, &tokens[2..5]);
        stepped.keep(&mut state, 3);
        assert_eq!(
            bits(&[stepped.scores(&mut state)]),
            want,
            "a check of 4, keep 2, a check of 3, keep 3"
        );
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn a_check_with_the_delta_step_keeps_no_copy_and_leaves_the_state() {
        let folder = four_bit_tiny_folder("local-llm-delta-no-copies");
        let mut model =
            GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
        model.steps = Steps {
            delta: true,
            ..Steps::NONE
        };
        let mut state = model.new_state();
        model.check(&mut state, &round_tokens(8));
        for layer in state.kept.delta.values() {
            assert!(
                layer.saved.is_empty(),
                "a check keeps no copy of a DeltaNet layer"
            );
            let memory = layer
                .memory
                .to_host_vec(&model.gpu.stream)
                .expect("copy the memory back");
            assert!(
                is_all_zero(&memory),
                "a check leaves the DeltaNet state at its start"
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn steps_give_the_bits_of_no_steps() {
        let folder = four_bit_tiny_folder("local-llm-steps-model");
        let dflash = tiny_drafter_folder("local-llm-steps-dflash", Change::Nothing);
        for text in [
            "stage_rows",
            "stage_overlap",
            "attention",
            "delta",
            "mix",
            "swaps",
            "reserve",
        ] {
            let steps = Steps::from_names(text).expect("a step of the table");
            let mut plain_none =
                GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
            plain_none.steps = Steps::NONE;
            let mut plain =
                GpuModel::open_with_budget(&folder, Some(0)).expect("the 4-bit model opens");
            plain.steps = steps;
            assert_eq!(
                bits_of_script(&plain),
                bits_of_script(&plain_none),
                "{text}: the 4-bit model"
            );
            let mut dflash_none = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
                .expect("the 4-bit model with its DFlash folder opens");
            dflash_none.steps = Steps::NONE;
            let mut with_dflash = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
                .expect("the 4-bit model with its DFlash folder opens");
            with_dflash.steps = steps;
            assert_eq!(
                bits_of_script(&with_dflash),
                bits_of_script(&dflash_none),
                "{text}: the 4-bit model with DFlash"
            );
        }
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn paged_kv_allocates_last_page_in_vram_without_page_cap() {
        let gpu = crate::gpu::Gpu::start().expect("start GPU");
        let mut kv = super::PagedAttentionLayer::new(&gpu.stream, 512);
        kv.ensure_positions(&gpu.stream, &[0, 32_768, (CONTEXT_LIMIT - 1) as u32]);
        assert_eq!(kv.vram_pages(), 3);
        assert_eq!(kv.host_pages(), 0);
        assert_eq!(kv.allocated_pages(), 3);
    }

    #[test]
    fn graph_recaptures_after_expert_vram_rebalance() {
        let folder = four_bit_tiny_folder("local-llm-graph-rebalance-model");
        let mut model =
            GpuModel::open_with_budget(&folder, Some(usize::MAX)).expect("the 4-bit model opens");
        model.steps = Steps::from_names("stage_rows,attention,delta,dense,expert_tiles")
            .expect("valid steps");
        let tokens: Vec<u32> = (0..8).map(|i| (i % 7) as u32 + 1).collect();
        let mut want_state = model.new_state();
        for token in &tokens {
            model.feed_round(&mut want_state, &[*token]);
        }
        let want = model.scores(&mut want_state);

        let mut state = model.new_state();
        model.feed_round(&mut state, &[tokens[0]]);
        assert!(
            state.round.graph.is_some(),
            "the first decode round is captured"
        );
        assert!(model.gpu.rebalance_expert_vram(0) > 0);
        for token in &tokens[1..] {
            model.feed_round(&mut state, &[*token]);
        }
        let got = model.scores(&mut state);
        assert_close(&got, &want, "rebalanced experts vs reference");
        std::fs::remove_dir_all(&folder).expect("remove the test folder");
    }

    #[test]
    fn feed_chunk_and_prefix_checkpoint_match_cold_round_prefill() {
        let dflash = tiny_drafter_folder("local-llm-chunk-prefix-dflash", Change::Nothing);
        let folder = four_bit_tiny_folder("local-llm-chunk-prefix-model");
        let mut model = GpuModel::open_with_dflash(&folder, Some(0), Some(&dflash))
            .expect("the 4-bit model with DFlash opens");
        model.steps = Steps::from_names("stage_rows,attention,delta,dense").expect("valid steps");
        let tokens: Vec<u32> = (0..19).map(|i| (i % 7) as u32 + 1).collect();

        let mut ref_state = model.new_state();
        for chunk in tokens.chunks(ROUND_WIDTH) {
            model.feed_round(&mut ref_state, chunk);
        }
        let ref_scores = model.scores(&mut ref_state);

        let mut chunk_state = model.new_state();
        model.feed_chunk(
            &mut chunk_state,
            &tokens[..13],
            &tokens[13..19],
            false,
            true,
        );
        let ckpt = model.checkpoint(&chunk_state, true);
        model.feed_chunk(&mut chunk_state, &tokens[13..19], &[], true, true);
        let chunk_scores = model.scores(&mut chunk_state);
        assert_close(&chunk_scores, &ref_scores, "feed_chunk vs feed_round");

        // Overwrite state with an unrelated prompt, then restore checkpoint + suffix.
        model.reset_state(&mut chunk_state);
        model.feed_round(&mut chunk_state, &[5, 6, 7]);
        model.restore_checkpoint(&mut chunk_state, &ckpt, Some(&ckpt));
        model.feed_chunk(&mut chunk_state, &tokens[13..19], &[], true, true);
        let restored_scores = model.scores(&mut chunk_state);
        assert_close(
            &restored_scores,
            &ref_scores,
            "restored checkpoint vs reference",
        );

        let ckpt_path = std::path::PathBuf::from(&folder).join("static-prefix.ckpt");
        let tag = model.cache_tag();
        let mut parked_state = model.new_state();
        model.feed_chunk(
            &mut parked_state,
            &tokens[..13],
            &tokens[13..19],
            false,
            true,
        );
        let parked = model.parked_checkpoint(&parked_state, None);
        let again = model.parked_checkpoint(&parked_state, Some(&parked));
        let saved = [parked, again, ckpt].map(Arc::new);
        save_checkpoints(&ckpt_path, &saved, &tag, &model.gpu.stream)
            .expect("save the checkpoints to disk");
        let loaded = load_checkpoints(&ckpt_path, &tag).expect("load the checkpoints from disk");
        assert_eq!(loaded.len(), saved.len());
        assert!(load_checkpoints(&ckpt_path, "wrong-tag").is_err());
        for checkpoint in saved.iter().map(Arc::as_ref).chain(&loaded) {
            model.reset_state(&mut chunk_state);
            model.feed_round(&mut chunk_state, &[5, 6, 7]);
            model.restore_checkpoint(&mut chunk_state, checkpoint, Some(checkpoint));
            model.feed_chunk(&mut chunk_state, &tokens[13..19], &[], true, true);
            let scores = model.scores(&mut chunk_state);
            assert_close(&scores, &ref_scores, "parked and loaded vs reference");
        }

        std::fs::remove_dir_all(&folder).expect("remove the test folder");
        std::fs::remove_dir_all(&dflash).expect("remove the test folder");
    }

    #[test]
    fn paged_warp_attention_matches_f32_across_multiple_pages() {
        let gpu = crate::gpu::Gpu::start().expect("start GPU");
        let head_dim = 256usize;
        let kv_heads = 2usize;
        let q_heads = 4usize;
        let kv_width = kv_heads * head_dim;
        let q_width = q_heads * head_dim;
        let total = 600usize;
        let mut kv = super::PagedAttentionLayer::new(&gpu.stream, kv_width);
        let all_pos: Vec<u32> = (0..total as u32).collect();
        kv.ensure_positions(&gpu.stream, &all_pos);

        let mut host_k = vec![0.0f32; total * kv_width];
        let mut host_v = vec![0.0f32; total * kv_width];
        for t in 0..total {
            for i in 0..kv_width {
                let k = (((t * 13 + i * 7) % 97) as f32 - 48.0) * 0.03;
                let v = (((t * 17 + i * 11) % 89) as f32 - 44.0) * 0.03;
                host_k[t * kv_width + i] = k;
                host_v[t * kv_width + i] = v;
            }
            let k_dev =
                DeviceBuffer::from_host(&gpu.stream, &host_k[t * kv_width..(t + 1) * kv_width])
                    .expect("upload k row");
            let v_dev =
                DeviceBuffer::from_host(&gpu.stream, &host_v[t * kv_width..(t + 1) * kv_width])
                    .expect("upload v row");
            let pos_dev = DeviceBuffer::from_host(&gpu.stream, &[t as u32]).expect("upload pos");
            unsafe {
                gpu.module
                    .kv_append_paged(
                        &gpu.stream,
                        crate::gpu::launch_blocks(kv_width, 256),
                        &k_dev,
                        &pos_dev,
                        &kv.keys_ptrs,
                    )
                    .expect("append k");
                gpu.module
                    .kv_append_paged(
                        &gpu.stream,
                        crate::gpu::launch_blocks(kv_width, 256),
                        &v_dev,
                        &pos_dev,
                        &kv.values_ptrs,
                    )
                    .expect("append v");
            }
        }

        let mut query = vec![0.0f32; q_width];
        for (i, slot) in query.iter_mut().enumerate() {
            *slot = (((i * 29) % 73) as f32 - 36.0) * 0.04;
        }
        let q_dev = DeviceBuffer::from_host(&gpu.stream, &query).expect("upload q");
        let pos_dev =
            DeviceBuffer::from_host(&gpu.stream, &[(total - 1) as u32]).expect("upload q pos");
        let mut out_dev = DeviceBuffer::<f32>::zeroed(&gpu.stream, q_width).expect("alloc out");
        unsafe {
            gpu.module
                .attend_paged(
                    &gpu.stream,
                    crate::gpu::launch_blocks(q_heads, head_dim),
                    &q_dev,
                    &kv.keys_ptrs,
                    &kv.values_ptrs,
                    head_dim as u32,
                    kv_width as u32,
                    &pos_dev,
                    &mut out_dev,
                )
                .expect("attend_paged");
        }
        let got = out_dev.to_host_vec(&gpu.stream).expect("read out");

        let scale = 1.0 / (head_dim as f32).sqrt();
        let heads_per_kv = q_heads / kv_heads;
        let mut want = vec![0.0f32; q_width];
        for h in 0..q_heads {
            let kv_first = (h / heads_per_kv) * head_dim;
            let qh = &query[h * head_dim..(h + 1) * head_dim];
            let mut scores = Vec::with_capacity(total);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..total {
                let kh = &host_k[t * kv_width + kv_first..t * kv_width + kv_first + head_dim];
                let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for t in 0..total {
                let w = exps[t] / sum_e;
                let vh = &host_v[t * kv_width + kv_first..t * kv_width + kv_first + head_dim];
                for d in 0..head_dim {
                    want[h * head_dim + d] += w * vh[d];
                }
            }
        }
        assert_close(&got, &want, "256-dim multi-page warp attend_paged");

        let mut split_work = DeviceBuffer::<f32>::zeroed(
            &gpu.stream,
            q_heads * crate::gpu::MOST_ATTN_SPLITS * super::ATTN_SPLIT_STRIDE,
        )
        .expect("alloc split work");
        let mut gqa_out = DeviceBuffer::<f32>::zeroed(&gpu.stream, q_width).expect("alloc gqa out");
        unsafe {
            gpu.module
                .attend_paged_gqa_split(
                    &gpu.stream,
                    crate::gpu::launch_blocks(kv_heads * crate::gpu::MOST_ATTN_SPLITS, head_dim),
                    &q_dev,
                    &kv.keys_ptrs,
                    &kv.values_ptrs,
                    kv_width as u32,
                    &pos_dev,
                    crate::gpu::MOST_ATTN_SPLITS as u32,
                    &mut split_work,
                )
                .expect("attend_paged_gqa_split");
            gpu.module
                .attend_paged_gqa_reduce(
                    &gpu.stream,
                    crate::gpu::launch_blocks(q_heads, head_dim),
                    &split_work,
                    &pos_dev,
                    crate::gpu::MOST_ATTN_SPLITS as u32,
                    &mut gqa_out,
                )
                .expect("attend_paged_gqa_reduce");
        }
        let got_gqa = gqa_out.to_host_vec(&gpu.stream).expect("read gqa out");
        assert_close(&got_gqa, &want, "256-dim multi-page Split-K GQA attention");
    }

    #[test]
    fn prefill_tiled_attention_matches_split_gqa_with_causal_pages() {
        let gpu = super::Gpu::start().expect("start GPU");
        let head_dim = super::MAX_HEAD_DIM;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let q_width = q_heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let kv_len = 540usize;
        let cols = 35usize;
        let mut kv = super::PagedAttentionLayer::new(&gpu.stream, kv_width);
        let all_pos: Vec<u32> = (0..kv_len as u32)
            .filter(|&t| !(256..512).contains(&t))
            .collect();
        kv.ensure_positions(&gpu.stream, &all_pos);
        for t in 0..kv_len {
            if (256..512).contains(&t) {
                continue;
            }
            let mut kt = vec![0.0f32; kv_width];
            let mut vt = vec![0.0f32; kv_width];
            for i in 0..kv_width {
                kt[i] = (((t * 17 + i * 31) % 211) as f32 - 105.0) * 0.015;
                vt[i] = (((t * 29 + i * 13) % 193) as f32 - 96.0) * 0.015;
            }
            let k_dev = DeviceBuffer::from_host(&gpu.stream, &kt).expect("upload k");
            let v_dev = DeviceBuffer::from_host(&gpu.stream, &vt).expect("upload v");
            let pos_dev = DeviceBuffer::from_host(&gpu.stream, &[t as u32]).expect("upload pos");
            unsafe {
                gpu.module
                    .kv_append_paged(
                        &gpu.stream,
                        crate::gpu::launch_blocks(kv_width, 256),
                        &k_dev,
                        &pos_dev,
                        &kv.keys_ptrs,
                    )
                    .expect("append k");
                gpu.module
                    .kv_append_paged(
                        &gpu.stream,
                        crate::gpu::launch_blocks(kv_width, 256),
                        &v_dev,
                        &pos_dev,
                        &kv.values_ptrs,
                    )
                    .expect("append v");
            }
        }

        let mut host_q = vec![0.0f32; cols * q_width];
        for c in 0..cols {
            for i in 0..q_width {
                host_q[c * q_width + i] = (((c * 23 + i * 11) % 197) as f32 - 98.0) * 0.02;
            }
        }
        let positions: Vec<u32> = (0..cols).map(|c| (kv_len - cols + c) as u32).collect();
        let q_dev = DeviceBuffer::from_host(&gpu.stream, &host_q).expect("upload q");
        let pos_dev = DeviceBuffer::from_host(&gpu.stream, &positions).expect("upload pos");

        let mut split_ref = DeviceBuffer::<f32>::zeroed(
            &gpu.stream,
            cols * q_heads * crate::gpu::MOST_ATTN_SPLITS * super::ATTN_SPLIT_STRIDE,
        )
        .expect("split_ref");
        let mut split_tile = DeviceBuffer::<f32>::zeroed(
            &gpu.stream,
            cols * q_heads * crate::gpu::MOST_ATTN_SPLITS * super::ATTN_SPLIT_STRIDE,
        )
        .expect("split_tile");
        let mut out_ref =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, cols * q_width).expect("out_ref");
        let mut out_tile =
            DeviceBuffer::<f32>::zeroed(&gpu.stream, cols * q_width).expect("out_tile");

        unsafe {
            gpu.module
                .attend_paged_gqa_split(
                    &gpu.stream,
                    crate::gpu::launch_blocks(
                        cols * kv_heads * crate::gpu::MOST_ATTN_SPLITS,
                        head_dim,
                    ),
                    &q_dev,
                    &kv.keys_ptrs,
                    &kv.values_ptrs,
                    kv_width as u32,
                    &pos_dev,
                    crate::gpu::MOST_ATTN_SPLITS as u32,
                    &mut split_ref,
                )
                .expect("attend_paged_gqa_split");
            gpu.module
                .attend_paged_gqa_reduce(
                    &gpu.stream,
                    crate::gpu::launch_blocks(cols * q_heads, head_dim),
                    &split_ref,
                    &pos_dev,
                    crate::gpu::MOST_ATTN_SPLITS as u32,
                    &mut out_ref,
                )
                .expect("attend_paged_gqa_reduce ref");
            gpu.module
                .attend_paged_gqa_prefill_split(
                    &gpu.stream,
                    crate::gpu::launch_blocks(
                        cols.div_ceil(super::PREFILL_Q_COLS)
                            * kv_heads
                            * crate::gpu::MOST_ATTN_SPLITS,
                        super::PREFILL_ATTN_THREADS,
                    ),
                    &q_dev,
                    &kv.keys_ptrs,
                    &kv.values_ptrs,
                    kv_width as u32,
                    &pos_dev,
                    crate::gpu::MOST_ATTN_SPLITS as u32,
                    &mut split_tile,
                )
                .expect("attend_paged_gqa_prefill_split");
            gpu.module
                .attend_paged_gqa_reduce(
                    &gpu.stream,
                    crate::gpu::launch_blocks(cols * q_heads, head_dim),
                    &split_tile,
                    &pos_dev,
                    crate::gpu::MOST_ATTN_SPLITS as u32,
                    &mut out_tile,
                )
                .expect("attend_paged_gqa_reduce tile");
        }
        let got_ref = out_ref.to_host_vec(&gpu.stream).expect("read out_ref");
        let got_tile = out_tile.to_host_vec(&gpu.stream).expect("read out_tile");
        let mut max_diff = 0.0f32;
        for (idx, (&a, &b)) in got_ref.iter().zip(got_tile.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
            assert!(
                d <= 2e-3 + 2e-3 * a.abs(),
                "prefill tiled attention mismatch at {idx}: ref={a} tile={b} diff={d}"
            );
        }
        assert!(max_diff < 1e-2);
    }

    #[test]
    fn fp8_kv_attention_matches_fp16_gqa_at_every_round_width() {
        let gpu = crate::gpu::Gpu::start().expect("start GPU");
        let head_dim = 256usize;
        let kv_heads = 2usize;
        let q_heads = 16usize;
        let kv_width = kv_heads * head_dim;
        let q_width = q_heads * head_dim;
        let kv_len = 540usize;

        let mut kv16 = super::PagedAttentionLayer::new(&gpu.stream, kv_width);
        let mut kv8 = super::PagedAttentionLayer::with_format(
            &gpu.stream,
            kv_width,
            head_dim,
            super::KvFormat::Fp8,
        );
        let all_pos: Vec<u32> = (0..kv_len as u32)
            .filter(|&t| !(256..512).contains(&t))
            .collect();
        kv16.ensure_positions(&gpu.stream, &all_pos);
        kv8.ensure_positions(&gpu.stream, &all_pos);

        let mut host_k = Vec::with_capacity(all_pos.len() * kv_width);
        let mut host_v = Vec::with_capacity(all_pos.len() * kv_width);
        for &t_u32 in &all_pos {
            let t = t_u32 as usize;
            for i in 0..kv_width {
                host_k.push((((t * 17 + i * 31) % 211) as f32 - 105.0) * 0.015);
                host_v.push((((t * 29 + i * 13) % 193) as f32 - 96.0) * 0.015);
            }
        }
        let k_dev = DeviceBuffer::from_host(&gpu.stream, &host_k).expect("upload k");
        let v_dev = DeviceBuffer::from_host(&gpu.stream, &host_v).expect("upload v");
        let all_pos_dev = DeviceBuffer::from_host(&gpu.stream, &all_pos).expect("upload all pos");
        unsafe {
            gpu.module
                .kv_append_paged_columns(
                    &gpu.stream,
                    cuda_core::LaunchConfig::for_num_elems(host_k.len() as u32),
                    &k_dev,
                    &all_pos_dev,
                    &kv16.keys_ptrs,
                )
                .expect("append kv16 k");
            gpu.module
                .kv_append_paged_columns(
                    &gpu.stream,
                    cuda_core::LaunchConfig::for_num_elems(host_v.len() as u32),
                    &v_dev,
                    &all_pos_dev,
                    &kv16.values_ptrs,
                )
                .expect("append kv16 v");
            gpu.module
                .kv_append_paged_fp8_columns(
                    &gpu.stream,
                    crate::gpu::launch_blocks(all_pos.len() * kv_heads * 2, 32),
                    &k_dev,
                    &v_dev,
                    &all_pos_dev,
                    &kv8.keys_ptrs,
                    &kv8.values_ptrs,
                    head_dim as u32,
                )
                .expect("append kv8 pair");
        }

        let rounds = [
            (1usize, kv_len - 6),
            (1, kv_len - 3),
            (1, kv_len),
            (2, kv_len),
            (4, kv_len),
            (8, kv_len),
            (35, kv_len),
        ];
        let mut seen: std::collections::HashMap<u32, Vec<f32>> = Default::default();
        for (cols, end) in rounds {
            let positions: Vec<u32> = (end - cols..end).map(|position| position as u32).collect();
            let mut host_q = vec![0.0f32; cols * q_width];
            for c in 0..cols {
                for i in 0..q_width {
                    let mixed = positions[c] as usize * 23 + i * 11;
                    host_q[c * q_width + i] = ((mixed % 197) as f32 - 98.0) * 0.02;
                }
            }
            let q_dev = DeviceBuffer::from_host(&gpu.stream, &host_q).expect("upload q");
            let pos_dev = DeviceBuffer::from_host(&gpu.stream, &positions).expect("upload q pos");

            let mut split_16 = DeviceBuffer::<f32>::zeroed(
                &gpu.stream,
                cols * q_heads * crate::gpu::MOST_ATTN_SPLITS * super::ATTN_SPLIT_STRIDE,
            )
            .expect("split_16");
            let mut split_8p = DeviceBuffer::<f32>::zeroed(
                &gpu.stream,
                cols * q_heads * crate::gpu::MOST_ATTN_SPLITS * super::ATTN_SPLIT_STRIDE,
            )
            .expect("split_8p");
            let mut out_16 =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, cols * q_width).expect("out_16");
            let mut out_8p =
                DeviceBuffer::<f32>::zeroed(&gpu.stream, cols * q_width).expect("out_8p");

            unsafe {
                gpu.module
                    .attend_paged_gqa_split(
                        &gpu.stream,
                        crate::gpu::launch_blocks(
                            cols * kv_heads * crate::gpu::MOST_ATTN_SPLITS,
                            head_dim,
                        ),
                        &q_dev,
                        &kv16.keys_ptrs,
                        &kv16.values_ptrs,
                        kv_width as u32,
                        &pos_dev,
                        crate::gpu::MOST_ATTN_SPLITS as u32,
                        &mut split_16,
                    )
                    .expect("fp16 ref");
                gpu.module
                    .attend_paged_gqa_reduce(
                        &gpu.stream,
                        crate::gpu::launch_blocks(cols * q_heads, head_dim),
                        &split_16,
                        &pos_dev,
                        crate::gpu::MOST_ATTN_SPLITS as u32,
                        &mut out_16,
                    )
                    .expect("reduce 16");
                gpu.module
                    .attend_paged_gqa_prefill_split_fp8(
                        &gpu.stream,
                        crate::gpu::launch_blocks(
                            cols.div_ceil(super::PREFILL8_Q_COLS)
                                * kv_heads
                                * crate::gpu::MOST_ATTN_SPLITS,
                            super::PREFILL8_ATTN_THREADS,
                        ),
                        &q_dev,
                        &kv8.keys_ptrs,
                        &kv8.values_ptrs,
                        kv_width as u32,
                        &pos_dev,
                        crate::gpu::MOST_ATTN_SPLITS as u32,
                        &mut split_8p,
                    )
                    .expect("fp8 prefill 8-col");
                gpu.module
                    .attend_paged_gqa_reduce(
                        &gpu.stream,
                        crate::gpu::launch_blocks(cols * q_heads, head_dim),
                        &split_8p,
                        &pos_dev,
                        crate::gpu::MOST_ATTN_SPLITS as u32,
                        &mut out_8p,
                    )
                    .expect("reduce 8p");
            }
            let r16 = out_16.to_host_vec(&gpu.stream).expect("read out_16");
            let r8p = out_8p.to_host_vec(&gpu.stream).expect("read out_8p");
            for (position, out) in positions.iter().zip(r8p.chunks(q_width)) {
                let first = seen.entry(*position).or_insert_with(|| out.to_vec());
                let same = first
                    .iter()
                    .zip(out)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "position {position} differs in a round of {cols}");
            }
            for (idx, (&a, &b)) in r16.iter().zip(r8p.iter()).enumerate() {
                let diff = (a - b).abs();
                assert!(
                    diff <= 3e-2 + 3e-2 * a.abs(),
                    "{cols} columns, fp8 vs fp16 mismatch at {idx}: ref={a} fp8={b} diff={diff}"
                );
            }
        }
    }

    #[test]
    fn paged_kv_cow_share_keeps_shared_ancestor_pages_and_clones_modified_page() {
        let gpu = crate::gpu::Gpu::start().expect("start GPU");
        let width = 32usize;
        let mut src =
            super::PagedAttentionLayer::with_format(&gpu.stream, width, 16, super::KvFormat::Fp8);
        let k0: Vec<f32> = (0..width).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let k300: Vec<f32> = (0..width).map(|i| (i as f32 + 2.0) * -0.5).collect();
        src.write_keys_at_host(&gpu.stream, 0, &k0);
        src.write_keys_at_host(&gpu.stream, 300, &k300);

        let snap = src.snapshot_shared_up_to(&gpu.stream, 301);
        let mut branch =
            super::PagedAttentionLayer::with_format(&gpu.stream, width, 16, super::KvFormat::Fp8);
        branch.restore_shared_pages(&gpu.stream, &snap);

        // Mutating page 1 (pos 301) triggers CoW only on page 1, keeping page 0 untouched.
        let k301_branch: Vec<f32> = vec![9.0; width];
        branch.write_keys_at_host(&gpu.stream, 301, &k301_branch);
        src.write_keys_at_host(&gpu.stream, 301, &vec![-3.0; width]);

        let got_src_301 = src.read_keys_at(&gpu.stream, 301);
        let got_branch_301 = branch.read_keys_at(&gpu.stream, 301);
        assert!((got_src_301[0] - (-3.0)).abs() < 0.2);
        assert!((got_branch_301[0] - 9.0).abs() < 0.2);
        let got_branch_0 = branch.read_keys_at(&gpu.stream, 0);
        assert!((got_branch_0[0] - 0.25).abs() < 0.05);
    }
}
