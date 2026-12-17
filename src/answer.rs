use crate::chat::{END_OF_TEXT, IM_END};
use crate::cpu::check::top_index;
use crate::cpu::model::CONTEXT_LIMIT;
use crate::gpu::expert_use::ExpertUse;
use crate::gpu::kv::DFLASH_WINDOW;
use crate::gpu::model::{GpuModel, GpuState, PrefixCheckpoint};
use crate::gpu::{PREFILL_CHUNK, PickHomes, ROUND_WIDTH};
use crate::tool_calls::THINK_CLOSE_ID;
use cuda_core::Stream;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

const CHECKPOINT_STRIDE: usize = PREFILL_CHUNK;
const MAX_PREFIX_CHECKPOINTS: usize = 48;
const KV_CHECKPOINT_STRIDE: usize = 8_192;
const MAX_KV_RING_CHECKPOINTS: usize = 8;
const MAX_KV_RING_BYTES: usize = 4usize << 30;
const MAX_SESSION_CHECKPOINTS: usize = 4;
const MAX_SESSION_KV_BYTES: usize = 6usize << 30;
const MAX_KV_CHECKPOINT_TOKENS: usize = 65_536;
const MIN_STATIC_PREFIX_TOKENS: usize = 256;
const MAX_RADIX_LEAVES: usize = 32;
const RADIX_MIN_FREE_VRAM_BYTES: usize = 256 << 20;
const CHUNK_SCRATCH_RESERVE_BYTES: usize = 512 << 20;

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

fn adaptive_drafts_from_env() -> bool {
    !matches!(
        std::env::var_os("LOCAL_LLM_ADAPTIVE_DRAFTS")
            .as_deref()
            .and_then(|v| v.to_str()),
        Some("0")
    )
}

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

    fn prefill_cached(
        &mut self,
        ids: &[u32],
        _static_prefix_len: Option<usize>,
        on: &mut dyn FnMut(Progress) -> bool,
    ) -> Option<usize> {
        let mut done = 0;
        for round in ids.chunks(ROUND_WIDTH) {
            self.feed_round(round);
            done += round.len();
            if !on(Progress::Read {
                done,
                total: ids.len(),
            }) {
                return None;
            }
        }
        Some(0)
    }
}

pub struct GpuEngine<'a> {
    model: &'a GpuModel,
    state: GpuState,
    drafts: usize,
    adaptive_drafts: bool,
    static_ckpt: Option<PrefixCheckpoint>,
    session_kv_ckpts: VecDeque<PrefixCheckpoint>,
    ring_ckpts: VecDeque<PrefixCheckpoint>,
    kv_ring_ckpts: VecDeque<PrefixCheckpoint>,
    paused_kv_tokens: Vec<Vec<u32>>,
    radix: RadixCache,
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
            adaptive_drafts: adaptive_drafts_from_env(),
            static_ckpt: None,
            session_kv_ckpts: VecDeque::new(),
            ring_ckpts: VecDeque::new(),
            kv_ring_ckpts: VecDeque::new(),
            paused_kv_tokens: Vec::new(),
            radix: RadixCache::new(),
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

    fn push_ring_checkpoint(&mut self, ckpt: PrefixCheckpoint) {
        if let Some(pos) = self.ring_ckpts.iter().position(|c| c.tokens == ckpt.tokens) {
            self.ring_ckpts.remove(pos);
        } else if self.ring_ckpts.len() >= MAX_PREFIX_CHECKPOINTS {
            self.ring_ckpts.pop_front();
        }
        self.ring_ckpts.push_back(ckpt);
    }

    fn push_kv_ring_checkpoint(&mut self, ckpt: PrefixCheckpoint) {
        self.radix.insert(ckpt.clone(), false);
        push_kv_ring_bounded(
            &mut self.kv_ring_ckpts,
            ckpt,
            MAX_KV_RING_CHECKPOINTS,
            MAX_KV_RING_BYTES,
        );
    }

    pub fn latest_session_checkpoint(&self) -> Option<&PrefixCheckpoint> {
        self.session_kv_ckpts.back()
    }

    pub fn add_session_checkpoint(&mut self, ckpt: PrefixCheckpoint) {
        self.radix.insert(ckpt.clone(), false);
        push_session_lru(
            &mut self.session_kv_ckpts,
            ckpt,
            MAX_SESSION_CHECKPOINTS,
            MAX_SESSION_KV_BYTES,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_range_chunked(
        &mut self,
        ids: &[u32],
        start: usize,
        end: usize,
        total: usize,
        need_final_logits: bool,
        save_strided: bool,
        on: &mut dyn FnMut(Progress) -> bool,
    ) -> bool {
        if start >= end {
            return true;
        }
        let dflash_start = total.saturating_sub(DFLASH_WINDOW);
        let pre_assistant = if end == total && total > start + 8 {
            Some(total - 4)
        } else {
            None
        };
        let mut last_ckpt = start;
        let mut last_kv_ckpt = start;
        let mut cursor = start;
        while cursor < end {
            let mut chunk_end = (cursor + PREFILL_CHUNK).min(end);
            if let Some(pa) = pre_assistant
                && cursor < pa
                && chunk_end > pa
            {
                chunk_end = pa;
            }
            let is_last = chunk_end == total && need_final_logits;
            let run_dflash = chunk_end > dflash_start;
            self.model.feed_chunk(
                &mut self.state,
                &ids[cursor..chunk_end],
                &ids[chunk_end..end],
                is_last,
                run_dflash,
            );
            cursor = chunk_end;
            if !on(Progress::Read {
                done: cursor,
                total,
            }) {
                return false;
            }
            if save_strided && cursor < end {
                let at_pre_assistant = pre_assistant == Some(cursor);
                if at_pre_assistant || cursor >= last_ckpt + CHECKPOINT_STRIDE {
                    self.push_ring_checkpoint(self.model.checkpoint(&self.state, false));
                    last_ckpt = cursor;
                }
                if cursor >= last_kv_ckpt + KV_CHECKPOINT_STRIDE {
                    self.push_kv_ring_checkpoint(self.model.checkpoint(&self.state, true));
                    last_kv_ckpt = cursor;
                }
            }
        }
        true
    }

    pub fn checkpoint_stream(&self) -> Result<Arc<Stream>, String> {
        self.model.checkpoint_stream()
    }

    /// Save the live state after a prefill was paused so a later resume can restore it.
    pub fn save_live_checkpoint(&mut self) {
        let ckpt = self.model.checkpoint(&self.state, true);
        if !ckpt.tokens.is_empty() {
            if !self.paused_kv_tokens.contains(&ckpt.tokens) {
                self.paused_kv_tokens.push(ckpt.tokens.clone());
            }
            self.push_kv_ring_checkpoint(ckpt);
        }
    }

    pub fn unprotect_kv_checkpoints(&mut self) {
        self.paused_kv_tokens.clear();
    }

    pub fn static_checkpoint(&self) -> Option<&PrefixCheckpoint> {
        self.static_ckpt.as_ref()
    }

    pub fn set_static_checkpoint(&mut self, ckpt: PrefixCheckpoint) {
        self.radix.insert(ckpt.clone(), true);
        self.static_ckpt = Some(ckpt);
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
        let mut guesses = match (self.model.has_dflash(), self.adaptive_drafts) {
            (true, true) => self.model.draft_block_adaptive(&mut self.state, id),
            (true, false) => self.model.draft_block(&mut self.state, id),
            (false, _) => vec![self.model.draft(&mut self.state, id)],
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

    fn prefill_cached(
        &mut self,
        ids: &[u32],
        static_prefix_len: Option<usize>,
        on: &mut dyn FnMut(Progress) -> bool,
    ) -> Option<usize> {
        if ids.is_empty() {
            return Some(0);
        }
        let free = crate::gpu::kv::free_vram_bytes().unwrap_or(usize::MAX);
        let needed = self
            .model
            .kv_bytes_for_tokens(ids.len())
            .saturating_add(CHUNK_SCRATCH_RESERVE_BYTES);
        let keep_unmatched = free >= needed;
        let protected = self.paused_kv_tokens.clone();
        self.kv_ring_ckpts.retain(|c| {
            ids.starts_with(&c.tokens) || protected.contains(&c.tokens) || keep_unmatched
        });
        let live = self.model.fed_tokens(&self.state);
        let live_lcp = common_prefix_len(live, ids).min(ids.len() - 1);
        let cached = if live_lcp == live.len() && live_lcp > 0 {
            live_lcp
        } else {
            let radix_hit = self
                .radix
                .longest_match(ids, live_lcp)
                .map(|(ckpt, need_kv)| (ckpt.clone(), need_kv));
            let ring_hit = {
                let candidates = [self.static_ckpt.as_ref()]
                    .into_iter()
                    .flatten()
                    .chain(self.session_kv_ckpts.iter())
                    .chain(self.ring_ckpts.iter())
                    .chain(self.kv_ring_ckpts.iter());
                pick_best_checkpoint(candidates, ids, live_lcp)
                    .map(|(ckpt, need_kv)| (ckpt.clone(), need_kv))
            };
            let best_hit = match (radix_hit, ring_hit) {
                (Some((rc, r_kv)), Some((bc, b_kv))) => {
                    if rc.tokens.len() > bc.tokens.len()
                        || (rc.tokens.len() == bc.tokens.len() && !r_kv && b_kv)
                    {
                        Some((rc, r_kv))
                    } else {
                        Some((bc, b_kv))
                    }
                }
                (Some(r), None) => Some(r),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            match best_hit {
                Some((ckpt, need_kv)) => {
                    let tokens_len = ckpt.tokens.len();
                    self.model
                        .restore_checkpoint(&mut self.state, &ckpt, need_kv);
                    tokens_len
                }
                None => {
                    self.model.reset_state(&mut self.state);
                    0
                }
            }
        };
        self.radix.evict_for_vram(RADIX_MIN_FREE_VRAM_BYTES);
        if !on(Progress::Read {
            done: cached,
            total: ids.len(),
        }) {
            return None;
        }
        let total = ids.len();
        match static_prefix_len {
            Some(sp) if sp > cached && sp < total && sp <= MAX_KV_CHECKPOINT_TOKENS => {
                if !self.feed_range_chunked(ids, cached, sp, total, false, false, on) {
                    return None;
                }
                if should_save_static(self.static_ckpt.as_ref(), &ids[..sp]) {
                    let ckpt = self.model.checkpoint(&self.state, true);
                    self.radix.insert(ckpt.clone(), true);
                    self.static_ckpt = Some(ckpt);
                }
                if !self.feed_range_chunked(ids, sp, total, total, true, true, on) {
                    return None;
                }
            }
            _ => {
                if !self.feed_range_chunked(ids, cached, total, total, true, true, on) {
                    return None;
                }
            }
        }
        self.model.release_chunk_and_promote(&mut self.state);
        if total > 64 {
            self.push_ring_checkpoint(self.model.checkpoint(&self.state, false));
        }
        if (MIN_STATIC_PREFIX_TOKENS..=MAX_KV_CHECKPOINT_TOKENS).contains(&total) {
            let matches_static = self.static_ckpt.as_ref().is_some_and(|s| s.tokens == ids);
            if !matches_static && should_record_session(&self.session_kv_ckpts, ids) {
                self.add_session_checkpoint(self.model.checkpoint(&self.state, true));
            }
        }
        Some(cached)
    }
}

fn should_save_static(existing: Option<&PrefixCheckpoint>, candidate: &[u32]) -> bool {
    if candidate.len() < MIN_STATIC_PREFIX_TOKENS {
        return false;
    }
    match existing {
        None => true,
        Some(prev) => {
            prev.tokens != candidate
                && (candidate.len() >= prev.tokens.len()
                    || common_prefix_len(&prev.tokens, candidate) * 2 >= prev.tokens.len())
        }
    }
}

fn should_record_session(sessions: &VecDeque<PrefixCheckpoint>, ids: &[u32]) -> bool {
    let mut best_match: Option<&PrefixCheckpoint> = None;
    for prev in sessions {
        let lcp = common_prefix_len(&prev.tokens, ids);
        if lcp * 4 >= prev.tokens.len() * 3 {
            best_match = Some(prev);
        }
    }
    match best_match {
        None => true,
        Some(prev) => {
            ids.len() >= prev.tokens.len()
                || common_prefix_len(&prev.tokens, ids) * 4 >= prev.tokens.len() * 3
        }
    }
}

fn push_kv_ring_bounded(
    ring: &mut VecDeque<PrefixCheckpoint>,
    ckpt: PrefixCheckpoint,
    max_entries: usize,
    max_bytes: usize,
) {
    if let Some(pos) = ring.iter().position(|c| c.tokens == ckpt.tokens) {
        ring.remove(pos);
    }
    let new_bytes = ckpt.kv_bytes();
    while !ring.is_empty()
        && (ring.len() >= max_entries
            || ring.iter().map(PrefixCheckpoint::kv_bytes).sum::<usize>() + new_bytes > max_bytes)
    {
        ring.pop_front();
    }
    ring.push_back(ckpt);
}

fn push_session_lru(
    sessions: &mut VecDeque<PrefixCheckpoint>,
    ckpt: PrefixCheckpoint,
    max_entries: usize,
    max_bytes: usize,
) {
    if !ckpt.has_kv() {
        return;
    }
    let match_idx = sessions.iter().rposition(|prev| {
        prev.tokens == ckpt.tokens
            || common_prefix_len(&prev.tokens, &ckpt.tokens) * 4 >= prev.tokens.len() * 3
            || ckpt.tokens.starts_with(&prev.tokens)
    });
    if let Some(idx) = match_idx {
        let prev_len = sessions[idx].tokens.len();
        if ckpt.tokens.len() < prev_len
            && common_prefix_len(&sessions[idx].tokens, &ckpt.tokens) * 4 < prev_len * 3
        {
            return;
        }
        sessions.remove(idx);
    }
    let new_bytes = ckpt.kv_bytes();
    while !sessions.is_empty()
        && (sessions.len() >= max_entries
            || sessions
                .iter()
                .map(PrefixCheckpoint::kv_bytes)
                .sum::<usize>()
                + new_bytes
                > max_bytes)
    {
        sessions.pop_front();
    }
    sessions.push_back(ckpt);
}

struct RadixNode {
    edge: Vec<u32>,
    ckpt: Option<PrefixCheckpoint>,
    last_used: u64,
    pinned: bool,
    children: Vec<RadixNode>,
}

pub struct RadixCache {
    root: RadixNode,
    tick: u64,
}

impl RadixCache {
    pub fn new() -> Self {
        Self {
            root: RadixNode {
                edge: Vec::new(),
                ckpt: None,
                last_used: 0,
                pinned: true,
                children: Vec::new(),
            },
            tick: 0,
        }
    }

    pub fn leaf_count(&self) -> usize {
        fn count(node: &RadixNode) -> usize {
            if node.children.is_empty() {
                usize::from(node.ckpt.is_some())
            } else {
                node.children.iter().map(count).sum()
            }
        }
        count(&self.root)
    }

    pub fn insert(&mut self, ckpt: PrefixCheckpoint, pinned: bool) {
        if ckpt.tokens.is_empty() {
            return;
        }
        self.tick += 1;
        let tick = self.tick;
        let tokens = ckpt.tokens.clone();
        insert_into_node(&mut self.root, &tokens, ckpt, pinned, tick);
        while self.leaf_count() > MAX_RADIX_LEAVES {
            if !evict_lru_leaf(&mut self.root) {
                break;
            }
        }
    }

    pub fn longest_match(
        &mut self,
        ids: &[u32],
        live_lcp: usize,
    ) -> Option<(&PrefixCheckpoint, bool)> {
        if ids.is_empty() {
            return None;
        }
        self.tick += 1;
        let tick = self.tick;
        let mut path = Vec::new();
        let mut cursor = 0usize;
        let mut best_depth: Option<(usize, bool)> = None;
        let mut node = &mut self.root;
        while cursor < ids.len() {
            let next_tok = ids[cursor];
            let Some(child_idx) = node
                .children
                .iter()
                .position(|c| c.edge.first() == Some(&next_tok))
            else {
                break;
            };
            let child = &mut node.children[child_idx];
            if !ids[cursor..].starts_with(&child.edge) {
                break;
            }
            cursor += child.edge.len();
            child.last_used = tick;
            path.push(child_idx);
            if let Some(ckpt) = &child.ckpt {
                let len = ckpt.tokens.len();
                let need_kv = live_lcp < len;
                if len > 0 && len < ids.len() && (!need_kv || ckpt.has_kv()) {
                    best_depth = Some((path.len(), need_kv));
                }
            }
            node = child;
        }
        let (depth, need_kv) = best_depth?;
        let mut cur = &self.root;
        for &idx in &path[..depth] {
            cur = &cur.children[idx];
        }
        cur.ckpt.as_ref().map(|c| (c, need_kv))
    }

    pub fn evict_for_vram(&mut self, min_free_vram_bytes: usize) {
        while crate::gpu::kv::free_vram_bytes().is_some_and(|free| free < min_free_vram_bytes) {
            if !evict_lru_leaf(&mut self.root) {
                break;
            }
        }
    }
}

impl Default for RadixCache {
    fn default() -> Self {
        Self::new()
    }
}

fn insert_into_node(
    node: &mut RadixNode,
    rem: &[u32],
    ckpt: PrefixCheckpoint,
    pinned: bool,
    tick: u64,
) {
    if rem.is_empty() {
        node.ckpt = Some(ckpt);
        node.pinned |= pinned;
        node.last_used = tick;
        return;
    }
    let first = rem[0];
    if let Some(pos) = node
        .children
        .iter()
        .position(|c| c.edge.first() == Some(&first))
    {
        let child = &mut node.children[pos];
        let lcp = common_prefix_len(&child.edge, rem);
        if lcp == child.edge.len() {
            child.last_used = tick;
            insert_into_node(child, &rem[lcp..], ckpt, pinned, tick);
            return;
        }
        let old_child = node.children.remove(pos);
        let shared_edge = old_child.edge[..lcp].to_vec();
        let mut moved_old = old_child;
        moved_old.edge = moved_old.edge[lcp..].to_vec();
        let mut split = RadixNode {
            edge: shared_edge,
            ckpt: None,
            last_used: tick,
            pinned: false,
            children: vec![moved_old],
        };
        if rem.len() == lcp {
            split.ckpt = Some(ckpt);
            split.pinned = pinned;
        } else {
            split.children.push(RadixNode {
                edge: rem[lcp..].to_vec(),
                ckpt: Some(ckpt),
                last_used: tick,
                pinned,
                children: Vec::new(),
            });
        }
        node.children.push(split);
        return;
    }
    node.children.push(RadixNode {
        edge: rem.to_vec(),
        ckpt: Some(ckpt),
        last_used: tick,
        pinned,
        children: Vec::new(),
    });
}

fn evict_lru_leaf(root: &mut RadixNode) -> bool {
    fn find_oldest(
        node: &RadixNode,
        depth: usize,
        best: &mut Option<(u64, Vec<usize>)>,
        path: &mut Vec<usize>,
    ) {
        if depth > 0 && node.children.is_empty() && !node.pinned {
            if best.as_ref().is_none_or(|(t, _)| node.last_used < *t) {
                *best = Some((node.last_used, path.clone()));
            }
            return;
        }
        for (idx, child) in node.children.iter().enumerate() {
            path.push(idx);
            find_oldest(child, depth + 1, best, path);
            path.pop();
        }
    }
    let mut best = None;
    let mut path = Vec::new();
    find_oldest(root, 0, &mut best, &mut path);
    let Some((_, victim)) = best else {
        return false;
    };
    fn remove_at(node: &mut RadixNode, path: &[usize]) {
        if path.len() == 1 {
            node.children.remove(path[0]);
            return;
        }
        let idx = path[0];
        remove_at(&mut node.children[idx], &path[1..]);
        if node.children[idx].children.is_empty()
            && node.children[idx].ckpt.is_none()
            && !node.children[idx].pinned
        {
            node.children.remove(idx);
        } else if node.children[idx].children.len() == 1
            && node.children[idx].ckpt.is_none()
            && !node.children[idx].pinned
        {
            let mut mid = node.children.remove(idx);
            let mut only = mid.children.remove(0);
            let mut merged = mid.edge;
            merged.extend_from_slice(&only.edge);
            only.edge = merged;
            node.children.push(only);
        }
    }
    remove_at(root, &victim);
    true
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn pick_best_checkpoint<'a>(
    candidates: impl IntoIterator<Item = &'a PrefixCheckpoint>,
    ids: &[u32],
    live_lcp: usize,
) -> Option<(&'a PrefixCheckpoint, bool)> {
    let mut best: Option<(&'a PrefixCheckpoint, bool)> = None;
    for candidate in candidates {
        let len = candidate.tokens.len();
        if len == 0 || len >= ids.len() || !ids.starts_with(&candidate.tokens) {
            continue;
        }
        let need_kv = live_lcp < len;
        if need_kv && !candidate.has_kv() {
            continue;
        }
        let better = match best {
            Some((prev, prev_need_kv)) => {
                len > prev.tokens.len() || (len == prev.tokens.len() && !need_kv && prev_need_kv)
            }
            None => true,
        };
        if better {
            best = Some((candidate, need_kv));
        }
    }
    best
}

#[derive(Clone, Debug)]
pub struct ThinkingLimit {
    pub tokens: usize,
    pub closing_ids: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct SampleOptions {
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub thinking: Option<ThinkingLimit>,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
            thinking: None,
        }
    }
}

#[derive(Default)]
struct GeneratedCounts {
    counts: HashMap<u32, u32>,
}

impl GeneratedCounts {
    fn add(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
    }

    fn apply(&self, row: &mut [f32], options: &SampleOptions) {
        if options.presence_penalty == 0.0 && options.frequency_penalty == 0.0 {
            return;
        }
        for (&token, &count) in &self.counts {
            if let Some(logit) = row.get_mut(token as usize) {
                if options.presence_penalty != 0.0 {
                    *logit -= options.presence_penalty;
                }
                if options.frequency_penalty != 0.0 {
                    *logit -= options.frequency_penalty * count as f32;
                }
            }
        }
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

    fn choose_all(
        &mut self,
        full: &Tokenizer,
        on: &mut dyn FnMut(Progress) -> bool,
        tokens: &[u32],
        fed: usize,
    ) -> Step {
        for (index, token) in tokens.iter().enumerate() {
            match self.choose(full, on, *token, fed + index) {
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
    answer_with(
        full,
        ids,
        max_tokens,
        None,
        &SampleOptions::default(),
        engine,
        on,
    )
    .map(|(ans, _)| ans)
}

pub fn answer_with(
    full: &Tokenizer,
    ids: &[u32],
    max_tokens: Option<usize>,
    static_prefix_len: Option<usize>,
    options: &SampleOptions,
    engine: &mut impl Engine,
    on: &mut dyn FnMut(Progress) -> bool,
) -> Option<(Answer, usize)> {
    let cached_tokens = engine.prefill_cached(ids, static_prefix_len, on)?;
    let mut scores = engine.scores();
    let mut generated = GeneratedCounts::default();
    generated.apply(&mut scores, options);
    let mut fed = ids.len();
    let mut stop_hold = String::new();
    let max_stop = options.stop.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut stop_hit = false;
    let mut aborted = false;
    let mut run = Run {
        chosen: 0,
        held: Vec::new(),
        printed: 0,
        max_tokens,
    };
    let mut rng_state = options.seed.unwrap_or_else(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seed =
            (ids.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ nanos ^ 0x517c_c1b7_2722_0a95;
        if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        }
    });
    let mut drafted = 0;
    let mut accepted = 0;
    let finish = {
        let mut emit = |progress: Progress| -> bool {
            match progress {
                Progress::Piece(piece) => {
                    if max_stop == 0 {
                        if !on(Progress::Piece(piece)) {
                            aborted = true;
                            return false;
                        }
                        return true;
                    }
                    stop_hold.push_str(piece);
                    if let Some(cut) = earliest_stop_index(&stop_hold, &options.stop) {
                        let safe = &stop_hold[..cut];
                        if !safe.is_empty() && !on(Progress::Piece(safe)) {
                            aborted = true;
                            return false;
                        }
                        stop_hold.clear();
                        stop_hit = true;
                        return false;
                    }
                    let safe_end = stop_hold.len().saturating_sub(max_stop);
                    let mut boundary = safe_end;
                    while boundary > 0 && !stop_hold.is_char_boundary(boundary) {
                        boundary -= 1;
                    }
                    if boundary > 0 {
                        let front: String = stop_hold.drain(..boundary).collect();
                        if !on(Progress::Piece(&front)) {
                            aborted = true;
                            return false;
                        }
                    }
                    true
                }
                other => {
                    if !on(other) {
                        aborted = true;
                        return false;
                    }
                    true
                }
            }
        };
        let mut thinking = options.thinking.as_ref();
        loop {
            if let Some(limit) = thinking
                && run.chosen >= limit.tokens
            {
                match run.choose_all(full, &mut emit, &limit.closing_ids, fed) {
                    Step::Go => {}
                    Step::Done(finish) => break finish,
                    Step::Refused => {
                        if stop_hit {
                            break Finish::Stop;
                        }
                        return None;
                    }
                }
                for round in limit.closing_ids.chunks(ROUND_WIDTH) {
                    engine.feed_round(round);
                }
                fed += limit.closing_ids.len();
                scores = engine.scores();
                generated.apply(&mut scores, options);
                thinking = None;
            }
            let token = select_token(&scores, options, &mut rng_state);
            if token == THINK_CLOSE_ID {
                thinking = None;
            }
            match run.choose(full, &mut emit, token, fed) {
                Step::Go => {}
                Step::Done(finish) => break finish,
                Step::Refused => {
                    if stop_hit {
                        break Finish::Stop;
                    }
                    return None;
                }
            }
            generated.add(token);
            let width = engine.draft_width();
            if width == 0 || fed + 1 + width > CONTEXT_LIMIT {
                engine.feed(token);
                scores = engine.scores();
                generated.apply(&mut scores, options);
                fed += 1;
                continue;
            }
            let drafts = engine.draft(token);
            let mut checked = vec![token];
            checked.extend_from_slice(&drafts);
            let mut rows = engine.check(&checked);
            drafted += drafts.len();
            let kept = if options.temperature > 0.0 {
                accept_stochastic_drafts(
                    &drafts,
                    &mut rows,
                    options,
                    &mut rng_state,
                    &mut generated,
                )
            } else {
                leading_matches(&drafts, &mut rows, options, &mut generated)
            };
            engine.keep(kept + 1);
            accepted += kept;
            if drafts[..kept].contains(&THINK_CLOSE_ID) {
                thinking = None;
            }
            match run.choose_all(full, &mut emit, &drafts[..kept], fed + 1) {
                Step::Go => {}
                Step::Done(finish) => break finish,
                Step::Refused => {
                    if stop_hit {
                        break Finish::Stop;
                    }
                    return None;
                }
            }
            fed += kept + 1;
            if kept == drafts.len() {
                generated.apply(&mut rows[kept], options);
            }
            scores = rows.remove(kept);
        }
    };
    if aborted {
        return None;
    }
    if !stop_hit {
        let decoded = decode(full, &run.held);
        let tail = &decoded[run.printed..];
        if !stop_hold.is_empty() || !tail.is_empty() {
            stop_hold.push_str(tail);
            if let Some(cut) = earliest_stop_index(&stop_hold, &options.stop) {
                stop_hold.truncate(cut);
            }
            if !send_piece(on, &stop_hold) {
                return None;
            }
        }
    }
    Some((
        Answer {
            finish,
            new_tokens: run.chosen,
            drafted,
            accepted,
        },
        cached_tokens,
    ))
}

fn earliest_stop_index(haystack: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(idx) = haystack.find(s.as_str()) {
            best = Some(match best {
                Some(prev) => prev.min(idx),
                None => idx,
            });
        }
    }
    best
}

fn next_u01(rng_state: &mut u64) -> f32 {
    *rng_state ^= *rng_state << 13;
    *rng_state ^= *rng_state >> 7;
    *rng_state ^= *rng_state << 17;
    if *rng_state == 0 {
        *rng_state = 0x9E37_79B9_7F4A_7C15;
    }
    ((*rng_state >> 11) as f64 / ((1u64 << 53) as f64)) as f32
}

fn candidate_probs(scores: &[f32], options: &SampleOptions) -> Vec<(usize, f32)> {
    let inv_t = 1.0 / options.temperature;
    let mut max_s = f32::NEG_INFINITY;
    for &s in scores {
        max_s = max_s.max(s);
    }
    if !max_s.is_finite() {
        return vec![(argmax(scores) as usize, 1.0)];
    }
    let cutoff = max_s - 20.0 * options.temperature;
    let mut probs: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, &s)| s >= cutoff)
        .map(|(i, &s)| (i, ((s - max_s) * inv_t).exp()))
        .collect();
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 || !total.is_finite() {
        return vec![(argmax(scores) as usize, 1.0)];
    }
    for (_, p) in &mut probs {
        *p /= total;
    }
    if options.top_p > 0.0 && options.top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= options.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let sub_total: f32 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= sub_total;
        }
    }
    probs
}

/// Verifies deterministic speculative drafts losslessly against target `(temperature, top_p)`
/// probabilities and excludes any rejected draft logit so the caller samples `p(x)/(1-p(draft))`.
fn accept_stochastic_drafts(
    drafts: &[u32],
    rows: &mut [Vec<f32>],
    options: &SampleOptions,
    rng_state: &mut u64,
    generated: &mut GeneratedCounts,
) -> usize {
    let mut kept = 0usize;
    for (&draft, row) in drafts.iter().zip(rows.iter_mut()) {
        generated.apply(row, options);
        let probs = candidate_probs(row, options);
        let p = probs
            .iter()
            .find(|&&(idx, _)| idx == draft as usize)
            .map_or(0.0, |&(_, p)| p);
        if next_u01(rng_state) < p {
            generated.add(draft);
            kept += 1;
        } else {
            if let Some(slot) = row.get_mut(draft as usize) {
                *slot = f32::NEG_INFINITY;
            }
            break;
        }
    }
    kept
}

fn select_token(scores: &[f32], options: &SampleOptions, rng_state: &mut u64) -> u32 {
    if options.temperature <= 0.0 {
        return argmax(scores);
    }
    let probs = candidate_probs(scores, options);
    let u = next_u01(rng_state);
    let mut acc = 0.0f32;
    for (idx, p) in &probs {
        acc += *p;
        if u <= acc {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}

fn send_piece(on: &mut dyn FnMut(Progress) -> bool, piece: &str) -> bool {
    piece.is_empty() || on(Progress::Piece(piece))
}

fn leading_matches(
    drafts: &[u32],
    rows: &mut [Vec<f32>],
    options: &SampleOptions,
    generated: &mut GeneratedCounts,
) -> usize {
    let mut matches = 0;
    for (draft, row) in drafts.iter().zip(rows.iter_mut()) {
        generated.apply(row, options);
        if argmax(row) != *draft {
            break;
        }
        generated.add(*draft);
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
    match full.decode(ids, false) {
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

    struct ThinkingCase {
        name: &'static str,
        replies: Vec<u32>,
        rounds: Vec<Vec<u32>>,
        fed: Vec<u32>,
        new_tokens: usize,
    }

    #[test]
    fn thinking_past_its_limit_is_closed_once() {
        let tokenizers = shared_tokenizers();
        let a = token_id(&tokenizers.full, "a");
        let b = token_id(&tokenizers.full, "b");
        let close = super::THINK_CLOSE_ID;
        let cases = [
            ThinkingCase {
                name: "two thinking tokens reach the limit, the closing text is fed, the answer goes on",
                replies: vec![a, a, b, b, b, IM_END],
                rounds: vec![vec![QUESTION_ID], vec![b, close]],
                fed: vec![a, a, b, b],
                new_tokens: 6,
            },
            ThinkingCase {
                name: "the model closed its thinking itself, nothing is fed for it",
                replies: vec![a, close, b, b, IM_END],
                rounds: vec![vec![QUESTION_ID]],
                fed: vec![a, close, b, b],
                new_tokens: 4,
            },
        ];
        for case in cases {
            let mut engine = Replies {
                replies: case.replies,
                ..Default::default()
            };
            let options = super::SampleOptions {
                thinking: Some(super::ThinkingLimit {
                    tokens: 2,
                    closing_ids: vec![b, close],
                }),
                ..Default::default()
            };
            let (finished, _) = super::answer_with(
                &tokenizers.full,
                &[QUESTION_ID],
                None,
                None,
                &options,
                &mut engine,
                &mut |_| true,
            )
            .expect("the closure never stops the run");
            assert_eq!(engine.rounds, case.rounds, "{}", case.name);
            assert_eq!(engine.fed, case.fed, "{}", case.name);
            assert_eq!(finished.new_tokens, case.new_tokens, "{}", case.name);
        }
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

    #[test]
    fn stochastic_drafts_accept_matching_and_exclude_rejected_tokens() {
        let options = super::SampleOptions {
            temperature: 1.0,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: Some(7),
            stop: Vec::new(),
            thinking: None,
        };
        let drafts = vec![2u32, 1u32];
        let mut rows = vec![vec![-30.0, -30.0, 20.0], vec![20.0, -30.0, -30.0]];
        let mut rng = 42u64;
        let mut generated = super::GeneratedCounts::default();
        let kept =
            super::accept_stochastic_drafts(&drafts, &mut rows, &options, &mut rng, &mut generated);
        assert_eq!(
            kept, 1,
            "token 2 has p=1 so accepted; token 1 has p=0 so rejected"
        );
        assert!(rows[1][1].is_infinite() && rows[1][1].is_sign_negative());
        assert_eq!(super::select_token(&rows[1], &options, &mut rng), 0);
    }

    #[test]
    fn presence_and_frequency_penalties_discourage_repeats() {
        let options = super::SampleOptions {
            temperature: 0.0,
            top_p: 1.0,
            presence_penalty: 1.0,
            frequency_penalty: 0.5,
            seed: None,
            stop: Vec::new(),
            thinking: None,
        };
        let mut generated = super::GeneratedCounts::default();
        let mut row = vec![2.0f32, 0.8, 0.2];
        assert_eq!(argmax(&row), 0);
        generated.add(0);
        generated.apply(&mut row, &options);
        assert_eq!(argmax(&row), 1, "presence + frequency push token 0 below 1");
        let mut only_presence = super::SampleOptions {
            frequency_penalty: 0.0,
            ..options
        };
        only_presence.presence_penalty = 1.0;
        let mut row = vec![2.0f32, 0.8, 0.2];
        generated.add(0);
        generated.apply(&mut row, &only_presence);
        assert_eq!(argmax(&row), 0, "2.0 - 1.0 stays above 0.8");
        generated.add(0);
        let mut row = vec![2.0f32, 0.8, 0.2];
        generated.apply(&mut row, &only_presence);
        assert_eq!(argmax(&row), 0, "presence is one-time regardless of count");
    }

    #[test]
    fn pick_best_checkpoint_handles_mid_session_rewrite_and_side_requests() {
        let base: Vec<u32> = (1..=40).collect();
        let static_ckpt = super::PrefixCheckpoint::dummy_for_test(base[..10].to_vec(), true);
        let ring_20 = super::PrefixCheckpoint::dummy_for_test(base[..20].to_vec(), false);
        let ring_30 = super::PrefixCheckpoint::dummy_for_test(base[..30].to_vec(), false);
        let session_36 = super::PrefixCheckpoint::dummy_for_test(base[..36].to_vec(), true);

        // Simulate SoL-Pi packing token 34..36 while live KV still matches 0..33.
        let mut rewritten = base[..38].to_vec();
        rewritten[33] = 999;
        let candidates = [&static_ckpt, &session_36, &ring_20, &ring_30];
        let (picked, need_kv) = super::pick_best_checkpoint(candidates, &rewritten, 33)
            .expect("must pick ring_30 instead of dropping to static_10");
        assert_eq!(picked.tokens.len(), 30);
        assert!(!need_kv);

        // Simulate another request wiping live state (live_lcp = 0) before returning to session.
        let (picked_full, need_kv_full) =
            super::pick_best_checkpoint(candidates, &base, 0).expect("must restore session KV");
        assert_eq!(picked_full.tokens.len(), 36);
        assert!(need_kv_full);
    }

    #[test]
    fn kv_ring_evicts_oldest_when_memory_cap_is_exceeded() {
        let mut ring = std::collections::VecDeque::new();
        for i in 0..4u32 {
            let tokens: Vec<u32> = (0..(i + 1) * 10).collect();
            let ckpt = super::PrefixCheckpoint::dummy_with_kv_bytes_for_test(tokens, 400);
            super::push_kv_ring_bounded(&mut ring, ckpt, 8, 1000);
        }
        assert_eq!(ring.len(), 2);
        assert_eq!(ring[0].tokens.len(), 30);
        assert_eq!(ring[1].tokens.len(), 40);
    }

    #[test]
    fn session_lru_retains_multiple_distinct_sessions_and_updates_matching() {
        let mut sessions = std::collections::VecDeque::new();
        let s1: Vec<u32> = (1..=300).collect();
        let s2: Vec<u32> = (1000..=1300).collect();
        let s3: Vec<u32> = (2000..=2300).collect();
        super::push_session_lru(
            &mut sessions,
            super::PrefixCheckpoint::dummy_with_kv_bytes_for_test(s1.clone(), 100),
            2,
            1024,
        );
        super::push_session_lru(
            &mut sessions,
            super::PrefixCheckpoint::dummy_with_kv_bytes_for_test(s2.clone(), 100),
            2,
            1024,
        );
        assert_eq!(sessions.len(), 2);

        let mut s1_ext = s1.clone();
        s1_ext.extend(301..=350);
        super::push_session_lru(
            &mut sessions,
            super::PrefixCheckpoint::dummy_with_kv_bytes_for_test(s1_ext.clone(), 100),
            2,
            1024,
        );
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].tokens, s2);
        assert_eq!(sessions[1].tokens, s1_ext);

        super::push_session_lru(
            &mut sessions,
            super::PrefixCheckpoint::dummy_with_kv_bytes_for_test(s3.clone(), 100),
            2,
            1024,
        );
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].tokens, s1_ext);
        assert_eq!(sessions[1].tokens, s3);
    }

    #[test]
    fn static_prefix_protection_rejects_unrelated_shorter_overwrite() {
        let existing_tokens: Vec<u32> = (1..=1000).collect();
        let existing = super::PrefixCheckpoint::dummy_for_test(existing_tokens.clone(), true);
        let unrelated_short: Vec<u32> = (5000..=5400).collect();
        assert!(!super::should_save_static(
            Some(&existing),
            &unrelated_short
        ));
        let mut updated_same = existing_tokens[..600].to_vec();
        updated_same.extend(9000..9200);
        assert!(super::should_save_static(Some(&existing), &updated_same));
        let longer: Vec<u32> = (5000..=6200).collect();
        assert!(super::should_save_static(Some(&existing), &longer));
    }

    #[test]
    fn radix_cache_splits_branches_matches_longest_and_evicts_lru_unpinned() {
        let mut radix = super::RadixCache::new();
        let sys: Vec<u32> = (1..=10).collect();
        let mut branch_a = sys.clone();
        branch_a.extend(11..=20);
        let mut branch_b = sys.clone();
        branch_b.extend(11..=15);
        branch_b.extend(100..=105);

        radix.insert(
            super::PrefixCheckpoint::dummy_for_test(sys.clone(), true),
            true,
        );
        radix.insert(
            super::PrefixCheckpoint::dummy_for_test(branch_a.clone(), true),
            false,
        );
        radix.insert(
            super::PrefixCheckpoint::dummy_for_test(branch_b.clone(), true),
            false,
        );

        let mut query_a = branch_a.clone();
        query_a.push(999);
        let (hit_a, need_kv_a) = radix
            .longest_match(&query_a, 0)
            .expect("branch_a prefix must hit");
        assert_eq!(hit_a.tokens, branch_a);
        assert!(need_kv_a);

        let mut query_b = branch_b.clone();
        query_b.push(888);
        let (hit_b, _) = radix
            .longest_match(&query_b, 0)
            .expect("branch_b split prefix must hit");
        assert_eq!(hit_b.tokens, branch_b);

        assert!(super::evict_lru_leaf(&mut radix.root));
        assert_eq!(radix.longest_match(&query_a, 0).unwrap().0.tokens.len(), 10);
        assert_eq!(
            radix.longest_match(&query_b, 0).unwrap().0.tokens.len(),
            branch_b.len()
        );

        assert!(super::evict_lru_leaf(&mut radix.root));
        assert!(!super::evict_lru_leaf(&mut radix.root));
    }
}
