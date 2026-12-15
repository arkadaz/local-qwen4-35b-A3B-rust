use crate::cpu::model::CONTEXT_LIMIT;
use crate::formats::{from_f16, to_f16};
use cuda_core::{CudaContext, DeviceBuffer, IntoResult, PinnedHostBuffer, Stream};
use std::sync::Arc;

pub const KV_PAGE_TOKENS: usize = 256;
pub const KV_PAGE_SHIFT: usize = 8;
pub const KV_PAGE_MASK: usize = KV_PAGE_TOKENS - 1;
pub const KV_PAGES: usize = CONTEXT_LIMIT / KV_PAGE_TOKENS;
pub const DFLASH_WINDOW: usize = 2048;
pub const DFLASH_RING_SLOTS: usize = 4096;

/// Keep KV pages in VRAM while there is free VRAM left, so long contexts do not
/// spill into pinned host RAM and pay PCIe bandwidth on every attention read.
/// Pages past the VRAM budget or the 1M context cap fall back to host memory.
const VRAM_KV_PAGES_PER_LAYER: usize = 512;
const VRAM_KV_MIN_FREE_BYTES: usize = 128 << 20;

pub enum KvSlab {
    Vram(DeviceBuffer<u16>),
    Host(PinnedHostBuffer<u16>),
}

impl KvSlab {
    pub fn dev_ptr(&self) -> u64 {
        match self {
            KvSlab::Vram(buffer) => buffer.cu_deviceptr(),
            KvSlab::Host(buffer) => buffer.as_ptr() as u64,
        }
    }

    pub fn is_vram(&self) -> bool {
        matches!(self, KvSlab::Vram(_))
    }

    fn read_range(&self, stream: &Stream, start: usize, len: usize) -> Vec<u16> {
        match self {
            KvSlab::Vram(buffer) => {
                let all = buffer
                    .to_host_vec(stream)
                    .expect("copy paged VRAM KV slice back");
                all[start..start + len].to_vec()
            }
            KvSlab::Host(buffer) => {
                stream
                    .synchronize()
                    .expect("sync stream before reading pinned KV page");
                buffer.as_slice()[start..start + len].to_vec()
            }
        }
    }

    fn zero(&mut self, stream: &Stream) {
        match self {
            KvSlab::Vram(buffer) => {
                let zeros = vec![0u16; buffer.len()];
                buffer
                    .copy_from_host(stream, &zeros)
                    .expect("zero VRAM KV page");
            }
            KvSlab::Host(buffer) => {
                stream
                    .synchronize()
                    .expect("sync stream before zeroing pinned KV page");
                buffer.as_mut_slice().fill(0);
            }
        }
    }
}

struct PagePair {
    keys: KvSlab,
    values: KvSlab,
}

pub struct PagedAttentionLayer {
    context: Arc<CudaContext>,
    width: usize,
    pages: Vec<Option<PagePair>>,
    keys_ptrs_host: Vec<u64>,
    values_ptrs_host: Vec<u64>,
    pub keys_ptrs: DeviceBuffer<u64>,
    pub values_ptrs: DeviceBuffer<u64>,
}

impl PagedAttentionLayer {
    pub fn new(stream: &Stream, width: usize) -> Self {
        let context = stream.context().clone();
        let keys_ptrs =
            DeviceBuffer::<u64>::zeroed(stream, KV_PAGES).expect("allocate KV key page table");
        let values_ptrs =
            DeviceBuffer::<u64>::zeroed(stream, KV_PAGES).expect("allocate KV value page table");
        let mut pages = Vec::with_capacity(KV_PAGES);
        for _ in 0..KV_PAGES {
            pages.push(None);
        }
        Self {
            context,
            width,
            pages,
            keys_ptrs_host: vec![0u64; KV_PAGES],
            values_ptrs_host: vec![0u64; KV_PAGES],
            keys_ptrs,
            values_ptrs,
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn allocated_pages(&self) -> usize {
        self.pages.iter().filter(|page| page.is_some()).count()
    }

    pub fn vram_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| match page {
                Some(pair) => pair.keys.is_vram(),
                None => false,
            })
            .count()
    }

    pub fn host_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| match page {
                Some(pair) => !pair.keys.is_vram(),
                None => false,
            })
            .count()
    }

    pub fn ensure_positions(&mut self, stream: &Stream, positions: &[u32]) {
        for &pos in positions {
            let page_idx = (pos as usize) >> KV_PAGE_SHIFT;
            assert!(
                page_idx < KV_PAGES,
                "position {pos} exceeds context limit {CONTEXT_LIMIT}"
            );
            if self.pages[page_idx].is_some() {
                continue;
            }
            let pair = self.allocate_page(stream, page_idx);
            let k_ptr = pair.keys.dev_ptr();
            let v_ptr = pair.values.dev_ptr();
            self.pages[page_idx] = Some(pair);
            self.keys_ptrs_host[page_idx] = k_ptr;
            self.values_ptrs_host[page_idx] = v_ptr;
            self.write_ptr_entry(stream, page_idx, k_ptr, v_ptr);
        }
    }

    pub fn clear_pages(&mut self, stream: &Stream) {
        for pair in self.pages.iter_mut().flatten() {
            pair.keys.zero(stream);
            pair.values.zero(stream);
        }
    }

    pub fn read_keys_at(&self, stream: &Stream, pos: usize) -> Vec<f32> {
        let page_idx = pos >> KV_PAGE_SHIFT;
        let slot = pos & KV_PAGE_MASK;
        let start = slot * self.width;
        match &self.pages[page_idx] {
            Some(pair) => pair
                .keys
                .read_range(stream, start, self.width)
                .into_iter()
                .map(from_f16)
                .collect(),
            None => vec![0.0f32; self.width],
        }
    }

    pub fn read_values_at(&self, stream: &Stream, pos: usize) -> Vec<f32> {
        let page_idx = pos >> KV_PAGE_SHIFT;
        let slot = pos & KV_PAGE_MASK;
        let start = slot * self.width;
        match &self.pages[page_idx] {
            Some(pair) => pair
                .values
                .read_range(stream, start, self.width)
                .into_iter()
                .map(from_f16)
                .collect(),
            None => vec![0.0f32; self.width],
        }
    }

    pub fn copy_boundary_page_to_host(
        &self,
        stream: &Stream,
        pos_count: usize,
    ) -> Option<(usize, Vec<u16>, Vec<u16>)> {
        let rem = pos_count & KV_PAGE_MASK;
        if rem == 0 {
            return None;
        }
        let page_idx = pos_count >> KV_PAGE_SHIFT;
        let pair = self.pages[page_idx].as_ref()?;
        let len = rem * self.width;
        Some((
            page_idx,
            pair.keys.read_range(stream, 0, len),
            pair.values.read_range(stream, 0, len),
        ))
    }

    pub fn snapshot_up_to(&self, stream: &Stream, token_count: usize) -> Vec<(Vec<u16>, Vec<u16>)> {
        let pages_needed = token_count.div_ceil(KV_PAGE_TOKENS);
        let mut out = Vec::with_capacity(pages_needed);
        for page_idx in 0..pages_needed {
            let remaining = token_count - page_idx * KV_PAGE_TOKENS;
            let tokens_in_page = remaining.min(KV_PAGE_TOKENS);
            let len = tokens_in_page * self.width;
            match &self.pages[page_idx] {
                Some(pair) => {
                    out.push((
                        pair.keys.read_range(stream, 0, len),
                        pair.values.read_range(stream, 0, len),
                    ));
                }
                None => out.push((vec![0u16; len], vec![0u16; len])),
            }
        }
        out
    }

    pub fn restore_pages(&mut self, stream: &Stream, saved: &[(Vec<u16>, Vec<u16>)]) {
        for (page_idx, (keys, values)) in saved.iter().enumerate() {
            let pos = (page_idx * KV_PAGE_TOKENS) as u32;
            self.ensure_positions(stream, &[pos]);
            let pair = match &mut self.pages[page_idx] {
                Some(pair) => pair,
                None => panic!("page {page_idx} must exist after ensure_positions"),
            };
            write_slab_range(stream, &mut pair.keys, 0, keys);
            write_slab_range(stream, &mut pair.values, 0, values);
        }
    }

    pub fn write_keys_at_host(&mut self, stream: &Stream, pos: usize, values: &[f32]) {
        assert_eq!(values.len(), self.width, "key slot width mismatch");
        self.ensure_positions(stream, &[pos as u32]);
        let page_idx = pos >> KV_PAGE_SHIFT;
        let slot = pos & KV_PAGE_MASK;
        let encoded: Vec<u16> = values.iter().map(|v| to_f16(*v)).collect();
        let pair = match &mut self.pages[page_idx] {
            Some(pair) => pair,
            None => panic!("page {page_idx} must exist after ensure_positions"),
        };
        let offset = slot * self.width;
        write_slab_range(stream, &mut pair.keys, offset, &encoded);
    }

    fn allocate_page(&self, stream: &Stream, page_idx: usize) -> PagePair {
        let elems = KV_PAGE_TOKENS * self.width;
        let page_bytes = 2 * elems * std::mem::size_of::<u16>();
        if page_idx < VRAM_KV_PAGES_PER_LAYER
            && free_vram_bytes().is_some_and(|free| free > page_bytes + VRAM_KV_MIN_FREE_BYTES)
        {
            let vram_pair = (
                DeviceBuffer::<u16>::zeroed(stream, elems),
                DeviceBuffer::<u16>::zeroed(stream, elems),
            );
            match vram_pair {
                (Ok(keys), Ok(values)) => {
                    return PagePair {
                        keys: KvSlab::Vram(keys),
                        values: KvSlab::Vram(values),
                    };
                }
                (Err(_), _) | (_, Err(_)) => (),
            }
        }
        let keys = PinnedHostBuffer::<u16>::zeroed(&self.context, elems)
            .expect("allocate pinned host KV key page");
        let values = PinnedHostBuffer::<u16>::zeroed(&self.context, elems)
            .expect("allocate pinned host KV value page");
        PagePair {
            keys: KvSlab::Host(keys),
            values: KvSlab::Host(values),
        }
    }

    fn write_ptr_entry(&mut self, stream: &Stream, page_idx: usize, k_ptr: u64, v_ptr: u64) {
        use cuda_core::IntoResult;
        let byte_offset = page_idx * std::mem::size_of::<u64>();
        let stream_raw = stream.cu_stream();
        unsafe {
            let k_dst = self.keys_ptrs.cu_deviceptr() + byte_offset as u64;
            let v_dst = self.values_ptrs.cu_deviceptr() + byte_offset as u64;
            cuda_core::sys::cuMemcpyHtoDAsync_v2(
                k_dst,
                (&raw const k_ptr).cast(),
                std::mem::size_of::<u64>(),
                stream_raw,
            )
            .result()
            .expect("update key KV page pointer");
            cuda_core::sys::cuMemcpyHtoDAsync_v2(
                v_dst,
                (&raw const v_ptr).cast(),
                std::mem::size_of::<u64>(),
                stream_raw,
            )
            .result()
            .expect("update value KV page pointer");
        }
    }
}

fn free_vram_bytes() -> Option<usize> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let status = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    status.result().ok()?;
    Some(free)
}

fn write_slab_range(stream: &Stream, slab: &mut KvSlab, offset: usize, encoded: &[u16]) {
    match slab {
        KvSlab::Vram(buffer) => {
            if offset == 0 && encoded.len() == buffer.len() {
                buffer
                    .copy_from_host(stream, encoded)
                    .expect("write VRAM KV page");
            } else {
                let mut host = buffer.to_host_vec(stream).expect("read VRAM KV page");
                host[offset..offset + encoded.len()].copy_from_slice(encoded);
                buffer
                    .copy_from_host(stream, &host)
                    .expect("write VRAM KV page");
            }
        }
        KvSlab::Host(buffer) => {
            stream
                .synchronize()
                .expect("sync stream before writing pinned KV page");
            buffer.as_mut_slice()[offset..offset + encoded.len()].copy_from_slice(encoded);
        }
    }
}

pub struct DflashCache {
    pub keys: DeviceBuffer<f32>,
    pub values: DeviceBuffer<f32>,
    pub width: usize,
}

impl DflashCache {
    pub fn new(stream: &Stream, width: usize) -> Self {
        let len = DFLASH_RING_SLOTS * width;
        Self {
            keys: DeviceBuffer::<f32>::zeroed(stream, len).expect("allocate DFlash key ring"),
            values: DeviceBuffer::<f32>::zeroed(stream, len).expect("allocate DFlash value ring"),
            width,
        }
    }
}
