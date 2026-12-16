use crate::cpu::model::CONTEXT_LIMIT;
use crate::formats::{FP8_MAX, from_f16, from_fp8, to_f16, to_fp8};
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
/// Every page of the 1M-token context may live in VRAM when free VRAM allows it
/// (long contexts demote hot experts to pinned host RAM to make room for KV);
/// pages beyond the available VRAM fall back to pinned host RAM.
const VRAM_KV_PAGES_PER_LAYER: usize = KV_PAGES;
const VRAM_KV_MIN_FREE_BYTES: usize = 64 << 20;
const F16_BYTES: usize = 2;
const F32_BYTES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    Fp16,
    Fp8,
}

impl KvFormat {
    pub fn slab_bytes(self, width: usize, head_dim: usize) -> usize {
        match self {
            KvFormat::Fp16 => KV_PAGE_TOKENS * width * F16_BYTES,
            KvFormat::Fp8 => {
                let kv_heads = width / head_dim.max(1);
                KV_PAGE_TOKENS * width + KV_PAGE_TOKENS * kv_heads * F32_BYTES
            }
        }
    }

    pub fn token_bytes(self, width: usize, head_dim: usize) -> usize {
        match self {
            KvFormat::Fp16 => width * F16_BYTES,
            KvFormat::Fp8 => width + (width / head_dim.max(1)) * F32_BYTES,
        }
    }
}

pub enum KvSlab {
    Vram(DeviceBuffer<u8>),
    Host(PinnedHostBuffer<u8>),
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

    pub fn byte_len(&self) -> usize {
        match self {
            KvSlab::Vram(buffer) => buffer.len(),
            KvSlab::Host(buffer) => buffer.len(),
        }
    }

    pub fn read_all(&self, stream: &Stream) -> Vec<u8> {
        match self {
            KvSlab::Vram(buffer) => buffer
                .to_host_vec(stream)
                .expect("copy paged VRAM KV slab back"),
            KvSlab::Host(buffer) => {
                stream
                    .synchronize()
                    .expect("sync stream before reading pinned KV slab");
                buffer.as_slice().to_vec()
            }
        }
    }

    pub fn read_all_sync(&self) -> Vec<u8> {
        match self {
            KvSlab::Vram(buffer) => {
                let mut out = vec![0u8; buffer.len()];
                unsafe {
                    cuda_core::sys::cuMemcpyDtoH_v2(
                        out.as_mut_ptr().cast(),
                        buffer.cu_deviceptr(),
                        buffer.len(),
                    )
                }
                .result()
                .expect("copy VRAM KV slab to host");
                out
            }
            KvSlab::Host(buffer) => buffer.as_slice().to_vec(),
        }
    }

    fn read_bytes(&self, stream: &Stream, start: usize, len: usize) -> Vec<u8> {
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

    fn cow_clone(&self, stream: &Stream, context: &Arc<CudaContext>, page_idx: usize) -> Self {
        let bytes = self.byte_len();
        if self.is_vram()
            && page_idx < VRAM_KV_PAGES_PER_LAYER
            && free_vram_bytes().is_some_and(|free| free > bytes + VRAM_KV_MIN_FREE_BYTES)
            && let Ok(dst) = DeviceBuffer::<u8>::zeroed(stream, bytes)
        {
            let KvSlab::Vram(src) = self else {
                unreachable!()
            };
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    dst.cu_deviceptr(),
                    src.cu_deviceptr(),
                    bytes,
                    stream.cu_stream(),
                )
            }
            .expect("copy-on-write clone VRAM KV slab");
            return KvSlab::Vram(dst);
        }
        let data = self.read_all(stream);
        let mut dst = PinnedHostBuffer::<u8>::zeroed(context, bytes)
            .expect("allocate pinned host CoW KV slab");
        dst.as_mut_slice().copy_from_slice(&data);
        KvSlab::Host(dst)
    }
}

pub struct PagePair {
    pub keys: KvSlab,
    pub values: KvSlab,
}

impl PagePair {
    pub fn vram_bytes(&self) -> usize {
        let mut total = 0usize;
        if self.keys.is_vram() {
            total += self.keys.byte_len();
        }
        if self.values.is_vram() {
            total += self.values.byte_len();
        }
        total
    }
}

pub struct PagedAttentionLayer {
    context: Arc<CudaContext>,
    width: usize,
    head_dim: usize,
    format: KvFormat,
    pages: Vec<Option<Arc<PagePair>>>,
    keys_ptrs_host: Vec<u64>,
    values_ptrs_host: Vec<u64>,
    pub keys_ptrs: DeviceBuffer<u64>,
    pub values_ptrs: DeviceBuffer<u64>,
}

impl PagedAttentionLayer {
    pub fn new(stream: &Stream, width: usize) -> Self {
        Self::with_format(stream, width, width.max(1), KvFormat::Fp16)
    }

    pub fn with_format(stream: &Stream, width: usize, head_dim: usize, format: KvFormat) -> Self {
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
            head_dim,
            format,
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

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn format(&self) -> KvFormat {
        self.format
    }

    pub fn allocated_pages(&self) -> usize {
        self.pages.iter().filter(|page| page.is_some()).count()
    }

    pub fn vram_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| page.as_ref().is_some_and(|pair| pair.keys.is_vram()))
            .count()
    }

    pub fn host_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| page.as_ref().is_some_and(|pair| !pair.keys.is_vram()))
            .count()
    }

    pub fn ensure_positions(&mut self, stream: &Stream, positions: &[u32]) {
        for &pos in positions {
            let page_idx = (pos as usize) >> KV_PAGE_SHIFT;
            assert!(
                page_idx < KV_PAGES,
                "position {pos} exceeds context limit {CONTEXT_LIMIT}"
            );
            if let Some(existing) = &self.pages[page_idx] {
                if Arc::strong_count(existing) > 1 {
                    let cloned = PagePair {
                        keys: existing.keys.cow_clone(stream, &self.context, page_idx),
                        values: existing.values.cow_clone(stream, &self.context, page_idx),
                    };
                    self.install_page(stream, page_idx, Arc::new(cloned));
                }
                continue;
            }
            let pair = self.allocate_page(stream, page_idx);
            self.install_page(stream, page_idx, Arc::new(pair));
        }
    }

    fn install_page(&mut self, stream: &Stream, page_idx: usize, pair: Arc<PagePair>) {
        let k_ptr = pair.keys.dev_ptr();
        let v_ptr = pair.values.dev_ptr();
        self.pages[page_idx] = Some(pair);
        self.keys_ptrs_host[page_idx] = k_ptr;
        self.values_ptrs_host[page_idx] = v_ptr;
        self.write_ptr_entry(stream, page_idx, k_ptr, v_ptr);
    }

    pub fn clear_pages(&mut self, stream: &Stream) {
        let mut any = false;
        for (idx, slot) in self.pages.iter_mut().enumerate() {
            if slot.take().is_some() {
                self.keys_ptrs_host[idx] = 0;
                self.values_ptrs_host[idx] = 0;
                any = true;
            }
        }
        if any {
            self.sync_ptr_tables(stream);
        }
    }

    /// Move KV pages that fell back to pinned host RAM back into VRAM while free
    /// VRAM allows, so long-context decode does not read them over PCIe.
    pub fn promote_host_pages(&mut self, stream: &Stream) -> usize {
        let slab_bytes = self.format.slab_bytes(self.width, self.head_dim);
        let page_bytes = 2 * slab_bytes;
        let mut promoted = 0usize;
        for page_idx in 0..self.pages.len() {
            let Some(pair) = self.pages[page_idx].as_ref() else {
                continue;
            };
            if pair.keys.is_vram() && pair.values.is_vram() {
                continue;
            }
            if page_idx >= VRAM_KV_PAGES_PER_LAYER
                || !free_vram_bytes().is_some_and(|free| free > page_bytes + VRAM_KV_MIN_FREE_BYTES)
            {
                break;
            }
            let keys_bytes = pair.keys.read_all_sync();
            let values_bytes = pair.values.read_all_sync();
            let mut keys = match DeviceBuffer::<u8>::zeroed(stream, slab_bytes) {
                Ok(buffer) => buffer,
                Err(_) => break,
            };
            let mut values = match DeviceBuffer::<u8>::zeroed(stream, slab_bytes) {
                Ok(buffer) => buffer,
                Err(_) => break,
            };
            keys.copy_from_host(stream, &keys_bytes)
                .expect("copy KV key page into VRAM");
            values
                .copy_from_host(stream, &values_bytes)
                .expect("copy KV value page into VRAM");
            let promoted_pair = Arc::new(PagePair {
                keys: KvSlab::Vram(keys),
                values: KvSlab::Vram(values),
            });
            self.install_page(stream, page_idx, promoted_pair);
            promoted += 1;
        }
        if promoted > 0 {
            self.sync_ptr_tables(stream);
        }
        promoted
    }

    pub fn snapshot_shared_up_to(
        &self,
        stream: &Stream,
        token_count: usize,
    ) -> Vec<Option<Arc<PagePair>>> {
        let pages_needed = token_count.div_ceil(KV_PAGE_TOKENS);
        if token_count & KV_PAGE_MASK != 0 {
            stream
                .synchronize()
                .expect("sync before taking shared KV snapshot");
        }
        self.pages[..pages_needed].to_vec()
    }

    pub fn restore_shared_pages(&mut self, stream: &Stream, shared: &[Option<Arc<PagePair>>]) {
        for (idx, slot) in self.pages.iter_mut().enumerate() {
            if let Some(Some(page)) = shared.get(idx) {
                self.keys_ptrs_host[idx] = page.keys.dev_ptr();
                self.values_ptrs_host[idx] = page.values.dev_ptr();
                *slot = Some(Arc::clone(page));
            } else {
                self.keys_ptrs_host[idx] = 0;
                self.values_ptrs_host[idx] = 0;
                *slot = None;
            }
        }
        self.sync_ptr_tables(stream);
    }

    pub fn snapshot_bytes_up_to(
        &self,
        stream: &Stream,
        token_count: usize,
    ) -> Vec<(Vec<u8>, Vec<u8>)> {
        let pages_needed = token_count.div_ceil(KV_PAGE_TOKENS);
        let full_bytes = self.format.slab_bytes(self.width, self.head_dim);
        let mut out = Vec::with_capacity(pages_needed);
        for page_idx in 0..pages_needed {
            match &self.pages[page_idx] {
                Some(pair) => {
                    out.push((pair.keys.read_all(stream), pair.values.read_all(stream)));
                }
                None => out.push((vec![0u8; full_bytes], vec![0u8; full_bytes])),
            }
        }
        out
    }

    pub fn restore_bytes_pages(&mut self, stream: &Stream, saved: &[(Vec<u8>, Vec<u8>)]) {
        self.clear_pages(stream);
        for (page_idx, (keys, values)) in saved.iter().enumerate() {
            let pos = (page_idx * KV_PAGE_TOKENS) as u32;
            self.ensure_positions(stream, &[pos]);
            let pair = self.make_writable_page(stream, page_idx);
            let pair_mut = Arc::get_mut(pair).expect("fresh page has refcount 1");
            write_slab_bytes(stream, &mut pair_mut.keys, 0, keys);
            write_slab_bytes(stream, &mut pair_mut.values, 0, values);
        }
    }

    pub fn read_keys_at(&self, stream: &Stream, pos: usize) -> Vec<f32> {
        self.read_side_at(stream, pos, true)
    }

    pub fn read_values_at(&self, stream: &Stream, pos: usize) -> Vec<f32> {
        self.read_side_at(stream, pos, false)
    }

    fn read_side_at(&self, stream: &Stream, pos: usize, is_key: bool) -> Vec<f32> {
        let page_idx = pos >> KV_PAGE_SHIFT;
        let slot = pos & KV_PAGE_MASK;
        match &self.pages[page_idx] {
            Some(pair) => {
                let slab = if is_key { &pair.keys } else { &pair.values };
                match self.format {
                    KvFormat::Fp16 => {
                        let start = slot * self.width * F16_BYTES;
                        let bytes = slab.read_bytes(stream, start, self.width * F16_BYTES);
                        bytes
                            .as_chunks::<F16_BYTES>()
                            .0
                            .iter()
                            .map(|c| from_f16(u16::from_le_bytes(*c)))
                            .collect()
                    }
                    KvFormat::Fp8 => {
                        let kv_heads = self.width / self.head_dim;
                        let codes = slab.read_bytes(stream, slot * self.width, self.width);
                        let scale_base = KV_PAGE_TOKENS * self.width + slot * kv_heads * F32_BYTES;
                        let sbytes = slab.read_bytes(stream, scale_base, kv_heads * F32_BYTES);
                        let mut out = Vec::with_capacity(self.width);
                        for h in 0..kv_heads {
                            let sb = h * F32_BYTES;
                            let scale = f32::from_le_bytes([
                                sbytes[sb],
                                sbytes[sb + 1],
                                sbytes[sb + 2],
                                sbytes[sb + 3],
                            ]);
                            let h_off = h * self.head_dim;
                            for d in 0..self.head_dim {
                                out.push(from_fp8(codes[h_off + d]) * scale);
                            }
                        }
                        out
                    }
                }
            }
            None => vec![0.0f32; self.width],
        }
    }

    pub fn write_keys_at_host(&mut self, stream: &Stream, pos: usize, values: &[f32]) {
        assert_eq!(values.len(), self.width, "key slot width mismatch");
        self.ensure_positions(stream, &[pos as u32]);
        let page_idx = pos >> KV_PAGE_SHIFT;
        let slot = pos & KV_PAGE_MASK;
        let format = self.format;
        let width = self.width;
        let head_dim = self.head_dim;
        let pair = self.make_writable_page(stream, page_idx);
        let pair_mut = Arc::get_mut(pair).expect("writable page has refcount 1");
        match format {
            KvFormat::Fp16 => {
                let mut bytes = Vec::with_capacity(width * F16_BYTES);
                for &v in values {
                    bytes.extend_from_slice(&to_f16(v).to_le_bytes());
                }
                write_slab_bytes(stream, &mut pair_mut.keys, slot * width * F16_BYTES, &bytes);
            }
            KvFormat::Fp8 => {
                let kv_heads = width / head_dim;
                let mut codes = Vec::with_capacity(width);
                let mut sbytes = Vec::with_capacity(kv_heads * F32_BYTES);
                for h in 0..kv_heads {
                    let slice = &values[h * head_dim..(h + 1) * head_dim];
                    let max_abs = slice.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let scale = if max_abs > 0.0 {
                        max_abs / FP8_MAX
                    } else {
                        0.0
                    };
                    let inv = if max_abs > 0.0 {
                        FP8_MAX / max_abs
                    } else {
                        0.0
                    };
                    sbytes.extend_from_slice(&scale.to_le_bytes());
                    for &v in slice {
                        codes.push(to_fp8(v * inv));
                    }
                }
                write_slab_bytes(stream, &mut pair_mut.keys, slot * width, &codes);
                let scale_off = KV_PAGE_TOKENS * width + slot * kv_heads * F32_BYTES;
                write_slab_bytes(stream, &mut pair_mut.keys, scale_off, &sbytes);
            }
        }
    }

    fn make_writable_page(&mut self, stream: &Stream, page_idx: usize) -> &mut Arc<PagePair> {
        if let Some(existing) = &self.pages[page_idx]
            && Arc::strong_count(existing) > 1
        {
            let cloned = PagePair {
                keys: existing.keys.cow_clone(stream, &self.context, page_idx),
                values: existing.values.cow_clone(stream, &self.context, page_idx),
            };
            self.install_page(stream, page_idx, Arc::new(cloned));
        }
        self.pages[page_idx]
            .as_mut()
            .expect("page must exist after ensure_positions")
    }

    fn allocate_page(&self, stream: &Stream, page_idx: usize) -> PagePair {
        let slab_bytes = self.format.slab_bytes(self.width, self.head_dim);
        let page_bytes = 2 * slab_bytes;
        if page_idx < VRAM_KV_PAGES_PER_LAYER
            && free_vram_bytes().is_some_and(|free| free > page_bytes + VRAM_KV_MIN_FREE_BYTES)
        {
            let vram_pair = (
                DeviceBuffer::<u8>::zeroed(stream, slab_bytes),
                DeviceBuffer::<u8>::zeroed(stream, slab_bytes),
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
        let keys = PinnedHostBuffer::<u8>::zeroed(&self.context, slab_bytes)
            .expect("allocate pinned host KV key page");
        let values = PinnedHostBuffer::<u8>::zeroed(&self.context, slab_bytes)
            .expect("allocate pinned host KV value page");
        PagePair {
            keys: KvSlab::Host(keys),
            values: KvSlab::Host(values),
        }
    }

    fn write_ptr_entry(&mut self, stream: &Stream, page_idx: usize, k_ptr: u64, v_ptr: u64) {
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

    fn sync_ptr_tables(&mut self, stream: &Stream) {
        self.keys_ptrs
            .copy_from_host(stream, &self.keys_ptrs_host)
            .expect("sync key KV page pointer table");
        self.values_ptrs
            .copy_from_host(stream, &self.values_ptrs_host)
            .expect("sync value KV page pointer table");
    }
}

pub fn free_vram_bytes() -> Option<usize> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let status = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    status.result().ok()?;
    Some(free)
}

fn write_slab_bytes(stream: &Stream, slab: &mut KvSlab, offset: usize, data: &[u8]) {
    match slab {
        KvSlab::Vram(buffer) => {
            if offset == 0 && data.len() == buffer.len() {
                buffer
                    .copy_from_host(stream, data)
                    .expect("write VRAM KV page");
            } else {
                let mut host = buffer.to_host_vec(stream).expect("read VRAM KV page");
                host[offset..offset + data.len()].copy_from_slice(data);
                buffer
                    .copy_from_host(stream, &host)
                    .expect("write VRAM KV page");
            }
        }
        KvSlab::Host(buffer) => {
            stream
                .synchronize()
                .expect("sync stream before writing pinned KV page");
            buffer.as_mut_slice()[offset..offset + data.len()].copy_from_slice(data);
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

#[cfg(test)]
mod tests {
    use super::{KvFormat, KvSlab, PagePair, PagedAttentionLayer};
    use crate::gpu::Gpu;
    use cuda_core::PinnedHostBuffer;
    use std::sync::Arc;

    #[test]
    fn promote_host_pages_moves_pinned_pages_to_vram_keeping_their_bytes() {
        let gpu = Gpu::start().expect("start GPU");
        let stream = &gpu.stream;
        let mut layer = PagedAttentionLayer::with_format(stream, 32, 16, KvFormat::Fp8);
        layer.ensure_positions(stream, &[0]);
        let keys: Vec<f32> = (0..32).map(|i| (i as f32 + 1.0) * 0.5).collect();
        layer.write_keys_at_host(stream, 0, &keys);
        let before = layer.read_keys_at(stream, 0);
        let pair = layer.pages[0].as_ref().expect("page").clone();
        let key_bytes = pair.keys.read_all(stream);
        let value_bytes = pair.values.read_all(stream);
        let mut host_keys = PinnedHostBuffer::<u8>::zeroed(stream.context(), key_bytes.len())
            .expect("pin host keys");
        host_keys.as_mut_slice().copy_from_slice(&key_bytes);
        let mut host_values = PinnedHostBuffer::<u8>::zeroed(stream.context(), value_bytes.len())
            .expect("pin host values");
        host_values.as_mut_slice().copy_from_slice(&value_bytes);
        let host_pair = Arc::new(PagePair {
            keys: KvSlab::Host(host_keys),
            values: KvSlab::Host(host_values),
        });
        layer.install_page(stream, 0, host_pair);
        assert_eq!(layer.host_pages(), 1);

        let promoted = layer.promote_host_pages(stream);

        assert_eq!(promoted, 1);
        assert_eq!(layer.host_pages(), 0);
        assert_eq!(layer.vram_pages(), 1);
        let got = layer.read_keys_at(stream, 0);
        assert_eq!(got, before);
    }
}
