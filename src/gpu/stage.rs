use super::{Gpu, PINNED_HOME, STAGED_HOME, WORD_BYTES};
use cuda_core::memory::memcpy_htod_async;
use cuda_core::{DeviceBuffer, Stream};
use std::collections::HashMap;
use std::sync::Arc;

const STAGED_PER_LAYER: usize = 96;

pub struct ExpertStage {
    copy: Arc<Stream>,
    pub records: DeviceBuffer<u32>,
    groups: HashMap<String, StagedGroup>,
}

struct StagedGroup {
    pinned_slots: Vec<usize>,
    homes: DeviceBuffer<u32>,
}

impl ExpertStage {
    pub fn homes(&self, group: &str) -> &DeviceBuffer<u32> {
        &self.group(group).homes
    }

    fn group(&self, group: &str) -> &StagedGroup {
        self.groups
            .get(group)
            .expect("the stage knows every expert group")
    }
}

impl Gpu {
    pub fn expert_stage(&self) -> ExpertStage {
        let mut waiting: HashMap<&str, Vec<usize>> = HashMap::new();
        for (group, expert) in &self.expert_order {
            waiting.entry(group).or_default().push(*expert);
        }
        let mut groups = HashMap::new();
        let mut words = 1;
        for (group, layer) in self.experts.borrow().iter() {
            let mut homes = layer.homes_host.clone();
            let mut pinned_slots = Vec::new();
            for &expert in waiting.get(group.as_str()).into_iter().flatten() {
                let home = layer.homes_host[expert];
                if home & PINNED_HOME != 0 && pinned_slots.len() < STAGED_PER_LAYER {
                    homes[expert] = STAGED_HOME | pinned_slots.len() as u32;
                    pinned_slots.push((home & !PINNED_HOME) as usize);
                }
            }
            words = words.max(pinned_slots.len() * layer.record_bytes / WORD_BYTES);
            let homes = DeviceBuffer::from_host(&self.stream, &homes)
                .expect("upload the homes of the staged experts");
            groups.insert(
                group.clone(),
                StagedGroup {
                    pinned_slots,
                    homes,
                },
            );
        }
        ExpertStage {
            copy: self.swaps.borrow().copy_stream(),
            records: DeviceBuffer::<u32>::zeroed(&self.stream, words)
                .expect("allocate the expert stage"),
            groups,
        }
    }

    pub fn start_stage(&self, stage: &ExpertStage, group: &str) {
        stage
            .copy
            .join(&self.stream)
            .expect("let the copies wait for the layer before");
        let layer = self.expert_layer(group);
        for (slot, pinned_slot) in stage.group(group).pinned_slots.iter().enumerate() {
            let pinned = layer.pinned.as_ref().expect("a staged expert is pinned");
            unsafe {
                memcpy_htod_async(
                    stage.records.cu_deviceptr() + (slot * layer.record_bytes) as u64,
                    pinned.as_ptr().add(pinned_slot * layer.record_bytes),
                    layer.record_bytes,
                    stage.copy.cu_stream(),
                )
            }
            .expect("copy an expert to the stage");
        }
    }

    pub fn wait_stage(&self, stage: &ExpertStage) {
        self.stream
            .join(&stage.copy)
            .expect("let the multiply wait for the staged experts");
    }
}
