//! Window snapshots at the end of an answer, for models whose only prefix state is the tail of
//! their sliding-window layers (`snapshots_window_at_request_end` on the model family).
//!
//! In hybrid mode a decode step never saves a state checkpoint, so its KV blocks are never
//! committed and the next turn of a conversation reads the whole previous answer again. A window
//! tail can still be copied after the fact (the ring keeps more than the window), so when a
//! request finishes the last full block of what it wrote becomes a checkpoint: its KV blocks are
//! committed and the tail is copied into a snapshot slot before the request's slot is released.

use onecat_kv::CheckpointTier;

use super::{ActiveSequence, ContinuousScheduler};

impl ContinuousScheduler {
    /// Turns window snapshots at the end of every answer on (needs the hybrid prefix cache).
    pub fn with_tail_snapshots(mut self, on: bool) -> Self {
        self.tail_snapshots = on && self.hybrid_cache.is_some();
        self
    }

    /// `(src_active_slot, dst_prefix_slot, token_count)` copies queued since the last dispatch.
    /// They must run on the workers before the same dispatch's released slots are freed.
    pub(crate) fn take_tail_saves(&mut self) -> Vec<(i32, i32, i32)> {
        std::mem::take(&mut self.pending_tail_saves)
    }

    /// Puts back tail saves drained into a step that was consumed without being dispatched.
    pub fn requeue_tail_saves(&mut self, saves: &[(i32, i32, i32)]) {
        if !saves.is_empty() {
            let mut restored = saves.to_vec();
            restored.append(&mut self.pending_tail_saves);
            self.pending_tail_saves = restored;
        }
    }

    /// Plans the end-of-answer checkpoint of `seq` (still registered in `kv_pool`).
    pub(super) fn plan_tail_snapshot(&mut self, seq: &ActiveSequence) {
        if !self.tail_snapshots || seq.gdn_slot < 0 || seq.generated_tokens.is_empty() {
            return;
        }
        let bs = self.kv_pool.block_size();
        let end = (seq.kv_len.min(seq.all_tokens.len()) / bs.max(1)) * bs;
        if end <= seq.req.prompt_tokens.len() {
            return;
        }
        let Some(boundary_hash) = super::vision_prefix::last_block_hash_for_prefix(
            &seq.all_tokens[..end],
            &seq.req.vision_images,
            seq.req.lora_hash(),
            bs,
        ) else {
            return;
        };
        let allocated = match self.hybrid_cache.as_mut() {
            Some(hc) if hc.contains(boundary_hash) => {
                hc.touch(boundary_hash);
                return;
            }
            Some(hc) => hc.alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint),
            None => return,
        };
        self.sync_state_unit_evictions(true);
        let Some(dst_prefix_slot) = allocated else {
            return;
        };
        super::vision_prefix::commit_kv_prefix(
            &mut self.kv_pool,
            seq.req.id,
            &seq.all_tokens,
            end,
            &seq.req.vision_images,
        );
        self.commit_lane_gdn_checkpoint(
            boundary_hash,
            end,
            dst_prefix_slot,
            CheckpointTier::Endpoint,
            &seq.split_checkpoints,
            &seq.checkpoint_targets,
            seq.restored_prefix_hash,
            seq.req.sampling.session_id,
        );
        if self
            .hybrid_cache
            .as_ref()
            .is_some_and(|hc| hc.contains(boundary_hash))
        {
            self.pending_tail_saves
                .push((seq.gdn_slot, dst_prefix_slot, end as i32));
        }
    }
}

#[cfg(test)]
#[path = "tail_snapshot_tests.rs"]
mod tests;
