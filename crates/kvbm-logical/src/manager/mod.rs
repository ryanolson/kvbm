// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Block lifecycle orchestration over the unified [`BlockStore`].
//!
//! [`BlockManager`] owns a single [`BlockStore`] and the [`BlockRegistry`].
//! All pool transitions go through the store's single mutex; the manager
//! adds the registry coordination, allocation eviction policy, and metrics.

mod builder;
mod inactive_lineage_hold;

#[cfg(test)]
mod tests;

pub use crate::pools::backends::ScorerParams;
pub use builder::{
    BlockManagerBuilderError, BlockManagerConfigBuilder, BlockManagerResetError,
    FrequencyTrackingCapacity, InactiveBackendConfig, LineageEviction,
};
pub use inactive_lineage_hold::{
    EvictionNotification, InactiveLineageHold, InactiveLineagePreflight,
};

use std::collections::HashMap;
use std::sync::Arc;

use crate::blocks::{BlockId, BlockMetadata, CompleteBlock, ImmutableBlock, MutableBlock};
use crate::metrics::BlockPoolMetrics;
use crate::pools::{
    BlockDuplicationPolicy, BlockStore, ExactReclaimEntryPlan, ExactReclaimExecuteError,
    ExactReclaimNameError, ExactReclaimRefreshError, FreshExactReclaimPlan, InactiveCandidate,
    InactiveFeatures, RebindPlan, RebindPrepareError, ReleaseOpts, SequenceHash,
};
#[cfg(test)]
use crate::pools::{ExactAllocationError, ExactInactiveVictim};
use crate::registry::BlockRegistry;

use inactive_lineage_hold::EvictionNotifier;

/// Manages the full block lifecycle over the unified [`BlockStore`].
///
/// Construct via [`BlockManager::builder()`].
/// The result of [`BlockManager::register_blocks_deferred`] for one block.
pub enum RegisteredBlock<T: BlockMetadata> {
    /// The block registered as itself: a new primary, or an `Allow`
    /// duplicate. Its block ID did not change.
    Fresh(ImmutableBlock<T>),
    /// Another block was already the primary of this hash (`Reject`).
    /// `original` still owns the input slot; dropping it returns the slot
    /// to the reset pool.
    Duplicate {
        canonical: ImmutableBlock<T>,
        original: CompleteBlock<T>,
    },
}

/// Most blocks that one store-lock hold registers. A larger batch takes the
/// lock once for each chunk, so a long prefill cannot block allocation or
/// match for the whole batch.
pub const REGISTER_CHUNK_BLOCKS: usize = 256;
const RELEASE_CHUNK_BLOCKS: usize = 256;

pub struct BlockManager<T: BlockMetadata> {
    pub(crate) store: Arc<BlockStore<T>>,
    pub(crate) block_registry: BlockRegistry,
    pub(crate) inactive_backend: InactiveBackendConfig,
    pub(crate) duplication_policy: BlockDuplicationPolicy,
    pub(crate) maximum_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) metrics: Arc<BlockPoolMetrics>,
    eviction_notifier: EvictionNotifier,
}

/// Failed registration that preserves every staged input block.
///
/// [`BlockManager::try_register_blocks`] returns this when an input block
/// belongs to another store. Call [`Self::into_blocks`] to recover unchanged
/// guards and register them through their owning manager.
#[must_use = "recover or drop the staged blocks"]
pub struct BlockRegistrationError<T: BlockMetadata> {
    blocks: Vec<CompleteBlock<T>>,
}

impl<T: BlockMetadata> BlockRegistrationError<T> {
    fn foreign_store(blocks: Vec<CompleteBlock<T>>) -> Self {
        Self { blocks }
    }

    /// Recover the unchanged staged blocks.
    pub fn into_blocks(self) -> Vec<CompleteBlock<T>> {
        self.blocks
    }

    fn block_count(&self) -> usize {
        self.blocks.len()
    }
}

impl<T: BlockMetadata> std::fmt::Debug for BlockRegistrationError<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BlockRegistrationError")
            .field("block_count", &self.blocks.len())
            .finish()
    }
}

impl<T: BlockMetadata> std::fmt::Display for BlockRegistrationError<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} completed blocks belong to another BlockManager",
            self.blocks.len()
        )
    }
}

impl<T: BlockMetadata> std::error::Error for BlockRegistrationError<T> {}

/// Batch callback fired after inactive slots have been evicted and reset.
pub trait BlockEvictionObserver: Send + Sync + 'static {
    fn on_blocks_evicted(&self, hashes: &[SequenceHash]);
}

impl<F> BlockEvictionObserver for F
where
    F: Fn(&[SequenceHash]) + Send + Sync + 'static,
{
    fn on_blocks_evicted(&self, hashes: &[SequenceHash]) {
        self(hashes);
    }
}

impl<T: BlockMetadata + Sync> BlockManager<T> {
    /// Create a new builder for `BlockManager`.
    pub fn builder() -> BlockManagerConfigBuilder<T> {
        BlockManagerConfigBuilder::default()
    }

    /// Stable, process-unique identifier for this manager's underlying
    /// [`BlockStore`](crate::pools::BlockStore). See [`crate::ManagerId`].
    /// Cheap (one field load via the store).
    ///
    /// Together with a [`BlockId`](crate::BlockId) this names a specific
    /// physical pool slot — the disambiguating runtime address that
    /// downstream consumers need after the policy parameter `T` has been
    /// type-erased through [`crate::LifecyclePinRef`].
    pub fn id(&self) -> crate::ManagerId {
        self.store.id()
    }

    /// The execution lane in which this manager reports its residency to the
    /// registry. See `BlockManagerConfigBuilder::lane`.
    pub fn lane(&self) -> u8 {
        self.store.presence_lane()
    }

    /// Allocate `count` mutable blocks, drawing first from the reset pool
    /// and then evicting from the inactive pool if needed.
    ///
    /// Returns `None` if fewer than `count` blocks are available across both pools.
    pub fn allocate_blocks(&self, count: usize) -> Option<Vec<MutableBlock<T>>> {
        self.allocate_blocks_with_evictions(count)
            .map(|(blocks, _evicted)| blocks)
    }

    /// Allocate exactly `count` mutable blocks from the reset pool.
    ///
    /// This does not evict or change inactive slots. It returns `None` when
    /// fewer than `count` reset slots exist. A zero count returns an empty
    /// allocation without changing the store.
    pub fn allocate_blocks_from_reset(&self, count: usize) -> Option<Vec<MutableBlock<T>>> {
        self.store.allocate_reset_blocks_atomic(count)
    }

    /// Like [`allocate_blocks`](Self::allocate_blocks) but also reports the
    /// [`SequenceHash`] of each block evicted from the inactive pool.
    pub fn allocate_blocks_with_evictions(
        &self,
        count: usize,
    ) -> Option<(Vec<MutableBlock<T>>, Vec<SequenceHash>)> {
        let allocation = self.store.allocate_atomic(count)?;
        self.notify_evictions(&allocation.1);
        Some(allocation)
    }

    /// Name one complete inactive cache entry for a later exact reclaim.
    ///
    /// The retained name keeps its original leaf slot and mutable generation
    /// private. A later refresh accepts a changed inactive epoch only when the
    /// original leaf registration remains in the same mutable tenure.
    #[cfg(test)]
    pub(crate) fn name_complete_inactive_entry(
        &self,
        candidate: InactiveCandidate,
    ) -> Result<ExactReclaimEntryPlan, ExactReclaimNameError> {
        self.store.name_complete_inactive_entry(candidate)
    }

    /// Return whether the inactive backend supports exact reclaim proofs.
    pub fn supports_exact_reclaim(&self) -> bool {
        self.store.supports_exact_reclaim()
    }

    /// Name one complete inactive entry from its logical leaf hash.
    ///
    /// This point query reaches entries outside bounded eviction snapshots. It
    /// does not expose physical block identities.
    pub fn name_complete_inactive_entry_by_hash(
        &self,
        seq_hash: SequenceHash,
    ) -> Result<ExactReclaimEntryPlan, ExactReclaimNameError> {
        self.store.name_complete_inactive_entry_by_hash(seq_hash)
    }

    /// Refresh and atomically combine named inactive cache entries.
    ///
    /// This resolves every entry under one store lock. It rejects shared
    /// physical slots and records the reset capacity for later execution.
    pub fn refresh_and_combine_exact_reclaim(
        &self,
        entries: &[ExactReclaimEntryPlan],
    ) -> Result<FreshExactReclaimPlan, ExactReclaimRefreshError> {
        self.store.refresh_and_combine_exact_reclaim(entries)
    }

    /// Execute a fresh opaque exact-reclaim plan without notifying observers.
    ///
    /// The plan is consumed. Call [`EvictionNotification::notify`] after the
    /// related source action commits.
    pub fn allocate_blocks_with_fresh_exact_reclaim_silent(
        &self,
        count: usize,
        plan: FreshExactReclaimPlan,
    ) -> Result<(Vec<MutableBlock<T>>, EvictionNotification), ExactReclaimExecuteError> {
        let FreshExactReclaimPlan {
            manager_id,
            expected_reset_slots,
            victims_leaf_to_root,
        } = plan;
        if manager_id != self.id() {
            return Err(ExactReclaimExecuteError::WrongManager);
        }

        let (blocks, evicted) = self
            .store
            .allocate_exact_reclaim(count, expected_reset_slots, &victims_leaf_to_root)
            .map_err(ExactReclaimExecuteError::from)?;
        let notification = self.eviction_notifier.deferred_notification(evicted);
        Ok((blocks, notification))
    }

    /// Execute a fresh opaque exact-reclaim plan and notify observers.
    pub fn allocate_blocks_with_fresh_exact_reclaim(
        &self,
        count: usize,
        plan: FreshExactReclaimPlan,
    ) -> Result<Vec<MutableBlock<T>>, ExactReclaimExecuteError> {
        let (blocks, notification) =
            self.allocate_blocks_with_fresh_exact_reclaim_silent(count, plan)?;
        notification.notify();
        Ok(blocks)
    }

    /// Allocate `count` mutable blocks with only caller-authorized inactive
    /// reclaim. Bind an [`InactiveCandidate`] with
    /// [`InactiveCandidate::exact_victim`] before this call. The request first
    /// uses reset slots, then consumes exactly the supplied inactive victims.
    /// A rejected request does not alter pool state.
    #[cfg(test)]
    pub(crate) fn allocate_blocks_with_exact_inactive(
        &self,
        count: usize,
        victims: &[ExactInactiveVictim],
    ) -> Result<Vec<MutableBlock<T>>, ExactAllocationError> {
        let (blocks, evicted) = self.store.allocate_exact_inactive(count, victims)?;
        self.notify_evictions(&evicted);
        Ok(blocks)
    }

    /// Reclaim one complete caller-authorized inactive plan and allocate
    /// `count` mutable destination blocks in the same store transaction.
    ///
    /// `expected_reset_slots` binds the pressure decision to the reset-pool
    /// capacity observed before this call. The plan uses leaf-to-root order.
    /// It can contain more slots than `count`. The transaction evicts every
    /// listed block, leaves surplus slots in Reset, and rejects any changed
    /// identity, capacity snapshot, or backend-invalid removal order without
    /// changing pool state.
    #[cfg(test)]
    pub(crate) fn allocate_blocks_with_exact_reclaim(
        &self,
        count: usize,
        expected_reset_slots: usize,
        victims: &[ExactInactiveVictim],
    ) -> Result<Vec<MutableBlock<T>>, ExactAllocationError> {
        let (blocks, notification) =
            self.allocate_blocks_with_exact_reclaim_silent(count, expected_reset_slots, victims)?;
        notification.notify();
        Ok(blocks)
    }

    /// Reclaim one complete inactive plan without calling eviction observers.
    ///
    /// The returned [`EvictionNotification`] owns the observer callback. The
    /// transaction finishes its physical pool mutation and destination
    /// allocation before this method returns. Call
    /// [`EvictionNotification::notify`] after every related source action
    /// commits.
    #[cfg(test)]
    pub(crate) fn allocate_blocks_with_exact_reclaim_silent(
        &self,
        count: usize,
        expected_reset_slots: usize,
        victims: &[ExactInactiveVictim],
    ) -> Result<(Vec<MutableBlock<T>>, EvictionNotification), ExactAllocationError> {
        let (blocks, evicted) =
            self.store
                .allocate_exact_reclaim(count, expected_reset_slots, victims)?;
        let notification = self.eviction_notifier.deferred_notification(evicted);
        Ok((blocks, notification))
    }

    /// Move every inactive block to the reset pool and drop its hash. Live blocks are not touched.
    /// Returns the number of blocks drained.
    pub fn drain_inactive_pool(&self) -> usize {
        let (blocks, evicted) = self.store.drain_inactive_to_mutable();
        let drained = evicted.len();
        self.notify_evictions(&evicted);
        drop(blocks);
        drained
    }

    /// Drain the inactive pool, returning all blocks to the reset pool.
    pub fn reset_inactive_pool(&self) -> Result<(), BlockManagerResetError> {
        self.drain_inactive_pool();
        let reset_count = self.store.reset_len();
        if reset_count != self.total_blocks() {
            return Err(BlockManagerResetError::BlockCountMismatch {
                expected: self.total_blocks(),
                actual: reset_count,
            });
        }

        Ok(())
    }

    /// Release cached slots above the highest live slot and requested minimum.
    ///
    /// Each selected inactive block is retired with the inactive descendants
    /// linked to it through registered blocks. A reset stops that link.
    /// The returned bound is a snapshot. Capacity changes still validate live slots.
    pub fn release_inactive_tail(&self, min_capacity: usize) -> usize {
        let (blocks, evicted) = self.store.inactive_tail_to_mutable(min_capacity);
        self.notify_evictions(&evicted);
        drop(blocks);
        self.occupied_high_water().max(min_capacity)
    }

    fn notify_evictions(&self, hashes: &[SequenceHash]) {
        self.eviction_notifier.notify(hashes);
    }

    /// Register a batch of completed blocks.
    ///
    /// Panics if a block belongs to another manager. Use
    /// [`try_register_blocks`](Self::try_register_blocks) when the caller can
    /// receive blocks from an external source.
    pub fn register_blocks(&self, blocks: Vec<CompleteBlock<T>>) -> Vec<ImmutableBlock<T>> {
        self.try_register_blocks(blocks).unwrap_or_else(|error| {
            panic!(
                "BlockManager::register_blocks received {} blocks from another manager",
                error.block_count()
            )
        })
    }

    /// Release a batch of immutable blocks under a *single* store-mutex
    /// acquisition — the batched inverse of [`register_blocks`](Self::register_blocks).
    ///
    /// Dropping N `ImmutableBlock`s one-at-a-time takes the store lock N
    /// times (once per `Drop` → `release_primary`); routing them through
    /// here takes it once. `reset_on_release`, when `Some(v)`, overrides
    /// every released block's per-slot reset flag *inside that same
    /// critical section* — `Some(true)` sends them straight to `Reset`
    /// (an eviction teardown), `Some(false)` forces the inactive pool,
    /// `None` leaves each slot's existing override (or the store-wide
    /// default) untouched (an ordinary finish). This replaces a separate
    /// per-block `ImmutableBlock::set_evict_on_reset` traversal that would
    /// otherwise take the lock once more per block.
    pub fn release_blocks(&self, blocks: Vec<ImmutableBlock<T>>, reset_on_release: Option<bool>) {
        self.store
            .release_blocks(blocks, ReleaseOpts { reset_on_release });
    }

    /// Releases all guards of one request: the immutable blocks through
    /// [`release_blocks`](Self::release_blocks) in bounded chunks, then the
    /// staged and mutable blocks.
    pub fn release_request_blocks(
        &self,
        blocks: crate::integrations::RequestBlocks<T>,
        reset_on_release: Option<bool>,
    ) {
        let crate::integrations::RequestBlocks {
            immutable,
            complete,
            mutable,
        } = blocks;
        let mut immutable = immutable.into_iter();
        loop {
            let chunk = immutable
                .by_ref()
                .take(RELEASE_CHUNK_BLOCKS)
                .collect::<Vec<_>>();
            if chunk.is_empty() {
                break;
            }
            self.release_blocks(chunk, reset_on_release);
        }
        drop(complete);
        drop(mutable);
    }

    /// Mark the single-owner inactive lineage suffix ending at the leaf
    /// `seq_hash` for evict-first (compaction poison). Membership-based: a
    /// no-op unless the leaf is currently resident-inactive, and only the
    /// valued lineage backend acts on it — every other backend ignores it.
    /// The walk stops at (without poisoning) the first shared branch point, so
    /// blocks a live sibling still needs are never demoted. Wired to a client
    /// compaction hint at the runtime layer (EV-PR4); mirrors the additive
    /// [`release_blocks`](Self::release_blocks) / `has_inactive` wrappers.
    pub fn poison_lineage(&self, seq_hash: SequenceHash) {
        self.store.poison_lineage(seq_hash);
    }

    /// Test-only: whether `seq_hash`'s resident inactive node is marked
    /// poisoned. Lets tests observe [`Self::poison_lineage`] reaching the
    /// valued backend end-to-end (EV-PR4).
    #[cfg(test)]
    pub(crate) fn test_is_poisoned(&self, seq_hash: SequenceHash) -> bool {
        self.store.test_is_poisoned(seq_hash)
    }

    /// Register a single completed block and return an immutable handle.
    ///
    /// Panics if the block belongs to another manager. Use
    /// [`try_register_blocks`](Self::try_register_blocks) for a recoverable
    /// foreign-store rejection.
    pub fn register_block(&self, block: CompleteBlock<T>) -> ImmutableBlock<T> {
        assert!(
            block.is_from_store(&self.store),
            "BlockManager::register_block received 1 block from another manager"
        );
        self.register_verified_block(block)
    }

    /// Register completed blocks after an all-or-nothing store-provenance
    /// preflight.
    ///
    /// If any block belongs to another manager, this method returns every
    /// input block unchanged. It does not register a hash, touch a metric, or
    /// change either store.
    ///
    /// A successful call gives the same result as [`register_block`] for each
    /// block in input order: output `i` is the registration of input `i`, a
    /// hash repeated in the batch sees the earlier entry, and each new
    /// canonical hash publishes one `Create` event. The store lock is taken
    /// once for each chunk of at most [`REGISTER_CHUNK_BLOCKS`] blocks.
    ///
    /// [`register_block`]: Self::register_block
    pub fn try_register_blocks(
        &self,
        blocks: Vec<CompleteBlock<T>>,
    ) -> Result<Vec<ImmutableBlock<T>>, BlockRegistrationError<T>> {
        if blocks.iter().any(|block| !block.is_from_store(&self.store)) {
            return Err(BlockRegistrationError::foreign_store(blocks));
        }
        Ok(self.register_verified_blocks(blocks))
    }

    /// Registers like [`try_register_blocks`](Self::try_register_blocks), but
    /// a `Reject` duplicate keeps its slot.
    ///
    /// Output `i` is the registration of input `i`. With `Reject`, an input
    /// whose hash already has a primary gives
    /// [`RegisteredBlock::Duplicate`]: the existing primary and the input
    /// block, which still owns its slot. The caller drops the input block
    /// when no reader of that slot remains. With `Allow`, every output is
    /// [`RegisteredBlock::Fresh`].
    pub fn register_blocks_deferred(
        &self,
        blocks: Vec<CompleteBlock<T>>,
    ) -> Result<Vec<RegisteredBlock<T>>, BlockRegistrationError<T>> {
        if blocks.iter().any(|block| !block.is_from_store(&self.store)) {
            return Err(BlockRegistrationError::foreign_store(blocks));
        }
        let mut registered = Vec::with_capacity(blocks.len());
        Self::for_each_chunk(blocks, |chunk| {
            let (inners, rejected) = self.register_verified_chunk(chunk);
            let mut rejected = rejected.into_iter().peekable();
            for (index, inner) in inners.into_iter().enumerate() {
                let block = ImmutableBlock::from_inner(inner);
                match rejected.next_if(|(rejected_index, _)| *rejected_index == index) {
                    Some((_, original)) => registered.push(RegisteredBlock::Duplicate {
                        canonical: block,
                        original,
                    }),
                    None => registered.push(RegisteredBlock::Fresh(block)),
                }
            }
        });
        Ok(registered)
    }

    fn register_verified_blocks(&self, blocks: Vec<CompleteBlock<T>>) -> Vec<ImmutableBlock<T>> {
        let mut registered = Vec::with_capacity(blocks.len());
        Self::for_each_chunk(blocks, |chunk| {
            let (inners, rejected) = self.register_verified_chunk(chunk);
            drop(rejected);
            registered.extend(inners.into_iter().map(ImmutableBlock::from_inner));
        });
        registered
    }

    fn for_each_chunk(blocks: Vec<CompleteBlock<T>>, mut f: impl FnMut(Vec<CompleteBlock<T>>)) {
        if blocks.len() <= REGISTER_CHUNK_BLOCKS {
            f(blocks);
            return;
        }
        let mut blocks = blocks.into_iter();
        loop {
            let chunk: Vec<_> = blocks.by_ref().take(REGISTER_CHUNK_BLOCKS).collect();
            if chunk.is_empty() {
                return;
            }
            f(chunk);
        }
    }

    fn register_verified_chunk(
        &self,
        blocks: Vec<CompleteBlock<T>>,
    ) -> crate::pools::store::RegisteredChunk<T> {
        if blocks.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let handles: Vec<_> = blocks
            .iter()
            .map(|block| {
                self.metrics.inc_registrations();
                self.block_registry
                    .register_sequence_hash(block.sequence_hash())
            })
            .collect();
        self.store
            .register_blocks(blocks, handles, self.duplication_policy)
    }

    fn register_verified_block(&self, block: CompleteBlock<T>) -> ImmutableBlock<T> {
        self.metrics.inc_registrations();
        let handle = self
            .block_registry
            .register_sequence_hash(block.sequence_hash());
        let inner = handle.register_block(block, self.duplication_policy, &self.store);
        ImmutableBlock::from_inner(inner)
    }

    /// Return whether any supplied hash is physically registered in this
    /// manager.
    ///
    /// The result includes active, inactive, and pressure-held residency.
    /// It does not prove request availability. In particular, a held hash
    /// returns `true` here but is unavailable from [`match_blocks`](Self::match_blocks)
    /// and [`scan_matches`](Self::scan_matches).
    ///
    /// This read takes the store mutex once. It does not resurrect a cached
    /// block, touch frequency tracking, reorder inactive candidates, or expose
    /// physical block identities.
    pub fn has_any_registered_hashes(&self, hashes: &[SequenceHash]) -> bool {
        self.store.has_any_registered_hashes(hashes)
    }

    /// Linear prefix match that counts every hit as a local use.
    ///
    /// [`match_prefix`](Self::match_prefix) with `touch = true`. This is
    /// the reuse path: a matched prefix is about to feed a local request,
    /// so the frequency tracker must see it.
    pub fn match_blocks(&self, seq_hash: &[SequenceHash]) -> Vec<ImmutableBlock<T>> {
        self.match_prefix(seq_hash, true)
    }

    /// Pin a complete inactive set, without an access-frequency update.
    ///
    /// Each returned block already survived its last owner's release. Active
    /// and pressure-held blocks prevent the complete match. A miss or repeated
    /// hash leaves inactive tenure and eviction order intact. This excludes
    /// temporary registrations and registrations whose owner can still roll back.
    pub fn match_inactive_blocks(&self, hashes: &[SequenceHash]) -> Vec<ImmutableBlock<T>> {
        self.store
            .match_inactive_primaries(hashes)
            .into_iter()
            .map(|(_, inner)| ImmutableBlock::from_inner(inner))
            .collect()
    }

    /// Linear prefix match: walks `seq_hash` left-to-right, stopping on
    /// the first hash that hits neither the active nor the inactive pool.
    ///
    /// The whole active-or-inactive prefix is resolved under a **single**
    /// store-mutex acquisition via [`BlockStore::match_prefix_locked_batch`]
    /// — no per-hash registry radix-tree lookup, no per-hash store lock.
    ///
    /// `touch` selects the retention policy. With `true` the frequency
    /// tracker sees every returned block exactly once (including inactive
    /// resurrections), batched *after* the store lock is released. With
    /// `false` the prefix is read without any retention effect, which is
    /// what a search on behalf of a remote peer needs: a block another
    /// node wants must not outrank a block this node still reads.
    pub fn match_prefix(&self, seq_hash: &[SequenceHash], touch: bool) -> Vec<ImmutableBlock<T>> {
        self.metrics
            .inc_match_hashes_requested(seq_hash.len() as u64);

        if seq_hash.is_empty() {
            self.metrics.inc_match_blocks_returned(0);
            return Vec::new();
        }

        // ONE store-lock acquisition for the whole active+inactive prefix.
        let inners = self.store.match_prefix_locked_batch(seq_hash);

        if touch && self.block_registry.has_frequency_tracking() {
            for inner in &inners {
                self.block_registry.touch(inner.sequence_hash());
            }
        }

        let matched: Vec<ImmutableBlock<T>> =
            inners.into_iter().map(ImmutableBlock::from_inner).collect();

        self.metrics.inc_match_blocks_returned(matched.len() as u64);
        tracing::debug!(
            num_hashes = seq_hash.len(),
            total_matched = matched.len(),
            "match_prefix result"
        );
        tracing::trace!(matched = ?matched, "matched blocks");
        matched
    }

    /// Scatter-gather scan: finds all blocks matching any hash, without
    /// stopping on misses.
    pub fn scan_matches(
        &self,
        seq_hashes: &[SequenceHash],
        touch: bool,
    ) -> HashMap<SequenceHash, ImmutableBlock<T>> {
        self.metrics
            .inc_scan_hashes_requested(seq_hashes.len() as u64);

        let mut result = HashMap::new();

        let active_found = self.scan_active_matches(seq_hashes, touch);
        for (hash, inner) in active_found {
            result.insert(hash, ImmutableBlock::from_inner(inner));
        }

        let remaining: Vec<SequenceHash> = seq_hashes
            .iter()
            .filter(|h| !result.contains_key(h))
            .copied()
            .collect();

        if !remaining.is_empty() {
            let inactive_found = self.store.scan_inactive_primaries(&remaining, touch);
            for (hash, inner) in inactive_found {
                result.insert(hash, ImmutableBlock::from_inner(inner));
            }
        }

        self.metrics.inc_scan_blocks_returned(result.len() as u64);

        result
    }

    /// Scan-style active lookup by sequence hash via the registry's
    /// stored Weak references — does not stop on miss.
    fn scan_active_matches(
        &self,
        hashes: &[SequenceHash],
        touch: bool,
    ) -> Vec<(SequenceHash, Arc<crate::blocks::ImmutableBlockInner<T>>)> {
        hashes
            .iter()
            .filter_map(|hash| {
                self.block_registry
                    .match_sequence_hash(*hash, touch)
                    .and_then(|handle| {
                        handle
                            .try_get_inner::<T>(&self.store, touch)
                            .map(|inner| (*hash, inner))
                    })
            })
            .collect()
    }

    /// Read-only snapshot of up to `max` inactive blocks that this pool's
    /// eviction policy ranks worst-first (poisoned leaves, then lowest-value
    /// or oldest). Non-destructive — it does not resurrect a block, touch its
    /// frequency, reorder the policy, or re-seed its sampling RNG.
    ///
    /// # What the order does and does not promise
    ///
    /// It ranks the blocks that are eviction candidates *right now*, which is
    /// not the same as replaying the pool's next `max` evictions:
    ///
    /// * on the lineage backend only leaves are candidates, and draining one
    ///   re-leafs its parent — a block this snapshot could not have listed,
    ///   because it was structurally unevictable when the peek ran. Where the
    ///   parent lands is policy-dependent: the total-order policies re-admit
    ///   it at its own older tick, *ahead* of candidates listed behind it,
    ///   while the valued policy restamps its recency so it re-enters as the
    ///   freshest leaf and sinks to the *back*. Either way the real drain
    ///   sequence diverges past the head. Interior nodes are absent here
    ///   entirely; reach them with [`inactive_advice`](Self::inactive_advice).
    /// * the head itself is exact for the total-order leaf policies (`Tick`,
    ///   `Fifo`), and for the poison prefix under the valued policy. Under the
    ///   valued policy with no poison it is a best-effort minimum, because real
    ///   eviction samples rather than scanning — see
    ///   [`InactiveFeatures::evict_rank`].
    ///
    /// A result shorter than `max` therefore does not mean the pool holds no
    /// further blocks: the valued policy scores only a bounded window of its
    /// leaf set per call (currently 4096 leaves, beyond any poison prefix,
    /// which is not subject to the window), and blocks that are structurally
    /// unevictable are never listed at all. Use
    /// [`inactive_len`](Self::inactive_len) for pool depth.
    ///
    /// Advisory only: entries are stale the instant the store lock drops, so a
    /// consumer must re-acquire authority over any block it acts on through
    /// the ordinary match / pin / hold path, and treat a candidate that went
    /// active or was evicted in between as *skipped*, not as an error.
    ///
    /// Empty on backends that expose no eviction order (`HashMap`, `Lru`,
    /// `MultiLru`); a consumer must degrade rather than depend on the signal.
    /// Intended for an out-of-band pressure pass — never the allocation path.
    pub fn inactive_candidates(&self, max: usize) -> Vec<InactiveCandidate> {
        self.store.inactive_candidates(max)
    }

    /// Atomically claim the exact inactive leaf and every real ancestor.
    ///
    /// The hold is available only when the inactive backend can prove a
    /// complete lineage. A stale candidate, an active block, a non-leaf, or
    /// a missing ancestor returns `None` without a partial state change.
    pub fn try_hold_inactive_lineage(
        &self,
        candidate: InactiveCandidate,
    ) -> Option<InactiveLineageHold<T>> {
        self.store
            .try_hold_inactive_lineage(candidate)
            .map(|store_hold| {
                InactiveLineageHold::new(self.id(), store_hold, self.eviction_notifier.clone())
            })
    }

    /// Name the current complete inactive lineage for a later exact hold or pin.
    ///
    /// This read-only preflight stores the manager identity, candidate tenure,
    /// and complete root-to-leaf source set. A later hold or pin must still
    /// find that exact set under the store lock.
    pub fn preflight_inactive_lineage(
        &self,
        candidate: InactiveCandidate,
    ) -> Option<InactiveLineagePreflight<T>> {
        self.store
            .preflight_inactive_lineage(candidate)
            .map(|source_blocks| InactiveLineagePreflight::new(self.id(), candidate, source_blocks))
    }

    /// Name the current complete inactive lineage from its logical leaf hash.
    ///
    /// This point preflight does not depend on a bounded candidate snapshot.
    /// The returned proof keeps the pool slot and mutable tenure private.
    pub fn preflight_inactive_lineage_by_hash(
        &self,
        seq_hash: SequenceHash,
    ) -> Option<InactiveLineagePreflight<T>> {
        self.store
            .preflight_inactive_lineage_by_hash(seq_hash)
            .map(|(candidate, source_blocks)| {
                InactiveLineagePreflight::new(self.id(), candidate, source_blocks)
            })
    }

    /// Atomically claim a preflighted inactive lineage.
    ///
    /// The descriptor is single use. A different manager, a stale candidate,
    /// or any changed source lineage returns `None` before the pool changes.
    pub fn try_hold_prepared_inactive_lineage(
        &self,
        prepared: InactiveLineagePreflight<T>,
    ) -> Option<InactiveLineageHold<T>> {
        if !prepared.matches_manager(self.id()) {
            return None;
        }
        let (candidate, source_blocks) = prepared.into_parts();
        self.store
            .try_hold_prepared_inactive_lineage(candidate, &source_blocks)
            .map(|store_hold| {
                InactiveLineageHold::new(self.id(), store_hold, self.eviction_notifier.clone())
            })
    }

    /// Pin selected blocks of a prepared inactive lineage in selection order.
    ///
    /// One store lock covers validation and promotion. Validation checks the
    /// manager, the leaf's inactive tenure, and the ordered source hashes and
    /// slots. An ancestor can return to the same slot with the same hash in a
    /// new inactive tenure. The proof still matches if the other checks pass.
    ///
    /// Returns `None` without changing the pool if those checks fail, the prepared
    /// leaf now has a registered child, a source is missing or held, or a selected
    /// hash is repeated or outside the lineage.
    /// An empty selection still validates the proof and returns an empty vector.
    ///
    /// The call promotes only selected blocks and records no touch. It leaves
    /// unselected ancestors in their current inactive tenure during the call.
    /// The returned pins protect only the selected blocks. Tick and Valued keep
    /// an exposed ancestor's age. FIFO appends it to the leaf queue.
    pub fn pin_prepared_inactive_lineage(
        &self,
        prepared: &InactiveLineagePreflight<T>,
        selected: &[SequenceHash],
    ) -> Option<Vec<ImmutableBlock<T>>> {
        self.store.pin_prepared_inactive_lineage(
            prepared.manager_id(),
            prepared.candidate(),
            prepared.source_blocks(),
            selected,
        )
    }

    /// Membership-based point advice, positionally aligned with `hashes`.
    /// `None` = that hash is not currently resident-inactive in this pool
    /// (it is active, absent, or the backend tracks no features). Resolved
    /// under a single store-lock acquisition, with the same read-only
    /// guarantees as [`inactive_candidates`](Self::inactive_candidates).
    ///
    /// Unlike a peek, this reaches *interior* lineage nodes too (reported with
    /// `is_leaf: false`), so a consumer can ask about a block it already knows
    /// about rather than only about eviction candidates.
    pub fn inactive_advice(&self, hashes: &[SequenceHash]) -> Vec<Option<InactiveFeatures>> {
        self.store.inactive_advice(hashes)
    }

    /// Depth of the inactive (cached) pool: every registered block held there,
    /// reclaimable by eviction but not necessarily a candidate today.
    ///
    /// This is **not** the count of blocks the pool could free right now. On
    /// the lineage backend an interior node is structurally protected by its
    /// descendants, so it is counted here yet never offered by
    /// [`inactive_candidates`](Self::inactive_candidates) — a 3-block
    /// single-owner chain reports `3` with exactly one candidate. Freeing an
    /// interior node takes draining the leaves below it first. Size
    /// immediately free-able supply from the candidate list, not from this.
    ///
    /// Cheap: one store-lock acquisition. Named for the pool it reports, not
    /// for this type's `*_blocks` getters — it is the pressure-pass companion
    /// of [`reset_len`](Self::reset_len).
    pub fn inactive_len(&self) -> usize {
        self.store.inactive_len()
    }

    /// Number of blocks in Reset state, including slots fenced from allocation.
    pub fn reset_len(&self) -> usize {
        self.store.reset_len()
    }

    /// Number of blocks available within the published capacity.
    pub fn total_blocks(&self) -> usize {
        self.store.total_blocks()
    }

    /// Maximum capacity from construction. Block IDs index physical pool units.
    pub fn maximum_blocks(&self) -> usize {
        self.maximum_blocks
    }

    /// One past the highest occupied block, including cached blocks and transfer pins.
    pub fn occupied_high_water(&self) -> usize {
        self.store.occupied_high_water()
    }

    /// Count all non-reset blocks, including inactive cached blocks.
    pub fn occupied_blocks(&self) -> usize {
        self.store.occupied_blocks()
    }

    /// Check capacity without mutation. Publication must repeat this check.
    pub fn validate_capacity(&self, capacity: usize) -> Result<(), String> {
        self.store.validate_capacity(capacity)
    }

    /// Publish capacity atomically. The caller must map storage before growth.
    /// Shrink rejects every occupied tail block, including inactive cached blocks.
    pub fn set_capacity(&self, capacity: usize) -> Result<(), String> {
        self.store.set_capacity(capacity)
    }

    /// Set the optional physical allocation ceiling.
    pub fn set_allocation_ceiling(&self, fence: Option<usize>) -> Result<(), String> {
        self.store.set_allocation_ceiling(fence)
    }

    /// Effective physical allocation ceiling, clamped to current capacity.
    pub fn allocation_ceiling(&self) -> usize {
        self.store.allocation_ceiling()
    }

    /// Reserve an allocation-eligible reset slot while copying an inactive
    /// block's physical contents out of band.
    pub fn prepare_rebind(&self, src: BlockId) -> Result<RebindPlan<T>, RebindPrepareError> {
        self.store.prepare_rebind(src)
    }

    /// Reserve a reset destination for a currently-held primary or duplicate.
    ///
    /// Copy the source data to [`RebindPlan::dst`] before committing the plan
    /// with [`RebindPlan::commit_live`].
    pub fn prepare_live_rebind(
        &self,
        block: &ImmutableBlock<T>,
    ) -> Result<RebindPlan<T>, RebindPrepareError> {
        self.store.prepare_live_rebind(block)
    }

    /// Strong guards for every live primary or duplicate block at or above
    /// `first`, in block-id order. Use it to plan live rebinds for a shrink.
    pub fn live_blocks_from(&self, first: BlockId) -> Vec<ImmutableBlock<T>> {
        self.store.live_blocks_from(first)
    }

    /// Blocks available for allocation (eligible reset + inactive pools).
    ///
    /// Reads both pool sizes under a single store-lock acquisition so the
    /// returned value is a coherent snapshot, never an over- or under-count
    /// produced by a concurrent reset↔inactive transition.
    pub fn available_blocks(&self) -> usize {
        self.store.available_len()
    }

    /// Tokens per block (constant after construction).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Current duplication policy.
    pub fn duplication_policy(&self) -> &BlockDuplicationPolicy {
        &self.duplication_policy
    }

    /// Reference to the shared block registry.
    pub fn block_registry(&self) -> &BlockRegistry {
        &self.block_registry
    }

    /// Construction policy selected for this manager's inactive pool.
    pub const fn inactive_backend(&self) -> &InactiveBackendConfig {
        &self.inactive_backend
    }

    /// Observe future inactive-pool evictions while the caller retains `observer`.
    pub fn observe_evictions(&self, observer: &Arc<dyn BlockEvictionObserver>) {
        self.eviction_notifier.observe(observer);
    }

    /// Reference to the block pool metrics.
    pub fn metrics(&self) -> &Arc<BlockPoolMetrics> {
        &self.metrics
    }

    /// Test-only accessor for the underlying [`BlockStore`]. Used to
    /// reach test hooks like `BlockStore::pause_release_primary` from
    /// race-window tests.
    #[cfg(test)]
    pub(crate) fn store_for_test(&self) -> &Arc<BlockStore<T>> {
        &self.store
    }
}
