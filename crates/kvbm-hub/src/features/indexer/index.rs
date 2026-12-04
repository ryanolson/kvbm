// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Manifest-scoped wrapper over Dynamo's [`PositionalCarrierIndex`].
//!
//! Each manifest has a grow-only capacity measured in positions
//! (`max_seq_len / block_size`). Block/carrier kind binding and poisoning live
//! here; Dynamo's index owns PLH storage and holder operations.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use dashmap::DashMap;
use dynamo_kv_router::carrier_feed::{
    CARRIER_FEED_VERSION, CarrierFeedFrame, CarrierFeedOp, CarrierFeedSnapshot, FeedKind,
    HolderSnapshot, ManifestSnapshot,
};
use dynamo_kv_router::indexer::positional_carrier::PositionalCarrierIndex;
use kvbm_logical::SequenceHash;
use kvbm_logical::events::{CreateKind, KvCacheEvents, KvbmCacheEvents};
use kvbm_protocols::cache_manifest::{CacheManifest, CacheManifestId, ResourceRole};
use parking_lot::{Mutex, RwLock};
use tokio::sync::mpsc::UnboundedSender;
use uuid::Uuid;

use super::protocol::{ByPositionResponse, IndexEntry, InstanceBinding};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyOutcome {
    Applied,
    Unbound,
    KindMismatch,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum BindError {
    #[error("carrier registration requires a BoundaryCapsule resource")]
    CarrierWithoutBoundaryCapsule,
    #[error("manifest {manifest} is already indexed as {existing:?}, not {requested:?}")]
    KindConflict {
        manifest: CacheManifestId,
        existing: CreateKind,
        requested: CreateKind,
    },
    #[error("id {holder} already publishes the events of instance {owner}")]
    HeldByAnotherInstance { holder: u128, owner: u128 },
    #[error("lane holder {holder} is the id of its own instance")]
    LaneHolderIsInstance { holder: u128 },
    #[error("lane holder {holder} appears more than one time")]
    DuplicateLaneHolder { holder: u128 },
}

#[derive(Clone, Copy)]
struct IndexerBinding {
    manifest: CacheManifestId,
    kind: CreateKind,
    poisoned: bool,
    /// The registered instance whose events this holder publishes. A
    /// registered instance is its own owner, and each of its lane holders
    /// names it.
    owner: u128,
}

struct ManifestIndex {
    kind: CreateKind,
    index: PositionalCarrierIndex<u128>,
}

struct CarrierFeedSequencer {
    epoch: u64,
    seq: u64,
    sink: OnceLock<UnboundedSender<CarrierFeedFrame>>,
}

impl CarrierFeedSequencer {
    fn new() -> Self {
        Self {
            epoch: Uuid::new_v4().as_u64_pair().0,
            seq: 0,
            sink: OnceLock::new(),
        }
    }

    fn publish(
        &mut self,
        manifest: CacheManifestId,
        index: &ManifestIndex,
        holder: u128,
        op: CarrierFeedOp,
    ) {
        self.seq = self
            .seq
            .checked_add(1)
            .expect("carrier feed sequence overflow");
        let frame = CarrierFeedFrame {
            version: CARRIER_FEED_VERSION,
            epoch: self.epoch,
            seq: self.seq,
            manifest: *manifest.as_bytes(),
            kind: feed_kind(index.kind),
            max_positions: index.index.max_positions(),
            holder,
            op,
        };
        if let Some(sink) = self.sink.get()
            && let Err(error) = sink.send(frame)
        {
            tracing::warn!(%error, "carrier feed publisher is no longer connected");
        }
    }
}

/// Manifest-scoped carrier indexes and the registered instance bindings.
pub struct ManifestIndexes {
    block_size: usize,
    initial_max_seq_len: usize,
    bindings: RwLock<HashMap<u128, IndexerBinding>>,
    indexes: DashMap<CacheManifestId, Arc<ManifestIndex>>,
    feed: Mutex<CarrierFeedSequencer>,
}

impl ManifestIndexes {
    pub fn new(initial_max_seq_len: usize, block_size: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(block_size > 0, "block_size must be > 0");
        anyhow::ensure!(
            initial_max_seq_len.is_multiple_of(block_size),
            "max_seq_len ({initial_max_seq_len}) must be evenly divisible by block_size ({block_size})"
        );
        Ok(Self {
            block_size,
            initial_max_seq_len,
            bindings: RwLock::new(HashMap::new()),
            indexes: DashMap::new(),
            feed: Mutex::new(CarrierFeedSequencer::new()),
        })
    }

    pub(crate) fn set_feed_sink(
        &self,
        sink: UnboundedSender<CarrierFeedFrame>,
    ) -> Result<(), UnboundedSender<CarrierFeedFrame>> {
        self.feed.lock().sink.set(sink)
    }

    /// The checks of [`Self::bind`], with no change to any binding.
    pub fn check_bind(
        &self,
        instance: u128,
        lane_holders: &[u128],
        manifest: &CacheManifest,
        kind: CreateKind,
    ) -> Result<(), BindError> {
        self.check_bind_in(
            &self.bindings.read(),
            instance,
            lane_holders,
            manifest,
            kind,
        )
    }

    /// A carrier manifest has a boundary capsule, and a manifest keeps one
    /// kind. The instance is not a lane holder of another instance. A lane
    /// holder is not the instance, appears one time, and is not a holder of
    /// another instance.
    fn check_bind_in(
        &self,
        bindings: &HashMap<u128, IndexerBinding>,
        instance: u128,
        lane_holders: &[u128],
        manifest: &CacheManifest,
        kind: CreateKind,
    ) -> Result<(), BindError> {
        if kind == CreateKind::Carrier
            && !manifest
                .resources()
                .iter()
                .any(|resource| resource.role() == ResourceRole::BoundaryCapsule)
        {
            return Err(BindError::CarrierWithoutBoundaryCapsule);
        }
        let manifest_id = manifest.id();
        if let Some(index) = self.indexes.get(&manifest_id)
            && index.kind != kind
        {
            return Err(BindError::KindConflict {
                manifest: manifest_id,
                existing: index.kind,
                requested: kind,
            });
        }
        let check_free = |holder: u128| match bindings.get(&holder) {
            Some(binding) if binding.owner != instance => Err(BindError::HeldByAnotherInstance {
                holder,
                owner: binding.owner,
            }),
            _ => Ok(()),
        };
        check_free(instance)?;
        for (position, &holder) in lane_holders.iter().enumerate() {
            if holder == instance {
                return Err(BindError::LaneHolderIsInstance { holder });
            }
            if lane_holders[..position].contains(&holder) {
                return Err(BindError::DuplicateLaneHolder { holder });
            }
            check_free(holder)?;
        }
        Ok(())
    }

    /// Bind `instance` and its lane holders to `manifest`.
    ///
    /// An instance with more than one execution lane can publish the events
    /// of each lane under a holder of its own, so a router reads the depth of
    /// each lane. A lane holder lives and dies with its instance: a new bind
    /// replaces the lane holders of the instance, and [`Self::unbind`] and
    /// [`Self::clear_instance`] apply to each of them.
    pub fn bind(
        &self,
        instance: u128,
        lane_holders: &[u128],
        manifest: &CacheManifest,
        kind: CreateKind,
        max_seq_len: Option<usize>,
    ) -> Result<(), BindError> {
        let manifest_id = manifest.id();
        let mut bindings = self.bindings.write();
        self.check_bind_in(&bindings, instance, lane_holders, manifest, kind)?;

        // The lane holders of an instance share its manifest.
        let previous = Self::manifest_of(&bindings, instance);
        if let Some(previous) = previous {
            for holder in Self::holders_of(&bindings, instance) {
                let stays = holder == instance || lane_holders.contains(&holder);
                if !stays || previous != manifest_id {
                    self.mutate_index(previous, holder, CarrierFeedOp::RemoveHolder);
                }
                if !stays {
                    bindings.remove(&holder);
                }
            }
        }

        if !self.indexes.contains_key(&manifest_id) {
            let index =
                PositionalCarrierIndex::new((self.initial_max_seq_len / self.block_size) as u64);
            self.indexes
                .insert(manifest_id, Arc::new(ManifestIndex { kind, index }));
        }
        if let Some(max_seq_len) = max_seq_len
            && let Some(index) = self.indexes.get(&manifest_id)
        {
            index.index.grow_to((max_seq_len / self.block_size) as u64);
        }

        for &holder in std::iter::once(&instance).chain(lane_holders) {
            bindings.insert(
                holder,
                IndexerBinding {
                    manifest: manifest_id,
                    kind,
                    poisoned: false,
                    owner: instance,
                },
            );
        }
        if let Some(previous) = previous {
            self.drop_unbound_index(&bindings, previous);
        }
        Ok(())
    }

    /// Remove `instance` and its lane holders.
    pub fn unbind(&self, instance: u128) {
        let mut bindings = self.bindings.write();
        let Some(manifest) = Self::manifest_of(&bindings, instance) else {
            return;
        };
        for holder in Self::holders_of(&bindings, instance) {
            bindings.remove(&holder);
            self.mutate_index(manifest, holder, CarrierFeedOp::RemoveHolder);
        }
        self.drop_unbound_index(&bindings, manifest);
    }

    /// Drop the index entries of `instance` and its lane holders, and keep
    /// their bindings.
    pub fn clear_instance(&self, instance: u128) {
        let bindings = self.bindings.read();
        let Some(manifest) = Self::manifest_of(&bindings, instance) else {
            return;
        };
        for holder in Self::holders_of(&bindings, instance) {
            self.mutate_index(manifest, holder, CarrierFeedOp::RemoveHolder);
        }
    }

    /// The manifest of a registered `instance`, which its lane holders share.
    /// `None` when `instance` is not a registered instance.
    fn manifest_of(
        bindings: &HashMap<u128, IndexerBinding>,
        instance: u128,
    ) -> Option<CacheManifestId> {
        bindings
            .get(&instance)
            .filter(|binding| binding.owner == instance)
            .map(|binding| binding.manifest)
    }

    /// The holders that `instance` owns, itself first.
    fn holders_of(bindings: &HashMap<u128, IndexerBinding>, instance: u128) -> Vec<u128> {
        let mut holders = bindings
            .iter()
            .filter(|(_, binding)| binding.owner == instance)
            .map(|(&holder, _)| holder)
            .collect::<Vec<_>>();
        holders.sort_unstable_by_key(|&holder| (holder != instance, holder));
        holders
    }

    /// Remove the index of `manifest` when no binding names it.
    fn drop_unbound_index(
        &self,
        bindings: &HashMap<u128, IndexerBinding>,
        manifest: CacheManifestId,
    ) {
        if !bindings
            .values()
            .any(|binding| binding.manifest == manifest)
        {
            self.indexes.remove(&manifest);
        }
    }

    pub fn apply(&self, batch: KvbmCacheEvents) -> ApplyOutcome {
        let instance = batch.instance_id;
        let bindings = self.bindings.read();
        let Some(binding) = bindings.get(&instance).copied() else {
            return ApplyOutcome::Unbound;
        };
        if binding.poisoned {
            return ApplyOutcome::KindMismatch;
        }
        let requested_kind = match &batch.events {
            KvCacheEvents::Create(_) => Some(CreateKind::Block),
            KvCacheEvents::CarrierCreate(_) => Some(CreateKind::Carrier),
            KvCacheEvents::Snapshot { kind, .. } => Some(*kind),
            KvCacheEvents::Remove(_) | KvCacheEvents::Shutdown => None,
        };
        if requested_kind.is_some_and(|kind| kind != binding.kind) {
            drop(bindings);
            let mut bindings = self.bindings.write();
            let Some(current) = bindings.get_mut(&instance) else {
                return ApplyOutcome::Unbound;
            };
            if current.manifest != binding.manifest || current.kind != binding.kind {
                return ApplyOutcome::KindMismatch;
            }
            current.poisoned = true;
            self.mutate_index(binding.manifest, instance, CarrierFeedOp::RemoveHolder);
            tracing::error!(
                instance,
                manifest = %binding.manifest,
                expected = ?binding.kind,
                actual = ?requested_kind,
                "indexer create kind mismatch; binding poisoned"
            );
            return ApplyOutcome::KindMismatch;
        }

        if !self.indexes.contains_key(&binding.manifest) {
            return ApplyOutcome::Unbound;
        }
        match batch.events {
            KvCacheEvents::Create(hashes) | KvCacheEvents::CarrierCreate(hashes) => {
                self.mutate_index(binding.manifest, instance, CarrierFeedOp::Insert(hashes))
            }
            KvCacheEvents::Remove(hashes) => {
                self.mutate_index(binding.manifest, instance, CarrierFeedOp::Remove(hashes))
            }
            KvCacheEvents::Shutdown => {
                self.mutate_index(binding.manifest, instance, CarrierFeedOp::RemoveHolder)
            }
            KvCacheEvents::Snapshot { hashes, .. } => self.mutate_index(
                binding.manifest,
                instance,
                CarrierFeedOp::ReplaceHolder(hashes),
            ),
        }
        ApplyOutcome::Applied
    }

    fn mutate_index(&self, manifest: CacheManifestId, holder: u128, op: CarrierFeedOp) {
        let Some(index) = self.indexes.get(&manifest) else {
            return;
        };
        let mut feed = self.feed.lock();
        match &op {
            CarrierFeedOp::Insert(hashes) => index.index.insert(holder, hashes),
            CarrierFeedOp::Remove(hashes) => index.index.remove(holder, hashes),
            CarrierFeedOp::RemoveHolder => index.index.remove_holder(holder),
            CarrierFeedOp::ReplaceHolder(hashes) => index.index.replace_holder(holder, hashes),
        }
        feed.publish(manifest, index.value().as_ref(), holder, op);
    }

    pub fn feed_snapshot(&self) -> CarrierFeedSnapshot {
        let _bindings = self.bindings.read();
        let feed = self.feed.lock();
        let mut manifests = Vec::with_capacity(self.indexes.len());

        for entry in self.indexes.iter() {
            let manifest_id = *entry.key();
            let index = entry.value();
            let mut hashes_by_holder = BTreeMap::<u128, Vec<SequenceHash>>::new();
            for position in 0..index.index.max_positions() {
                for hit in index.index.entries_at(position) {
                    for holder in hit.holders {
                        hashes_by_holder.entry(holder).or_default().push(hit.hash);
                    }
                }
            }
            let holders = hashes_by_holder
                .into_iter()
                .map(|(holder, hashes)| HolderSnapshot { holder, hashes })
                .collect();
            manifests.push(ManifestSnapshot {
                manifest: *manifest_id.as_bytes(),
                kind: feed_kind(index.kind),
                max_positions: index.index.max_positions(),
                holders,
            });
        }
        manifests.sort_unstable_by_key(|manifest| manifest.manifest);
        CarrierFeedSnapshot {
            version: CARRIER_FEED_VERSION,
            epoch: feed.epoch,
            seq: feed.seq,
            manifests,
        }
    }

    /// Returns the deepest held hash and holders for an ascending-position query.
    ///
    /// `hashes` must be ordered by ascending `position()`, as produced by
    /// `positional_lineage_hashes`. Unsorted input may return a shallower result.
    ///
    /// Each holder is a registered instance: the hit of a lane holder names
    /// the instance that owns the lane, one time. A peer opens a session to an
    /// instance, not to a lane.
    pub fn query_holders(
        &self,
        manifest: CacheManifestId,
        hashes: &[SequenceHash],
    ) -> Option<(SequenceHash, Vec<u128>, CreateKind)> {
        let bindings = self.bindings.read();
        let index = self.indexes.get(&manifest)?;
        index
            .index
            .deepest(hashes)
            .map(|hit| (hit.hash, owners_of(&bindings, hit.holders), index.kind))
    }

    /// Kind of a manifest that has at least one binding or applied event; None if unknown.
    pub fn kind(&self, manifest: CacheManifestId) -> Option<CreateKind> {
        self.indexes.get(&manifest).map(|index| index.kind)
    }

    /// Each holder's deepest held hash. `hashes` must be ordered by ascending
    /// `position()`. Empty if the manifest is unknown. A lane holder reports
    /// the depth of its lane, apart from the other lanes of its instance.
    pub fn deepest_by_holder(
        &self,
        manifest: CacheManifestId,
        hashes: &[SequenceHash],
    ) -> Vec<(u128, SequenceHash)> {
        self.indexes
            .get(&manifest)
            .map(|index| index.index.deepest_by_holder(hashes))
            .unwrap_or_default()
    }

    /// Returns the deepest held entry for an ascending-position query.
    ///
    /// `hashes` must be ordered by ascending `position()`, as produced by
    /// `positional_lineage_hashes`. Unsorted input may return a shallower result.
    pub fn query(&self, manifest: CacheManifestId, hashes: &[SequenceHash]) -> Option<IndexEntry> {
        self.query_holders(manifest, hashes)
            .map(|(hash, holders, _)| entry_of_ids(hash, holders))
    }

    /// The entries at `position`. Like [`Self::query`], each entry names the
    /// instances that own its holders.
    pub fn by_position(&self, manifest: CacheManifestId, position: usize) -> ByPositionResponse {
        let bindings = self.bindings.read();
        let Some(index) = self.indexes.get(&manifest) else {
            return ByPositionResponse {
                position,
                entries: Vec::new(),
            };
        };
        let entries = index
            .index
            .entries_at(position as u64)
            .into_iter()
            .map(|hit| entry_of_ids(hit.hash, owners_of(&bindings, hit.holders)))
            .collect();
        ByPositionResponse { position, entries }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn max_seq_len(&self) -> usize {
        self.indexes
            .iter()
            .map(|index| index.index.max_positions() as usize * self.block_size)
            .max()
            .unwrap_or(self.initial_max_seq_len)
    }

    /// The binding of each registered instance, with its sorted lane
    /// holders, sorted by instance. The lane holders of an instance share its
    /// manifest and kind.
    pub(super) fn bindings(&self) -> Vec<InstanceBinding> {
        let mut instances = BTreeMap::<u128, (IndexerBinding, Vec<u128>)>::new();
        for (&holder, &binding) in self.bindings.read().iter() {
            let (_, lane_holders) = instances
                .entry(binding.owner)
                .or_insert((binding, Vec::new()));
            if holder != binding.owner {
                lane_holders.push(holder);
            }
        }
        instances
            .into_iter()
            .map(|(instance, (binding, mut lane_holders))| {
                lane_holders.sort_unstable();
                InstanceBinding {
                    instance: instance.to_string(),
                    manifest: binding.manifest.to_string(),
                    create_kind: binding.kind,
                    lane_holders: lane_holders.iter().map(u128::to_string).collect(),
                }
            })
            .collect()
    }
}

/// The sorted instances that own `holders`. A lane holder names its
/// instance, and the instance appears one time. The index holds only bound
/// holders, because an unbind removes the entries of each holder under the
/// write lock of the bindings.
fn owners_of(bindings: &HashMap<u128, IndexerBinding>, holders: Vec<u128>) -> Vec<u128> {
    holders
        .into_iter()
        .filter_map(|holder| bindings.get(&holder).map(|binding| binding.owner))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn feed_kind(kind: CreateKind) -> FeedKind {
    match kind {
        CreateKind::Block => FeedKind::Block,
        CreateKind::Carrier => FeedKind::Carrier,
    }
}

/// Builds a serializable [`IndexEntry`] from an already-sorted id list.
fn entry_of_ids(hash: SequenceHash, ids: Vec<u128>) -> IndexEntry {
    IndexEntry {
        hash: format!("{hash}"),
        hash_u128: hash.as_u128().to_string(),
        position: hash.position(),
        instances: ids.into_iter().map(|i| i.to_string()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_router::carrier_feed::{CarrierFeedFrame, CarrierFeedReplica, FeedApply};
    use dynamo_tokens::TokenBlockSequence;
    use kvbm_logical::KvbmSequenceHashProvider;
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    fn manifest(seed: u8, boundary_capsule: bool) -> CacheManifest {
        let resources = if boundary_capsule {
            vec![
                kvbm_protocols::cache_manifest::ResourceRequirement::new(
                    kvbm_common::LogicalResourceId(1),
                    ResourceRole::BoundaryCapsule,
                    4,
                )
                .unwrap(),
            ]
        } else {
            vec![
                kvbm_protocols::cache_manifest::ResourceRequirement::new(
                    kvbm_common::LogicalResourceId(1),
                    ResourceRole::PrefixHistory,
                    4,
                )
                .unwrap(),
            ]
        };
        CacheManifest::new(
            kvbm_protocols::cache_manifest::ModelIdentity::new(
                "test-architecture",
                "test-revision",
                [seed; 32],
            )
            .unwrap(),
            "test-cache-abi",
            resources,
            std::collections::BTreeMap::new(),
        )
        .unwrap()
    }

    /// Builds `n` PLHs at positions 0..n for a given salt by laying down
    /// `n * block_size` tokens.
    fn plhs(block_size: u32, n: usize, salt: u64) -> Vec<SequenceHash> {
        let tokens: Vec<u32> = (0..(block_size as usize * n) as u32).collect();
        let seq = TokenBlockSequence::from_slice(&tokens, block_size, Some(salt));
        seq.blocks()
            .iter()
            .map(|b| b.kvbm_sequence_hash())
            .collect()
    }

    fn create(hashes: Vec<SequenceHash>, instance: u128) -> KvbmCacheEvents {
        KvbmCacheEvents {
            events: KvCacheEvents::Create(hashes),
            instance_id: instance,
        }
    }

    fn feed_receiver(indexes: &ManifestIndexes) -> UnboundedReceiver<CarrierFeedFrame> {
        let (sender, receiver) = unbounded_channel();
        indexes.set_feed_sink(sender).unwrap();
        receiver
    }

    fn drain_feed(receiver: &mut UnboundedReceiver<CarrierFeedFrame>) -> Vec<CarrierFeedFrame> {
        let mut frames = Vec::new();
        while let Ok(frame) = receiver.try_recv() {
            frames.push(frame);
        }
        frames
    }

    #[test]
    fn feed_sequence_advances_without_a_publisher() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let manifest = manifest(10, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        indexes.apply(create(plhs(4, 2, 1337), 1));
        assert_eq!(indexes.feed_snapshot().seq, 1);
    }

    #[test]
    fn feed_frames_replay_into_a_router_replica() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let mut receiver = feed_receiver(&indexes);
        let initial_manifest = manifest(11, false);
        indexes
            .bind(1, &[], &initial_manifest, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(2, &[], &initial_manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 3, 1337);
        assert_eq!(
            indexes.apply(create(hashes.clone(), 1)),
            ApplyOutcome::Applied
        );
        assert_eq!(
            indexes.apply(create(hashes.clone(), 2)),
            ApplyOutcome::Applied
        );

        let snapshot = indexes.feed_snapshot();
        assert_eq!(drain_feed(&mut receiver).len(), 2);
        let replica = CarrierFeedReplica::new(8);
        assert_eq!(
            replica.install_snapshot(snapshot).unwrap(),
            FeedApply::Applied
        );

        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Remove(hashes[..2].to_vec()),
            instance_id: 1,
        });
        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Shutdown,
            instance_id: 2,
        });
        let migrated_manifest = manifest(13, false);
        indexes
            .bind(1, &[], &migrated_manifest, CreateKind::Block, None)
            .unwrap();
        indexes.apply(create(hashes.clone(), 1));
        indexes.unbind(2);
        let tail = drain_feed(&mut receiver);
        assert_eq!(
            tail.iter().map(|frame| frame.seq).collect::<Vec<_>>(),
            vec![3, 4, 5, 6, 7]
        );
        for frame in tail {
            assert_eq!(replica.apply(frame), FeedApply::Applied);
        }

        let expected = indexes
            .query_holders(initial_manifest.id(), &hashes)
            .map(|(hash, holders, _)| (hash, holders));
        let actual = replica
            .deepest(initial_manifest.id().as_bytes(), &hashes)
            .map(|hit| (hit.hash, hit.holders));
        assert_eq!(actual, expected);
        let expected = indexes
            .query_holders(migrated_manifest.id(), &hashes)
            .map(|(hash, holders, _)| (hash, holders));
        let actual = replica
            .deepest(migrated_manifest.id().as_bytes(), &hashes)
            .map(|hit| (hit.hash, hit.holders));
        assert_eq!(actual, expected);
    }

    #[test]
    fn feed_snapshot_replays_a_buffered_tail() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let mut receiver = feed_receiver(&indexes);
        let manifest = manifest(12, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 2, 1337);
        indexes.apply(create(hashes.clone(), 1));
        let snapshot = indexes.feed_snapshot();
        drain_feed(&mut receiver);

        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Remove(hashes.clone()),
            instance_id: 1,
        });
        let tail = receiver.try_recv().unwrap();
        let replica = CarrierFeedReplica::new(8);
        assert_eq!(replica.apply(tail), FeedApply::NeedsSnapshot);
        assert_eq!(
            replica.install_snapshot(snapshot).unwrap(),
            FeedApply::Applied
        );
        assert!(replica.deepest(manifest.id().as_bytes(), &hashes).is_none());
    }

    #[test]
    fn new_rejects_non_divisible() {
        assert!(ManifestIndexes::new(10, 4).is_err());
        assert!(ManifestIndexes::new(10, 0).is_err());
        assert!(ManifestIndexes::new(16, 4).is_ok());
    }

    #[test]
    fn position_bucketing_and_by_position() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let manifest = manifest(1, false);
        indexes
            .bind(100, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        assert_eq!(indexes.max_seq_len(), 16);
        let hashes = plhs(4, 3, 1337);
        assert_eq!(
            indexes.apply(create(hashes.clone(), 100)),
            ApplyOutcome::Applied
        );

        // Each PLH lands in its own positional bucket.
        for (pos, h) in hashes.iter().enumerate() {
            assert_eq!(h.position() as usize, pos);
            let resp = indexes.by_position(manifest.id(), pos);
            assert_eq!(resp.position, pos);
            assert_eq!(resp.entries.len(), 1);
            assert_eq!(resp.entries[0].instances, vec!["100".to_string()]);
            assert_eq!(resp.entries[0].hash_u128, h.as_u128().to_string());
        }
        // Empty / out-of-range buckets.
        assert!(indexes.by_position(manifest.id(), 3).entries.is_empty());
        assert!(indexes.by_position(manifest.id(), 99).entries.is_empty());
    }

    #[test]
    fn shared_prefix_lists_both_instances() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let manifest = manifest(2, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(2, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 2, 1337);
        indexes.apply(create(hashes.clone(), 1));
        indexes.apply(create(hashes, 2));

        let resp = indexes.by_position(manifest.id(), 0);
        assert_eq!(resp.entries.len(), 1);
        assert_eq!(
            resp.entries[0].instances,
            vec!["1".to_string(), "2".to_string()]
        );
    }

    #[test]
    fn query_returns_deepest_match() {
        let indexes = ManifestIndexes::new(64, 4).unwrap();
        let manifest = manifest(3, false);
        indexes
            .bind(7, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        // instance 7 holds a 3-deep sequence.
        let hashes = plhs(4, 3, 42);
        indexes.apply(create(hashes.clone(), 7));

        // Query with the full sequence → deepest (position 2).
        let hit = indexes.query(manifest.id(), &hashes).expect("hit");
        assert_eq!(hit.position, 2);
        assert_eq!(hit.instances, vec!["7".to_string()]);

        // A query whose deep blocks are unknown falls back to the shallow hit.
        let unknown = plhs(4, 5, 999);
        let mut mixed = vec![hashes[0], hashes[1]];
        mixed.extend_from_slice(&unknown[2..]); // positions 2..4 unknown
        let hit = indexes.query(manifest.id(), &mixed).expect("shallow hit");
        assert_eq!(hit.position, 1);
    }

    #[test]
    fn query_miss_returns_none() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let manifest = manifest(4, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 2, 1);
        assert!(indexes.query(manifest.id(), &hashes).is_none());
    }

    #[test]
    fn query_holders_returns_deepest_hash_and_sorted_ids() {
        let indexes = ManifestIndexes::new(64, 4).unwrap();
        let manifest = manifest(5, false);
        indexes
            .bind(9, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(2, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 3, 42);
        // Two holders of the shared 3-deep sequence; insert ids out of order.
        indexes.apply(create(hashes.clone(), 9));
        indexes.apply(create(hashes.clone(), 2));

        let (matched, ids, kind) = indexes.query_holders(manifest.id(), &hashes).expect("hit");
        assert_eq!(matched, hashes[2], "deepest candidate hash");
        assert_eq!(ids, vec![2u128, 9u128], "holder ids, sorted");
        assert_eq!(kind, CreateKind::Block);

        // Mirrors `query()`: same deepest block, stringified.
        let entry = indexes.query(manifest.id(), &hashes).expect("hit");
        assert_eq!(entry.hash_u128, hashes[2].as_u128().to_string());
        assert_eq!(entry.instances, vec!["2".to_string(), "9".to_string()]);

        // Full miss.
        assert!(
            indexes
                .query_holders(manifest.id(), &plhs(4, 2, 999))
                .is_none()
        );
    }

    #[test]
    fn shared_read_api_returns_deepest_hash_per_holder_and_kind() {
        let indexes = ManifestIndexes::new(64, 4).unwrap();
        let bound_manifest = manifest(15, false);
        indexes
            .bind(1, &[], &bound_manifest, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(2, &[], &bound_manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 3, 42);
        indexes.apply(create(hashes.clone(), 1));
        indexes.apply(create(vec![hashes[0]], 2));

        let deepest = indexes.deepest_by_holder(bound_manifest.id(), &hashes);
        assert_eq!(deepest.len(), 2);
        assert!(deepest.contains(&(1, hashes[2])));
        assert!(deepest.contains(&(2, hashes[0])));
        assert_eq!(indexes.kind(bound_manifest.id()), Some(CreateKind::Block));

        let unknown_manifest = manifest(16, false);
        assert!(
            indexes
                .deepest_by_holder(unknown_manifest.id(), &hashes)
                .is_empty()
        );
        assert_eq!(indexes.kind(unknown_manifest.id()), None);
    }

    /// Each lane holder of an instance reports the depth of its own lane to
    /// a router, and a remote lookup names the instance one time. A holder
    /// that no registration names stays unbound.
    #[test]
    fn lane_holders_report_each_lane_and_a_lookup_names_their_instance() {
        let indexes = ManifestIndexes::new(64, 4).unwrap();
        let manifest = manifest(17, false);
        indexes
            .bind(1, &[11, 12], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 3, 42);
        assert_eq!(
            indexes.apply(create(hashes.clone(), 11)),
            ApplyOutcome::Applied
        );
        assert_eq!(
            indexes.apply(create(vec![hashes[0]], 12)),
            ApplyOutcome::Applied
        );
        assert_eq!(
            indexes.apply(create(hashes.clone(), 13)),
            ApplyOutcome::Unbound
        );

        let mut deepest = indexes.deepest_by_holder(manifest.id(), &hashes);
        deepest.sort_unstable_by_key(|(holder, _)| *holder);
        assert_eq!(deepest, vec![(11, hashes[2]), (12, hashes[0])]);

        let (hash, holders, kind) = indexes.query_holders(manifest.id(), &hashes).unwrap();
        assert_eq!(
            (hash, holders, kind),
            (hashes[2], vec![1], CreateKind::Block)
        );
        let (_, holders, _) = indexes.query_holders(manifest.id(), &hashes[..1]).unwrap();
        assert_eq!(
            holders,
            vec![1],
            "two lanes of one instance give one holder"
        );
        assert_eq!(
            indexes.by_position(manifest.id(), 0).entries[0].instances,
            vec!["1".to_string()],
            "a dump names the instance of each lane, like a lookup"
        );
        assert_eq!(
            indexes.bindings(),
            vec![InstanceBinding {
                instance: "1".to_string(),
                manifest: manifest.id().to_string(),
                create_kind: CreateKind::Block,
                lane_holders: vec!["11".to_string(), "12".to_string()],
            }]
        );
    }

    /// A new bind replaces the lane holders of an instance, and an unbind or a
    /// clear applies to each of them.
    #[test]
    fn lane_holders_live_and_die_with_their_instance() {
        let indexes = ManifestIndexes::new(64, 4).unwrap();
        let manifest = manifest(18, false);
        indexes
            .bind(1, &[11, 12], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 2, 7);
        indexes.apply(create(hashes.clone(), 11));
        indexes.apply(create(hashes.clone(), 12));

        indexes.clear_instance(1);
        assert!(indexes.deepest_by_holder(manifest.id(), &hashes).is_empty());
        assert_eq!(
            indexes.apply(create(hashes.clone(), 12)),
            ApplyOutcome::Applied,
            "a clear keeps the bindings"
        );

        indexes
            .bind(1, &[11], &manifest, CreateKind::Block, None)
            .unwrap();
        assert!(
            indexes.deepest_by_holder(manifest.id(), &hashes).is_empty(),
            "the replaced lane holder leaves the index"
        );
        assert_eq!(
            indexes.apply(create(hashes.clone(), 12)),
            ApplyOutcome::Unbound
        );
        assert_eq!(
            indexes.apply(create(hashes.clone(), 11)),
            ApplyOutcome::Applied
        );

        indexes.unbind(1);
        assert_eq!(
            indexes.apply(create(hashes.clone(), 11)),
            ApplyOutcome::Unbound
        );
        assert!(indexes.kind(manifest.id()).is_none());
    }

    /// A lane holder is not its instance, not a duplicate, and not a holder of
    /// another instance, so one instance cannot publish for another.
    #[test]
    fn a_lane_holder_cannot_shadow_another_holder() {
        let indexes = ManifestIndexes::new(64, 4).unwrap();
        let manifest = manifest(19, false);
        indexes
            .bind(1, &[11], &manifest, CreateKind::Block, None)
            .unwrap();
        for (instance, holders, error) in [
            (
                2,
                vec![11],
                BindError::HeldByAnotherInstance {
                    holder: 11,
                    owner: 1,
                },
            ),
            (
                2,
                vec![1],
                BindError::HeldByAnotherInstance {
                    holder: 1,
                    owner: 1,
                },
            ),
            (2, vec![2], BindError::LaneHolderIsInstance { holder: 2 }),
            (
                2,
                vec![21, 21],
                BindError::DuplicateLaneHolder { holder: 21 },
            ),
            (
                11,
                vec![],
                BindError::HeldByAnotherInstance {
                    holder: 11,
                    owner: 1,
                },
            ),
        ] {
            let expected = Err(error);
            assert_eq!(
                indexes.check_bind(instance, &holders, &manifest, CreateKind::Block),
                expected
            );
            assert_eq!(
                indexes.bind(instance, &holders, &manifest, CreateKind::Block, None),
                expected
            );
        }
        indexes
            .bind(1, &[11, 12], &manifest, CreateKind::Block, None)
            .unwrap();
    }

    #[test]
    fn remove_prunes_entry_when_last_holder_leaves() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let manifest = manifest(6, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(2, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 1, 5);
        indexes.apply(create(hashes.clone(), 1));
        indexes.apply(create(hashes.clone(), 2));

        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Remove(hashes.clone()),
            instance_id: 1,
        });
        assert_eq!(
            indexes.by_position(manifest.id(), 0).entries[0].instances,
            vec!["2".to_string()]
        );

        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Remove(hashes.clone()),
            instance_id: 2,
        });
        assert!(indexes.by_position(manifest.id(), 0).entries.is_empty());
    }

    #[test]
    fn remove_instance_sweeps_all_positions() {
        let indexes = ManifestIndexes::new(16, 4).unwrap();
        let manifest = manifest(7, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(2, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 3, 5);
        indexes.apply(create(hashes.clone(), 1));
        indexes.apply(create(hashes, 2));
        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Shutdown,
            instance_id: 1,
        });
        for pos in 0..3 {
            assert_eq!(
                indexes.by_position(manifest.id(), pos).entries[0].instances,
                vec!["2".to_string()]
            );
        }
        indexes.apply(KvbmCacheEvents {
            events: KvCacheEvents::Shutdown,
            instance_id: 2,
        });
        for pos in 0..3 {
            assert!(indexes.by_position(manifest.id(), pos).entries.is_empty());
        }
    }

    #[test]
    fn out_of_range_create_is_dropped() {
        let indexes = ManifestIndexes::new(8, 4).unwrap(); // 2 positions: 0,1
        let manifest = manifest(8, false);
        indexes
            .bind(1, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 4, 9); // positions 0..3
        indexes.apply(create(hashes, 1));
        assert_eq!(indexes.by_position(manifest.id(), 0).entries.len(), 1);
        assert_eq!(indexes.by_position(manifest.id(), 1).entries.len(), 1);
        assert!(indexes.by_position(manifest.id(), 2).entries.is_empty());
        assert!(indexes.by_position(manifest.id(), 3).entries.is_empty());
    }

    #[test]
    fn grow_raises_capacity_and_never_lowers() {
        let indexes = ManifestIndexes::new(8, 4).unwrap(); // 2 positions
        let index_manifest = manifest(9, false);
        indexes
            .bind(1, &[], &index_manifest, CreateKind::Block, Some(8))
            .unwrap();
        assert_eq!(indexes.max_seq_len(), 8);

        let hashes = plhs(4, 4, 9); // positions 0..3
        indexes.apply(create(hashes.clone(), 1));
        assert!(
            indexes
                .by_position(index_manifest.id(), 2)
                .entries
                .is_empty()
        );
        assert!(
            indexes
                .by_position(index_manifest.id(), 3)
                .entries
                .is_empty()
        );

        // Grow to fit 16 tokens → 4 positions; deeper creates now land.
        indexes
            .bind(1, &[], &index_manifest, CreateKind::Block, Some(16))
            .unwrap();
        assert_eq!(indexes.max_seq_len(), 16);
        indexes.apply(create(hashes.clone(), 1));
        assert_eq!(indexes.by_position(index_manifest.id(), 3).entries.len(), 1);

        // A smaller (or equal) max_seq_len never shrinks capacity.
        indexes
            .bind(1, &[], &index_manifest, CreateKind::Block, Some(8))
            .unwrap();
        assert_eq!(indexes.max_seq_len(), 16);

        // Starting from an empty index (max_seq_len 0) grows on demand.
        let empty = ManifestIndexes::new(0, 4).unwrap();
        let empty_manifest = manifest(10, false);
        empty
            .bind(2, &[], &empty_manifest, CreateKind::Block, None)
            .unwrap();
        assert_eq!(empty.max_seq_len(), 0);
        empty.apply(create(hashes.clone(), 2));
        assert!(empty.by_position(empty_manifest.id(), 0).entries.is_empty());
        empty
            .bind(2, &[], &empty_manifest, CreateKind::Block, Some(16))
            .unwrap();
        assert_eq!(empty.max_seq_len(), 16);
        empty.apply(create(hashes, 2));
        assert_eq!(empty.by_position(empty_manifest.id(), 3).entries.len(), 1);
    }

    #[test]
    fn identical_hashes_are_isolated_by_manifest() {
        let indexes = ManifestIndexes::new(32, 4).unwrap();
        let manifest_a = manifest(1, false);
        let manifest_b = manifest(2, false);
        let hash = plhs(4, 1, 17)[0];
        indexes
            .bind(10, &[], &manifest_a, CreateKind::Block, None)
            .unwrap();
        indexes
            .bind(20, &[], &manifest_b, CreateKind::Block, None)
            .unwrap();
        assert_eq!(indexes.apply(create(vec![hash], 10)), ApplyOutcome::Applied);
        assert_eq!(indexes.apply(create(vec![hash], 20)), ApplyOutcome::Applied);

        assert_eq!(
            indexes.query_holders(manifest_a.id(), &[hash]).unwrap().1,
            vec![10]
        );
        assert_eq!(
            indexes.query_holders(manifest_b.id(), &[hash]).unwrap().1,
            vec![20]
        );
        assert!(indexes.query(manifest(3, false).id(), &[hash]).is_none());
    }

    #[test]
    fn kind_mismatch_clears_and_poisons_until_rebinding() {
        let indexes = ManifestIndexes::new(32, 4).unwrap();
        let manifest = manifest(4, false);
        let hash = plhs(4, 1, 21)[0];
        indexes
            .bind(30, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        assert_eq!(indexes.apply(create(vec![hash], 30)), ApplyOutcome::Applied);
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::CarrierCreate(vec![hash]),
                instance_id: 30,
            }),
            ApplyOutcome::KindMismatch
        );
        assert!(indexes.query(manifest.id(), &[hash]).is_none());
        assert_eq!(
            indexes.apply(create(vec![hash], 30)),
            ApplyOutcome::KindMismatch
        );

        indexes
            .bind(30, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        assert_eq!(indexes.apply(create(vec![hash], 30)), ApplyOutcome::Applied);
        assert_eq!(
            indexes.query_holders(manifest.id(), &[hash]).unwrap().1,
            vec![30]
        );
    }

    #[test]
    fn carrier_requires_boundary_capsule_and_manifest_kind_is_fixed() {
        let indexes = ManifestIndexes::new(32, 4).unwrap();
        let no_capsule = manifest(5, false);
        assert_eq!(
            indexes.bind(40, &[], &no_capsule, CreateKind::Carrier, None),
            Err(BindError::CarrierWithoutBoundaryCapsule)
        );

        let capsule = manifest(6, true);
        indexes
            .bind(41, &[], &capsule, CreateKind::Block, None)
            .unwrap();
        assert!(matches!(
            indexes.bind(42, &[], &capsule, CreateKind::Carrier, None),
            Err(BindError::KindConflict {
                existing: CreateKind::Block,
                requested: CreateKind::Carrier,
                ..
            })
        ));

        let carrier_manifest = manifest(10, true);
        indexes
            .bind(43, &[], &carrier_manifest, CreateKind::Carrier, None)
            .unwrap();
        let hash = plhs(4, 1, 71)[0];
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::CarrierCreate(vec![hash]),
                instance_id: 43,
            }),
            ApplyOutcome::Applied
        );
        assert_eq!(
            indexes
                .query_holders(carrier_manifest.id(), &[hash])
                .unwrap()
                .2,
            CreateKind::Carrier
        );
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::Create(vec![hash]),
                instance_id: 43,
            }),
            ApplyOutcome::KindMismatch
        );
        assert!(indexes.query(carrier_manifest.id(), &[hash]).is_none());
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::CarrierCreate(vec![hash]),
                instance_id: 43,
            }),
            ApplyOutcome::KindMismatch
        );
        indexes
            .bind(43, &[], &carrier_manifest, CreateKind::Carrier, None)
            .unwrap();
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::CarrierCreate(vec![hash]),
                instance_id: 43,
            }),
            ApplyOutcome::Applied
        );
    }

    #[test]
    fn snapshot_replaces_instance_hashes_and_remove_keeps_event_order() {
        let indexes = ManifestIndexes::new(32, 4).unwrap();
        let manifest = manifest(7, false);
        indexes
            .bind(50, &[], &manifest, CreateKind::Block, None)
            .unwrap();
        let hashes = plhs(4, 3, 44);
        let shallow = hashes[0];
        let deep = hashes[2];
        assert_eq!(indexes.apply(create(vec![deep], 50)), ApplyOutcome::Applied);
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::Snapshot {
                    kind: CreateKind::Block,
                    hashes: vec![shallow],
                },
                instance_id: 50,
            }),
            ApplyOutcome::Applied
        );
        assert!(indexes.query(manifest.id(), &[deep]).is_none());
        assert_eq!(
            indexes
                .query(manifest.id(), &[shallow, deep])
                .unwrap()
                .hash_u128,
            shallow.as_u128().to_string()
        );

        let new_hash = plhs(4, 1, 45)[0];
        assert_eq!(
            indexes.apply(create(vec![new_hash], 50)),
            ApplyOutcome::Applied
        );
        assert_eq!(
            indexes.apply(create(vec![new_hash], 50)),
            ApplyOutcome::Applied
        );
        assert_eq!(
            indexes.apply(KvbmCacheEvents {
                events: KvCacheEvents::Remove(vec![new_hash]),
                instance_id: 50,
            }),
            ApplyOutcome::Applied
        );
        assert!(indexes.query(manifest.id(), &[new_hash]).is_none());
    }

    #[test]
    fn rebinding_migrates_and_unbinding_drops_empty_indexes() {
        let indexes = ManifestIndexes::new(32, 4).unwrap();
        let manifest_a = manifest(8, false);
        let manifest_b = manifest(9, false);
        let hash = plhs(4, 1, 51)[0];
        indexes
            .bind(60, &[], &manifest_a, CreateKind::Block, None)
            .unwrap();
        assert_eq!(indexes.apply(create(vec![hash], 60)), ApplyOutcome::Applied);

        indexes
            .bind(60, &[], &manifest_b, CreateKind::Block, None)
            .unwrap();
        assert!(indexes.query(manifest_a.id(), &[hash]).is_none());
        assert!(indexes.query(manifest_b.id(), &[hash]).is_none());
        assert_eq!(indexes.apply(create(vec![hash], 60)), ApplyOutcome::Applied);
        assert_eq!(indexes.bindings().len(), 1);
        indexes.unbind(60);
        assert!(indexes.query(manifest_b.id(), &[hash]).is_none());
        assert!(indexes.bindings().is_empty());
    }
}
