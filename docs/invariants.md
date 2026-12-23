# Invariants

These are the rules that several parts of KVBM keep together and that one file
does not show. Read the section for the part you change. Change this page only
when the design changes. The lesson from a race or a flaky test goes in the doc
comment of its regression test.

## Block identity

- **Each logical resource has its own registry and manager.** A positional
  lineage hash names tokens, position and ancestry. It does not name the
  resource. In a shared registry, one resource could receive the block of
  another. Look up each block through its resource. `BlockManagerSet`, filled in
  `leader/construct.rs` of `kvbm-connector`.
- **At most one resource publishes block events.** An event names a hash and not
  a resource. If two resources hold the same hash, a subscriber can get a second
  Create, or a Remove while one of them still holds the block. The vLLM connector
  breaks this rule with more than one resource: it attaches one `EventsManager`
  to every registry. See the `FIXME` in `leader/construct.rs`.
- **A second registration of a hash never replaces the primary block.** `Reject`
  returns the existing primary and discards the new payload. `Allow` keeps the
  new block as a duplicate, but a lookup by hash cannot reach it.
  `BlockDuplicationPolicy`.
- **A prepared lineage is checked and pinned under one store lock.** The check
  covers the manager, the tenure of the leaf, and the hash and slot of each
  block in the lineage. With a separate check, an ancestor could move to another
  slot before the pin, while every hash stayed the same.
  `BlockStore::pin_prepared_inactive_lineage`.
- **The tenure of an ancestor is not part of that check.** An ancestor that left
  and came back to the same slot with the same hash passes. Only the leaf must
  have the tenure that the caller prepared.
  `BlockStore::pin_prepared_inactive_lineage`.

## Copies and receipts

- **`Err` from a CUDA dispatch means that no work reached the stream.** After
  that point, an error comes back inside a receipt. The caller can release its
  buffers at once on `Err`, but must wait for the drain outcome of a receipt.
  `CudaSubmissionGuard::dispatch_error`.
- **A failed stream synchronization keeps the registrations until process
  exit.** The receipt then reports `Unproven`, because a queued copy can still
  use the mappings. `CudaSubmissionGuard`.
- **A transform keeps its scratch table until the upload drains.** The table
  comes from a pool. Another transform would overwrite it while the upload still
  reads it. If the drain fails, the table never returns to the pool.
  `with_transform_scratch_upload`.
- **The status event is reserved before a NIXL request is posted.** A
  reservation can fail. After the post, the backend can already access the
  buffers, so the error would release memory that is in use.
  `TransferContext::reserve_nixl_status`.
- **A layer receipt is checked before its layer event is recorded.** A dispatch
  can return a receipt for a copy that failed. The event would report that copy
  as done. `finish_layer_transfer`, called by `save_kv_layer`.
- **A layer wait that times out keeps everything the receipt holds.** A timeout
  does not prove that the copy drained. `finish_layer_transfer`.

## Registered memory

- **Storage outlives its NIXL registration.** The owner deregisters first and
  releases the storage second. If NIXL refuses, both the handle and the storage
  stay until process exit. Dropping the handle would deregister again.
  `NixlRegistered::release_storage`.

## Onboard

An onboard copies blocks from G2 to G1. It has two terminals. The **logical**
terminal gives the result to the handle. The **physical** terminal, a fence,
says that no worker can still touch the blocks.

- **A lost reply does not end a copy.** The worker can still read the source and
  write the destination. On `TransferDrainOutcome::Unproven`, the source stays
  pinned and the fence stays incomplete until the worker proves the drain.
  `dispatch_onboard`, `LocalConnectorEngine::pause_load_action`.
- **The worker sink gets the load result only after the drain.** The handle can
  fail earlier, for example on a timeout. The scheduler can reuse the blocks
  that a failed load names. If it did so before the drain, the worker could
  still overwrite them. `finish_load_action`, `finish_physical_load_action`.
- **A failed serial onboard names each destination that was never dispatched.**
  It names them together with the failed copy. vLLM invalidates only the named
  blocks, so it would use an unnamed one as if it held KV.
  `include_undispatched_destinations`.
- **Proof for one resource copy covers only that copy.** After `Completed`, the
  remaining resources go through admission again, under the same load and fence.
  Completing the fence at the first proof would free destinations that the next
  copies still write. `resolve_paused_load`, `spawn_resource_onboard`.
- **A pause ends dispatch for a bundle onboard and for a
  conditional-disaggregation decode.** They do not resume their tail after the
  proof. If the paused copy completed, its blocks stay valid and vLLM recomputes
  the tail. `BundleContinuation::outcome`, `CdDecodeContinuation::outcome`.
- **A failed prefill kick settles in this order:** stash the failure, logical
  terminal, physical terminal, cleanup. The connector can release the request as
  soon as it sees a terminal. Without the stash, it would finalize the session and
  tell the decode peer that the kick succeeded. `settle_onboard`.
- **A paused onboard keeps the engine alive.** The connector can drop while a
  copy has no proof. If the pause registry dropped too, the pool could give the
  held blocks to another request. `PausedOnboards::insert`.

## Request finish and preemption

- **The request index lock is taken before the action record.** Request finish
  and drain settlement both take the two locks. The reverse order can deadlock.
  `finish_physical_load_action`, `arm_request_finish`.
- **A receive stays tracked until the worker sink returns.** The fence can be
  complete while the receive is not delivered yet. Finish must see that receive.
  It either joins the receive or turns it into the request drain, so the
  scheduler gets one release. `deliver_claimed_receive`, `arm_request_finish`.
- **A consumed receive is acknowledged before its onboard handle drops.** The
  scheduler can consume the receive before the sink returns. Without the
  acknowledgment, a later finish waits for an entry that is already gone.
  `acknowledge_load_receive`.
- **A pending finish keeps the connector slot until the request appears in the
  scheduler's finished set.** Neither the logical terminal nor the drain proof is
  enough, because the worker's reply can still be in transit.
  `request_finished` and `update_connector_output` in `kvbm-connector`.
- **A restored request waits until its old actions drain.** A preempted request
  can still have a save in flight. If its new match started first, the scheduler
  could get terminals from both generations for one request ID.
  `RequestActions::prior_generation_draining`.
