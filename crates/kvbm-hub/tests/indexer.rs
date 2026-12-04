// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests for the KV indexer feature: mock `PUB` publishers push
//! `KvbmCacheEvents` over ZMQ to the hub's `SUB` ingest socket; tests assert the
//! index and its carrier feed through `/v1/ext/indexer/...`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_kv_router::carrier_feed::{
    CARRIER_FEED_TOPIC, CarrierFeedOp, FeedKind, decode_frame, decode_snapshot,
};
use dynamo_tokens::TokenBlockSequence;
use futures::{SinkExt, StreamExt};
use kvbm_hub::{
    Feature, HubServer, IndexerConfigResponse, IndexerFeatureConfig, IndexerManager, test_hub,
};
use kvbm_logical::events::{KvCacheEvents, KvbmCacheEvents};
use kvbm_logical::{KvbmSequenceHashProvider, SequenceHash};
use kvbm_protocols::cache_manifest::{
    CacheManifest, ModelIdentity, ResourceRequirement, ResourceRole,
};
use serde_json::Value;
use tmq::{
    Context, Multipart,
    publish::{Publish, publish},
    subscribe::{Subscribe, subscribe},
};
use velo_ext::InstanceId;

const BLOCK_SIZE: u32 = 4;
const MAX_SEQ_LEN: usize = 64;

fn test_manifest() -> CacheManifest {
    CacheManifest::new(
        ModelIdentity::new("test-architecture", "test-revision", [7; 32]).unwrap(),
        "test-cache-abi",
        vec![
            ResourceRequirement::new(
                kvbm_common::LogicalResourceId(1),
                ResourceRole::PrefixHistory,
                BLOCK_SIZE,
            )
            .unwrap(),
        ],
        std::collections::BTreeMap::new(),
    )
    .unwrap()
}

fn carrier_manifest() -> CacheManifest {
    CacheManifest::new(
        ModelIdentity::new("test-architecture", "test-revision", [8; 32]).unwrap(),
        "test-carrier-cache-abi",
        vec![
            ResourceRequirement::new(
                kvbm_common::LogicalResourceId(1),
                ResourceRole::BoundaryCapsule,
                BLOCK_SIZE,
            )
            .unwrap(),
        ],
        std::collections::BTreeMap::new(),
    )
    .unwrap()
}

async fn start_hub() -> (HubServer, Arc<IndexerManager>) {
    let manager = Arc::new(
        kvbm_hub::IndexerManager::new(
            MAX_SEQ_LEN,
            BLOCK_SIZE as usize,
            Some("tcp://127.0.0.1:0".to_string()),
            Some("127.0.0.1".to_string()),
        )
        .expect("build indexer manager"),
    );

    let server = kvbm_hub::create_server_builder()
        .bind_addr("127.0.0.1".parse().unwrap())
        .discovery_port(0)
        .control_port(0)
        .heartbeat_interval(Duration::from_secs(3600))
        .heartbeat_max_failures(u32::MAX)
        .registration_ttl(Duration::from_secs(3600))
        .extension(Arc::clone(&manager))
        .serve()
        .await
        .expect("start hub");
    (server, manager)
}

async fn start_hub_with_required_kind(
    kind: kvbm_logical::events::CreateKind,
) -> (HubServer, Arc<IndexerManager>) {
    let manager = Arc::new(
        IndexerManager::new(
            MAX_SEQ_LEN,
            BLOCK_SIZE as usize,
            Some("tcp://127.0.0.1:0".to_string()),
            Some("127.0.0.1".to_string()),
        )
        .expect("build indexer manager")
        .with_required_kind(kind),
    );

    let server = kvbm_hub::create_server_builder()
        .bind_addr("127.0.0.1".parse().unwrap())
        .discovery_port(0)
        .control_port(0)
        .heartbeat_interval(Duration::from_secs(3600))
        .heartbeat_max_failures(u32::MAX)
        .registration_ttl(Duration::from_secs(3600))
        .extension(Arc::clone(&manager))
        .serve()
        .await
        .expect("start hub");
    (server, manager)
}

async fn start_nats_hub(
    server_url: &str,
    subject_prefix: &str,
) -> (HubServer, Arc<IndexerManager>) {
    let manager = Arc::new(
        IndexerManager::new(MAX_SEQ_LEN, BLOCK_SIZE as usize, None, None)
            .expect("build indexer manager")
            .with_event_plane(
                kvbm_hub::EventPlane::Nats,
                server_url.to_string(),
                Some(subject_prefix.to_string()),
            ),
    );
    let server = kvbm_hub::create_server_builder()
        .bind_addr("127.0.0.1".parse().unwrap())
        .discovery_port(0)
        .control_port(0)
        .heartbeat_interval(Duration::from_secs(3600))
        .heartbeat_max_failures(u32::MAX)
        .registration_ttl(Duration::from_secs(3600))
        .extension(Arc::clone(&manager))
        .serve()
        .await
        .expect("start hub");
    (server, manager)
}

/// Builds `n` PLHs at positions 0..n by laying down `n * BLOCK_SIZE` tokens.
fn plhs(n: usize, salt: u64) -> Vec<SequenceHash> {
    let tokens: Vec<u32> = (0..(BLOCK_SIZE as usize * n) as u32).collect();
    let seq = TokenBlockSequence::from_slice(&tokens, BLOCK_SIZE, Some(salt));
    seq.blocks()
        .iter()
        .map(|b| b.kvbm_sequence_hash())
        .collect()
}

fn connect_pub(endpoint: &str) -> Publish {
    let ctx = Context::new();
    publish(&ctx)
        .set_linger(0)
        .connect(endpoint)
        .expect("connect PUB")
}

fn connect_sub(endpoint: &str) -> Subscribe {
    let ctx = Context::new();
    subscribe(&ctx)
        .set_linger(0)
        .connect(endpoint)
        .expect("connect SUB")
        .subscribe(CARRIER_FEED_TOPIC)
        .expect("subscribe to carrier feed")
}

async fn send_batch(sock: &mut Publish, events: KvCacheEvents, instance_id: u128) {
    let batch = KvbmCacheEvents {
        events,
        instance_id,
    };
    let payload = rmp_serde::to_vec(&batch).expect("encode batch");
    let frames: Vec<Vec<u8>> = vec![b"kvbm.kv_index".to_vec(), payload];
    sock.send(Multipart::from(frames)).await.expect("PUB send");
}

async fn get_json(http: &reqwest::Client, base: &str, path: &str) -> Value {
    http.get(format!("{base}/v1/ext/indexer{path}"))
        .send()
        .await
        .expect("GET")
        .json()
        .await
        .expect("json")
}

fn instances(entry: &Value) -> Vec<String> {
    let mut ids: Vec<u128> = entry["instances"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().parse().unwrap())
        .collect();
    ids.sort_unstable();
    ids.into_iter().map(|id| id.to_string()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn required_create_kind_rejects_carrier_and_accepts_block() {
    let (server, manager) =
        start_hub_with_required_kind(kvbm_logical::events::CreateKind::Block).await;
    let manifest = test_manifest();
    let manifest_id = manifest.id();
    let carrier_registration = Feature::Indexer(IndexerFeatureConfig {
        max_seq_len: Some(MAX_SEQ_LEN),
        manifest: manifest.clone(),
        create_kind: kvbm_logical::events::CreateKind::Carrier,
        lane_holders: Vec::new(),
    });

    let rejected =
        test_hub::register_as(&server, InstanceId::new_v4(), &carrier_registration).await;
    assert!(rejected.is_err());
    assert_eq!(manager.indexes().kind(manifest_id), None);

    let block_registration = Feature::Indexer(IndexerFeatureConfig {
        max_seq_len: Some(MAX_SEQ_LEN),
        manifest,
        create_kind: kvbm_logical::events::CreateKind::Block,
        lane_holders: Vec::new(),
    });
    let _registration = test_hub::register_as(&server, InstanceId::new_v4(), &block_registration)
        .await
        .expect("register block publisher");
    assert_eq!(
        manager.indexes().kind(manifest_id),
        Some(kvbm_logical::events::CreateKind::Block)
    );

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_instances_publish_index_and_query() {
    let (server, _) = start_hub().await;
    let base = format!("http://{}", server.discovery_addr());
    let http = reqwest::Client::new();
    let manifest = test_manifest();
    let manifest_id = manifest.id();

    // GET /config: feature present, sizing reported, ZMQ endpoint advertised.
    let cfg: IndexerConfigResponse =
        serde_json::from_value(get_json(&http, &base, "/config").await).expect("config");
    assert_eq!(cfg.block_size, BLOCK_SIZE as usize);
    assert_eq!(cfg.max_seq_len, MAX_SEQ_LEN);
    assert_eq!(cfg.num_positions, MAX_SEQ_LEN / BLOCK_SIZE as usize);
    assert!(
        cfg.zmq_endpoint.starts_with("tcp://127.0.0.1:"),
        "endpoint: {}",
        cfg.zmq_endpoint
    );

    // Two workers holding the same 3-block prefix.
    let instance_a = InstanceId::new_v4();
    let instance_b = InstanceId::new_v4();
    let id_a = instance_a.as_u128();
    let id_b = instance_b.as_u128();
    let expected_holders = {
        let mut ids = [id_a, id_b];
        ids.sort_unstable();
        ids.into_iter().map(|id| id.to_string()).collect::<Vec<_>>()
    };
    let indexer = Feature::Indexer(IndexerFeatureConfig {
        max_seq_len: Some(MAX_SEQ_LEN),
        manifest,
        create_kind: kvbm_logical::events::CreateKind::Block,
        lane_holders: Vec::new(),
    });
    let _registration = test_hub::register_as(&server, instance_a, &indexer)
        .await
        .expect("bind first indexer instance");
    let _registration = test_hub::register_as(&server, instance_b, &indexer)
        .await
        .expect("bind second indexer instance");
    let registrations = get_json(&http, &base, "/instances").await;
    assert_eq!(registrations["bindings"].as_array().unwrap().len(), 2);
    let binding_instances = registrations["bindings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|binding| {
            binding["instance"]
                .as_str()
                .unwrap()
                .parse::<u128>()
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert!(
        binding_instances.windows(2).all(|pair| pair[0] <= pair[1]),
        "bindings are sorted by instance"
    );
    assert_eq!(
        registrations["bindings"][0]["manifest"].as_str(),
        Some(manifest_id.to_string().as_str())
    );
    let invalid_manifest_path = http
        .get(format!(
            "{base}/v1/ext/indexer/manifests/not-hex/hashes/by_position/0"
        ))
        .send()
        .await
        .expect("bad manifest request");
    assert_eq!(
        invalid_manifest_path.status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    let hashes = plhs(3, 1337);

    let mut pub_a = connect_pub(&cfg.zmq_endpoint);
    let mut pub_b = connect_pub(&cfg.zmq_endpoint);
    // Give the SUB time to register the PUB connections before the first send.
    tokio::time::sleep(Duration::from_millis(300)).await;

    // by_position/0 lists both instances. Resend each poll to defeat ZMQ's
    // slow-joiner (a PUB drops messages sent before the SUB connection
    // completes). Create is idempotent in the index.
    let deadline = Instant::now() + Duration::from_secs(8);
    let body = loop {
        send_batch(&mut pub_a, KvCacheEvents::Create(hashes.clone()), id_a).await;
        send_batch(&mut pub_b, KvCacheEvents::Create(hashes.clone()), id_b).await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        let body = get_json(
            &http,
            &base,
            &format!("/manifests/{manifest_id}/hashes/by_position/0"),
        )
        .await;
        let ready = body["entries"]
            .as_array()
            .map(|e| !e.is_empty() && instances(&e[0]).len() == 2)
            .unwrap_or(false);
        if ready {
            break body;
        }
        assert!(
            Instant::now() < deadline,
            "timed out indexing creates: {body}"
        );
    };
    assert_eq!(instances(&body["entries"][0]), expected_holders);

    // POST /query with the full sequence → deepest match (position 2).
    let resp: Value = http
        .post(format!("{base}/v1/ext/indexer/query"))
        .json(&serde_json::json!({ "manifest": manifest_id, "hashes": hashes }))
        .send()
        .await
        .expect("POST query")
        .json()
        .await
        .expect("query json");
    let hit = &resp["hit"];
    assert_eq!(hit["position"].as_u64(), Some(2));
    assert_eq!(instances(hit), expected_holders);

    // Remove instance A's blocks → only B remains at position 0.
    let deadline = Instant::now() + Duration::from_secs(8);
    let body = loop {
        send_batch(&mut pub_a, KvCacheEvents::Remove(hashes.clone()), id_a).await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        let body = get_json(
            &http,
            &base,
            &format!("/manifests/{manifest_id}/hashes/by_position/0"),
        )
        .await;
        let ready = body["entries"]
            .as_array()
            .and_then(|e| e.first())
            .map(|e0| instances(e0) == vec![id_b.to_string()])
            .unwrap_or(false);
        if ready {
            break body;
        }
        assert!(
            Instant::now() < deadline,
            "timed out indexing remove: {body}"
        );
    };
    assert_eq!(instances(&body["entries"][0]), vec![id_b.to_string()]);

    server.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn carrier_feed_publishes_frames_and_snapshots() {
    let (server, _) = start_hub().await;
    let base = format!("http://{}", server.discovery_addr());
    let http = reqwest::Client::new();
    let manifest = carrier_manifest();
    let manifest_id = manifest.id();
    let cfg: IndexerConfigResponse =
        serde_json::from_value(get_json(&http, &base, "/config").await).expect("config");
    assert!(cfg.feed_endpoint.starts_with("tcp://127.0.0.1:"));

    let instance = InstanceId::new_v4();
    let instance_id = instance.as_u128();
    let _registration = test_hub::register_as(
        &server,
        instance,
        &Feature::Indexer(IndexerFeatureConfig {
            max_seq_len: Some(MAX_SEQ_LEN),
            manifest,
            create_kind: kvbm_logical::events::CreateKind::Carrier,
            lane_holders: Vec::new(),
        }),
    )
    .await
    .expect("bind carrier indexer instance");

    let mut feed_sub = connect_sub(&cfg.feed_endpoint);
    let mut event_pub = connect_pub(&cfg.zmq_endpoint);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let hashes = plhs(2, 1337);
    let deadline = Instant::now() + Duration::from_secs(8);
    let frame = loop {
        send_batch(
            &mut event_pub,
            KvCacheEvents::CarrierCreate(hashes.clone()),
            instance_id,
        )
        .await;
        if let Ok(Some(Ok(multipart))) =
            tokio::time::timeout(Duration::from_millis(200), feed_sub.next()).await
            && let Some(payload) = multipart.iter().last()
            && let Ok(frame) = decode_frame(payload)
        {
            break frame;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for a carrier feed frame"
        );
    };

    assert_eq!(frame.manifest, manifest_id.as_bytes().to_owned());
    assert_eq!(frame.kind, FeedKind::Carrier);
    assert_eq!(
        frame.max_positions,
        (MAX_SEQ_LEN / BLOCK_SIZE as usize) as u64
    );
    assert_eq!(frame.holder, instance_id);
    assert!(matches!(
        &frame.op,
        CarrierFeedOp::Insert(frame_hashes) if frame_hashes == &hashes
    ));

    let snapshot_response = http
        .get(format!("{base}/v1/ext/indexer/feed/snapshot"))
        .send()
        .await
        .expect("GET feed snapshot");
    assert_eq!(
        snapshot_response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/msgpack")
    );
    let snapshot = decode_snapshot(&snapshot_response.bytes().await.expect("read feed snapshot"))
        .expect("decode feed snapshot");
    let control_snapshot = http
        .get(format!(
            "http://{}/v1/ext/indexer/feed/snapshot",
            server.control_addr()
        ))
        .send()
        .await
        .expect("GET feed snapshot from control port");
    assert_eq!(control_snapshot.status(), reqwest::StatusCode::OK);
    assert_eq!(snapshot.epoch, frame.epoch);
    assert!(snapshot.seq >= frame.seq);
    let manifest_snapshot = snapshot
        .manifests
        .iter()
        .find(|entry| entry.manifest == *manifest_id.as_bytes())
        .expect("carrier manifest in snapshot");
    assert_eq!(manifest_snapshot.kind, FeedKind::Carrier);
    assert_eq!(
        manifest_snapshot.holders,
        vec![dynamo_kv_router::carrier_feed::HolderSnapshot {
            holder: instance_id,
            hashes,
        }]
    );

    server.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nats_carrier_feed_publishes_frames_and_snapshots_when_configured() {
    let Ok(nats_server) = std::env::var("KVBM_TEST_NATS_SERVER") else {
        return;
    };
    let subject_prefix = format!("kvbm.hub.test.{}", InstanceId::new_v4().as_u128());
    let (server, _) = start_nats_hub(&nats_server, &subject_prefix).await;
    let base = format!("http://{}", server.discovery_addr());
    let http = reqwest::Client::new();
    let cfg: IndexerConfigResponse =
        serde_json::from_value(get_json(&http, &base, "/config").await).expect("config");
    assert_eq!(cfg.event_plane, kvbm_hub::EventPlane::Nats);
    assert!(cfg.zmq_endpoint.is_empty());
    assert!(cfg.feed_endpoint.is_empty());
    assert_eq!(cfg.nats_subject_prefix, subject_prefix);

    let client = async_nats::connect(&nats_server)
        .await
        .expect("connect test NATS client");
    let feed_topic = std::str::from_utf8(CARRIER_FEED_TOPIC).expect("feed topic is valid UTF-8");
    let mut feed_sub = client
        .subscribe(format!("{subject_prefix}.{feed_topic}"))
        .await
        .expect("subscribe to NATS carrier feed");
    let manifest = carrier_manifest();
    let manifest_id = manifest.id();
    let instance = InstanceId::new_v4();
    let instance_id = instance.as_u128();
    let _registration = test_hub::register_as(
        &server,
        instance,
        &Feature::Indexer(IndexerFeatureConfig {
            max_seq_len: Some(MAX_SEQ_LEN),
            manifest,
            create_kind: kvbm_logical::events::CreateKind::Carrier,
            lane_holders: Vec::new(),
        }),
    )
    .await
    .expect("bind carrier indexer instance");

    let hashes = plhs(2, 1337);
    let batch = KvbmCacheEvents {
        events: KvCacheEvents::CarrierCreate(hashes.clone()),
        instance_id,
    };
    tokio::time::timeout(
        Duration::from_secs(5),
        client.publish(
            format!("{subject_prefix}.kvbm.kv_index"),
            rmp_serde::to_vec(&batch)
                .expect("encode carrier batch")
                .into(),
        ),
    )
    .await
    .expect("publish carrier event")
    .expect("NATS publish");
    let message = tokio::time::timeout(Duration::from_secs(5), feed_sub.next())
        .await
        .expect("wait for NATS feed frame")
        .expect("feed subscription ended");
    let frame = decode_frame(&message.payload).expect("decode carrier feed frame");
    assert_eq!(frame.manifest, manifest_id.as_bytes().to_owned());
    assert_eq!(frame.kind, FeedKind::Carrier);
    assert_eq!(frame.holder, instance_id);
    assert!(matches!(
        &frame.op,
        CarrierFeedOp::Insert(frame_hashes) if frame_hashes == &hashes
    ));

    let snapshot_response = http
        .get(format!("{base}/v1/ext/indexer/feed/snapshot"))
        .send()
        .await
        .expect("GET feed snapshot");
    let snapshot = decode_snapshot(&snapshot_response.bytes().await.expect("read feed snapshot"))
        .expect("decode feed snapshot");
    assert!(snapshot.seq >= frame.seq);
    assert!(
        snapshot
            .manifests
            .iter()
            .any(|entry| entry.manifest == *manifest_id.as_bytes())
    );

    server.shutdown().await.expect("shutdown");
}

/// An instance that registers a lane holder for each execution lane publishes
/// the events of each lane under its lane holder. The carrier feed reports
/// each lane apart, and a remote lookup names the instance. A registration
/// that names a holder of another instance is refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lane_holders_publish_each_lane_and_a_query_names_the_instance() {
    let (server, indexes) = start_hub().await;
    let base = format!("http://{}", server.discovery_addr());
    let http = reqwest::Client::new();
    let manifest = carrier_manifest();
    let manifest_id = manifest.id();
    let cfg: IndexerConfigResponse =
        serde_json::from_value(get_json(&http, &base, "/config").await).expect("config");

    let instance = InstanceId::new_v4();
    let lanes = [InstanceId::new_v4(), InstanceId::new_v4()];
    let indexer = |instance_lanes: Vec<InstanceId>| {
        Feature::Indexer(IndexerFeatureConfig {
            max_seq_len: Some(MAX_SEQ_LEN),
            manifest: manifest.clone(),
            create_kind: kvbm_logical::events::CreateKind::Carrier,
            lane_holders: instance_lanes,
        })
    };
    let _registration = test_hub::register_as(&server, instance, &indexer(lanes.to_vec()))
        .await
        .expect("bind an instance with lane holders");
    assert!(
        test_hub::register_as(&server, InstanceId::new_v4(), &indexer(vec![lanes[1]]))
            .await
            .is_err(),
        "a lane holder of another instance is refused"
    );

    let mut event_pub = connect_pub(&cfg.zmq_endpoint);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let hashes = plhs(3, 1337);
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        send_batch(
            &mut event_pub,
            KvCacheEvents::CarrierCreate(hashes.clone()),
            lanes[0].as_u128(),
        )
        .await;
        send_batch(
            &mut event_pub,
            KvCacheEvents::CarrierCreate(vec![hashes[0]]),
            lanes[1].as_u128(),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        if indexes
            .indexes()
            .deepest_by_holder(manifest_id, &hashes)
            .len()
            == 2
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out indexing the lane creates"
        );
    }
    let mut deepest = indexes.indexes().deepest_by_holder(manifest_id, &hashes);
    deepest.sort_unstable_by_key(|(holder, _)| *holder);
    let mut expected = vec![
        (lanes[0].as_u128(), hashes[2]),
        (lanes[1].as_u128(), hashes[0]),
    ];
    expected.sort_unstable_by_key(|(holder, _)| *holder);
    assert_eq!(deepest, expected);

    // A router reads the depth of each lane from the carrier feed.
    let snapshot = decode_snapshot(
        &http
            .get(format!("{base}/v1/ext/indexer/feed/snapshot"))
            .send()
            .await
            .expect("GET feed snapshot")
            .bytes()
            .await
            .expect("read feed snapshot"),
    )
    .expect("decode feed snapshot");
    let mut holders = snapshot
        .manifests
        .into_iter()
        .find(|entry| entry.manifest == *manifest_id.as_bytes())
        .expect("carrier manifest in snapshot")
        .holders;
    holders.sort_unstable_by_key(|holder| holder.holder);
    let mut expected = vec![
        dynamo_kv_router::carrier_feed::HolderSnapshot {
            holder: lanes[0].as_u128(),
            hashes: hashes.clone(),
        },
        dynamo_kv_router::carrier_feed::HolderSnapshot {
            holder: lanes[1].as_u128(),
            hashes: vec![hashes[0]],
        },
    ];
    expected.sort_unstable_by_key(|holder| holder.holder);
    assert_eq!(holders, expected, "the feed reports each lane apart");

    let resp: Value = http
        .post(format!("{base}/v1/ext/indexer/query"))
        .json(&serde_json::json!({ "manifest": manifest_id, "hashes": hashes }))
        .send()
        .await
        .expect("POST query")
        .json()
        .await
        .expect("query json");
    assert_eq!(resp["hit"]["position"].as_u64(), Some(2));
    assert_eq!(
        instances(&resp["hit"]),
        vec![instance.as_u128().to_string()]
    );

    server.shutdown().await.expect("shutdown");
}
