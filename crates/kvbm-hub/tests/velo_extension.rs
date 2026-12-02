// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::http::StatusCode;
use axum::routing::{get, post};
use kvbm_hub::velo_hub::store::Removal;
use kvbm_hub::velo_hub::{Committed, Extension, RegistrationView, Rejection, Txn};
use kvbm_hub::{HubConfigResponse, test_hub};

#[derive(Default)]
struct CustomExtension {
    registered: AtomicUsize,
}

impl CustomExtension {
    fn public(self: Arc<Self>) -> Router {
        Router::new().route("/ping", get(|| async { StatusCode::OK }))
    }

    fn control(self: Arc<Self>) -> Router {
        Router::new().route("/apply", post(|| async { StatusCode::OK }))
    }
}

impl Extension for CustomExtension {
    const NAME: &'static str = "custom-ext";
    type Registration = ();
    type Staged = ();

    fn admit(
        &self,
        _view: &RegistrationView<'_>,
        _payload: Option<&Self::Registration>,
    ) -> Result<(), Rejection> {
        Ok(())
    }

    async fn prepare(
        &self,
        _txn: &Txn<'_>,
        _payload: Option<Self::Registration>,
    ) -> Result<Self::Staged, Rejection> {
        Ok(())
    }

    fn commit(&self, _staged: Self::Staged, _registration: &Committed<'_>) {}

    async fn on_registered(&self, _registration: &Committed<'_>) {
        self.registered.fetch_add(1, Ordering::SeqCst);
    }

    fn on_removed(&self, _removal: Removal) {}

    fn public_routes(self: Arc<Self>) -> Router {
        self.public()
    }

    fn control_routes(self: Arc<Self>) -> Router {
        self.control()
    }
}

#[tokio::test]
async fn plain_velo_extension_mounts_outside_the_kvbm_aggregate() {
    let extension = Arc::new(CustomExtension::default());
    let server =
        test_hub::serve(kvbm_hub::create_server_builder().velo_extension(Arc::clone(&extension)))
            .await;
    let http = reqwest::Client::new();
    let discovery = format!("http://{}", server.discovery_addr());
    let control = format!("http://{}", server.control_addr());

    let ping = http
        .get(format!("{discovery}/v1/ext/custom-ext/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(ping.status(), 200);

    let apply = http
        .post(format!("{control}/v1/ext/custom-ext/apply"))
        .send()
        .await
        .unwrap();
    assert_eq!(apply.status(), 200);

    let wrong_port = http
        .post(format!("{discovery}/v1/ext/custom-ext/apply"))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_port.status(), 404);

    let config: HubConfigResponse = http
        .get(format!(
            "{discovery}{}",
            kvbm_hub::protocol::paths::HUB_CONFIG
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        config
            .features
            .iter()
            .all(|feature| feature.key.as_str() != "custom-ext")
    );

    let client = test_hub::client(&server);
    test_hub::register(&client, test_hub::peer(), &[])
        .await
        .unwrap();
    assert_eq!(extension.registered.load(Ordering::SeqCst), 1);

    server.shutdown().await.unwrap();
}
