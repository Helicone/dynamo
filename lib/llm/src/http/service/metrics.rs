// SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::{extract::State, http::StatusCode, response::IntoResponse, routing::get, Router};
use prometheus::{Encoder, HistogramOpts, HistogramVec, IntCounterVec, IntGaugeVec, Opts};
use reqwest::Client;
use serde::Serialize;
use std::{
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::spawn;

pub use prometheus::Registry;

use super::RouteDoc;

/// Value for the `status` label in the request counter for successful requests
pub const REQUEST_STATUS_SUCCESS: &str = "success";

/// Value for the `status` label in the request counter if the request failed
pub const REQUEST_STATUS_ERROR: &str = "error";

/// Partial value for the `type` label in the request counter for streaming requests
pub const REQUEST_TYPE_STREAM: &str = "stream";

/// Partial value for the `type` label in the request counter for unary requests
pub const REQUEST_TYPE_UNARY: &str = "unary";

/// Request data for external observability integration
#[derive(Serialize)]
pub struct HeliconeProviderRequest {
    pub url: String,
    pub json: serde_json::Value,
    pub meta: serde_json::Value,
}

/// Response data for external observability integration
#[derive(Serialize)]
pub struct HeliconeProviderResponse {
    pub json: serde_json::Value,
    pub status: u16,
    pub headers: serde_json::Value,
}

/// Timing information for request/response cycle
#[derive(Serialize)]
pub struct HeliconeTiming {
    #[serde(rename = "startTime")]
    pub start_time: String,
    #[serde(rename = "endTime")]
    pub end_time: String,
    #[serde(rename = "timeToFirstToken")]
    pub time_to_first_token: Option<u64>,
}

/// Complete trace data for external observability integration
#[derive(Serialize)]
pub struct HeliconeTrace {
    #[serde(rename = "providerRequest")]
    pub provider_request: HeliconeProviderRequest,
    #[serde(rename = "providerResponse", skip_serializing_if = "Option::is_none")]
    pub provider_response: Option<HeliconeProviderResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timing: Option<HeliconeTiming>,
    pub provider: String,
}

/// Logger for external observability integration
#[derive(Clone)]
pub struct HeliconeLogger {
    client: Client,
    endpoint: String,
    api_key: Option<String>,
    enabled: bool,
}

impl HeliconeLogger {
    pub fn new(endpoint: Option<String>) -> Self {
        let endpoint = endpoint.unwrap_or_default();
        let api_key = std::env::var("HELICONE_API_KEY").ok();
        let enabled = !endpoint.is_empty();
        
        if enabled {
            tracing::debug!("Helicone logger initialized: endpoint={}, has_api_key={}", endpoint, api_key.is_some());
        }
        
        Self {
            client: Client::new(),
            endpoint,
            api_key,
            enabled,
        }
    }

    pub fn log_async(&self, trace: HeliconeTrace) {
        if !self.enabled {
            return;
        }

        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        let api_key = self.api_key.clone();
        
        spawn(async move {
            let mut request = client
                .post(&endpoint)
                .header("Content-Type", "application/json");
                
            // Add Authorization header if API key is available
            if let Some(key) = api_key {
                request = request.header("Authorization", format!("Bearer {}", key));
            }
            
            match request.json(&trace).send().await {
                Ok(response) => {
                    if response.status().is_success() {
                        tracing::debug!("Sent Helicone trace successfully");
                    } else {
                        tracing::warn!("Helicone trace request failed with status: {}", response.status());
                    }
                }
                Err(e) => {
                    tracing::error!("Failed to send Helicone trace: {}", e);
                }
            }
        });
    }
}

pub struct Metrics {
    request_counter: IntCounterVec,
    inflight_gauge: IntGaugeVec,
    request_duration: HistogramVec,
    input_sequence_length: HistogramVec,
    output_sequence_length: HistogramVec,
    time_to_first_token: HistogramVec,
    inter_token_latency: HistogramVec,
    helicone_logger: HeliconeLogger,
}

/// RAII object for inflight gauge and request counters
/// If this object is dropped without calling `mark_ok`, then the request will increment
/// the request counter with the `status` label with [`REQUEST_STATUS_ERROR`]; otherwise, it will increment
/// the counter with `status` label [`REQUEST_STATUS_SUCCESS`]
pub struct InflightGuard {
    metrics: Arc<Metrics>,
    model: String,
    endpoint: Endpoint,
    request_type: RequestType,
    status: Status,
    timer: Instant,
}

/// Requests will be logged by the type of endpoint hit
/// This will include llamastack in the future
pub enum Endpoint {
    /// OAI Completions
    Completions,

    /// OAI Chat Completions
    ChatCompletions,

    /// OAI Embeddings
    Embeddings,

    /// OAI Responses
    Responses,
}

/// Metrics for the HTTP service
pub enum RequestType {
    /// SingleIn / SingleOut
    Unary,

    /// SingleIn / ManyOut
    Stream,
}

/// Status
pub enum Status {
    Success,
    Error,
}

/// Track response-specific metrics
pub struct ResponseMetricCollector {
    metrics: Arc<Metrics>,
    model: String,
    request_id: String,
    start_time: Instant,
    start_timestamp: u64,
    // we use is_first_token to distinguish TTFT from ITL. It is true by default and
    // flipped to false when the first token is returned and TTFT is published.
    is_first_token: bool,
    // we track the last response time so that ITL for the newly returned tokens can
    // be computed.
    last_response_time: Option<Duration>,
    osl: usize,
    // Store the original request data for Helicone logging
    original_request: Option<serde_json::Value>,
    endpoint_url: String,
    time_to_first_token: Option<u64>,
    // Accumulate response chunks to build complete response
    response_chunks: Vec<String>,
    // Track token counts for Helicone logging
    input_tokens: usize,
    total_output_tokens: usize,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new("nv_llm", None)
    }
}

impl Metrics {
    /// Create Metrics with the given prefix and optional Helicone endpoint
    /// The following metrics will be created:
    /// - `{prefix}_http_service_requests_total` - IntCounterVec for the total number of requests processed
    /// - `{prefix}_http_service_inflight_requests` - IntGaugeVec for the number of inflight requests
    /// - `{prefix}_http_service_request_duration_seconds` - HistogramVec for the duration of requests
    /// - `{prefix}_http_service_input_sequence_tokens` - HistogramVec for input sequence length in tokens
    /// - `{prefix}_http_service_output_sequence_tokens` - HistogramVec for output sequence length in tokens
    /// - `{prefix}_http_service_time_to_first_token_seconds` - HistogramVec for time to first token in seconds
    /// - `{prefix}_http_service_inter_token_latency_seconds` - HistogramVec for inter-token latency in seconds
    pub fn new(prefix: &str, helicone_endpoint: Option<String>) -> Self {
        let request_counter = IntCounterVec::new(
            Opts::new(
                format!("{}_http_service_requests_total", prefix),
                "Total number of LLM requests processed",
            ),
            &["model", "endpoint", "request_type", "status"],
        )
        .unwrap();

        let inflight_gauge = IntGaugeVec::new(
            Opts::new(
                format!("{}_http_service_inflight_requests", prefix),
                "Number of inflight requests",
            ),
            &["model"],
        )
        .unwrap();

        let buckets = vec![0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];

        let request_duration = HistogramVec::new(
            HistogramOpts::new(
                format!("{}_http_service_request_duration_seconds", prefix),
                "Duration of LLM requests",
            )
            .buckets(buckets),
            &["model"],
        )
        .unwrap();

        let input_sequence_length = HistogramVec::new(
            HistogramOpts::new(
                format!("{}_http_service_input_sequence_tokens", prefix),
                "Input sequence length in tokens",
            )
            .buckets(vec![
                0.0, 50.0, 100.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0, 32000.0, 64000.0,
                128000.0,
            ]),
            &["model"],
        )
        .unwrap();

        let output_sequence_length = HistogramVec::new(
            HistogramOpts::new(
                format!("{}_http_service_output_sequence_tokens", prefix),
                "Output sequence length in tokens",
            )
            .buckets(vec![
                0.0, 50.0, 100.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0, 32000.0,
            ]),
            &["model"],
        )
        .unwrap();

        let time_to_first_token = HistogramVec::new(
            HistogramOpts::new(
                format!("{}_http_service_time_to_first_token_seconds", prefix),
                "Time to first token in seconds",
            )
            .buckets(vec![
                0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0,
                60.0, 120.0, 240.0, 480.0,
            ]),
            &["model"],
        )
        .unwrap();

        let inter_token_latency = HistogramVec::new(
            HistogramOpts::new(
                format!("{}_http_service_inter_token_latency_seconds", prefix),
                "Inter-token latency in seconds",
            )
            .buckets(vec![
                0.0, 0.001, 0.005, 0.01, 0.015, 0.02, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0,
            ]),
            &["model"],
        )
        .unwrap();

        Metrics {
            request_counter,
            inflight_gauge,
            request_duration,
            input_sequence_length,
            output_sequence_length,
            time_to_first_token,
            inter_token_latency,
            helicone_logger: HeliconeLogger::new(helicone_endpoint),
        }
    }

    /// Get the number of successful requests for the given dimensions:
    /// - model
    /// - endpoint (completions/chat_completions)
    /// - request type (unary/stream)
    /// - status (success/error)
    pub fn get_request_counter(
        &self,
        model: &str,
        endpoint: &Endpoint,
        request_type: &RequestType,
        status: &Status,
    ) -> u64 {
        self.request_counter
            .with_label_values(&[
                model,
                endpoint.as_str(),
                request_type.as_str(),
                status.as_str(),
            ])
            .get()
    }

    /// Increment the counter for requests for the given dimensions:
    /// - model
    /// - endpoint (completions/chat_completions)
    /// - request type (unary/stream)
    /// - status (success/error)
    fn inc_request_counter(
        &self,
        model: &str,
        endpoint: &Endpoint,
        request_type: &RequestType,
        status: &Status,
    ) {
        self.request_counter
            .with_label_values(&[
                model,
                endpoint.as_str(),
                request_type.as_str(),
                status.as_str(),
            ])
            .inc()
    }

    /// Get the number if inflight requests for the given model
    pub fn get_inflight_count(&self, model: &str) -> i64 {
        self.inflight_gauge.with_label_values(&[model]).get()
    }

    fn inc_inflight_gauge(&self, model: &str) {
        self.inflight_gauge.with_label_values(&[model]).inc()
    }

    fn dec_inflight_gauge(&self, model: &str) {
        self.inflight_gauge.with_label_values(&[model]).dec()
    }

    pub fn register(&self, registry: &Registry) -> Result<(), prometheus::Error> {
        registry.register(Box::new(self.request_counter.clone()))?;
        registry.register(Box::new(self.inflight_gauge.clone()))?;
        registry.register(Box::new(self.request_duration.clone()))?;
        registry.register(Box::new(self.input_sequence_length.clone()))?;
        registry.register(Box::new(self.output_sequence_length.clone()))?;
        registry.register(Box::new(self.time_to_first_token.clone()))?;
        registry.register(Box::new(self.inter_token_latency.clone()))?;
        Ok(())
    }

    /// Create a new [`InflightGuard`] for the given model and annotate if its a streaming request,
    /// and the kind of endpoint that was hit
    ///
    /// The [`InflightGuard`] is an RAII object will handle incrementing the inflight gauge and
    /// request counters.
    pub fn create_inflight_guard(
        self: Arc<Self>,
        model: &str,
        endpoint: Endpoint,
        streaming: bool,
    ) -> InflightGuard {
        let request_type = if streaming {
            RequestType::Stream
        } else {
            RequestType::Unary
        };

        InflightGuard::new(
            self.clone(),
            model.to_string().to_lowercase(),
            endpoint,
            request_type,
        )
    }

    /// Create a new [`ResponseMetricCollector`] for collecting per-response metrics (i.e., TTFT, ITL)
    pub fn create_response_collector(
        self: Arc<Self>, 
        model: &str, 
        request_id: &str,
        original_request: Option<serde_json::Value>,
        endpoint_url: String,
    ) -> ResponseMetricCollector {
        ResponseMetricCollector::new(
            self, 
            model.to_string().to_lowercase(), 
            request_id.to_string(),
            original_request,
            endpoint_url,
        )
    }
}

impl InflightGuard {
    fn new(
        metrics: Arc<Metrics>,
        model: String,
        endpoint: Endpoint,
        request_type: RequestType,
    ) -> Self {
        // Start the timer
        let timer = Instant::now();

        // Increment the inflight gauge when the guard is created
        metrics.inc_inflight_gauge(&model);

        // Return the RAII Guard
        InflightGuard {
            metrics,
            model,
            endpoint,
            request_type,
            status: Status::Error,
            timer,
        }
    }

    pub(crate) fn mark_ok(&mut self) {
        self.status = Status::Success;
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        // Decrement the gauge when the guard is dropped
        self.metrics.dec_inflight_gauge(&self.model);

        // the frequency on incrementing the full request counter is relatively low
        // if we were incrementing the counter on every forward pass, we'd use static CounterVec or
        // discrete counter object without the more costly lookup required for the following calls
        self.metrics.inc_request_counter(
            &self.model,
            &self.endpoint,
            &self.request_type,
            &self.status,
        );

        // Record the duration of the request
        self.metrics
            .request_duration
            .with_label_values(&[&self.model])
            .observe(self.timer.elapsed().as_secs_f64());
    }
}

impl std::fmt::Display for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Endpoint::Completions => write!(f, "completions"),
            Endpoint::ChatCompletions => write!(f, "chat_completions"),
            Endpoint::Embeddings => write!(f, "embeddings"),
            Endpoint::Responses => write!(f, "responses"),
        }
    }
}

impl Endpoint {
    pub fn as_str(&self) -> &'static str {
        match self {
            Endpoint::Completions => "completions",
            Endpoint::ChatCompletions => "chat_completions",
            Endpoint::Embeddings => "embeddings",
            Endpoint::Responses => "responses",
        }
    }
}

impl RequestType {
    pub fn as_str(&self) -> &'static str {
        match self {
            RequestType::Unary => REQUEST_TYPE_UNARY,
            RequestType::Stream => REQUEST_TYPE_STREAM,
        }
    }
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Success => REQUEST_STATUS_SUCCESS,
            Status::Error => REQUEST_STATUS_ERROR,
        }
    }
}

impl ResponseMetricCollector {
    fn new(
        metrics: Arc<Metrics>, 
        model: String, 
        request_id: String,
        original_request: Option<serde_json::Value>,
        endpoint_url: String,
    ) -> Self {
        let start_timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
        
        // Send initial request trace to observability backend if configured
        if let Some(ref request_data) = original_request {
            let trace = HeliconeTrace {
                provider_request: HeliconeProviderRequest {
                    url: endpoint_url.clone(),
                    json: request_data.clone(),
                    meta: serde_json::json!({
                        "helicone-request-id": request_id,
                        "helicone-user-id": "dynamo-user"
                    }),
                },
                provider_response: None,
                timing: None,
                provider: "OPENAI".to_string(),
            };
            
            metrics.helicone_logger.log_async(trace);
        }

        ResponseMetricCollector {
            metrics,
            model,
            request_id,
            start_timestamp,
            is_first_token: true,
            last_response_time: None,
            start_time: Instant::now(),
            osl: 0,
            original_request,
            endpoint_url,
            time_to_first_token: None,
            response_chunks: Vec::new(),
            input_tokens: 0,
            total_output_tokens: 0,
        }
    }

    /// Observe the current output sequence length
    pub fn observe_current_osl(&mut self, osl: usize) {
        self.osl = osl;
    }

    /// Observe a response with input sequence length and number of new tokens
    pub fn observe_response(&mut self, isl: usize, num_tokens: usize) {
        if num_tokens == 0 {
            return;
        }

        // Update token counts for observability
        self.input_tokens = isl;
        self.total_output_tokens += num_tokens;

        if self.is_first_token {
            // NOTE: when there are multiple tokens in the first response,
            // we use the full response time as TTFT and ignore the ITL
            self.is_first_token = false;

            // Capture TTFT on first token
            self.time_to_first_token = Some(self.start_time.elapsed().as_millis() as u64);

            // Publish TTFT
            let ttft = self.start_time.elapsed().as_secs_f64();
            self.metrics
                .time_to_first_token
                .with_label_values(&[&self.model])
                .observe(ttft);

            // Publish ISL
            // TODO: publish ISL as soon as the tokenization process completes
            self.metrics
                .input_sequence_length
                .with_label_values(&[&self.model])
                .observe(isl as f64);
        }

        let current_duration = self.start_time.elapsed();

        if let Some(last_response_time) = self.last_response_time {
            let response_duration = current_duration - last_response_time;
            let itl = response_duration.as_secs_f64() / num_tokens as f64;
            for _ in 0..num_tokens {
                self.metrics
                    .inter_token_latency
                    .with_label_values(&[&self.model])
                    .observe(itl);
            }
        }

        self.last_response_time = Some(current_duration);
    }

    /// Capture response text chunks for building the complete response
    pub fn observe_response_chunk(&mut self, chunk: &str) {
        self.response_chunks.push(chunk.to_string());
    }
}

impl Drop for ResponseMetricCollector {
    fn drop(&mut self) {
        // Publish final OSL when the collector is dropped
        self.metrics
            .output_sequence_length
            .with_label_values(&[&self.model])
            .observe(self.osl as f64);

        // Send complete trace to observability backend with request and response data
        if let Some(ref original_request) = self.original_request {
            let end_timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
            let complete_response = self.response_chunks.join("");
            
            // Build a proper OpenAI-style response
            let response_json = serde_json::json!({
                "id": format!("chatcmpl-{}", &self.request_id[..8]),
                "object": "chat.completion",
                "created": self.start_timestamp / 1000,
                "model": &self.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": complete_response
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": self.input_tokens,
                    "completion_tokens": self.total_output_tokens,
                    "total_tokens": self.input_tokens + self.total_output_tokens
                }
            });

            let trace = HeliconeTrace {
                provider_request: HeliconeProviderRequest {
                    url: self.endpoint_url.clone(),
                    json: original_request.clone(),
                    meta: serde_json::json!({
                        "helicone-request-id": &self.request_id,
                        "helicone-user-id": "dynamo-user"
                    }),
                },
                provider_response: Some(HeliconeProviderResponse {
                    json: response_json,
                    status: 200,
                    headers: serde_json::json!({
                        "content-type": "application/json"
                    }),
                }),
                timing: Some(HeliconeTiming {
                    start_time: (self.start_timestamp / 1000).to_string(),
                    end_time: (end_timestamp / 1000).to_string(),
                    time_to_first_token: self.time_to_first_token,
                }),
                provider: "OPENAI".to_string(),
            };
            
            self.metrics.helicone_logger.log_async(trace);
        }
    }
}

/// Create a new router with the given path
pub fn router(registry: Registry, path: Option<String>) -> (Vec<RouteDoc>, Router) {
    let registry = Arc::new(registry);
    let path = path.unwrap_or_else(|| "/metrics".to_string());
    let doc = RouteDoc::new(axum::http::Method::GET, &path);
    let route = Router::new()
        .route(&path, get(handler_metrics))
        .with_state(registry);
    (vec![doc], route)
}

/// Metrics Handler
async fn handler_metrics(State(registry): State<Arc<Registry>>) -> impl IntoResponse {
    let encoder = prometheus::TextEncoder::new();
    let metric_families = registry.gather();
    let mut buffer = vec![];
    if encoder.encode(&metric_families, &mut buffer).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to encode metrics",
        )
            .into_response();
    }

    let metrics = match String::from_utf8(buffer) {
        Ok(metrics) => metrics,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to encode metrics",
            )
                .into_response()
        }
    };

    (StatusCode::OK, metrics).into_response()
}
