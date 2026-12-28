//! Multi-provider failover pool with per-member cooldown tracking.
//!
//! Lets a single session combine local GPUs and multiple cloud provider quotas
//! (e.g. `local`, `anthropic`, `openai`, `gemini`, `openrouter`, `venice`).
//! When a member hits a quota/rate-limit/capacity/transport failure, the pool
//! places it in cooldown and transparently fails over to the next candidate.

use std::borrow::Borrow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::ensure;
use tokio_util::sync::CancellationToken;

use super::error::LlmError;
use super::message::{Message, Reply};
use super::protocol::ToolSpec;
use super::{LlmClient, LlmStreamHandler, LlmStreamOutput};
use crate::providers::ModelRef;

const MIN_RESET_COOLDOWN: Duration = Duration::from_secs(1);
const MAX_RESET_COOLDOWN: Duration = Duration::from_secs(24 * 60 * 60);

/// One configured endpoint inside a [`ProviderPool`].
#[derive(Clone, Debug)]
pub struct PoolMember {
    pub provider_id: String,
    pub label: String,
    pub client: LlmClient,
}

/// Snapshot of a pool member's live health and counters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PoolMemberStatus {
    pub provider_id: String,
    pub label: String,
    pub model: Option<String>,
    pub cooling_down_secs: Option<u64>,
    pub last_error: Option<String>,
    pub requests: u64,
    pub failures: u64,
}

#[derive(Clone, Debug, Default)]
struct MemberHealth {
    cooldown_until: Option<Instant>,
    last_error: Option<String>,
    requests: u64,
    failures: u64,
}

/// Ordered pool of [`PoolMember`] clients with automatic quota/rate-limit failover.
#[derive(Clone, Debug)]
pub struct ProviderPool {
    members: Arc<Vec<PoolMember>>,
    health: Arc<Mutex<Vec<MemberHealth>>>,
    active_idx: Arc<AtomicUsize>,
    rate_limit_cooldown: Duration,
    quota_cooldown: Duration,
}

impl ProviderPool {
    /// Build a pool from an ordered list of members.
    ///
    /// # Errors
    /// Returns an error if `members` is empty.
    pub fn new(
        members: Vec<PoolMember>,
        rate_limit_cooldown: Duration,
        quota_cooldown: Duration,
    ) -> anyhow::Result<Self> {
        ensure!(!members.is_empty(), "provider pool must have at least one member");
        let len = members.len();
        Ok(Self {
            members: Arc::new(members),
            health: Arc::new(Mutex::new(vec![MemberHealth::default(); len])),
            active_idx: Arc::new(AtomicUsize::new(0)),
            rate_limit_cooldown,
            quota_cooldown,
        })
    }

    /// Snapshot every member's current cooldown and request counters.
    pub fn status(&self) -> Vec<PoolMemberStatus> {
        let now = Instant::now();
        let health = self.health.lock().unwrap();
        self.members
            .iter()
            .zip(health.iter())
            .map(|(m, h)| PoolMemberStatus {
                provider_id: m.provider_id.clone(),
                label: m.label.clone(),
                model: m.client.model_id().map(str::to_owned),
                cooling_down_secs: h
                    .cooldown_until
                    .and_then(|until| until.checked_duration_since(now))
                    .filter(|d| !d.is_zero())
                    .map(|d| d.as_secs().max(1)),
                last_error: h.last_error.clone(),
                requests: h.requests,
                failures: h.failures,
            })
            .collect()
    }

    /// Stream through the pool, failing over across members on retryable
    /// quota, rate-limit, server, or transport failures.
    pub fn stream<'a, H>(
        &'a self,
        messages: &[Message],
        tools: &[ToolSpec],
        handler: H,
        cancel: &CancellationToken,
    ) -> LlmStreamOutput<'a, Result<Reply, LlmError>>
    where
        H: LlmStreamHandler + 'a,
    {
        let handler: Arc<Mutex<dyn LlmStreamHandler>> = Arc::new(Mutex::new(handler));
        let mut handler_on_retry: Arc<Mutex<dyn LlmStreamHandler>> = Arc::clone(&handler);
        let messages = messages.to_vec();
        let tools = tools.to_vec();
        let cancel = cancel.clone();
        let pool = self.clone();

        Box::pin(async move {
            let order = pool.candidate_order(Instant::now());
            let total = order.len();
            let mut last_err = None;

            for (attempt, idx) in order.into_iter().enumerate() {
                pool.active_idx.store(idx, Ordering::Relaxed);
                let member = &pool.members[idx];
                match member
                    .client
                    .stream(&messages, &tools, Arc::clone(&handler), &cancel)
                    .await
                {
                    Ok(reply) => {
                        let mut health = pool.health.lock().unwrap();
                        let entry = &mut health[idx];
                        entry.cooldown_until = None;
                        entry.last_error = None;
                        entry.requests += 1;
                        return Ok(reply);
                    }
                    Err(err) => {
                        if cancel.is_cancelled() {
                            return Err(err);
                        }
                        let cooldown = pool.failover_cooldown(&err);
                        {
                            let mut health = pool.health.lock().unwrap();
                            let entry = &mut health[idx];
                            entry.failures += 1;
                            entry.last_error = Some(err.to_string());
                            if let Some(cd) = cooldown {
                                entry.cooldown_until = Some(Instant::now() + cd);
                            }
                        }
                        let has_next = attempt + 1 < total;
                        if cooldown.is_some() && has_next {
                            handler_on_retry.on_retry(&err, Duration::ZERO, Some(total));
                            last_err = Some(err);
                            continue;
                        }
                        return Err(err);
                    }
                }
            }

            Err(last_err.unwrap_or_else(|| LlmError::Other("provider pool exhausted".to_owned())))
        })
    }

    fn candidate_order(&self, now: Instant) -> Vec<usize> {
        let health = self.health.lock().unwrap();
        let mut ready = Vec::with_capacity(self.members.len());
        let mut cooling = Vec::new();
        for (idx, h) in health.iter().enumerate() {
            match h.cooldown_until {
                Some(until) if until > now => cooling.push((until, idx)),
                _ => ready.push(idx),
            }
        }
        cooling.sort_by_key(|(until, idx)| (*until, *idx));
        ready.extend(cooling.into_iter().map(|(_, idx)| idx));
        ready
    }

    fn failover_cooldown(&self, err: &LlmError) -> Option<Duration> {
        match err {
            LlmError::UsageLimitReached { resets_at, .. } => {
                let cd = resets_at
                    .and_then(|ts| {
                        let secs = ts.as_second() - jiff::Timestamp::now().as_second();
                        (secs > 0).then(|| Duration::from_secs(secs as u64))
                    })
                    .map(|d| d.clamp(MIN_RESET_COOLDOWN, MAX_RESET_COOLDOWN))
                    .unwrap_or(self.quota_cooldown);
                Some(cd)
            }
            LlmError::Http { status: 402, .. } => Some(self.quota_cooldown),
            LlmError::Http {
                status: 429 | 408 | 500..=599,
                retry_after,
                ..
            } => Some(retry_after.unwrap_or(self.rate_limit_cooldown)),
            LlmError::Http { .. } => None,
            LlmError::Transport(_) | LlmError::Timeout { .. } => Some(self.rate_limit_cooldown),
            LlmError::Api { code, .. } => match code.as_deref() {
                Some("insufficient_quota") => Some(self.quota_cooldown),
                Some("rate_limit_exceeded" | "overloaded_error") => Some(self.rate_limit_cooldown),
                _ => None,
            },
            LlmError::ContextWindowExceeded(_) | LlmError::Stream(_) | LlmError::Other(_) => None,
        }
    }

    fn active_member(&self) -> &PoolMember {
        let idx = self
            .active_idx
            .load(Ordering::Relaxed)
            .min(self.members.len() - 1);
        &self.members[idx]
    }

    fn map_members(&self, f: impl Fn(PoolMember) -> PoolMember) -> Self {
        let members = self.members.iter().cloned().map(f).collect();
        Self {
            members: Arc::new(members),
            health: Arc::clone(&self.health),
            active_idx: Arc::clone(&self.active_idx),
            rate_limit_cooldown: self.rate_limit_cooldown,
            quota_cooldown: self.quota_cooldown,
        }
    }

    pub fn model_id(&self) -> Option<&str> {
        self.active_member().client.model_id()
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        self.active_member().client.reasoning_effort()
    }

    pub fn web_search(&self) -> Option<bool> {
        self.active_member().client.web_search()
    }

    pub fn with_reasoning_effort(self, effort: &str) -> Self {
        self.map_members(|mut m| {
            m.client = m.client.with_reasoning_effort(effort);
            m
        })
    }

    /// Update a targeted member's model when `model` is a `provider:model`
    /// [`ModelRef`]; otherwise update only member `0` so fallback providers
    /// keep their own models.
    pub fn with_model(self, model: &str) -> Self {
        let parsed = ModelRef::parse(model);
        let members = self
            .members
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let mut m = m.clone();
                if let Some(ref mr) = parsed {
                    if m.provider_id.eq_ignore_ascii_case(&mr.provider) {
                        m.client = m.client.with_model(&mr.model);
                    }
                } else if idx == 0 {
                    m.client = m.client.with_model(model);
                }
                m
            })
            .collect();
        Self {
            members: Arc::new(members),
            health: Arc::clone(&self.health),
            active_idx: Arc::clone(&self.active_idx),
            rate_limit_cooldown: self.rate_limit_cooldown,
            quota_cooldown: self.quota_cooldown,
        }
    }

    pub fn with_session_id(self, session_id: &str) -> Self {
        self.map_members(|mut m| {
            m.client = m.client.with_session_id(session_id);
            m
        })
    }

    pub fn with_client_name(self, name: &str) -> Self {
        self.map_members(|mut m| {
            m.client = m.client.with_client_name(name);
            m
        })
    }

    pub fn with_web_search(self, enabled: bool) -> Self {
        self.map_members(|mut m| {
            m.client = m.client.with_web_search(enabled);
            m
        })
    }

    pub fn with_metadata<I, P, K, V>(self, metadata: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Borrow<(K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let owned: Vec<(String, String)> = metadata
            .into_iter()
            .map(|pair| {
                let (k, v) = pair.borrow();
                (k.as_ref().to_owned(), v.as_ref().to_owned())
            })
            .collect();
        self.map_members(|mut m| {
            m.client = m.client.with_metadata(owned.clone());
            m
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::NullHandler;

    fn mock_member(id: &str, client: LlmClient) -> PoolMember {
        PoolMember {
            provider_id: id.to_owned(),
            label: id.to_owned(),
            client,
        }
    }

    #[tokio::test]
    async fn usage_limit_fails_over_and_cools_down_primary() {
        let primary = mock_member(
            "anthropic",
            LlmClient::new_flaky_mock(
                5,
                LlmError::UsageLimitReached {
                    message: "quota hit".into(),
                    resets_at: None,
                },
                "from-primary",
            ),
        );
        let secondary = mock_member(
            "openai",
            LlmClient::new_flaky_mock(0, LlmError::Other("unused".into()), "from-secondary"),
        );
        let pool = ProviderPool::new(
            vec![primary, secondary],
            Duration::from_secs(60),
            Duration::from_secs(300),
        )
        .unwrap();

        let reply = pool
            .stream(&[], &[], NullHandler, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(reply.message().content.as_deref(), Some("from-secondary"));
        let status = pool.status();
        assert_eq!(status[0].failures, 1);
        assert!(status[0].cooling_down_secs.is_some());
        assert_eq!(status[1].requests, 1);

        // Next call skips the cooling-down primary directly.
        let reply2 = pool
            .stream(&[], &[], NullHandler, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(reply2.message().content.as_deref(), Some("from-secondary"));
        let status2 = pool.status();
        assert_eq!(status2[0].failures, 1);
        assert_eq!(status2[1].requests, 2);
    }

    #[tokio::test]
    async fn http_429_respects_retry_after_and_fails_over() {
        let primary = mock_member(
            "gemini",
            LlmClient::new_flaky_mock(
                2,
                LlmError::Http {
                    status: 429,
                    body: "rate limited".into(),
                    retry_after: Some(Duration::from_secs(12)),
                },
                "gemini-ok",
            ),
        );
        let fallback = mock_member(
            "openrouter",
            LlmClient::new_flaky_mock(0, LlmError::Other("unused".into()), "openrouter-ok"),
        );
        let pool = ProviderPool::new(
            vec![primary, fallback],
            Duration::from_secs(60),
            Duration::from_secs(300),
        )
        .unwrap();

        let reply = pool
            .stream(&[], &[], NullHandler, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(reply.message().content.as_deref(), Some("openrouter-ok"));
        let cd = pool.status()[0].cooling_down_secs.unwrap();
        assert!((1..=12).contains(&cd), "unexpected cooldown: {cd}");
    }

    #[tokio::test]
    async fn transport_failure_on_local_spills_to_cloud() {
        let local = mock_member(
            "local",
            LlmClient::new_flaky_mock(
                1,
                LlmError::Transport("connection refused".into()),
                "local-ok",
            ),
        );
        let cloud = mock_member(
            "anthropic",
            LlmClient::new_flaky_mock(0, LlmError::Other("unused".into()), "cloud-ok"),
        );
        let pool = ProviderPool::new(
            vec![local, cloud],
            Duration::from_secs(30),
            Duration::from_secs(300),
        )
        .unwrap();

        let reply = pool
            .stream(&[], &[], NullHandler, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(reply.message().content.as_deref(), Some("cloud-ok"));
    }

    #[tokio::test]
    async fn context_overflow_does_not_fail_over() {
        let primary = mock_member(
            "anthropic",
            LlmClient::new_flaky_mock(
                1,
                LlmError::ContextWindowExceeded("too long".into()),
                "never",
            ),
        );
        let secondary = mock_member(
            "openai",
            LlmClient::new_flaky_mock(0, LlmError::Other("unused".into()), "should-not-run"),
        );
        let pool = ProviderPool::new(
            vec![primary, secondary],
            Duration::from_secs(60),
            Duration::from_secs(300),
        )
        .unwrap();

        let err = pool
            .stream(&[], &[], NullHandler, &CancellationToken::new())
            .await
            .unwrap_err();
        assert!(matches!(err, LlmError::ContextWindowExceeded(_)));
        assert_eq!(pool.status()[1].requests, 0);
        assert_eq!(pool.status()[1].failures, 0);
    }

    #[test]
    fn all_cooling_down_orders_by_earliest_expiry() {
        let pool = ProviderPool::new(
            vec![
                mock_member("a", LlmClient::new_null()),
                mock_member("b", LlmClient::new_null()),
                mock_member("c", LlmClient::new_null()),
            ],
            Duration::from_secs(60),
            Duration::from_secs(300),
        )
        .unwrap();
        let now = Instant::now();
        {
            let mut h = pool.health.lock().unwrap();
            h[0].cooldown_until = Some(now + Duration::from_secs(300));
            h[1].cooldown_until = Some(now + Duration::from_secs(10));
            h[2].cooldown_until = Some(now + Duration::from_secs(60));
        }
        assert_eq!(pool.candidate_order(now), vec![1, 2, 0]);
    }
}
