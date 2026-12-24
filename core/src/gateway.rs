//! Phase 4 gateway daemon routing primitives.
//!
//! Maps incoming external events (source + topic) onto target `zish bus`
//! channels with explicit allowlisting and hop initialization (`hop = 0`).

use serde::{Deserialize, Serialize};

use crate::fleet::Owner;

/// Declarative route mapping an external trigger to a `zish bus` channel.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct GatewayRoute {
    pub id: String,
    pub source: String,
    pub topic: String,
    pub target_channel: String,
    pub owner: Owner,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

const fn default_true() -> bool {
    true
}

/// Incoming event envelope evaluated by [`match_route`].
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct GatewayEvent {
    pub source: String,
    pub topic: String,
    pub payload: String,
}

/// Validated dispatch target ready to publish on `zish bus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchPlan {
    pub route_id: String,
    pub channel: String,
    pub from: String,
    pub hop: u32,
    pub text: String,
}

/// Match an incoming event against enabled allowlisted routes (fail-closed).
pub fn match_route(routes: &[GatewayRoute], event: &GatewayEvent) -> Option<DispatchPlan> {
    let route = routes
        .iter()
        .find(|r| r.enabled && r.source == event.source && r.topic == event.topic)?;
    if route.target_channel.trim().is_empty()
        || route.target_channel.contains('/')
        || route.target_channel.contains("..")
    {
        return None;
    }
    Some(DispatchPlan {
        route_id: route.id.clone(),
        channel: route.target_channel.clone(),
        from: format!("gateway:{}", route.source),
        hop: 0,
        text: event.payload.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_enabled_exact_match_only_and_rejects_traversal() {
        let routes = vec![
            GatewayRoute {
                id: "gh-pr".into(),
                source: "github".into(),
                topic: "pull_request".into(),
                target_channel: "reviews".into(),
                owner: Owner::Shared,
                enabled: true,
            },
            GatewayRoute {
                id: "disabled".into(),
                source: "cron".into(),
                topic: "nightly".into(),
                target_channel: "ops".into(),
                owner: Owner::Shared,
                enabled: false,
            },
        ];
        let hit = match_route(
            &routes,
            &GatewayEvent {
                source: "github".into(),
                topic: "pull_request".into(),
                payload: "PR #42".into(),
            },
        )
        .unwrap();
        assert_eq!(hit.channel, "reviews");
        assert_eq!(hit.hop, 0);
        assert!(match_route(
            &routes,
            &GatewayEvent {
                source: "cron".into(),
                topic: "nightly".into(),
                payload: "tick".into(),
            },
        )
        .is_none());
    }
}
