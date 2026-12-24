//! Event-driven wake/hibernate scheduler joining `bus_tail`, `fleet`, and `ask_queue`.
//!
//! Ensembles rest at `EnsembleState::Sleeping` (0 VRAM / 0 live tokens). On each
//! tick, [`poll_once`] checks unread `bus` deltas, enforces cursor advancement
//! and the hop-limit storm breaker, marks woken ensembles `Queued`, and collects
//! only green-edge human escalations from `~/.zish/asks/`.

use std::path::Path;
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::ask_queue::{self, AskEntry};
use crate::bus_tail::{self, BusMessage};
use crate::fleet::{self, EnsembleSpec, EnsembleState, Owner, WakeDecision};

/// One batch of unread `bus` messages that woke a sleeping ensemble.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeBatch {
    pub ensemble_id: String,
    pub channel: String,
    pub messages: Vec<BusMessage>,
    pub new_cursor: String,
}

/// Owned copy of a green-edge escalation item surfaced to the human inbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedEscalation {
    pub ensemble_id: String,
    pub owner: Owner,
    pub ask: AskEntry,
}

/// Host-side resource limits enforced before waking sleeping ensembles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerLimits {
    /// Maximum ensembles allowed in `Queued` or `Running` concurrently.
    pub max_running: usize,
}

impl Default for SchedulerLimits {
    fn default() -> Self {
        Self { max_running: usize::MAX }
    }
}

/// Outcome of a single scheduler poll pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SchedulerReport {
    pub wakes: Vec<WakeBatch>,
    pub dropped_hop_limit: usize,
    pub deferred_for_slots: usize,
    pub blocked_for_budget: usize,
    pub pending_escalations: Vec<OwnedEscalation>,
}

/// Run one non-blocking scheduler pass over `bus_root` and `ask_dir`.
///
/// Updates each woken or hop-dropped ensemble's `cursor` monotonically and flips
/// woken `Sleeping` ensembles to `Queued`.
pub fn poll_once(
    bus_root: &Path,
    ask_dir: &Path,
    ensembles: &mut [EnsembleSpec],
    limit_per_channel: usize,
) -> std::io::Result<SchedulerReport> {
    poll_once_with_limits(
        bus_root,
        ask_dir,
        ensembles,
        limit_per_channel,
        SchedulerLimits::default(),
        |_| true,
    )
}

/// Run one scheduler pass enforcing `limits.max_running` VRAM/slot concurrency
/// and a pre-wake `budget_ok` predicate (exhausted ensembles become `Blocked`
/// without advancing their cursor).
pub fn poll_once_with_limits<B>(
    bus_root: &Path,
    ask_dir: &Path,
    ensembles: &mut [EnsembleSpec],
    limit_per_channel: usize,
    limits: SchedulerLimits,
    mut budget_ok: B,
) -> std::io::Result<SchedulerReport>
where
    B: FnMut(&EnsembleSpec) -> bool,
{
    let mut report = SchedulerReport::default();
    let mut active_slots = ensembles
        .iter()
        .filter(|e| matches!(e.state, EnsembleState::Running | EnsembleState::Queued))
        .count();

    for spec in ensembles.iter_mut() {
        if !matches!(spec.state, EnsembleState::Sleeping | EnsembleState::Queued) {
            continue;
        }
        if spec.state == EnsembleState::Sleeping && !budget_ok(spec) {
            spec.state = EnsembleState::Blocked;
            report.blocked_for_budget += 1;
            continue;
        }
        if spec.state == EnsembleState::Sleeping && active_slots >= limits.max_running {
            report.deferred_for_slots += 1;
            continue;
        }
        let mut next_cursor = spec.cursor.clone();
        let mut woke_any = false;

        for channel in spec.channels.clone() {
            let msgs = bus_tail::read_channel(
                bus_root,
                &channel,
                spec.cursor.as_deref(),
                limit_per_channel,
            )?;
            let mut wake_msgs = Vec::new();
            let mut channel_cursor = spec.cursor.clone();

            for msg in msgs {
                match fleet::wake_decision(spec, &channel, &msg) {
                    WakeDecision::Wake => {
                        advance_cursor(&mut channel_cursor, &msg.cursor);
                        wake_msgs.push(msg);
                    }
                    WakeDecision::DropHopLimit => {
                        // Advance past storm messages so they cannot re-trigger endlessly.
                        advance_cursor(&mut channel_cursor, &msg.cursor);
                        report.dropped_hop_limit += 1;
                    }
                    WakeDecision::IgnoreWrongChannel | WakeDecision::IgnoreSeenCursor => {}
                }
            }

            if let Some(ref c) = channel_cursor {
                advance_cursor(&mut next_cursor, c);
            }
            if !wake_msgs.is_empty() {
                let new_cursor = channel_cursor.unwrap_or_default();
                report.wakes.push(WakeBatch {
                    ensemble_id: spec.id.clone(),
                    channel,
                    messages: wake_msgs,
                    new_cursor,
                });
                woke_any = true;
            }
        }

        if let Some(c) = next_cursor {
            spec.cursor = Some(c);
        }
        if woke_any && spec.state == EnsembleState::Sleeping {
            spec.state = EnsembleState::Queued;
            active_slots += 1;
        }
    }

    let asks = ask_queue::list_pending(ask_dir)?;
    report.pending_escalations = fleet::escalation_inbox(&asks, ensembles)
        .into_iter()
        .map(|item| OwnedEscalation {
            ensemble_id: item.ensemble_id.to_owned(),
            owner: item.owner.clone(),
            ask: item.ask.clone(),
        })
        .collect();

    Ok(report)
}

fn advance_cursor(slot: &mut Option<String>, candidate: &str) {
    let should_replace = slot.as_deref().is_none_or(|cur| candidate > cur);
    if should_replace {
        *slot = Some(candidate.to_owned());
    }
}

/// Periodically invoke [`poll_once`] until `cancel` is triggered, forwarding
/// non-empty [`SchedulerReport`]s to `on_report`.
pub async fn run_loop<F>(
    bus_root: &Path,
    ask_dir: &Path,
    ensembles: &mut [EnsembleSpec],
    interval: Duration,
    limit_per_channel: usize,
    cancel: &CancellationToken,
    mut on_report: F,
) -> std::io::Result<()>
where
    F: FnMut(SchedulerReport),
{
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return Ok(()),
            _ = ticker.tick() => {
                let report = poll_once(bus_root, ask_dir, ensembles, limit_per_channel)?;
                if !report.wakes.is_empty()
                    || report.dropped_hop_limit > 0
                    || !report.pending_escalations.is_empty()
                {
                    on_report(report);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fleet::EscalationPolicy;

    fn write_bus_msg(root: &Path, channel: &str, cursor: &str, body: &str) {
        let dir = root.join(channel);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(cursor), body).unwrap();
    }

    #[test]
    fn poll_once_wakes_drops_hop_storm_and_filters_escalations() {
        let bus = tempfile::tempdir().unwrap();
        let asks = tempfile::tempdir().unwrap();

        write_bus_msg(
            bus.path(),
            "tasks",
            "0000000000000001-000",
            r#"{"ts":1,"from":"captain","hop":1,"text":"build"}"#,
        );
        write_bus_msg(
            bus.path(),
            "tasks",
            "0000000000000002-000",
            r#"{"ts":2,"from":"loop","hop":9,"text":"storm"}"#,
        );
        std::fs::write(
            asks.path().join("captain-01.json"),
            r#"{"question":"Deploy?"}"#,
        )
        .unwrap();
        std::fs::write(
            asks.path().join("worker-01.json"),
            r#"{"question":"Internal?"}"#,
        )
        .unwrap();

        let mut ensembles = vec![
            EnsembleSpec {
                id: "captain".into(),
                owner: Owner::Human("alice".into()),
                escalation: EscalationPolicy::Allow,
                state: EnsembleState::Sleeping,
                channels: vec![],
                cursor: None,
                budget_ref: None,
                slot_id: None,
                max_hop: 8,
            },
            EnsembleSpec {
                id: "worker".into(),
                owner: Owner::Shared,
                escalation: EscalationPolicy::Never,
                state: EnsembleState::Sleeping,
                channels: vec!["tasks".into()],
                cursor: None,
                budget_ref: None,
                slot_id: Some(0),
                max_hop: 8,
            },
        ];

        let report = poll_once(bus.path(), asks.path(), &mut ensembles, 32).unwrap();
        assert_eq!(report.wakes.len(), 1);
        assert_eq!(report.wakes[0].ensemble_id, "worker");
        assert_eq!(report.wakes[0].messages.len(), 1);
        assert_eq!(report.wakes[0].messages[0].text, "build");
        assert_eq!(report.dropped_hop_limit, 1);
        assert_eq!(ensembles[1].state, EnsembleState::Queued);
        assert_eq!(ensembles[1].cursor.as_deref(), Some("0000000000000002-000"));
        assert_eq!(report.pending_escalations.len(), 1);
        assert_eq!(report.pending_escalations[0].ensemble_id, "captain");

        // Second tick sees no new messages and does not re-drop the storm message.
        let report2 = poll_once(bus.path(), asks.path(), &mut ensembles, 32).unwrap();
        assert!(report2.wakes.is_empty());
        assert_eq!(report2.dropped_hop_limit, 0);
    }

    #[test]
    fn enforces_max_running_slots_and_blocks_exhausted_budget() {
        let bus = tempfile::tempdir().unwrap();
        let asks = tempfile::tempdir().unwrap();
        write_bus_msg(
            bus.path(),
            "work",
            "0000000000000001-000",
            r#"{"ts":1,"from":"lead","hop":0,"text":"job"}"#,
        );
        let mk = |id: &str, budget: Option<&str>| EnsembleSpec {
            id: id.into(),
            owner: Owner::Shared,
            escalation: EscalationPolicy::Never,
            state: EnsembleState::Sleeping,
            channels: vec!["work".into()],
            cursor: None,
            budget_ref: budget.map(str::to_owned),
            slot_id: None,
            max_hop: 8,
        };
        let mut ensembles = vec![
            mk("broke", Some("empty")),
            mk("w1", Some("ok")),
            mk("w2", Some("ok")),
        ];
        let report = poll_once_with_limits(
            bus.path(),
            asks.path(),
            &mut ensembles,
            16,
            SchedulerLimits { max_running: 1 },
            |e| e.budget_ref.as_deref() != Some("empty"),
        )
        .unwrap();
        assert_eq!(report.blocked_for_budget, 1);
        assert_eq!(ensembles[0].state, EnsembleState::Blocked);
        assert_eq!(report.wakes.len(), 1);
        assert_eq!(report.wakes[0].ensemble_id, "w1");
        assert_eq!(ensembles[1].state, EnsembleState::Queued);
        assert_eq!(report.deferred_for_slots, 1);
        assert_eq!(ensembles[2].state, EnsembleState::Sleeping);
        assert!(ensembles[2].cursor.is_none());
    }
}
