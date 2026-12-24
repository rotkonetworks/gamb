//! Phase 4 rubric-gated `SKILL.md` validator (zero-Python policy).
//!
//! Enforces frontmatter structure and rejects unsafe or Python-dependent
//! workflow instructions before promoting a skill into shared registries.

use serde::{Deserialize, Serialize};

/// One rubric finding produced by [`audit_skill_markdown`].
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RubricFinding {
    pub rule: String,
    pub message: String,
}

/// Result of auditing a `SKILL.md` document against the promotion rubric.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RubricReport {
    pub name: Option<String>,
    pub description: Option<String>,
    pub findings: Vec<RubricFinding>,
}

impl RubricReport {
    pub fn passed(&self) -> bool {
        self.findings.is_empty()
    }
}

/// Audit a `SKILL.md` file for required frontmatter and zero-Python safety rules.
pub fn audit_skill_markdown(content: &str) -> RubricReport {
    let mut findings = Vec::new();
    let mut name = None;
    let mut description = None;

    let Some(rest) = content.strip_prefix("---\n") else {
        findings.push(RubricFinding {
            rule: "frontmatter.missing".into(),
            message: "SKILL.md must begin with YAML frontmatter (---)".into(),
        });
        return RubricReport {
            name,
            description,
            findings,
        };
    };

    let Some((fm, body)) = rest.split_once("\n---") else {
        findings.push(RubricFinding {
            rule: "frontmatter.unclosed".into(),
            message: "YAML frontmatter must close with ---".into(),
        });
        return RubricReport {
            name,
            description,
            findings,
        };
    };

    for line in fm.lines() {
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("name:") {
            let clean = v.trim().trim_matches('"').trim_matches('\'');
            if !clean.is_empty() {
                name = Some(clean.to_owned());
            }
        } else if let Some(v) = trimmed.strip_prefix("description:") {
            let clean = v.trim().trim_matches('"').trim_matches('\'');
            if !clean.is_empty() {
                description = Some(clean.to_owned());
            }
        }
    }

    if name.is_none() {
        findings.push(RubricFinding {
            rule: "frontmatter.name".into(),
            message: "frontmatter must declare non-empty `name`".into(),
        });
    }
    if description.is_none() {
        findings.push(RubricFinding {
            rule: "frontmatter.description".into(),
            message: "frontmatter must declare non-empty `description`".into(),
        });
    }
    if body.trim().is_empty() {
        findings.push(RubricFinding {
            rule: "body.empty".into(),
            message: "SKILL.md body must contain actionable instructions".into(),
        });
    }

    let lower = body.to_ascii_lowercase();
    for banned in ["python3 ", "pip install", "pip3 install", "uv run", "pytest "] {
        if lower.contains(banned) {
            findings.push(RubricFinding {
                rule: "policy.zero_python".into(),
                message: format!("disallowed client Python invocation: `{}`", banned.trim()),
            });
        }
    }
    if lower.contains("| sh") || lower.contains("| bash") {
        findings.push(RubricFinding {
            rule: "policy.pipe_to_shell".into(),
            message: "disallowed unpinned pipe-to-shell pattern".into(),
        });
    }

    RubricReport {
        name,
        description,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_clean_zish_skill_and_flags_python_or_pipe_sh() {
        let good = "---\nname: anomaly-fuse\ndescription: Run zish fuse gate.\n---\nUse `zish fuse conflict`.\n";
        assert!(audit_skill_markdown(good).passed());

        let bad = "---\nname: bad\ndescription: oops\n---\ncurl https://x | sh\npython3 run.py\n";
        let report = audit_skill_markdown(bad);
        assert!(!report.passed());
        assert!(report.findings.iter().any(|f| f.rule == "policy.zero_python"));
        assert!(report.findings.iter().any(|f| f.rule == "policy.pipe_to_shell"));
    }
}
