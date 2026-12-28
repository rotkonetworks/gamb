#!/usr/bin/env bash
# export-trajectories.sh — durable, redacted trajectory exporter for gamb sessions.
#
# Archives Claude-Code-style JSONL sessions from
#   $SOURCE_HOME/projects/*/sessions/*.jsonl     (default ~/.gamb)
#   $P1_HOME/projects/*/sessions/*.jsonl         (default ~/.local/share/glimmer-tickets/gamb-p1-home)
# (including session_for_* sub-agent transcripts) into a durable local archive
# (default ~/.local/share/gamb-trajectories/):
#   sessions/<sha256-of-source-path>.jsonl        redacted, lossless copy
#   sessions/<sha256-of-source-path>.meta.json    compact metadata sidecar
#   manifest.jsonl                                one row per exported session
#   index.jsonl                                   same rows (convenience copy)
#
# Original local sessions are NEVER modified; only redacted copies are
# written. Redaction (jq, streaming, string values only) covers secrets,
# API keys, bearer tokens, private keys, SSH credentials, and private
# RFC1918 / loopback IPs, replacing values with [REDACTED:TYPE] placeholders.
# Secrets are never echoed.
#
# Metadata per session: model, repo, exit_ok, tokens, is_subagent, ts
# (unix-ms of the first timestamped record), plus line/byte counts.
#
# Usage:  export-trajectories.sh [--dry-run] [--check-only]
#             [--archive DIR] [--source-home DIR] [--p1-home DIR]
#             [--limit N] [--pattern GLOB] [--jobs N] [--no-index]
#
# ZERO Python: pure bash + jq + coreutils (sha256sum, wc, grep, find).
set -euo pipefail
export LC_ALL=C

ARCHIVE_DIR="${GAMB_TRAJECTORIES_DIR:-$HOME/.local/share/gamb-trajectories}"
SOURCE_HOME="${GAMB_SOURCE_HOME:-$HOME/.gamb}"
P1_HOME="${GAMB_P1_HOME:-$HOME/.local/share/glimmer-tickets/gamb-p1-home}"
DRY_RUN=0; LIMIT=0; PATTERN='*'; JOBS="${GAMB_EXPORT_JOBS:-4}"
WRITE_INDEX=1; CHECK_ONLY=0
DEFAULT_MODEL="${GAMB_MODEL:-}"

usage() {
    cat <<'EOF'
Usage: export-trajectories.sh [options]
  --dry-run           Print the plan only; write nothing.
  --check-only        Verify an existing archive; write nothing.
  --archive DIR       Archive root (default: ~/.local/share/gamb-trajectories).
  --source-home DIR   Main session home (default: ~/.gamb).
  --p1-home DIR       P1 session home (default: ~/.local/share/glimmer-tickets/gamb-p1-home).
  --limit N           Export at most N sessions (smoke test).
  --pattern GLOB      Only session filenames matching GLOB (e.g. 'session_for_*').
  --jobs N            Parallel workers (default: 4; 1 = sequential).
  --no-index          Skip writing index.jsonl (still writes manifest.jsonl).
  --help              Show this help.
EOF
}

command -v jq >/dev/null 2>&1 || { printf 'error: jq is required\n' >&2; exit 2; }
command -v sha256sum >/dev/null 2>&1 || { printf 'error: sha256sum is required\n' >&2; exit 2; }
[[ "$JOBS" =~ ^[0-9]+$ && $JOBS -ge 1 ]] || { printf 'error: --jobs must be a positive integer\n' >&2; exit 2; }
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { printf 'error: --limit must be a non-negative integer\n' >&2; exit 2; }

# Default model: env first, then the first top-level-ish `model = "..."` in a
# config.toml under either home (sessions rarely carry a model field).
if [[ -z "$DEFAULT_MODEL" ]]; then
    for cfg in "$P1_HOME/config.toml" "$SOURCE_HOME/config.toml"; do
        [[ -f "$cfg" ]] || continue
        DEFAULT_MODEL="$(awk -F'"' '/^model[ \t]*=/ {print $2; exit}' "$cfg")"
        [[ -n "$DEFAULT_MODEL" ]] && break
    done
fi
DEFAULT_MODEL="${DEFAULT_MODEL:-unknown}"

# ---------------------------------------------------------------------------
# Redaction program (written once to a temp file; read-only for workers).
# ---------------------------------------------------------------------------
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/gamb-export.XXXXXX")"
trap 'rm -rf "$WORKDIR"' EXIT
REDACT_JQ="$WORKDIR/redact.jq"
cat > "$REDACT_JQ" <<'JQ'
def red:
  (((. // "") | tostring)
    | gsub("-----BEGIN [A-Z ]*PRIVATE KEY-----"; "[REDACTED:PRIVATE_KEY]")
    | gsub("-----END [A-Z ]*PRIVATE KEY-----"; "[REDACTED:PRIVATE_KEY]")
    | gsub("(?i)[?&](?:token|key|api_key|access_token|refresh_token|secret|password|passwd|pwd|auth)=[^&\\s\"'\\\\]+"; "?[REDACTED:SECRET]")
    | gsub("(?i)Authorization[\"' ]*[:=][\"' ]*(?:Bearer|Basic|Token|Digest)[ ]+[^\"'\\s,]+"; "Authorization: [REDACTED:TOKEN]")
    | gsub("(?i)\\b(?:Bearer|Token)[ ][A-Za-z0-9._~+/=-]+"; "Bearer [REDACTED:TOKEN]")
    | gsub("(?i)\"(?:[A-Za-z0-9_.-]*(?:api[_-]?key|secret|password|passwd|pwd|access[_-]?token|refresh[_-]?token|auth[_-]?token|private[_-]?key|client[_-]?secret|session[_-]?key|signing[_-]?key|encryption[_-]?key|secret[_-]?key|master[_-]?key|private[_-]?key)[A-Za-z0-9_.-]*)[ ]*:[ ]*\"[^\"]*\""; "\"[REDACTED:SECRET]\"")
    | gsub("(?i)\\b(?:[A-Za-z0-9_]*(?:API_?KEY|SECRET|PASSWORD|PASSWD|PWD|ACCESS_?TOKEN|REFRESH_?TOKEN|AUTH_?TOKEN|PRIVATE_?KEY|CLIENT_?SECRET|SESSION_?KEY|SIGNING_?KEY|ENCRYPTION_?KEY|SECRET_?KEY|MASTER_?KEY)[A-Za-z0-9_]*)[ ]*[:=][ ]*[^\\s\"'`,;]+"; "[REDACTED:SECRET]")
    | gsub("sk-ant-[A-Za-z0-9_-]{8,}"; "[REDACTED:ANTHROPIC_KEY]")
    | gsub("sk-[A-Za-z0-9_-]{20,}"; "[REDACTED:API_KEY]")
    | gsub("gh[pousr]_[A-Za-z0-9]{20,}"; "[REDACTED:GITHUB_TOKEN]")
    | gsub("xox[bpas]-[A-Za-z0-9-]{10,}"; "[REDACTED:SLACK_TOKEN]")
    | gsub("\\bAKIA[0-9A-Z]{16,}\\b"; "[REDACTED:AWS_KEY_ID]")
    | gsub("\\bASIA[0-9A-Z]{16,}\\b"; "[REDACTED:AWS_KEY_ID]")
    | gsub("(?i)\\b(?:access|secret|session)_key[_-]?id\\b[ ]*[:=][ ]*[A-Za-z0-9/_+=]{20,}"; "[REDACTED:AWS_KEY]")
    | gsub("ssh-rsa[ ]+[A-Za-z0-9+/=]+"; "ssh-rsa [REDACTED:SSH_KEY]")
    | gsub("ssh-ed25519[ ]+[A-Za-z0-9+/=]+"; "ssh-ed25519 [REDACTED:SSH_KEY]")
    | gsub("ecdsa-sha2-nistp[0-9]+[ ]+[A-Za-z0-9+/=]+"; "ecdsa-sha2-nistp256 [REDACTED:SSH_KEY]")
    | gsub("(?i)(?:sshpass|SSHPASS|SSH_PASSWORD)[ ]*[:=][ ]*[^\\s\"'`,;]+"; "SSHPASS=[REDACTED:SECRET]")
    | gsub("\\b10\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}\\b"; "[REDACTED:RFC1918_IP]")
    | gsub("\\b192\\.168\\.[0-9]{1,3}\\.[0-9]{1,3}\\b"; "[REDACTED:RFC1918_IP]")
    | gsub("\\b172\\.(?:1[6-9]|2[0-9]|3[01])\\.[0-9]{1,3}\\.[0-9]{1,3}\\b"; "[REDACTED:RFC1918_IP]")
    | gsub("(?i)\\b(?:localhost|127\\.0\\.0\\.1|::1)\\b"; "[REDACTED:LOCALHOST]")
  );
def walk:
  if type == "string" then red
  elif type == "array" then map(walk)
  elif type == "object" then with_entries(.value |= walk)
  else . end;
walk
JQ

# Leak self-check pattern: known secret markers that must never survive.
LEAK_RE='sk-ant-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[bpas]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16,}|ASIA[0-9A-Z]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer [A-Za-z0-9._~+/=-]{16,}'

# compute_meta SRC DEST — compact metadata object (see header). Writes DEST.
compute_meta() {
    local src="$1" dest="$2" tmp model repo ts tokens_json exit_ok lines bytes is_sub
    tmp="$(mktemp "$WORKDIR/meta.XXXXXX")"
    model="$(jq -rn --arg def "$DEFAULT_MODEL" \
        '[inputs | (.model // .msg.model // empty)] | if length > 0 then .[0] else $def end' \
        "$src" 2>/dev/null || printf '%s' "$DEFAULT_MODEL")"
    repo="$(basename "$(dirname "$(dirname "$src")")")"
    ts="$(jq -rn '[inputs | (.ts // .msg.ts? // empty)] | first // 0' "$src" 2>/dev/null || printf '0')"
    tokens_json="$(jq -rn '
        def unwrap: .msg // .;
        [inputs | unwrap | select(.type == "token_usage")]
        | if length == 0 then {input: 0, output: 0, cached_input: 0, context: 0, total: 0}
          else (last) as $l | {input: ($l.total_input_tokens // 0),
              output: ($l.total_output_tokens // 0),
              cached_input: ($l.total_cached_input_tokens // 0),
              context: ($l.context_tokens // 0),
              total: (($l.total_input_tokens // 0) + ($l.total_output_tokens // 0))} end' \
        "$src" 2>/dev/null || printf '{"input":0,"output":0,"cached_input":0,"context":0,"total":0}')"
    exit_ok="$(jq -rn '
        def bad: (((.exit_code? // .msg.exit_code? // null) as $e | $e != null and $e != 0)
                  or ((.exit_ok // .msg.exit_ok // true) == false)
                  or ((.status // .msg.status // "") == "error"));
        [inputs] | if any(bad) then false else true end' \
        "$src" 2>/dev/null || printf 'true')"
    lines="$(wc -l < "$src" | tr -d ' ')"
    bytes="$(wc -c < "$src" | tr -d ' ')"
    case "$(basename "$src")" in session_for_*) is_sub=true ;; *) is_sub=false ;; esac
    jq -cn --arg model "$model" --arg repo "$repo" --argjson exit_ok "$exit_ok" \
        --argjson ts "$ts" --argjson tokens "$tokens_json" --argjson lines "$lines" \
        --argjson bytes "$bytes" --argjson is_subagent "$is_sub" \
        '{model: $model, repo: $repo, exit_ok: $exit_ok, ts: $ts, tokens: $tokens,
          is_subagent: $is_subagent, lines: $lines, bytes: $bytes,
          schema: "gamb-trajectory/v1"}' > "$tmp" || return 1
    jq -e . >/dev/null 2>&1 < "$tmp" || { rm -f "$tmp"; return 1; }
    mv "$tmp" "$dest"
}

# export_one SRC DEST META — redacted, lossless copy + metadata sidecar.
export_one() {
    local src="$1" dest="$2" meta="$3"
    if jq -e -c . "$src" >/dev/null 2>&1; then
        jq -c -f "$REDACT_JQ" "$src" > "$dest" \
            || { printf 'error: redaction failed for %s\n' "$src" >&2; return 1; }
    else
        # Invalid-JSONL fallback: still lossless and still redacted, line by line.
        : > "$dest"
        while IFS= read -r line || [[ -n "$line" ]]; do
            printf '%s\n' "$line" | jq -c -R -f "$REDACT_JQ" >> "$dest" \
                || printf '%s\n' "$line" >> "$dest"
        done < "$src"
    fi
    [[ -s "$dest" ]] || { printf 'error: empty export for %s\n' "$src" >&2; return 1; }
    if grep -Eq "$LEAK_RE" "$dest"; then
        printf 'error: redacted output for %s still contains secret markers; refusing\n' "$src" >&2
        return 1
    fi
    compute_meta "$src" "$meta"
}

# discover — candidate sessions, one per line, sorted; skips *.events.jsonl.
discover() {
    local home
    for home in "$SOURCE_HOME" "$P1_HOME"; do
        [[ -d "$home/projects" ]] || continue
        while IFS= read -r f; do
            [[ "$(basename "$f")" == *.events.jsonl ]] && continue
            case "$(basename "$f")" in $PATTERN) printf '%s\n' "$f" ;; esac
        done < <(find "$home/projects" -type f -name '*.jsonl' -print 2>/dev/null | LC_ALL=C sort)
    done
}

# --worker SRC DEST META: internal parallel entry point (re-invokes this
# script; REDACT_JQ / WORKDIR are re-created per invocation). Handled before
# option parsing; the functions above must be defined first.
if [[ "${1:-}" == "--worker" ]]; then
    shift
    export_one "$1" "$2" "$3"
    exit $?
fi

while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --check-only) CHECK_ONLY=1 ;;
        --no-index) WRITE_INDEX=0 ;;
        --archive) ARCHIVE_DIR="${2:?--archive requires a value}"; shift ;;
        --source-home) SOURCE_HOME="${2:?--source-home requires a value}"; shift ;;
        --p1-home) P1_HOME="${2:?--p1-home requires a value}"; shift ;;
        --limit) LIMIT="${2:?--limit requires a value}"; shift ;;
        --pattern) PATTERN="${2:?--pattern requires a value}"; shift ;;
        --jobs) JOBS="${2:?--jobs requires a value}"; shift ;;
        --help) usage; exit 0 ;;
        *) printf 'error: unknown option: %s (see --help)\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

# ---------------------------------------------------------------------------
# --check-only: verify an existing archive without writing.
# ---------------------------------------------------------------------------
if ((CHECK_ONLY)); then
    sessions_dir="$ARCHIVE_DIR/sessions"
    [[ -d "$sessions_dir" ]] || { printf 'check: FAIL — no sessions dir: %s\n' "$sessions_dir" >&2; exit 1; }
    [[ -f "$ARCHIVE_DIR/manifest.jsonl" ]] || { printf 'check: FAIL — no manifest.jsonl\n' >&2; exit 1; }
    [[ -f "$ARCHIVE_DIR/index.jsonl" ]] || { printf 'check: FAIL — no index.jsonl\n' >&2; exit 1; }
    n_sessions="$(find "$sessions_dir" -maxdepth 1 -type f -name '*.jsonl' | wc -l | tr -d ' ')"
    n_meta="$(find "$sessions_dir" -maxdepth 1 -type f -name '*.meta.json' | wc -l | tr -d ' ')"
    n_manifest="$(wc -l < "$ARCHIVE_DIR/manifest.jsonl" | tr -d ' ')"
    printf 'check: sessions=%s meta=%s manifest_rows=%s\n' "$n_sessions" "$n_meta" "$n_manifest"
    (( n_sessions > 0 )) || { printf 'check: FAIL — empty archive\n' >&2; exit 1; }
    (( n_sessions == n_meta )) || { printf 'check: FAIL — meta count != session count\n' >&2; exit 1; }
    (( n_sessions == n_manifest )) || { printf 'check: FAIL — manifest rows != session count\n' >&2; exit 1; }
    grep -qEq "$LEAK_RE" "$sessions_dir"/*.jsonl 2>/dev/null \
        && { printf 'check: FAIL — secret markers found in exported sessions\n' >&2; exit 1; } || true
    printf 'check: PASS\n'
    exit 0
fi

mapfile -t sources < <(discover)
(( ${#sources[@]} > 0 )) || { printf 'error: no sessions discovered under %s or %s\n' "$SOURCE_HOME" "$P1_HOME" >&2; exit 1; }
if (( LIMIT > 0 && ${#sources[@]} > LIMIT )); then sources=("${sources[@]:0:$LIMIT}"); fi

declare -a dests metas
for src in "${sources[@]}"; do
    digest="$(printf '%s' "$src" | sha256sum | awk '{print $1}')"
    dests+=("$ARCHIVE_DIR/sessions/$digest.jsonl")
    metas+=("$ARCHIVE_DIR/sessions/$digest.meta.json")
done

if (( DRY_RUN )); then
    printf 'dry-run: archive=%s sessions=%s jobs=%s\n' "$ARCHIVE_DIR" "${#sources[@]}" "$JOBS"
    for i in "${!sources[@]}"; do printf 'dry-run: %s -> %s\n' "${sources[$i]}" "${dests[$i]}"; done
    exit 0
fi

mkdir -p "$ARCHIVE_DIR/sessions"
if (( JOBS > 1 && ${#sources[@]} > 1 )); then
    plan="$WORKDIR/plan.tsv"
    for i in "${!sources[@]}"; do printf '%s\t%s\t%s\n' "${sources[$i]}" "${dests[$i]}" "${metas[$i]}" >> "$plan"; done
    xargs -d '\n' -P "$JOBS" -I{} bash -c \
        'IFS="$(printf "\t")" read -r s d m <<<"$1"; bash "$2" --worker "$s" "$d" "$m"' _ {} "$0" \
        < "$plan" || { printf 'error: parallel export failed\n' >&2; exit 1; }
else
    for i in "${!sources[@]}"; do
        export_one "${sources[$i]}" "${dests[$i]}" "${metas[$i]}" \
            || { printf 'error: export failed for %s\n' "${sources[$i]}" >&2; exit 1; }
    done
fi

# Manifest last, only on full success: a stale manifest is never mistaken
# for a complete export. Rows are built from the .meta.json sidecars.
manifest_tmp="$WORKDIR/manifest.jsonl"
: > "$manifest_tmp"
for i in "${!sources[@]}"; do
    jq -cn --arg source "${sources[$i]}" --arg file "${dests[$i]}" \
        --arg source_sha256 "$(printf '%s' "${sources[$i]}" | sha256sum | awk '{print $1}')" \
        --slurpfile meta "${metas[$i]}" \
        '$meta[0] + {source: $source, file: $file, source_sha256: $source_sha256}' \
        >> "$manifest_tmp" || { printf 'error: manifest row failed for %s\n' "${sources[$i]}" >&2; exit 1; }
done
mv "$manifest_tmp" "$ARCHIVE_DIR/manifest.jsonl"
if (( WRITE_INDEX )); then cp "$ARCHIVE_DIR/manifest.jsonl" "$ARCHIVE_DIR/index.jsonl"; fi
printf 'exported %s session(s) to %s (manifest: %s)\n' "${#sources[@]}" "$ARCHIVE_DIR" "$ARCHIVE_DIR/manifest.jsonl"
