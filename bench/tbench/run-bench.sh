#!/usr/bin/env bash
set -euo pipefail

# Pure-bash/awk/jq Terminal Bench runner — ZERO Python.
# Usage:
#   run-bench.sh <run_name> <agent> [task_dir=tasks] [timeout_s=120] [effort=low]
# Agents:
#   gamb         -> ~/.local/bin/gamb --provider local --harness gamb --yolo --effort <e> -m <model> exec "<prompt>"
#   gamb-pi      -> ~/.local/bin/gamb --provider local --harness pi   --yolo --effort <e> -m <model> exec "<prompt>"
#   gamb-codex   -> ~/.local/bin/gamb --provider local --harness codex --yolo --effort <e> -m <model> exec "<prompt>"
#   gamb-claude  -> ~/.local/bin/gamb --provider local --harness claude --yolo --effort <e> -m <model> exec "<prompt>"
#   nanocode-pi  -> nanocode-exec exec --harness pi -m <model> --context-window 130816 -t <e> "<prompt>" (via native Rust quic-http-proxy on 127.0.0.1:8096)
#   nanocode-codex -> nanocode-exec exec --harness codex --compact-instructions -m <model> --context-window 130816 -t <e> "<prompt>"

RUN_NAME="${1:?usage: run-bench.sh <run_name> <agent> [task_dir] [timeout_s] [effort] [filter_csv]}"
AGENT="${2:?agent required}"
TASK_SUBDIR="${3:-tasks}"
TIMEOUT_S="${4:-120}"
EFFORT="${5:-low}"
FILTER_CSV="${6:-}"

ROOT="$(cd "$(dirname "$0")" && pwd)"
TASK_DIR="$ROOT/$TASK_SUBDIR"
MODEL="Muse-Glimmer-1.5-30B-EXL3-3.5bpw"
METRICS_URL="http://127.0.0.1:8096/metrics"
RESULTS_DIR="$ROOT/results"
TRACES_DIR="$ROOT/results/${RUN_NAME}-${AGENT}-traces"
OUT_JSONL="$RESULTS_DIR/${RUN_NAME}-${AGENT}.jsonl"

mkdir -p "$RESULTS_DIR" "$TRACES_DIR"
: > "$OUT_JSONL"

metric_val() {
  local key="$1"
  curl -sf --max-time 3 "$METRICS_URL" 2>/dev/null \
    | awk -v k="$key" '$1 == k && !found { val=$2; found=1 } END { print (found ? val : "0") }'
}

wait_idle() {
  local tries=0
  while (( tries < 60 )); do
    local p d
    p=$(metric_val "tabbyapi:requests_processing")
    d=$(metric_val "tabbyapi:requests_deferred")
    if [[ "$p" == "0" && "$d" == "0" ]]; then
      return 0
    fi
    sleep 1
    tries=$((tries + 1))
  done
  echo "[warn] server stayed busy for 60s before task" >&2
}

should_run() {
  local name="$1"
  [[ -z "$FILTER_CSV" ]] && return 0
  echo ",$FILTER_CSV," | grep -q ",$name,"
}

PASSED=0
TOTAL=0
SUM_WALL_MS=0
SUM_PT=0
SUM_CACHED=0
SUM_CT=0

for tpath in "$TASK_DIR"/*; do
  [[ -d "$tpath" ]] || continue
  tname="$(basename "$tpath")"
  should_run "$tname" || continue
  TOTAL=$((TOTAL + 1))

  WORK="$(mktemp -d /tmp/tbench-${tname}.XXXXXX)"
  VLOG="$(mktemp -d /tmp/tbench-log-${tname}.XXXXXX)"
  TRACE="$TRACES_DIR/${tname}.log"
  PROMPT="$(cat "$tpath/instruction.md")"

  (cd "$WORK" && bash "$tpath/setup.sh") >/dev/null 2>&1

  wait_idle
  B_PT=$(metric_val "tabbyapi:prompt_tokens_total")
  B_CA=$(metric_val "tabbyapi:prompt_tokens_cached_total")
  B_CT=$(metric_val "tabbyapi:tokens_predicted_total")
  B_RQ=$(metric_val "tabbyapi:requests_total")

  T0=$(date +%s%3N)
  EXIT_CODE=0
  case "$AGENT" in
    gamb|gamb-pi|gamb-codex|gamb-claude)
      H="${AGENT#gamb-}"
      [[ "$AGENT" == "gamb" ]] && H="gamb"
      (
        cd "$WORK"
        timeout "${TIMEOUT_S}s" /home/alice/.local/bin/gamb \
          --provider local --harness "$H" --model "$MODEL" --effort "$EFFORT" --yolo --no-web-search \
          exec "$PROMPT"
      ) >"$TRACE" 2>&1 || EXIT_CODE=$?
      ;;
    nanocode-pi)
      (
        cd "$WORK"
        NANOCODE_OPENAI_BASE_URL="http://127.0.0.1:8096/v1" \
        NANOCODE_OPENAI_API_KEY="local" \
        timeout "${TIMEOUT_S}s" /home/alice/rotko/nanocode/target/release/nanocode-exec \
          exec --harness pi -m "$MODEL" --context-window 130816 -t "$EFFORT" "$PROMPT"
      ) >"$TRACE" 2>&1 || EXIT_CODE=$?
      ;;
    nanocode-codex)
      (
        cd "$WORK"
        NANOCODE_OPENAI_BASE_URL="http://127.0.0.1:8096/v1" \
        NANOCODE_OPENAI_API_KEY="local" \
        timeout "${TIMEOUT_S}s" /home/alice/rotko/nanocode/target/release/nanocode-exec \
          exec --harness codex --compact-instructions -m "$MODEL" --context-window 130816 -t "$EFFORT" "$PROMPT"
      ) >"$TRACE" 2>&1 || EXIT_CODE=$?
      ;;
    *)
      echo "unknown agent: $AGENT" >&2
      rm -rf "$WORK" "$VLOG"
      exit 2
      ;;
  esac
  T1=$(date +%s%3N)
  WALL_MS=$((T1 - T0))

  sleep 0.3
  A_PT=$(metric_val "tabbyapi:prompt_tokens_total")
  A_CA=$(metric_val "tabbyapi:prompt_tokens_cached_total")
  A_CT=$(metric_val "tabbyapi:tokens_predicted_total")
  A_RQ=$(metric_val "tabbyapi:requests_total")

  D_PT=$(awk -v a="$A_PT" -v b="$B_PT" 'BEGIN{print int(a-b)}')
  D_CA=$(awk -v a="$A_CA" -v b="$B_CA" 'BEGIN{print int(a-b)}')
  D_CT=$(awk -v a="$A_CT" -v b="$B_CT" 'BEGIN{print int(a-b)}')
  D_RQ=$(awk -v a="$A_RQ" -v b="$B_RQ" 'BEGIN{print int(a-b)}')
  CACHE_HIT=$(awk -v ca="$D_CA" -v pt="$D_PT" 'BEGIN{tot=ca+pt; printf "%.1f", (tot>0)?(100.0*ca/tot):0}')

  REWARD=0
  if (cd "$WORK" && NANOEVAL_VERIFIER_LOGS="$VLOG" sh "$tpath/tests/test.sh") >/dev/null 2>&1; then
    REWARD=1
  elif [[ -f "$VLOG/reward.txt" ]] && [[ "$(tr -d ' \r\n' < "$VLOG/reward.txt")" == "1" ]]; then
    REWARD=1
  fi

  STATUS="FAIL"
  if [[ "$REWARD" == "1" ]]; then
    STATUS="PASS"
    PASSED=$((PASSED + 1))
  elif [[ "$EXIT_CODE" == "124" ]]; then
    STATUS="TIMEOUT"
  fi

  SUM_WALL_MS=$((SUM_WALL_MS + WALL_MS))
  SUM_PT=$((SUM_PT + D_PT))
  SUM_CACHED=$((SUM_CACHED + D_CA))
  SUM_CT=$((SUM_CT + D_CT))

  printf '[%s] %-24s %-7s %6.2fs req=%2d pt=%6d cached=%6d (%5.1f%%) out=%5d ec=%d\n' \
    "$AGENT" "$tname" "$STATUS" "$(awk -v w="$WALL_MS" 'BEGIN{print w/1000}')" \
    "$D_RQ" "$D_PT" "$D_CA" "$CACHE_HIT" "$D_CT" "$EXIT_CODE"

  jq -nc \
    --arg run "$RUN_NAME" \
    --arg agent "$AGENT" \
    --arg task "$tname" \
    --arg status "$STATUS" \
    --argjson reward "$REWARD" \
    --argjson exit_code "$EXIT_CODE" \
    --argjson wall_ms "$WALL_MS" \
    --argjson requests "$D_RQ" \
    --argjson prompt_tokens "$D_PT" \
    --argjson cached_tokens "$D_CA" \
    --argjson cache_hit_pct "$CACHE_HIT" \
    --argjson output_tokens "$D_CT" \
    '{run:$run,agent:$agent,task:$task,status:$status,reward:$reward,exit_code:$exit_code,wall_ms:$wall_ms,requests:$requests,prompt_tokens:$prompt_tokens,cached_tokens:$cached_tokens,cache_hit_pct:$cache_hit_pct,output_tokens:$output_tokens}' \
    >> "$OUT_JSONL"

  rm -rf "$WORK" "$VLOG"
done

OVERALL_HIT=$(awk -v ca="$SUM_CACHED" -v pt="$SUM_PT" 'BEGIN{tot=ca+pt; printf "%.1f", (tot>0)?(100.0*ca/tot):0}')
echo "=== SUMMARY [$RUN_NAME / $AGENT]: ${PASSED}/${TOTAL} passed | wall=$(awk -v w="$SUM_WALL_MS" 'BEGIN{printf "%.1fs", w/1000}') | pt=${SUM_PT} cached=${SUM_CACHED} (${OVERALL_HIT}%) out=${SUM_CT} ==="
