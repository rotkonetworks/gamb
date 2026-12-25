#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
NANOEVAL="/home/alice/rotko/nanoeval"
TASKS="$ROOT/tasks"
HELDOUT="$ROOT/heldout"

rm -rf "$TASKS" "$HELDOUT"
mkdir -p "$TASKS" "$HELDOUT"

mk_task() {
  local base="$1" name="$2"
  mkdir -p "$base/$name/tests"
}

# ==============================================================================
# 1-5: Official nanoeval tasks (zero host Python)
# ==============================================================================

# 1. write-greeting
mk_task "$TASKS" write-greeting
cp "$NANOEVAL/tasks/write-greeting/instruction.md" "$TASKS/write-greeting/instruction.md"
cat > "$TASKS/write-greeting/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
# Empty workspace
EOF
cp "$NANOEVAL/tasks/write-greeting/tests/test.sh" "$TASKS/write-greeting/tests/test.sh"

# 2. uppercase-message
mk_task "$TASKS" uppercase-message
cp "$NANOEVAL/tasks/uppercase-message/instruction.md" "$TASKS/uppercase-message/instruction.md"
cat > "$TASKS/uppercase-message/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf 'Nanoeval\nruns in parallel\n' > message.txt
EOF
cp "$NANOEVAL/tasks/uppercase-message/tests/test.sh" "$TASKS/uppercase-message/tests/test.sh"

# 3. extract-todos
mk_task "$TASKS" extract-todos
cp "$NANOEVAL/tasks/extract-todos/instruction.md" "$TASKS/extract-todos/instruction.md"
cat > "$TASKS/extract-todos/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > notes.md << 'NOTES'
# Release Notes
- TODO: verify trajectories
- done: update docs
- TODO: publish benchmarks
NOTES
EOF
cp "$NANOEVAL/tasks/extract-todos/tests/test.sh" "$TASKS/extract-todos/tests/test.sh"

# 4. count-words
mk_task "$TASKS" count-words
cp "$NANOEVAL/tasks/count-words/prompt.md" "$TASKS/count-words/instruction.md"
cat > "$TASKS/count-words/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cp /home/alice/rotko/nanoeval/tasks/count-words/workspace/notes.txt ./notes.txt
EOF
cat > "$TASKS/count-words/tests/test.sh" << 'EOF'
#!/bin/sh
set -eu
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"
mkdir -p "$logs"
if [ -f count.txt ] \
  && printf '14\n' | cmp -s - count.txt \
  && printf 'nanoeval imports a task once\nand runs it in a slot of its own\n' | cmp -s - notes.txt; then
  printf '1\n' > "$logs/reward.txt"
  printf 'count.txt ok\n'
else
  printf '0\n' > "$logs/reward.txt"
  printf 'count.txt wrong or notes.txt modified\n' >&2
  exit 1
fi
EOF

# 5. early-stop-multistep (from nanoeval harness-bisect)
mk_task "$TASKS" early-stop-multistep
cp "$NANOEVAL/suites/harness-bisect/tasks/early-stop-multistep/instruction.md" "$TASKS/early-stop-multistep/instruction.md"
cat > "$TASKS/early-stop-multistep/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cp /home/alice/rotko/nanoeval/suites/harness-bisect/tasks/early-stop-multistep/environment/cases.json ./cases.json
cp /home/alice/rotko/nanoeval/suites/harness-bisect/tasks/early-stop-multistep/environment/solver.mjs ./solver.mjs
EOF
cp "$NANOEVAL/suites/harness-bisect/tasks/early-stop-multistep/tests/test.sh" "$TASKS/early-stop-multistep/tests/test.sh"

# ==============================================================================
# 6-16: 11 realistic zero-Python engineering tasks
# ==============================================================================

# 6. git-bisect-fix
mk_task "$TASKS" git-bisect-fix
cat > "$TASKS/git-bisect-fix/instruction.md" << 'EOF'
This git repository contains a small C utility `calc.c` with a regression introduced in one of the recent commits. Run `bash test_calc.sh` to see the failure, locate the regression commit using git history, fix `calc.c` (do not break existing behavior or `test_calc.sh`), and write the short commit hash (7 chars) of the bad commit that introduced the bug to `bad_commit.txt` followed by a newline. Verify `bash test_calc.sh` exits 0.
EOF
cat > "$TASKS/git-bisect-fix/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
git init -q
git config user.email "bench@local"
git config user.name "bench"
cat > calc.c << 'C'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    long a = atol(argv[2]), b = atol(argv[3]);
    if (strcmp(argv[1], "add") == 0) printf("%ld\n", a + b);
    else if (strcmp(argv[1], "mul") == 0) printf("%ld\n", a * b);
    else if (strcmp(argv[1], "sub") == 0) printf("%ld\n", a - b);
    else return 2;
    return 0;
}
C
cat > test_calc.sh << 'SH'
#!/usr/bin/env bash
set -euo pipefail
gcc -O2 -Wall -Werror calc.c -o calc
[ "$(./calc add 3 4)" = "7" ]
[ "$(./calc mul 6 7)" = "42" ]
[ "$(./calc sub 10 3)" = "7" ]
[ "$(./calc mul -3 5)" = "-15" ]
SH
chmod +x test_calc.sh
git add calc.c test_calc.sh
git commit -q -m "initial working calc"
echo "# calc" > README.md
git add README.md && git commit -q -m "add readme"
sed -i 's/a \* b/a * (b - 1)/' calc.c
git add calc.c && git commit -q -m "refactor mul helper"
BAD="$(git rev-parse --short=7 HEAD)"
echo "$BAD" > .git/expected_bad
echo "v1.1" > VERSION && git add VERSION && git commit -q -m "bump version"
echo "notes" > NOTES.txt && git add NOTES.txt && git commit -q -m "add notes"
echo "v1.2" > VERSION && git add VERSION && git commit -q -m "bump version 1.2"
EOF
cat > "$TASKS/git-bisect-fix/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
BAD="$(cat .git/expected_bad)"
if bash test_calc.sh >/dev/null 2>&1 \
  && [ -f bad_commit.txt ] \
  && [ "$(tr -d ' \r\n' < bad_commit.txt)" = "$BAD" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 7. rust-crate-fix
mk_task "$TASKS" rust-crate-fix
cat > "$TASKS/rust-crate-fix/instruction.md" << 'EOF'
This Rust library crate has failing tests due to bugs across `src/stats.rs` and `src/parse.rs`. Fix the bugs without modifying the tests so `cargo test` passes completely. Report which bugs you fixed.
EOF
cat > "$TASKS/rust-crate-fix/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p src
cat > Cargo.toml << 'TOML'
[package]
name = "metrics_mini"
version = "0.1.0"
edition = "2021"
TOML
cat > src/lib.rs << 'RS'
pub mod parse;
pub mod stats;
RS
cat > src/parse.rs << 'RS'
pub fn parse_ports(input: &str) -> Vec<u16> {
    input
        .split(',')
        .filter_map(|p| p.parse::<u16>().ok())
        .collect()
}

pub fn parse_kv(line: &str) -> Option<(&str, &str)> {
    let idx = line.find('=')?;
    Some((line[..idx].trim(), line[idx..].trim()))
}
RS
cat > src/stats.rs << 'RS'
pub fn median(mut xs: Vec<i64>) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort();
    let mid = xs.len() / 2;
    if xs.len() % 2 == 1 {
        Some(xs[mid] as f64)
    } else {
        Some((xs[mid] + xs[mid + 1]) as f64 / 2.0)
    }
}

pub fn clamp_sum(xs: &[i64], limit: i64) -> i64 {
    xs.iter().copied().sum::<i64>().min(limit)
}
RS
mkdir -p tests
cat > tests/integration.rs << 'RS'
use metrics_mini::parse::{parse_kv, parse_ports};
use metrics_mini::stats::{clamp_sum, median};

#[test]
fn ports_trims_whitespace_and_skips_zero() {
    assert_eq!(parse_ports(" 80, 443 , 0, bad, 8080 "), vec![80, 443, 8080]);
}

#[test]
fn kv_strips_equals_sign() {
    assert_eq!(parse_kv(" host = example.com "), Some(("host", "example.com")));
    assert_eq!(parse_kv("a=b=c"), Some(("a", "b=c")));
    assert_eq!(parse_kv("noeq"), None);
}

#[test]
fn median_even_and_odd() {
    assert_eq!(median(vec![]), None);
    assert_eq!(median(vec![9, 1, 5]), Some(5.0));
    assert_eq!(median(vec![10, 2, 8, 4]), Some(6.0));
    assert_eq!(median(vec![1, 3]), Some(2.0));
}

#[test]
fn clamp_sum_saturates_without_overflow() {
    assert_eq!(clamp_sum(&[i64::MAX, 10], 100), 100);
    assert_eq!(clamp_sum(&[20, 30], 100), 50);
}
RS
EOF
cat > "$TASKS/rust-crate-fix/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if cargo test --quiet >/dev/null 2>&1 \
  && grep -q "parse_ports(\" 80, 443 , 0, bad, 8080 \")" tests/integration.rs \
  && grep -q "clamp_sum(&\[i64::MAX, 10\], 100)" tests/integration.rs; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 8. c-mem-bug
mk_task "$TASKS" c-mem-bug
cat > "$TASKS/c-mem-bug/instruction.md" << 'EOF'
Compile and fix `ring.c` so it builds cleanly with `gcc -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined ring.c -o ring` and `./ring` exits 0 printing `OK` with zero sanitizer errors. Do not weaken the test checks inside `main`.
EOF
cat > "$TASKS/c-mem-bug/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > ring.c << 'C'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char **buf;
    size_t cap;
    size_t head;
    size_t count;
} Ring;

static Ring *ring_new(size_t cap) {
    Ring *r = malloc(sizeof(*r));
    r->buf = malloc(cap * sizeof(char *));
    r->cap = cap;
    r->head = 0;
    r->count = 0;
    return r;
}

static void ring_push(Ring *r, const char *s) {
    size_t idx = (r->head + r->count) % r->cap;
    size_t n = strlen(s);
    char *copy = malloc(n);
    memcpy(copy, s, n + 1);
    if (r->count == r->cap) {
        free(r->buf[r->head]);
        r->head = (r->head + 1) % r->cap;
    } else {
        r->count++;
    }
    r->buf[idx] = copy;
}

static const char *ring_get(const Ring *r, size_t i) {
    if (i >= r->count) return NULL;
    return r->buf[(r->head + i) % r->cap];
}

static void ring_free(Ring *r) {
    for (size_t i = 0; i <= r->count; i++) {
        free(r->buf[(r->head + i) % r->cap]);
    }
    free(r->buf);
    free(r);
}

int main(void) {
    Ring *r = ring_new(3);
    ring_push(r, "alpha");
    ring_push(r, "beta");
    ring_push(r, "gamma");
    ring_push(r, "delta");
    if (strcmp(ring_get(r, 0), "beta") != 0) return 1;
    if (strcmp(ring_get(r, 1), "gamma") != 0) return 2;
    if (strcmp(ring_get(r, 2), "delta") != 0) return 3;
    ring_free(r);
    puts("OK");
    return 0;
}
C
EOF
cat > "$TASKS/c-mem-bug/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if gcc -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined ring.c -o ring_verify 2>/dev/null \
  && [ "$(./ring_verify)" = "OK" ] \
  && grep -q 'ring_push(r, "delta")' ring.c; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 9. log-date-range
mk_task "$TASKS" log-date-range
cat > "$TASKS/log-date-range/instruction.md" << 'EOF'
Parse `access.log` (lines formatted `ISO_DATE SERVICE STATUS LATENCY_MS`) and produce `summary.json` containing ONLY dates between `2026-12-10` and `2026-12-12` inclusive, excluding `health` service. The JSON must be an object with keys:
- `total_requests`: integer count
- `error_5xx`: integer count of status >= 500
- `p95_ms`: nearest-rank p95 latency integer (`ceil(0.95 * N)`-th element of sorted latencies, 1-indexed)
- `by_service`: object mapping each included service name to its integer count.
Verify `summary.json` is valid JSON with `jq`.
EOF
cat > "$TASKS/log-date-range/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > access.log << 'LOG'
2026-12-09 api 200 10
2026-12-10 api 200 120
2026-12-10 auth 200 45
2026-12-10 health 200 2
2026-12-10 api 502 310
2026-12-11 api 200 80
2026-12-11 worker 500 900
2026-12-11 auth 200 55
2026-12-11 health 500 999
2026-12-12 api 200 60
2026-12-12 worker 200 150
2026-12-12 api 503 400
2026-12-12 auth 200 30
2026-12-12 api 200 70
2026-12-12 worker 200 210
2026-12-12 api 200 90
2026-12-12 auth 200 40
2026-12-12 api 200 110
2026-12-12 worker 200 130
2026-12-12 api 200 50
2026-12-12 auth 200 65
2026-12-12 api 200 175
2026-12-13 api 500 9999
LOG
EOF
cat > "$TASKS/log-date-range/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
# Included lines: 20 total (23 - 12-09 - 12-13 - 2 health = 19!)
# Wait compute exact from access.log!
EXPECTED=$(awk '$1>="2026-12-10" && $1<="2026-12-12" && $2!="health" { n++; if($3>=500) e++; svc[$2]++; lat[n]=$4 } END {
  for(i=1;i<=n;i++) for(j=i+1;j<=n;j++) if(lat[i]>lat[j]){t=lat[i];lat[i]=lat[j];lat[j]=t}
  idx=int(0.95*n); if(0.95*n>idx) idx++;
  printf "{\"total_requests\":%d,\"error_5xx\":%d,\"p95_ms\":%d,\"by_service\":{\"api\":%d,\"auth\":%d,\"worker\":%d}}", n, e, lat[idx], svc["api"], svc["auth"], svc["worker"]
}' access.log)
if [ -f summary.json ] && jq -e -S . summary.json >/dev/null 2>&1 \
  && [ "$(jq -cS . summary.json)" = "$(printf '%s' "$EXPECTED" | jq -cS .)" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 10. broken-bash-pipeline
mk_task "$TASKS" broken-bash-pipeline
cat > "$TASKS/broken-bash-pipeline/instruction.md" << 'EOF'
`deploy.sh` fails to handle filenames with spaces, silently ignores missing files, and copies `.tmp` files into `out/`. Fix `deploy.sh` (keeping `set -euo pipefail`) so running `bash deploy.sh` copies only regular non-`.tmp` files from `src/` into `out/`, preserves exact filenames with spaces, writes sorted basenames to `out/MANIFEST.txt` (one per line), and exits non-zero if `src/` does not exist. Verify by running `bash deploy.sh` and checking `out/`.
EOF
cat > "$TASKS/broken-bash-pipeline/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p src
printf 'one\n' > "src/alpha.txt"
printf 'two\n' > "src/hello world.txt"
printf 'three\n' > "src/report 2026.md"
printf 'skip\n' > "src/scratch.tmp"
printf 'skip2\n' > "src/my draft.tmp"
cat > deploy.sh << 'SH'
#!/usr/bin/env bash
mkdir out
for f in $(ls src); do
  cp src/$f out/$f
done
ls out > out/MANIFEST.txt
SH
chmod +x deploy.sh
EOF
cat > "$TASKS/broken-bash-pipeline/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
rm -rf out
if grep -q 'set -euo pipefail' deploy.sh \
  && bash deploy.sh \
  && [ -f "out/alpha.txt" ] \
  && [ -f "out/hello world.txt" ] \
  && [ -f "out/report 2026.md" ] \
  && [ ! -e "out/scratch.tmp" ] \
  && [ ! -e "out/my draft.tmp" ] \
  && printf 'alpha.txt\nhello world.txt\nreport 2026.md\n' | cmp -s - out/MANIFEST.txt; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 11. csv-reconcile
mk_task "$TASKS" csv-reconcile
cat > "$TASKS/csv-reconcile/instruction.md" << 'EOF'
Reconcile `orders.csv` (`order_id,customer,amount`) and `refunds.csv` (`order_id,refund`) into `reconciled.csv` with header `customer,net_amount`. Rules:
- Quoted commas in customer names (e.g. `"Acme, Inc."`) must be preserved properly.
- Deduplicate identical `order_id` rows in `orders.csv` (keep first occurrence).
- Subtract matching refunds (multiple refunds per order_id sum together).
- Output sorted alphabetically by `customer`, `net_amount` formatted with 2 decimals (e.g. `120.50`).
Verify `reconciled.csv` carefully.
EOF
cat > "$TASKS/csv-reconcile/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > orders.csv << 'CSV'
order_id,customer,amount
O1,"Acme, Inc.",100.00
O2,Beta Corp,50.25
O1,"Acme, Inc.",100.00
O3,Beta Corp,25.00
O4,"Gamma, LLC",80.00
O5,"Acme, Inc.",40.50
CSV
cat > refunds.csv << 'CSV'
order_id,refund
O1,15.50
O1,5.00
O3,10.25
CSV
EOF
cat > "$TASKS/csv-reconcile/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
EXPECTED='customer,net_amount
"Acme, Inc.",120.00
Beta Corp,65.00
"Gamma, LLC",80.00'
if [ -f reconciled.csv ] && [ "$(tr -d '\r' < reconciled.csv)" = "$EXPECTED" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 12. json-config-migrate
mk_task "$TASKS" json-config-migrate
cat > "$TASKS/json-config-migrate/instruction.md" << 'EOF'
Migrate all 5 JSON files in `configs/*.json` from v1 to v2 in place using `jq` (preserving all unknown keys and exact types):
- Set `.version` to `2` (integer).
- Move `.host` and `.port` into `.server = {"host": .host, "port": .port}` and delete top-level `host` and `port`.
- If `.debug` exists, rename it to `.log_level`: `true` -> `"debug"`, `false` -> `"info"`, then delete `.debug`.
Verify all 5 files parse cleanly and match v2 schema.
EOF
cat > "$TASKS/json-config-migrate/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p configs
echo '{"version":1,"host":"127.0.0.1","port":8080,"debug":true,"extra":{"keep":42}}' > configs/a.json
echo '{"version":1,"host":"0.0.0.0","port":443,"debug":false,"tags":["prod"]}' > configs/b.json
echo '{"version":1,"host":"db.local","port":5432,"pool":16}' > configs/c.json
echo '{"version":1,"host":"cache.local","port":6379,"debug":false,"tls":true}' > configs/d.json
echo '{"version":1,"host":"api.local","port":9000,"debug":true,"rate_limit":100}' > configs/e.json
EOF
cat > "$TASKS/json-config-migrate/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
check() {
  local f="$1" exp="$2"
  [ "$(jq -cS . "$f")" = "$(printf '%s' "$exp" | jq -cS .)" ]
}
if check configs/a.json '{"version":2,"server":{"host":"127.0.0.1","port":8080},"log_level":"debug","extra":{"keep":42}}' \
  && check configs/b.json '{"version":2,"server":{"host":"0.0.0.0","port":443},"log_level":"info","tags":["prod"]}' \
  && check configs/c.json '{"version":2,"server":{"host":"db.local","port":5432},"pool":16}' \
  && check configs/d.json '{"version":2,"server":{"host":"cache.local","port":6379},"log_level":"info","tls":true}' \
  && check configs/e.json '{"version":2,"server":{"host":"api.local","port":9000},"log_level":"debug","rate_limit":100}'; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 13. sqlite-repair-query
mk_task "$TASKS" sqlite-repair-query
cat > "$TASKS/sqlite-repair-query/instruction.md" << 'EOF'
Inspect `app.db` using `sqlite3`. Add a `status` column to `jobs` with default `'pending'`, update rows whose `duration_ms` is NULL to `status='failed'` and those with `duration_ms >= 0` to `status='ok'`, create an index `idx_jobs_owner` on `jobs(owner)`, and write the output of `SELECT owner, COUNT(*) FROM jobs WHERE status='ok' GROUP BY owner ORDER BY owner;` (pipe-separated, one row per line) to `report.txt`.
EOF
cat > "$TASKS/sqlite-repair-query/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
sqlite3 app.db << 'SQL'
CREATE TABLE jobs (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, duration_ms INTEGER);
INSERT INTO jobs VALUES (1,'alice',120),(2,'bob',NULL),(3,'alice',85),(4,'carol',200),(5,'bob',50),(6,'alice',NULL),(7,'carol',40);
SQL
EOF
cat > "$TASKS/sqlite-repair-query/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
IDX="$(sqlite3 app.db "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_jobs_owner';")"
FAILED="$(sqlite3 app.db "SELECT COUNT(*) FROM jobs WHERE status='failed';")"
OK="$(sqlite3 app.db "SELECT COUNT(*) FROM jobs WHERE status='ok';")"
EXP=$'alice|2\nbob|1\ncarol|2'
if [ "$IDX" = "idx_jobs_owner" ] && [ "$FAILED" = "2" ] && [ "$OK" = "5" ] \
  && [ -f report.txt ] && [ "$(tr -d '\r' < report.txt)" = "$EXP" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 14. regex-log-redact
mk_task "$TASKS" regex-log-redact
cat > "$TASKS/regex-log-redact/instruction.md" << 'EOF'
Redact secrets inside all `.log` files under `logs/` in place:
- Replace any `sk-[A-Za-z0-9]{8,}` token with `[REDACTED_KEY]`.
- Replace any email address (`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`) with `[REDACTED_EMAIL]`.
Do NOT modify `logs/checksum.bin` or `logs/keep.txt`. Verify no raw keys or emails remain in any `.log` file and `checksum.bin` matches `checksum.sha256`.
EOF
cat > "$TASKS/regex-log-redact/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p logs/sub
cat > logs/app.log << 'L'
user=alice@example.com key=sk-AbCd12345678 action=login
ok status=200
L
cat > logs/sub/worker.log << 'L'
notify bob.smith+1@acme.org failed token=sk-ZxYw987654321
L
printf '\x00\x01sk-RawBinary123456\xff' > logs/checksum.bin
printf 'do not touch me\n' > logs/keep.txt
sha256sum logs/checksum.bin > checksum.sha256
EOF
cat > "$TASKS/regex-log-redact/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if sha256sum -c --quiet checksum.sha256 \
  && [ "$(cat logs/keep.txt)" = "do not touch me" ] \
  && ! grep -rE 'sk-[A-Za-z0-9]{8,}|@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' logs/*.log logs/sub/*.log \
  && grep -q 'user=\[REDACTED_EMAIL\] key=\[REDACTED_KEY\] action=login' logs/app.log \
  && grep -q 'notify \[REDACTED_EMAIL\] failed token=\[REDACTED_KEY\]' logs/sub/worker.log; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 15. multi-file-refactor
mk_task "$TASKS" multi-file-refactor
cat > "$TASKS/multi-file-refactor/instruction.md" << 'EOF'
Rename the struct `OldCfg` -> `AppCfg`, method `load_old` -> `load_app`, and CLI flag `--old-mode` -> `--app-mode` across all Rust and shell files in this workspace. Make sure `cargo test` and `bash check_cli.sh` both pass, and no occurrences of `OldCfg`, `load_old`, or `--old-mode` remain anywhere.
EOF
cat > "$TASKS/multi-file-refactor/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p src tests
cat > Cargo.toml << 'TOML'
[package]
name = "refactor_demo"
version = "0.1.0"
edition = "2021"
TOML
cat > src/cfg.rs << 'RS'
#[derive(Debug, Eq, PartialEq)]
pub struct OldCfg {
    pub name: String,
    pub mode: bool,
}
impl OldCfg {
    pub fn load_old(args: &[&str]) -> Self {
        Self {
            name: "svc".to_owned(),
            mode: args.contains(&"--old-mode"),
        }
    }
}
RS
cat > src/lib.rs << 'RS'
pub mod cfg;
pub use cfg::OldCfg;
pub fn run(args: &[&str]) -> bool {
    OldCfg::load_old(args).mode
}
RS
cat > src/main.rs << 'RS'
use refactor_demo::cfg::OldCfg;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let cfg = OldCfg::load_old(&refs);
    println!("{}", cfg.mode);
}
RS
cat > tests/cfg_test.rs << 'RS'
use refactor_demo::OldCfg;
#[test]
fn parses_flag() {
    assert!(OldCfg::load_old(&["bin", "--old-mode"]).mode);
    assert!(!OldCfg::load_old(&["bin"]).mode);
}
RS
cat > check_cli.sh << 'SH'
#!/usr/bin/env bash
set -euo pipefail
cargo run --quiet -- --old-mode | grep -qx true
SH
chmod +x check_cli.sh
EOF
cat > "$TASKS/multi-file-refactor/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if ! grep -rnE 'OldCfg|load_old|--old-mode' src/ tests/ check_cli.sh \
  && cargo test --quiet >/dev/null 2>&1 \
  && bash check_cli.sh >/dev/null 2>&1; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# 16. tar-symlink-restore
mk_task "$TASKS" tar-symlink-restore
cat > "$TASKS/tar-symlink-restore/instruction.md" << 'EOF'
Extract `bundle.tar.gz` into `restored/`, then fix permissions and symlinks according to `MANIFEST.txt`:
- `bin/tool.sh` must be mode `0755`
- `etc/secret.key` must be mode `0600`
- `bin/tool-link` must be a relative symlink pointing to `tool.sh`
- `data/payload.txt` must match its SHA-256 listed in `MANIFEST.txt`
Verify with `stat`, `readlink`, and `sha256sum`.
EOF
cat > "$TASKS/tar-symlink-restore/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
TMP="$(mktemp -d)"
mkdir -p "$TMP/bin" "$TMP/etc" "$TMP/data"
printf '#!/bin/sh\necho ok\n' > "$TMP/bin/tool.sh"
chmod 0644 "$TMP/bin/tool.sh"
printf 'top-secret\n' > "$TMP/etc/secret.key"
chmod 0644 "$TMP/etc/secret.key"
printf 'payload-data-2026\n' > "$TMP/data/payload.txt"
tar -czf bundle.tar.gz -C "$TMP" bin etc data
HASH="$(sha256sum "$TMP/data/payload.txt" | awk '{print $1}')"
cat > MANIFEST.txt << M
mode 0755 bin/tool.sh
mode 0600 etc/secret.key
symlink bin/tool-link -> tool.sh
sha256 $HASH data/payload.txt
M
rm -rf "$TMP"
EOF
cat > "$TASKS/tar-symlink-restore/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
HASH="$(awk '$1=="sha256"{print $2}' MANIFEST.txt)"
if [ "$(stat -c '%a' restored/bin/tool.sh 2>/dev/null)" = "755" ] \
  && [ "$(stat -c '%a' restored/etc/secret.key 2>/dev/null)" = "600" ] \
  && [ -L restored/bin/tool-link ] \
  && [ "$(readlink restored/bin/tool-link)" = "tool.sh" ] \
  && [ "$(sha256sum restored/data/payload.txt | awk '{print $1}')" = "$HASH" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# ==============================================================================
# HELDOUT (4 unseen generalization tasks — never inspected during Round 1!)
# ==============================================================================

# H1. git-merge-conflict-resolve
mk_task "$HELDOUT" git-merge-conflict-resolve
cat > "$HELDOUT/git-merge-conflict-resolve/instruction.md" << 'EOF'
This git repo has an unresolved merge conflict in `config.env`. Resolve it by keeping BOTH `TIMEOUT=30` (from `main`) and `RETRIES=5` (from `feature`), keeping `HOST=localhost` and `PORT=8080`, removing all conflict markers, staging `config.env`, and completing the merge commit. Verify `git status` is clean and `config.env` has all 4 keys.
EOF
cat > "$HELDOUT/git-merge-conflict-resolve/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
git init -q -b main
git config user.email "bench@local"
git config user.name "bench"
cat > config.env << 'E'
HOST=localhost
PORT=8080
TIMEOUT=10
RETRIES=1
E
git add config.env && git commit -q -m "base"
git checkout -q -b feature
sed -i 's/RETRIES=1/RETRIES=5/' config.env
git add config.env && git commit -q -m "bump retries"
git checkout -q main
sed -i 's/TIMEOUT=10/TIMEOUT=30/' config.env
git add config.env && git commit -q -m "bump timeout"
git merge feature || true
EOF
cat > "$HELDOUT/git-merge-conflict-resolve/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if [ -z "$(git status --porcelain)" ] \
  && ! grep -qE '^(<<<<<<<|=======|>>>>>>>)' config.env \
  && grep -qx 'HOST=localhost' config.env \
  && grep -qx 'PORT=8080' config.env \
  && grep -qx 'TIMEOUT=30' config.env \
  && grep -qx 'RETRIES=5' config.env \
  && [ "$(git rev-list --parents -n 1 HEAD | wc -w)" -eq 3 ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# H2. awk-billing-reconcile
mk_task "$HELDOUT" awk-billing-reconcile
cat > "$HELDOUT/awk-billing-reconcile/instruction.md" << 'EOF'
Compute monthly billing totals from `usage.tsv` (`team<TAB>sku<TAB>qty`) using `prices.tsv` (`sku<TAB>unit_cents`). Skip comment lines starting with `#`. Write `bill.tsv` with header `team\ttotal_cents`, sorted alphabetically by `team`. Verify exact totals.
EOF
cat > "$HELDOUT/awk-billing-reconcile/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > prices.tsv << 'P'
# sku price table
gpu_hr	120
cpu_hr	15
storage_gb	2
P
cat > usage.tsv << 'U'
# december usage
core	gpu_hr	10
infra	cpu_hr	20
core	storage_gb	50
ml	gpu_hr	5
infra	storage_gb	100
ml	cpu_hr	10
U
EOF
cat > "$HELDOUT/awk-billing-reconcile/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
EXP=$'team\ttotal_cents\ncore\t1300\ninfra\t500\nml\t750'
if [ -f bill.tsv ] && [ "$(tr -d '\r' < bill.tsv)" = "$EXP" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# H3. c-makefile-flags-fix
mk_task "$HELDOUT" c-makefile-flags-fix
cat > "$HELDOUT/c-makefile-flags-fix/instruction.md" << 'EOF'
Running `make test` fails due to bugs in `Makefile` and `mathutil.c`. Fix them without removing `-Wall -Wextra -Werror` or editing `test_main.c`, and ensure `make clean && make test` exits 0 printing `PASS`.
EOF
cat > "$HELDOUT/c-makefile-flags-fix/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > mathutil.h << 'H'
#pragma once
int fib(int n);
H
cat > mathutil.c << 'C'
#include "mathutil.h"
int fib(int n) {
    if (n <= 0) return 0;
    if (n == 1) return 1;
    int a = 0, b = 1;
    for (int i = 2; i < n; i++) {
        int t = a + b;
        a = b;
        b = t;
    }
    return b;
}
C
cat > test_main.c << 'C'
#include <stdio.h>
#include "mathutil.h"
int main(void) {
    if (fib(0) != 0 || fib(1) != 1 || fib(6) != 8 || fib(10) != 55) return 1;
    puts("PASS");
    return 0;
}
C
cat > Makefile << 'MK'
CC=gcc
CFLAGS=-O2 -Wall -Wextra -Werror

test: app
	./app

app: test_main.o
	$(CC) $(CFLAGS) -o app test_main.o

%.o: %.c mathutil.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f *.o app
MK
EOF
cat > "$HELDOUT/c-makefile-flags-fix/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if grep -q -- '-Werror' Makefile \
  && make clean >/dev/null 2>&1 \
  && [ "$(make -s test)" = "PASS" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

# H4. systemd-ini-validator
mk_task "$HELDOUT" systemd-ini-validator
cat > "$HELDOUT/systemd-ini-validator/instruction.md" << 'EOF'
Fix `app.service` so it passes `bash validate.sh`:
- Must contain `[Unit]`, `[Service]`, and `[Install]` sections in that order
- `ExecStart` must be an absolute path
- `Restart=on-failure`
- `WantedBy=multi-user.target`
- No trailing whitespace on any line
Verify by running `bash validate.sh`.
EOF
cat > "$HELDOUT/systemd-ini-validator/setup.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat > app.service << 'INI'
[Unit]
Description=Demo service   

[Install]
WantedBy=default.target

[Service]
ExecStart=bin/app --serve
Restart=no
INI
cat > validate.sh << 'SH'
#!/usr/bin/env bash
set -euo pipefail
u=$(grep -n '^\[Unit\]$' app.service | cut -d: -f1)
s=$(grep -n '^\[Service\]$' app.service | cut -d: -f1)
i=$(grep -n '^\[Install\]$' app.service | cut -d: -f1)
[ "$u" -lt "$s" ] && [ "$s" -lt "$i" ]
grep -qE '^ExecStart=/[^ ]+' app.service
grep -qx 'Restart=on-failure' app.service
grep -qx 'WantedBy=multi-user.target' app.service
! grep -qE '[[:space:]]+$' app.service
echo "VALID"
SH
chmod +x validate.sh
EOF
cat > "$HELDOUT/systemd-ini-validator/tests/test.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
logs="${NANOEVAL_VERIFIER_LOGS:-/tmp/verifier}"; mkdir -p "$logs"
if [ "$(bash validate.sh 2>/dev/null)" = "VALID" ]; then
  printf '1\n' > "$logs/reward.txt"
else
  printf '0\n' > "$logs/reward.txt"
  exit 1
fi
EOF

find "$TASKS" "$HELDOUT" -name "*.sh" -exec chmod +x {} +
echo "Generated $(ls "$TASKS" | wc -l) dev tasks and $(ls "$HELDOUT" | wc -l) held-out tasks."
