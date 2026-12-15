#!/usr/bin/env bash
# Validate the NV-aligned Xeon PR CI config on one SPR host before merging.
#
#   bash validate_on_spr.sh --repo https://github.com/<fork>/sglang.git --sha <commit> \
#        [--workdir ~/xeon-nv-prefetch-validate] [--prefetch] [--parts "0 1 2 3"]
#
# It does what pr-test-xeon.yml's build-test job does with the branch's own scripts:
#   1. build the image from <sha> (the test_utils.py change lives in the image);
#   2. --prefetch: list the gated models (xeon_ci_hf_repos.py) and fetch them with
#      prefetch_hf_models.py and ~/huggingface_token.txt, as the trusted step does;
#   3. run every partition of extra-test-cpu-intel,extra-tp-test-cpu-intel in
#      UNTRUSTED containers (XEON_CI_UNTRUSTED=1: no token, throwaway overlays, no
#      HF_HUB_OFFLINE) with SGLANG_IS_IN_CI=true, two partitions at a time, one per
#      socket, exactly as the workflow pins them;
#   4. summarize: Test Summary per partition, gated 401s, OfflineModeIsEnabled,
#      CI_OFFLINE decisions, LongBench download.
# Run it as the runner user on an idle SPR (it refuses while a CI job runs).
set -uo pipefail

REPO="" SHA="" WORKDIR="$HOME/xeon-nv-prefetch-validate" PREFETCH=0 PARTS="0 1 2 3"
while [[ $# -gt 0 ]]; do
  case $1 in
    --repo) REPO=$2; shift 2 ;;
    --sha) SHA=$2; shift 2 ;;
    --workdir) WORKDIR=$2; shift 2 ;;
    --prefetch) PREFETCH=1; shift ;;
    --parts) PARTS=$2; shift 2 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
[[ -n $REPO && -n $SHA ]] || { echo "need --repo and --sha"; exit 2; }
SUITES="extra-test-cpu-intel,extra-tp-test-cpu-intel"
RUN="$WORKDIR/runs/$(date -u +%Y%m%d_%H%M%S)"; mkdir -p "$RUN"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$RUN/driver.log"; }
die() { log "ERROR: $*"; exit 1; }

pgrep -f Runner.Worker >/dev/null && die "a CI job is running on this host; run when idle"

# ---- source -------------------------------------------------------------------
SRC="$WORKDIR/src"
if [[ ! -d $SRC/.git ]]; then git clone --quiet --filter=blob:none "$REPO" "$SRC" || die "clone failed"; fi
git -C "$SRC" fetch --quiet "$REPO" "$SHA" 2>/dev/null || git -C "$SRC" fetch --quiet origin || die "fetch failed"
git -C "$SRC" checkout --quiet --force "$SHA" || die "checkout of $SHA failed"
git -C "$SRC" clean -fdxq
log "source $(git -C "$SRC" rev-parse HEAD)  run dir $RUN"

# ---- image --------------------------------------------------------------------
TAG="xeon-nv-prefetch-validate:${SHA:0:10}"
if ! docker image inspect "$TAG" >/dev/null 2>&1; then
  log "building $TAG (log: build.log, ~20 min)"
  docker build --build-arg "SGLANG_REPO=$REPO" --build-arg "VER_SGLANG=$SHA" \
    -f "$SRC/docker/xeon.Dockerfile" -t "$TAG" --no-cache "$SRC" > "$RUN/build.log" 2>&1 \
    || die "build failed; see $RUN/build.log"
fi
[[ $(docker run --rm --entrypoint git "$TAG" rev-parse HEAD) == "$SHA"* ]] || die "image is not $SHA"
docker run --rm --entrypoint bash "$TAG" -c "source /opt/.venv/bin/activate && python3 -c 'import sglang.test.test_utils as t; import inspect; assert hasattr(t, \"_run_bench_model_batch_once\"); assert \"SGLANG_XEON_NIGHTLY\" in inspect.getsource(t.intel_amx_benchmark)'" >/dev/null 2>&1 \
  || die "image lacks the test_utils.py change"
log "image $TAG ok"

# ---- prefetch (trusted step) -------------------------------------------------
if [[ $PREFETCH == 1 ]]; then
  IDS=$(python3 -I "$SRC/scripts/ci/xeon/xeon_ci_hf_repos.py" --repo-root "$SRC" --suites "$SUITES" 2>>"$RUN/prefetch.log" | sed -n 's/^repo_ids=//p')
  log "gated models to prefetch: ${IDS:-<none>}"
  [[ -r $HOME/huggingface_token.txt ]] || die "--prefetch needs ~/huggingface_token.txt"
  # As the workflow step: root, digest-pinned python image, trusted scripts read-only.
  docker run --rm --pull missing -e REPO_IDS="$IDS" \
    -e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub --env-file <(printf 'HF_TOKEN=%s\n' "$(tr -d '[:space:]' < "$HOME/huggingface_token.txt")") \
    -v "$HOME/.cache/huggingface:/hf" -v "$SRC/scripts/ci/utils:/ci:ro" \
    python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 \
    sh -euc 'python -I -m pip install --isolated --disable-pip-version-check --quiet --root-user-action=ignore --no-cache-dir --no-deps --only-binary=:all: --index-url https://pypi.org/simple --target /tmp/deps -r /ci/prefetch_requirements.txt && PYTHONPATH=/tmp/deps python -S /ci/prefetch_hf_models.py' \
    >> "$RUN/prefetch.log" 2>&1 || log "prefetch exited non-zero (see prefetch.log); continuing as CI would"
  log "prefetch done: $(grep -c '' "$RUN/prefetch.log") log lines, $(grep -c '::warning::' "$RUN/prefetch.log") warnings"
fi

# ---- tests (untrusted containers, as build-test) ----------------------------
START="$SRC/scripts/ci/xeon/xeon_ci_start_container.sh"
REMOVE="$SRC/scripts/ci/xeon/xeon_ci_remove_container.sh"
run_socket() {  # sid cpus mems part
  local sid=$1 cpus=$2 mems=$3 part=$4 cname=xeon_nvpf_val_s$1
  ( cd "$SRC" && XEON_CI_UNTRUSTED=1 GITHUB_WORKSPACE="$SRC" bash "$START" --name "$cname" --image "$TAG" -- \
      --cpuset-cpus="$cpus" --cpuset-mems="$mems" --memory=240g --shm-size=32g \
      -e SGLANG_CPU_OMP_THREADS_BIND="$cpus" ) || return 1
  docker exec -e SGLANG_IS_IN_CI=true -w /sglang-checkout/ "$cname" bash -c \
    "source /opt/.venv/bin/activate && cd ./test && python3 run_suite.py --hw cpu --suite $SUITES --auto-partition-id $part --auto-partition-size 4 --timeout-from-est-time"
}
trap 'bash "$REMOVE" xeon_nvpf_val_s0 xeon_nvpf_val_s1 >/dev/null 2>&1' EXIT

set -- $PARTS
while [[ $# -gt 0 ]]; do
  p0=$1; p1=${2:-}; shift; [[ -n $p1 ]] && shift
  log "partitions $p0${p1:+ and $p1}: running (socket0${p1:+, socket1})"
  run_socket 0 "0-31" 0 "$p0" > "$RUN/part$p0.log" 2>&1 & P0=$!
  [[ -n $p1 ]] && { run_socket 1 "32-63" 1 "$p1" > "$RUN/part$p1.log" 2>&1 & P1=$!; }
  wait $P0; [[ -n $p1 ]] && wait $P1
  bash "$REMOVE" xeon_nvpf_val_s0 xeon_nvpf_val_s1 >/dev/null 2>&1
done

# ---- summary --------------------------------------------------------------------
{
  echo "# NV-aligned Xeon PR CI validation, $(hostname), $(git -C "$SRC" rev-parse --short HEAD)"
  for f in "$RUN"/part*.log; do
    echo "## $(basename "$f" .log)"
    grep -h "Test Summary" "$f" || echo "(no Test Summary: see the log)"
    grep -h "✗ FAILED:" "$f" | sort -u
    echo "gated 401: $(grep -c 'Cannot access gated repo' "$f")"
    echo "OfflineModeIsEnabled: $(grep -c 'OfflineModeIsEnabled' "$f")"
    echo "CI_OFFLINE offline launches: $(grep -c 'CI_OFFLINE: Launching server HF_HUB_OFFLINE=1\|CI_OFFLINE: Enabled HF_HUB_OFFLINE=1' "$f")"
    echo "CI_OFFLINE online fallbacks: $(grep -c 'retrying with online mode' "$f")"
    echo "LongBench download: $(grep -c 'Downloading 48 samples from LongBench' "$f"), 429s: $(grep -c '429 Too Many Requests' "$f")"
  done
} | tee "$RUN/summary.md"
log "done. Copy back: tar czf $(basename "$RUN").tgz -C '$(dirname "$RUN")' '$(basename "$RUN")'"
