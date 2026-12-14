#!/usr/bin/env bash
# A/B the nightly Qwen3.5-35B-A3B-FP8 one-batch FTL between two sglang commits on
# one GNR host, the way the Xeon nightly measures it.
#
#   bash xeon_fp8_ftl_ab.sh [--rounds 3] [--commits "A_SHA B_SHA"] [--workdir DIR]
#                           [--hf-cache DIR] [--model M] [--rebuild] [--force]
#
# Per commit: build the Xeon image from that commit's docker/xeon.Dockerfile (as the
# nightly does, --no-cache), tagged xeon-ftl-ab:<sha10>. The nightly's sglang_xeon tag
# is never touched. Per round and commit (order alternates AB / BA): start a container
# like the nightly (--shm-size=32g, no cpuset), launch the server with the nightly
# args (CPU_BASE_ARGS, --tp 6), then run the commit's own one-batch benchmark
# (bs16 1024/1024) twice. Run 1 matches the nightly (first benchmark after launch);
# run 2 shows whether a slow FTL is a first-run effect. FTL = last_ttft, as in the
# nightly report. Host CPU MHz is sampled during each benchmark.
#
# The HF cache is mounted read-only with HF_HUB_OFFLINE=1: the model must already be
# cached (the nightly runner's cache is). Results: <workdir>/runs/<UTC>/, summary.md.
set -euo pipefail

# 12-04 nightly (FP8 FTL 3.09 s) vs 12-13 nightly (9.51 / 10.22 s).
COMMITS="4a8d6c47014f9c9342835dc5b540fb79b886dd40 ee864f1505004e4e79c765a008f57052fd410a30"
ROUNDS=3
WORKDIR="$HOME/xeon-ftl-ab"
HF_CACHE="$HOME/.cache/huggingface"
MODEL="Qwen/Qwen3.5-35B-A3B-FP8"
REBUILD=0
FORCE=0
PORT=30000
while [[ $# -gt 0 ]]; do
  case "$1" in
    --commits) COMMITS=$2; shift 2 ;;
    --rounds) ROUNDS=$2; shift 2 ;;
    --workdir) WORKDIR=$2; shift 2 ;;
    --hf-cache) HF_CACHE=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --rebuild) REBUILD=1; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n 2,20p "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

RUN="$WORKDIR/runs/$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$RUN/driver.log"; }
die() { log "ERROR: $*"; exit 1; }

# ---- preflight -------------------------------------------------------------------
command -v docker >/dev/null || die "docker not found"
docker info >/dev/null 2>&1 || die "cannot talk to docker (need docker group or sudo)"
if pgrep -x Runner.Worker >/dev/null && [[ $FORCE != 1 ]]; then
  die "a CI job is running on this host (Runner.Worker). Wait until it finishes, or pass --force."
fi
MODEL_DIR="$HF_CACHE/hub/models--${MODEL//\//--}"
[[ -d $MODEL_DIR/snapshots ]] || die "$MODEL is not in $HF_CACHE (looked for $MODEL_DIR). Pass --hf-cache."
read -r -a SHAS <<< "$COMMITS"
[[ ${#SHAS[@]} -ge 2 ]] || die "--commits needs at least two SHAs"
for s in "${SHAS[@]}"; do [[ $s =~ ^[0-9a-f]{7,40}$ ]] || die "not a commit SHA: $s"; done
{
  echo "host=$(hostname) date=$(date -u +%FT%TZ) rounds=$ROUNDS model=$MODEL"
  echo "commits=${SHAS[*]}"
  lscpu | grep -E "Model name|Socket|NUMA node\(s\)|^CPU\(s\)" || true
  free -g | head -2
} > "$RUN/host.txt"
log "run dir: $RUN"
log "about $(( ${#SHAS[@]} * 20 + ROUNDS * ${#SHAS[@]} * 12 )) min in total (builds about 20 min each). Do not start it within 4 h before the nightly (18:07 UTC)."

# ---- build -----------------------------------------------------------------------
declare -A IMG
for s in "${SHAS[@]}"; do
  if [[ ${#s} == 40 ]]; then full=$s; else
    full=$(curl -fsSL "https://api.github.com/repos/sgl-project/sglang/commits/$s" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])') \
      || die "cannot resolve $s on GitHub; pass full 40-character SHAs"
  fi
  tag="xeon-ftl-ab:${full:0:10}"
  IMG[$s]=$tag
  if [[ $REBUILD != 1 ]] && docker image inspect "$tag" >/dev/null 2>&1; then
    log "image $tag exists, reusing (pass --rebuild to rebuild)"
    continue
  fi
  ctx="$RUN/ctx-${full:0:10}"; mkdir -p "$ctx"
  curl -fsSL "https://raw.githubusercontent.com/sgl-project/sglang/$full/docker/xeon.Dockerfile" -o "$ctx/xeon.Dockerfile" \
    || die "cannot fetch docker/xeon.Dockerfile at $full"
  log "building $tag (log: build-${full:0:10}.log)"
  docker build --no-cache \
    --build-arg "SGLANG_REPO=https://github.com/sgl-project/sglang.git" \
    --build-arg "VER_SGLANG=$full" \
    -f "$ctx/xeon.Dockerfile" -t "$tag" "$ctx" > "$RUN/build-${full:0:10}.log" 2>&1 \
    || die "build of $full failed; see $RUN/build-${full:0:10}.log"
  got=$(docker run --rm --entrypoint git "$tag" rev-parse HEAD)
  [[ $got == "$full" ]] || die "image $tag has source $got, expected $full"
  log "built $tag"
done

# ---- measure ---------------------------------------------------------------------
CNAME=xeon_ftl_ab
cleanup() { docker rm -f "$CNAME" >/dev/null 2>&1 || true; [[ -n ${SAMPLER:-} ]] && kill "$SAMPLER" 2>/dev/null || true; }
trap cleanup EXIT

mhz_sampler() {  # $1 output file: one line per second, mean and min MHz over online CPUs
  while true; do
    awk -F: -v t="$(date -u +%H:%M:%S)" '/^cpu MHz/ {v=$2+0; s+=v; n++; if (n==1||v<min) min=v} END {if (n) printf "%s %.0f %.0f\n", t, s/n, min}' /proc/cpuinfo >> "$1"
    sleep 1
  done
}

SERVER_ARGS="--model-path $MODEL --tp 6 --device cpu --trust-remote-code --disable-radix-cache --disable-overlap-schedule --mem-fraction-static 0.8 --enable-torch-compile --torch-compile-max-bs 1 --host 127.0.0.1 --port $PORT"
echo "$SERVER_ARGS" > "$RUN/server_args.txt"

measure() {  # $1 round, $2 commit
  local r=$1 s=$2 tag=${IMG[$2]} short=${IMG[$2]#xeon-ftl-ab:}
  local out="$RUN/r${r}-${short}"; mkdir -p "$out"
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
  docker run -dt --name "$CNAME" --shm-size=32g \
    -v "$HF_CACHE:/root/.cache/huggingface:ro" \
    -e HF_HUB_OFFLINE=1 -e SGLANG_IS_IN_CI=true -e PYTHONUNBUFFERED=1 \
    "$tag" >/dev/null
  log "round $r, $short: launching server"
  docker exec "$CNAME" bash -c "source /opt/.venv/bin/activate && (nohup python3 -m sglang.launch_server $SERVER_ARGS > /tmp/server.log 2>&1 & echo \$! > /tmp/server.pid)"
  local t0=$SECONDS ok=0
  while (( SECONDS - t0 < 2400 )); do
    if docker exec "$CNAME" curl -fs -m 5 "http://127.0.0.1:$PORT/health_generate" >/dev/null 2>&1; then ok=1; break; fi
    docker exec "$CNAME" bash -c 'kill -0 "$(cat /tmp/server.pid)"' >/dev/null 2>&1 || break
    sleep 10
  done
  docker cp "$CNAME:/tmp/server.log" "$out/server.log" >/dev/null 2>&1 || true
  [[ $ok == 1 ]] || { log "round $r, $short: server did not come up; see $out/server.log"; echo "{\"error\": \"server_launch\"}" > "$out/error.json"; return 0; }
  log "round $r, $short: server ready after $(( SECONDS - t0 )) s"
  local mod
  mod=$(docker exec "$CNAME" bash -c "source /opt/.venv/bin/activate && python3 -c 'import sglang.benchmark.server_batch' 2>/dev/null && echo sglang.benchmark.server_batch || echo sglang.benchmark.one_batch_server")
  for k in 1 2; do
    : > "$out/mhz-$k.txt"
    mhz_sampler "$out/mhz-$k.txt" & SAMPLER=$!
    docker exec "$CNAME" bash -c "source /opt/.venv/bin/activate && cd /tmp && python3 -m $mod --model $MODEL --base-url http://127.0.0.1:$PORT --batch-size 16 --input-len 1024 --output-len 1024 --show-report --pydantic-result-filename=/tmp/res-$k.json --no-append-to-github-summary --trust-remote-code" > "$out/bench-$k.log" 2>&1 || log "round $r, $short: benchmark $k exited non-zero"
    kill "$SAMPLER" 2>/dev/null || true; wait "$SAMPLER" 2>/dev/null || true; SAMPLER=
    docker cp "$CNAME:/tmp/res-$k.json" "$out/res-$k.json" >/dev/null 2>&1 || true
    log "round $r, $short: benchmark $k FTL=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d=d[-1] if isinstance(d,list) else d; print(round(d["last_ttft"],2))' "$out/res-$k.json" 2>/dev/null || echo n/a) s"
  done
  echo "$mod" > "$out/bench_module.txt"
  docker cp "$CNAME:/tmp/server.log" "$out/server.log" >/dev/null 2>&1 || true
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
}

for r in $(seq 1 "$ROUNDS"); do
  if (( r % 2 )); then order=("${SHAS[@]}"); else order=(); for (( i=${#SHAS[@]}-1; i>=0; i-- )); do order+=("${SHAS[$i]}"); done; fi
  for s in "${order[@]}"; do measure "$r" "$s"; done
done

# ---- summary ---------------------------------------------------------------------
python3 - "$RUN" "${SHAS[@]}" <<'EOF' | tee "$RUN/summary.md"
import json, glob, os, statistics, sys
run, shas = sys.argv[1], sys.argv[2:]
def load(p):
    try:
        d = json.load(open(p)); d = d[-1] if isinstance(d, list) else d
        return d
    except Exception:
        return None
def mhz(p):
    try:
        rows = [l.split() for l in open(p) if l.strip()]
        return round(statistics.mean(float(r[1]) for r in rows)), round(min(float(r[2]) for r in rows))
    except Exception:
        return None, None
print("| commit | round | FTL run1 (s) | FTL run2 (s) | ≈ITL run1 (ms) | MHz mean/min run1 | MHz mean/min run2 |")
print("| --- | --- | --- | --- | --- | --- | --- |")
per = {}
for d in sorted(glob.glob(os.path.join(run, "r*-*")), key=lambda p: (p.split("-")[-1], p)):
    if not os.path.isdir(d): continue
    name = os.path.basename(d); rnd, short = name.split("-", 1)
    a, b = load(f"{d}/res-1.json"), load(f"{d}/res-2.json")
    m1, m2 = mhz(f"{d}/mhz-1.txt"), mhz(f"{d}/mhz-2.txt")
    f1 = round(a["last_ttft"], 2) if a else None
    f2 = round(b["last_ttft"], 2) if b else None
    itl = None
    if a and a.get("last_gen_throughput"):
        itl = round(1000 * a["batch_size"] / a["last_gen_throughput"], 2)
    per.setdefault(short, []).append(f1)
    print(f"| {short} | {rnd[1:]} | {f1} | {f2} | {itl} | {m1[0]}/{m1[1]} | {m2[0]}/{m2[1]} |")
print()
for short, v in per.items():
    v = [x for x in v if x is not None]
    if v:
        print(f"- {short}: FTL run1 median {statistics.median(v):.2f} s over {len(v)} rounds (min {min(v):.2f}, max {max(v):.2f})")
EOF
log "done. Copy back: tar czf $(basename "$RUN").tgz -C '$(dirname "$RUN")' '$(basename "$RUN")'"
