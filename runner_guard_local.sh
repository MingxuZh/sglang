#!/usr/bin/env bash
# Run ON a Xeon CI host, as root:  sudo bash runner_guard_local.sh <status|log|enforce> [runner_dir]
#   status   read-only: current guard / .env / busy / recent refusals
#   log      install the guard in log mode (records refusals, blocks nothing)
#   enforce  same, but refuse jobs that break the rules
# runner_dir defaults to the single dir containing a .runner file under /home or /opt.
set -uo pipefail
GUARD_REF=3a18a97c6a171318806772b92e96a574032438c0
GUARD_SHA256=7d311cead2792e77c9c970fcd80661b07dd6769b4cba8b8578b8356a9a7faf3d
GUARD_URL="https://raw.githubusercontent.com/sgl-project/sglang/${GUARD_REF}/scripts/ci/xpu/runner_job_started_guard.sh"
IPATH=/usr/local/sbin/runner_job_started_guard.sh
WAIT_IDLE=${WAIT_IDLE:-1800}   # seconds to wait for a running job to finish before giving up

action=${1:-}; dir=${2:-}
[[ $action == status || $action == log || $action == enforce ]] || { sed -n '2,7p' "$0"; exit 1; }
[[ $(id -u) == 0 ]] || { echo "run with sudo"; exit 1; }
if [[ -z $dir ]]; then
  mapfile -t found < <(find /home /opt -maxdepth 4 -name .runner -type f 2>/dev/null | xargs -r -n1 dirname)
  [[ ${#found[@]} == 1 ]] || { echo "found ${#found[@]} runner dirs: ${found[*]:-none}; pass one as 2nd arg"; exit 1; }
  dir=${found[0]}
fi
env_file="$dir/.env"
[[ -f $dir/.runner && -f $dir/svc.sh && -f $dir/.service ]] || { echo "$dir is not a runner installed as a service"; exit 1; }
svc=$(cat "$dir/.service")
busy() { pgrep -x Runner.Worker >/dev/null; }
getv() { grep -E "^$1=" "$env_file" 2>/dev/null | tail -1 | cut -d= -f2-; }

echo "runner dir: $dir  service: $svc"
if [[ $action == status ]]; then
  echo "guard file: $( [[ -f $IPATH ]] && { sha256sum "$IPATH" | cut -c1-12; stat -c '%U:%G %a' "$IPATH"; } | xargs || echo none)"
  echo ".env: hook=$(getv ACTIONS_RUNNER_HOOK_JOB_STARTED) mode=$(getv XPU_RUNNER_GUARD_MODE) allowlist='$(getv XPU_RUNNER_GUARD_WORKFLOWS)' owner=$(stat -c '%U:%G %a' "$env_file" 2>/dev/null)"
  echo "service active: $(systemctl is-active "$svc")  job running: $(busy && echo yes || echo no)"
  echo "refusals (last 2 days, from syslog):"; journalctl -t sglang-xpu-runner-guard --since "-2d" --no-pager -q 2>/dev/null | tail -5
  exit 0
fi

# 1. fetch + verify the guard (pinned commit and checksum)
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
curl -fsSL "$GUARD_URL" -o "$tmp" || { echo "download failed: $GUARD_URL"; exit 1; }
echo "$GUARD_SHA256  $tmp" | sha256sum -c --quiet || { echo "checksum mismatch, not installing"; exit 1; }

# 2. wait until no job is running, so the restart never kills a job
waited=0
while busy; do
  (( waited >= WAIT_IDLE )) && { echo "a job is still running after ${WAIT_IDLE}s; nothing changed, try later"; exit 3; }
  (( waited % 60 == 0 )) && echo "waiting for the running job to finish (${waited}s)..."
  sleep 10; waited=$((waited + 10))
done

# 3. install guard, update .env (backup first, keep all other lines), lock .env
install -o root -g root -m 755 "$tmp" "$IPATH"
[[ -f $env_file ]] && cp -p "$env_file" "$env_file.bak.$(date +%Y%m%d%H%M%S)"
new=$(mktemp)
{ grep -vE '^(ACTIONS_RUNNER_HOOK_JOB_STARTED|XPU_RUNNER_GUARD_MODE)=' "$env_file" 2>/dev/null || true
  echo "ACTIONS_RUNNER_HOOK_JOB_STARTED=$IPATH"
  echo "XPU_RUNNER_GUARD_MODE=$action"; } > "$new"
cat "$new" > "$env_file"; rm -f "$new"
chown root:root "$env_file"; chmod 644 "$env_file"

# 4. restart the runner service
busy && echo "note: a job started in the meantime; restarting will cancel it" && sleep 5
(cd "$dir" && ./svc.sh stop >/dev/null && ./svc.sh start >/dev/null)
sleep 3
if systemctl is-active --quiet "$svc"; then
  echo "OK: guard installed, mode=$action, service $svc active"
  echo "--- $env_file"; cat "$env_file"
else
  echo "FAIL: service $svc is not active; check: systemctl status $svc"; exit 2
fi
