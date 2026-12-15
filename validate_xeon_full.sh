#!/usr/bin/env bash
set -euo pipefail

repo=${1:?Usage: bash validate_xeon_full.sh REPO_URL FULL_COMMIT_SHA}
sha=${2:?Missing full commit SHA}
[[ $sha =~ ^[0-9a-f]{40}$ ]] || { echo 'Expected full commit SHA'; exit 2; }
if pgrep -x Runner.Worker >/dev/null; then
  echo 'Active CI job on this machine. Use an idle, reserved SPR.'
  exit 1
fi
root="$HOME/xeon-full-validation"
mkdir -p "$root"
exec 9>"$root/run.lock"
flock -n 9 || { echo 'Another validation is running'; exit 1; }
run=$(mktemp -d "$root/${sha:0:10}.XXXXXXXX")
echo "Run directory: $run"
echo "Host: $(hostname)  Commit: $sha"
src="$run/src"
git init -q "$src"
git -C "$src" fetch --quiet --depth=1 "$repo" "$sha"
git -C "$src" checkout --quiet --detach FETCH_HEAD
[[ $(git -C "$src" rev-parse HEAD) == "$sha" ]]
scripts="$src/scripts/ci/xeon"
grep -q 'SGLANG_TEST_OFFLINE_CACHED_MODELS=1' "$scripts/xeon_ci_start_container.sh" || { echo 'Wrong startup script'; exit 1; }
python3 "$scripts/test_xeon_ci_container_scripts.py"
echo "Building image, see $run/build.log"
docker build --no-cache --iidfile "$run/image-id" --build-arg "SGLANG_REPO=$repo" \
  --build-arg "VER_SGLANG=$sha" -f "$src/docker/xeon.Dockerfile" -t xeon-full-validation:local \
  "$src" >"$run/build.log" 2>&1 || { tail -40 "$run/build.log"; exit 1; }
image=$(<"$run/image-id")
[[ $(docker run --rm --entrypoint git "$image" rev-parse HEAD) == "$sha" ]] || { echo 'Image SHA mismatch'; exit 1; }
prefix="xeon_full_${BASHPID}"
cleanup() {
  bash "$scripts/xeon_ci_remove_container.sh" "${prefix}_0" "${prefix}_1"
}
trap cleanup EXIT
run_part() {
  local part=$1 socket=$2 cpus=$3 name="${prefix}_$2"
  cd "$src" || return 1
  XEON_CI_UNTRUSTED=1 GITHUB_WORKSPACE="$src" bash "$scripts/xeon_ci_start_container.sh" \
    --name "$name" --image "$image" -- --cpuset-cpus="$cpus" --cpuset-mems="$socket" \
    --memory=240g --shm-size=32g -e SGLANG_CPU_OMP_THREADS_BIND="$cpus" || return 1
  docker exec -w /sglang-checkout/ "$name" bash -ec '
    source /opt/.venv/bin/activate
    [[ $SGLANG_TEST_OFFLINE_CACHED_MODELS == 1 && -z $HF_TOKEN && -z $HF_HUB_OFFLINE && -z $SGLANG_IS_IN_CI ]] || { echo "Unexpected PR environment"; exit 1; }
    env -u SGLANG_USE_CPU_ENGINE python3 -c "import torch, sgl_kernel; from sglang.srt.platforms import current_platform; assert current_platform.is_cpu() and torch.cpu._is_amx_tile_supported() and hasattr(torch.ops.sgl_kernel, \"convert_weight_packed\")"
    python3 -c "import inspect, sglang.test.test_utils as utils; assert all(\"SGLANG_TEST_OFFLINE_CACHED_MODELS\" in inspect.getsource(func) for func in (utils.popen_launch_server, utils.run_bench_model_batch))"
    cd test
    exec python3 run_suite.py --hw cpu --suite extra-test-cpu-intel,extra-tp-test-cpu-intel \
      --auto-partition-id "$1" --auto-partition-size 4 --timeout-from-est-time --continue-on-error
  ' bash "$part"
}
failed=0
total=0
report() {
  local part=$1 status=$2 logfile="$run/part$1.log" summary
  summary=$(grep 'Test Summary:' "$logfile" | tail -1 || true)
  echo "part$part exit=$status ${summary:-MISSING SUMMARY}" | tee -a "$run/summary.txt"
  if [[ $summary =~ Test\ Summary:\ ([0-9]+)/([0-9]+)\ passed ]]; then
    total=$((total + BASH_REMATCH[2]))
    if (( status != 0 || BASH_REMATCH[1] != BASH_REMATCH[2] || BASH_REMATCH[2] == 0 )); then failed=1; fi
  else
    failed=1
  fi
}
for first in 0 2; do
  second=$((first + 1))
  echo "$(date -u) Starting partitions $first and $second"
  run_part "$first" 0 0-31 >"$run/part$first.log" 2>&1 & left=$!
  run_part "$second" 1 32-63 >"$run/part$second.log" 2>&1 & right=$!
  left_rc=0; right_rc=0
  wait "$left" || left_rc=$?
  wait "$right" || right_rc=$?
  report "$first" "$left_rc"
  report "$second" "$right_rc"
  cleanup
done
trap - EXIT
if (( failed )); then result=FAIL; else result=PASS; fi
echo "$result: $total registered test files in four partitions, SHA $sha" | tee -a "$run/summary.txt"
exit "$failed"