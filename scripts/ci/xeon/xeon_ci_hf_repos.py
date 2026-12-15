#!/usr/bin/env python3
"""List the Hugging Face repo ids the Xeon CPU suites name, for the prefetch.

The CPU counterpart of `scripts/ci/hf_repo_scan.py --partitions` (which only
covers CUDA suites): it reuses that file's static scanner, so test sources are
read as data and never imported. Unlike hf_repo_scan.py, it parses the scanned
tree (the PR) with the `ci_register.py` of its own checkout (the base branch),
so no code of the scanned tree runs. Run it on a GitHub-hosted runner all the
same: it reads PR files.

The tests run online without a token: CI_OFFLINE (SGLANG_IS_IN_CI) loads a
cached model offline, and anything else, public models and datasets included,
downloads anonymously at test time. Only a gated repo needs the token, so only
gated models are listed. Of the ids the scan yields, most public ones are only
named by unit tests (conversation templates, parsers) and some are hundreds of
GB, so prefetching them would fill the hosts' disks for nothing. A gated model
over --max-gb is left out too (a warning names it).

The list is the union over every file of the suites, not one partition: any
Xeon host can run any partition, so each host ends up needing all of them, and
a repo already in the host cache costs the prefetch one metadata call.

    python3 scripts/ci/xeon/xeon_ci_hf_repos.py --repo-root pr \\
        --suites extra-test-cpu-intel,extra-tp-test-cpu-intel >> "$GITHUB_OUTPUT"
    repo_ids=meta-llama/Llama-3.2-1B-Instruct openai/gpt-oss-20b ...

A scan problem is a warning and an empty list, never a failure: the tests then
download what they need the way they would without a prefetch.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

# scripts/ci/, where hf_repo_scan.py and its rerun_groups import live.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# This file's checkout, whose ci_register.py parses the scanned tree.
OWN_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

import hf_repo_scan  # noqa: E402


def cpu_suite_repo_ids(repo_root: str, suites: list) -> list:
    # Our ci_register.py, reading the scanned tree's files as data.
    ci_register = hf_repo_scan.load_ci_register(OWN_ROOT)
    tests = ci_register.collect_tests(
        ci_register.registered_test_files(repo_root), sanity_check=False
    )
    suite_tests, _ = ci_register.filter_tests(tests, ci_register.HWBackend.CPU, suites)
    scanner = hf_repo_scan.RepoIdScanner(repo_root)
    ids = set()
    for test in suite_tests:
        ids |= scanner.file_repo_ids(os.path.relpath(test.filename, repo_root))
    return sorted(ids)


# prefetch_hf_models.py leaves these out of a repo's download; size them the same.
_SKIPPED_DIRS = ("original/", "onnx/", "openvino/")
_SKIPPED_SUFFIXES = (".pth", ".gguf", ".onnx", ".h5", ".msgpack", ".tflite")


def download_gb(siblings: list) -> float:
    """What prefetch_hf_models.files_to_download would fetch, in GB."""
    files = {s["rfilename"]: s.get("size") or 0 for s in siblings}
    st_dirs = {os.path.dirname(f) for f in files if f.endswith(".safetensors")}
    total = sum(
        size
        for f, size in files.items()
        if not f.startswith(_SKIPPED_DIRS)
        and not f.endswith(_SKIPPED_SUFFIXES)
        and not (f.endswith((".bin", ".pt")) and os.path.dirname(f) in st_dirs)
    )
    return total / 1e9


def model_info(repo_id: str) -> dict:
    """The Hub's public metadata of a model, anonymously; {} if it is not one."""
    url = "https://huggingface.co/api/models/{}?blobs=true".format(
        urllib.parse.quote(repo_id, safe="/")
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 404):
            return {}
        raise


def gated_models(repo_ids: list, max_gb: float) -> list:
    keep = []
    for repo_id in repo_ids:
        try:
            info = model_info(repo_id)
        except Exception as exc:
            # Unknown: keep it, the prefetch decides with the token.
            print(f"::warning::{repo_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            keep.append(repo_id)
            continue
        if not info.get("gated"):
            continue  # not a model, or public: the test downloads it
        gb = download_gb(info.get("siblings", []))
        if gb > max_gb:
            print(
                f"::warning::not prefetching gated {repo_id}: {gb:.0f} GB > {max_gb:g} GB",
                file=sys.stderr,
            )
            continue
        keep.append(repo_id)
    return keep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root", required=True, help="Checkout whose tests are scanned."
    )
    parser.add_argument(
        "--suites", required=True, help="Comma-separated CPU suites, as run_suite.py."
    )
    parser.add_argument(
        "--max-gb", type=float, default=100, help="Largest gated repo to list."
    )
    args = parser.parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    try:
        ids = cpu_suite_repo_ids(os.path.abspath(args.repo_root), suites)
        ids = gated_models(ids, args.max_gb)
    except Exception as exc:
        print(
            f"::warning::xeon_ci_hf_repos: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        ids = []
    print(f"repo_ids={' '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
