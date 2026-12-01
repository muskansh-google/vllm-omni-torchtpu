# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for the release tooling under .buildkite/ and docker/.

Covers ci_gate.py, plan_publish.py (.buildkite/release/), wheel_utils.py
(.buildkite/scripts/), check_prod_deps.py (docker/) and the Docker build /
release scripts. They need only the standard library, pytest and packaging, so
they also run with ``--noconftest`` on a host without vLLM.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import zipfile
from types import ModuleType

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_BUILDKITE = _REPO_ROOT / ".buildkite"
_DOCKER = _REPO_ROOT / "docker"


def _load(path: pathlib.Path) -> ModuleType:
    name = f"_release_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ci_gate = _load(_BUILDKITE / "release/ci_gate.py")
plan_publish = _load(_BUILDKITE / "release/plan_publish.py")
wheel_utils = _load(_BUILDKITE / "scripts/wheel_utils.py")
check_prod_deps = _load(_DOCKER / "check_prod_deps.py")


# The tests/conftest.py autouse fixtures touch the TPU and vllm_torchtpu;
# these tests are pure CPU, so override them with no-ops.
@pytest.fixture(autouse=True)
def _sync_tpu() -> None:
    """Release tooling tests run on CPU without a TPU accelerator."""


@pytest.fixture(autouse=True)
def _omni_model_patches() -> None:
    """No model patches needed."""


@pytest.fixture(autouse=True)
def _torchtpu_eager_mode() -> None:
    """No torch_tpu eager mode needed."""


# --- ci_gate.py ---------------------------------------------------------------

BUILD_URL = "https://buildkite.com/vllm/vllm-omni-torchtpu-ci/builds/42"
CTX = ci_gate.CONTEXT


def _status(context: str, state: str, url: str = BUILD_URL) -> dict:
    return {"context": context, "state": state, "target_url": url}


def _nightly_statuses(state: str = "success", url: str = BUILD_URL) -> list[dict]:
    return [
        _status(f"{CTX}/unit-tests-omni-nightly", state, f"{url}#1"),
        _status(f"{CTX}/unit-tests-omni-multichip-nightly", state, f"{url}#2"),
    ]


def test_ci_gate_targets_this_repo() -> None:
    assert ci_gate.REPO == "vllm-project/vllm-omni-torchtpu"
    assert ci_gate.CONTEXT == "buildkite/vllm-omni-torchtpu-ci"


def test_ci_gate_required_steps_match_pipeline() -> None:
    pipeline = (_BUILDKITE / "pipeline.yml").read_text(encoding="utf-8")
    for step in ci_gate.REQUIRED_NIGHTLY_STEPS:
        assert f'key: "{step}"' in pipeline


@pytest.mark.parametrize(
    "context",
    [
        f"{CTX}/unit-tests-omni-nightly",
        f"{CTX}/unit_tests_omni_nightly",
        f"{CTX}/Unit Tests - Omni (Nightly)",
    ],
)
def test_ci_gate_step_name_normalizes_label_and_key(context: str) -> None:
    assert ci_gate.step_name(context) == "unit_tests_omni_nightly"


def test_ci_gate_passes_full_nightly_build() -> None:
    statuses = [_status(CTX, "success"), *_nightly_statuses()]
    url, reason = ci_gate.check("abc", statuses)
    assert reason is None
    assert url == BUILD_URL


def test_ci_gate_accepts_step_keys() -> None:
    statuses = [
        _status(CTX, "success"),
        _status(f"{CTX}/unit_tests_omni_nightly", "success", f"{BUILD_URL}#1"),
        _status(
            f"{CTX}/unit_tests_omni_multichip_nightly", "success", f"{BUILD_URL}#2"
        ),
    ]
    assert ci_gate.check("abc", statuses) == (BUILD_URL, None)


def test_ci_gate_fails_without_build() -> None:
    url, reason = ci_gate.check("abc", [])
    assert url is None
    assert "no buildkite/vllm-omni-torchtpu-ci build" in reason


def test_ci_gate_fails_on_failed_build() -> None:
    statuses = [_status(CTX, "failure"), *_nightly_statuses()]
    url, reason = ci_gate.check("abc", statuses)
    assert url is None
    assert "failure, not success" in reason


def test_ci_gate_fails_on_pr_lane_build() -> None:
    statuses = [
        _status(CTX, "success"),
        _status(f"{CTX}/unit-tests-omni-pr", "success", f"{BUILD_URL}#1"),
    ]
    url, reason = ci_gate.check("abc", statuses)
    assert url is None
    assert "unit_tests_omni_nightly" in reason
    assert "unit_tests_omni_multichip_nightly" in reason


def test_ci_gate_requires_every_nightly_step() -> None:
    statuses = [
        _status(CTX, "success"),
        _status(f"{CTX}/unit-tests-omni-nightly", "success", f"{BUILD_URL}#1"),
        _status(
            f"{CTX}/unit-tests-omni-multichip-nightly", "failure", f"{BUILD_URL}#2"
        ),
    ]
    url, reason = ci_gate.check("abc", statuses)
    assert url is None
    assert "unit_tests_omni_multichip_nightly" in reason
    assert "unit_tests_omni_nightly," not in reason


def test_ci_gate_ignores_steps_of_older_builds() -> None:
    older = "https://buildkite.com/vllm/vllm-omni-torchtpu-ci/builds/41"
    statuses = [_status(CTX, "success"), *_nightly_statuses(url=older)]
    url, reason = ci_gate.check("abc", statuses)
    assert url is None
    assert reason is not None


def test_ci_gate_newest_step_status_wins() -> None:
    # Newest first: a retried step that failed after an earlier success.
    statuses = [
        _status(CTX, "success"),
        *_nightly_statuses("failure"),
        *_nightly_statuses("success"),
    ]
    url, _ = ci_gate.check("abc", statuses)
    assert url is None


# --- plan_publish.py ----------------------------------------------------------

PROD = "us-central1-docker.pkg.dev/p/r/vllm-omni-torchtpu-prod@sha256:" + "a" * 64


def _steps(**overrides: object) -> list[dict]:
    kwargs: dict = {
        "version": "0.34.0",
        "prod": PROD,
        "prerelease": False,
        "branch": "releases/v0.34.0",
        "torchtpu_version": "0.34.0",
    }
    kwargs.update(overrides)
    return plan_publish.build_steps(**kwargs)


def test_plan_publish_steps_and_dependencies() -> None:
    steps = _steps()
    assert [s["key"] for s in steps] == [
        "approve_publish",
        "publish_images",
        "publish_wheel",
        "verify_published",
    ]
    by_key = {s["key"]: s for s in steps}
    assert by_key["approve_publish"]["depends_on"] == ["plan_publish"]
    assert by_key["publish_images"]["depends_on"] == ["approve_publish"]
    assert by_key["publish_wheel"]["depends_on"] == ["approve_publish"]
    assert by_key["verify_published"]["depends_on"] == [
        "publish_images",
        "publish_wheel",
    ]
    for key in ("publish_images", "publish_wheel", "verify_published"):
        assert by_key[key]["agents"] == {"queue": "release-vllm-torchtpu"}
    assert by_key["publish_images"]["secrets"] == ["DOCKERHUB_TOKEN_VLLM_OMNI_TORCHTPU"]
    assert by_key["publish_wheel"]["env"] == {"PUBLISH_PYPI": "vllm-omni-torchtpu"}
    assert by_key["publish_wheel"]["commands"] == [
        "bash .buildkite/scripts/publish_wheel.sh"
    ]
    # Only the Docker Hub step may read the Docker Hub token.
    assert "secrets" not in by_key["publish_wheel"]
    assert "secrets" not in by_key["verify_published"]


def test_plan_publish_prompt_names_version_digest_and_repo() -> None:
    prompt = _steps()[0]["prompt"]
    assert "vllm-omni-torchtpu 0.34.0" in prompt
    assert PROD in prompt
    assert "vllm/vllm-omni-torchtpu:v0.34.0" in prompt
    assert "vllm-torchtpu 0.34.0" in prompt


def test_plan_publish_release_offers_latest() -> None:
    latest = _steps()[0]["fields"][0]
    assert latest["key"] == "dockerhub_move_latest"
    assert [o["value"] for o in latest["options"]] == ["yes", "no"]
    assert latest["default"] == "yes"


def test_plan_publish_prerelease_never_moves_latest() -> None:
    latest = _steps(version="0.34.0rc1", prerelease=True)[0]["fields"][0]
    assert [o["value"] for o in latest["options"]] == ["no"]
    assert latest["default"] == "no"


def test_plan_publish_overwrite_defaults_to_no() -> None:
    overwrite = _steps()[0]["fields"][1]
    assert overwrite["key"] == "dockerhub_overwrite"
    assert overwrite["default"] == "no"


def test_plan_publish_teams_and_queue() -> None:
    block = _steps()[0]
    assert "allowed_teams" not in block
    steps = _steps(teams=["release-approvers"], queue="release-omni")
    assert steps[0]["allowed_teams"] == ["release-approvers"]
    assert steps[1]["agents"] == {"queue": "release-omni"}


def test_plan_publish_main_prints_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    meta = {
        "release-version": "0.34.0rc1",
        "release-image-prod": PROD,
        "release-prerelease": "yes",
        "release-torchtpu-version": "0.34.0",
    }
    monkeypatch.setattr(plan_publish, "meta", meta.__getitem__)
    monkeypatch.setenv("BUILDKITE_BRANCH", "releases/v0.34.0")
    monkeypatch.setenv("RELEASE_APPROVER_TEAMS", "a,,b")
    monkeypatch.delenv("RELEASE_QUEUE", raising=False)
    monkeypatch.delenv("RELEASE_DOCKERHUB_REPO", raising=False)
    plan_publish.main()
    steps = json.loads(capsys.readouterr().out)["steps"]
    assert steps[0]["allowed_teams"] == ["a", "b"]
    assert "0.34.0rc1" in steps[0]["block"]
    assert [o["value"] for o in steps[0]["fields"][0]["options"]] == ["no"]


# --- wheel_utils.py -----------------------------------------------------------


def _wheel(tmp_path: pathlib.Path, name: str, members: list[str]) -> str:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        for member in members:
            zf.writestr(member, "")
    return str(path)


GOOD_MEMBERS = [
    "vllm_omni_torchtpu/__init__.py",
    "vllm_omni_torchtpu/worker/base.py",
    "vllm_omni_torchtpu-0.34.0.dist-info/METADATA",
    "vllm_omni_torchtpu-0.34.0.dist-info/entry_points.txt",
]


def test_verify_built_wheel_accepts_release(capsys: pytest.CaptureFixture) -> None:
    wheel_utils.verify_built_wheel(
        "dist/vllm_omni_torchtpu-0.34.0rc1-py3-none-any.whl", "0.34.0rc1"
    )
    assert "0.34.0rc1" in capsys.readouterr().out


def test_verify_built_wheel_rejects_wrong_version() -> None:
    with pytest.raises(SystemExit, match="!= release version"):
        wheel_utils.verify_built_wheel(
            "vllm_omni_torchtpu-0.0.0-py3-none-any.whl", "0.34.0"
        )


def test_verify_built_wheel_rejects_platform_wheel() -> None:
    with pytest.raises(SystemExit, match="not py3-none-any"):
        wheel_utils.verify_built_wheel(
            "vllm_omni_torchtpu-0.34.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "0.34.0",
        )


def test_verify_wheel_contents(tmp_path: pathlib.Path) -> None:
    good = _wheel(tmp_path, "good.whl", GOOD_MEMBERS)
    wheel_utils.verify_wheel_contents(good)

    for stray in ("tests/test_packaging.py", ".buildkite/pipeline.yml", "docs/x.md"):
        bad = _wheel(tmp_path, "bad.whl", [*GOOD_MEMBERS, stray])
        with pytest.raises(SystemExit, match="stray files"):
            wheel_utils.verify_wheel_contents(bad)

    empty = _wheel(tmp_path, "empty.whl", GOOD_MEMBERS[2:])
    with pytest.raises(SystemExit, match="no vllm_omni_torchtpu modules"):
        wheel_utils.verify_wheel_contents(empty)


@pytest.mark.parametrize(
    "filename",
    [
        "vllm_omni_torchtpu-0.34.0-py3-none-any.whl",
        "vllm_omni_torchtpu-0.34.0.tar.gz",
    ],
)
def test_verify_publish_dist_accepts(filename: str) -> None:
    wheel_utils.verify_publish_dist(filename, "vllm-omni-torchtpu", "0.34.0")


@pytest.mark.parametrize(
    ("filename", "match"),
    [
        ("vllm_torchtpu_core-0.34.0-py3-none-any.whl", "PUBLISH_PYPI"),
        ("vllm_omni_torchtpu-0.34.1.tar.gz", "release version"),
    ],
)
def test_verify_publish_dist_rejects(filename: str, match: str) -> None:
    with pytest.raises(SystemExit, match=match):
        wheel_utils.verify_publish_dist(filename, "vllm-omni-torchtpu", "0.34.0")


def _jwt(claims: dict) -> str:
    def enc(obj: dict) -> str:
        raw = json.dumps(obj).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{enc({'alg': 'RS256'})}.{enc(claims)}.sig"


def test_gcp_oidc_claims() -> None:
    good = {"iss": "https://accounts.google.com", "aud": "pypi"}
    claims = wheel_utils.decode_jwt_claims(_jwt(good))
    assert claims == good
    assert wheel_utils.check_gcp_oidc_claims(claims, "pypi") is None
    assert "not Google Cloud" in wheel_utils.check_gcp_oidc_claims(
        {**good, "iss": "https://token.actions.githubusercontent.com"}, "pypi"
    )
    assert "audience" in wheel_utils.check_gcp_oidc_claims(
        {**good, "aud": "sigstore"}, "pypi"
    )


def test_decode_jwt_claims_rejects_non_jwt() -> None:
    with pytest.raises(SystemExit, match="not a JWT"):
        wheel_utils.decode_jwt_claims("not-a-token")


def test_wheel_utils_cli_rejects_unknown_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["wheel_utils.py", "nope"])
    with pytest.raises(SystemExit, match="unknown command"):
        wheel_utils.main()


# --- docker/check_prod_deps.py ------------------------------------------------


def test_build_vllm_constraints_filters_markers_extras_and_urls() -> None:
    env = {
        "platform_machine": "x86_64",
        "python_version": "3.12",
        "sys_platform": "linux",
    }
    requires = [
        "transformers<5.21.0,>=5.16.1",
        "fastapi[standard]<0.137.0,>=0.133.0",
        "mistral_common[image,audio]>=1.11.6",
        "numpy",
        'protobuf>=5.29.6; platform_machine != "s390x"',
        'protobuf==7.36.1; platform_machine == "s390x"',
        'six>=1.16.0; python_version > "3.11"',
        'tomli>=2.0; python_version < "3.11"',
        'zentorch==2.14.0.1; extra == "zen"',
        'soundfile; sys_platform == "linux" and extra == "audio"',
        'weird>=1.0; extra != "dev"',
        "vllm-local @ https://example.com/vllm_local-1.0.whl",
        "git-dep @ git+https://github.com/example/repo.git@main",
    ]
    constraints = check_prod_deps.build_vllm_constraints(requires, environment=env)
    assert constraints == [
        "transformers<5.21.0,>=5.16.1",
        "fastapi<0.137.0,>=0.133.0",
        "mistral_common>=1.11.6",
        "numpy",
        "protobuf>=5.29.6",
        "six>=1.16.0",
    ]


def test_build_vllm_constraints_empty() -> None:
    assert check_prod_deps.build_vllm_constraints([]) == []


def test_check_freeze_diff_allows_new_and_non_protected_changes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = (
        "# comment\n"
        "torch==2.13.0+cpu\n"
        "transformers==5.20.2\n"
        "packaging==26.2\n"
        "vllm @ git+https://github.com/vllm-project/vllm.git@abc123\n"
    )
    after = (
        "torch==2.13.0+cpu\n"
        "transformers==5.20.2\n"
        "packaging==26.3\n"
        "diffusers==0.40.0\n"
        "accelerate==1.12.0\n"
        "vllm @ git+https://github.com/vllm-project/vllm.git@abc123\n"
    )
    changed = check_prod_deps.check_freeze_diff(before, after)
    assert changed == [("packaging", "26.2", "26.3")]
    out = capsys.readouterr().out
    assert "packaging: 26.2 -> 26.3" in out


def test_check_freeze_diff_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    freeze = "torch==2.13.0+cpu\ntransformers==5.20.2\n"
    assert check_prod_deps.check_freeze_diff(freeze, freeze) == []
    assert "none" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("before_line", "after_line", "expected_name"),
    [
        ("torch==2.13.0+cpu", "torch==2.14.0+cpu", "torch"),
        (
            "vllm @ git+https://github.com/vllm-project/vllm.git@aaa",
            "vllm==0.33.0",
            "vllm",
        ),
        ("transformers==5.20.2", "transformers==5.19.0", "transformers"),
        ("diffusers==0.42.0", "diffusers==0.40.0", "diffusers"),
        ("accelerate==1.13.0", "accelerate==1.12.0", "accelerate"),
        ("tokenizers==0.23.3", "tokenizers==0.22.0", "tokenizers"),
        ("huggingface_hub==2.4.0", "huggingface-hub==1.33.0", "huggingface-hub"),
        ("safetensors==0.8.0", "", "safetensors"),
    ],
)
def test_check_freeze_diff_fails_on_protected_packages(
    before_line: str,
    after_line: str,
    expected_name: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match=expected_name):
        check_prod_deps.check_freeze_diff(before_line + "\n", after_line + "\n")
    out = capsys.readouterr().out
    assert f"{expected_name}:" in out
    assert "->" in out


def test_verify_uv_pip_check_passes_when_clean() -> None:
    output = (
        "Using Python 3.12.16 environment at: /usr/local\n"
        "Checked 212 packages in 145ms\n"
        "All installed packages are compatible\n"
    )
    check_prod_deps.verify_uv_pip_check(
        output,
        returncode=0,
        core_req="vllm-torchtpu-core>=0.33.0",
        core_version="0.33.0",
    )


def test_verify_uv_pip_check_allows_single_known_core_0_0_0_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = (
        "Using Python 3.12.16 environment at: /usr/local\n"
        "Checked 270 packages in 7ms\n"
        "Found 1 incompatibility\n"
        "The package `vllm-omni-torchtpu` requires `vllm-torchtpu-core>=0.33.0`, "
        "but `0.0.0` is installed\n"
    )
    check_prod_deps.verify_uv_pip_check(
        output,
        returncode=1,
        core_req="vllm-torchtpu-core>=0.33.0",
        core_version="0.0.0",
    )
    assert "0.0.0 core stamp" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("output", "core_version", "match"),
    [
        # Same line is rejected if installed core is not stamped 0.0.0.
        (
            "Checked 270 packages in 7ms\n"
            "Found 1 incompatibility\n"
            "The package `vllm-omni-torchtpu` requires `vllm-torchtpu-core>=0.33.0`, "
            "but `0.0.0` is installed\n",
            "0.32.0",
            "unexpected incompatibilities",
        ),
        # Another package mentioning vllm-torchtpu-core must fail (no broad grep -v).
        (
            "Checked 270 packages in 7ms\n"
            "Found 1 incompatibility\n"
            "The package `other-pkg` requires `vllm-torchtpu-core>=0.33.0`, "
            "but `0.0.0` is installed\n",
            "0.0.0",
            "other-pkg",
        ),
        # Non-0.0.0 version mismatch for vllm-omni-torchtpu must fail.
        (
            "Checked 270 packages in 7ms\n"
            "Found 1 incompatibility\n"
            "The package `vllm-omni-torchtpu` requires `vllm-torchtpu-core>=0.33.0`, "
            "but `0.32.0` is installed\n",
            "0.0.0",
            "0.32.0",
        ),
        # Known line alongside another real incompatibility must fail.
        (
            "Checked 270 packages in 7ms\n"
            "Found 2 incompatibilities\n"
            "The package `vllm-omni-torchtpu` requires `vllm-torchtpu-core>=0.33.0`, "
            "but `0.0.0` is installed\n"
            "The package `gcsfs` requires `fsspec>=2026.9.0`, "
            "but `2025.9.0` is installed\n",
            "0.0.0",
            "gcsfs",
        ),
        # Non-zero exit with no recognized problem line must fail.
        (
            "Checked 270 packages in 7ms\n",
            "0.0.0",
            "no recognized incompatibility",
        ),
    ],
)
def test_verify_uv_pip_check_rejects_unexpected_issues(
    output: str, core_version: str, match: str
) -> None:
    with pytest.raises(SystemExit, match=match):
        check_prod_deps.verify_uv_pip_check(
            output,
            returncode=1,
            core_req="vllm-torchtpu-core>=0.33.0",
            core_version=core_version,
        )


def test_check_prod_deps_cli_rejects_unknown_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["check_prod_deps.py", "nope"])
    with pytest.raises(SystemExit, match="unknown command"):
        check_prod_deps.main()


# --- Docker build and release scripts -----------------------------------------


def _run_build_image_with_stub(tmp_path: pathlib.Path, args: list[str]) -> list[str]:
    """Run docker/build_image.sh with a stub `docker` binary and return its argv."""
    args_file = tmp_path / "docker_args.json"
    stub = tmp_path / "docker"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ.get('PATH', '')}"}
    proc = subprocess.run(
        ["bash", str(_DOCKER / "build_image.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    return json.loads(args_file.read_text(encoding="utf-8"))


def test_build_image_help_reflects_keeping_base_core() -> None:
    proc = subprocess.run(
        ["bash", str(_DOCKER / "build_image.sh"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "main's HEAD" not in proc.stdout
    assert "keep the" in proc.stdout and "base image's core" in proc.stdout


def test_build_image_dev_keeps_base_core_by_default(tmp_path: pathlib.Path) -> None:
    argv = _run_build_image_with_stub(tmp_path, ["--target", "dev", "-t", "local:dev"])
    assert "CORE_COMMIT=" in argv
    assert "VLLM_COMMIT_HASH=" in argv
    assert "BASE_IMAGE=vllm/vllm-torchtpu:nightly" in argv


def test_build_image_dev_accepts_explicit_core_commit(
    tmp_path: pathlib.Path,
) -> None:
    argv = _run_build_image_with_stub(
        tmp_path,
        [
            "--target",
            "dev",
            "--core-commit",
            "deadbeef",
            "--core-version",
            "0.34.0",
            "-t",
            "local:dev",
        ],
    )
    assert "CORE_COMMIT=deadbeef" in argv
    assert "CORE_VERSION=0.34.0" in argv


def test_release_and_nightly_scripts_do_not_reinstall_core_from_git() -> None:
    build_image = (_DOCKER / "build_image.sh").read_text(encoding="utf-8")
    nightly = (_BUILDKITE / "scripts/publish_nightly_images.sh").read_text(
        encoding="utf-8"
    )
    release_build = (_BUILDKITE / "release/build_images.sh").read_text(encoding="utf-8")
    readme = (_BUILDKITE / "release/README.md").read_text(encoding="utf-8")
    dockerfile = (_DOCKER / "Dockerfile").read_text(encoding="utf-8")

    assert "git ls-remote" not in build_image
    assert "git ls-remote" not in nightly
    assert "--core-commit" not in nightly
    assert "releases/v${TORCHTPU}" not in release_build
    assert "--core-commit" not in release_build
    assert "import vllm_omni_torchtpu, vllm_omni" in release_build
    assert (
        "reinstalls\n`vllm-torchtpu-core` at the `vllm-torchtpu` `main`" not in readme
    )
    assert "/workspace/vllm-torchtpu/src:/workspace/vllm-torchtpu" in dockerfile
