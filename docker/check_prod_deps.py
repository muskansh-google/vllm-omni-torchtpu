#!/usr/bin/env python3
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
"""Dependency guards for the prod stage of docker/Dockerfile.

Invoked during the prod Docker build from the bind-mounted build context (not
copied into the final image) to:
  1. Generate pip/uv constraints from the base image's installed vLLM metadata.
  2. Diff pre-installed packages before and after the omni install and fail if
     any shared base runtime package changed version.
  3. Run `uv pip check --system` and fail on any incompatibility other than the
     single known base-image `vllm-torchtpu-core` 0.0.0 stamp line.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from packaging.markers import Marker, Variable
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# Pre-installed base packages that the prod omni install must not move.
PROTECTED_PACKAGES = frozenset(
    {
        "torch",
        "vllm",
        "transformers",
        "diffusers",
        "accelerate",
        "tokenizers",
        "huggingface-hub",
        "safetensors",
        "vllm-torchtpu-core",
        "torch-tpu",
        "torchvision",
    }
)

_UV_CHECK_HEADER_RE = re.compile(
    r"^(?:Using Python .+|Checked \d+ packages? in .+|"
    r"All installed packages are compatible|"
    r"Found \d+ incompatibilit(?:y|ies))$"
)


def _marker_uses_extra(marker: Marker) -> bool:
    """Return True if a PEP 508 marker references the ``extra`` variable."""
    stack: list[object] = list(marker._markers)
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, tuple) and len(item) == 3:
            lhs, _op, rhs = item
            if (isinstance(lhs, Variable) and lhs.value == "extra") or (
                isinstance(rhs, Variable) and rhs.value == "extra"
            ):
                return True
    return False


def build_vllm_constraints(
    requires: Iterable[str] | None = None,
    environment: dict[str, str] | None = None,
) -> list[str]:
    """Build constraint lines from installed vLLM ``Requires-Dist`` metadata.

    Evaluates environment markers, skips ``extra``-conditioned requirements and
    direct-URL requirements, strips extras, and emits ``name+specifier``.
    """
    if requires is None:
        requires = importlib.metadata.requires("vllm") or []

    constraints: list[str] = []
    for raw in requires:
        req = Requirement(raw)
        if req.url:
            continue
        if req.marker is not None:
            if _marker_uses_extra(req.marker):
                continue
            if not req.marker.evaluate(environment):
                continue
        constraints.append(f"{req.name}{req.specifier}")
    return constraints


def write_vllm_constraints(out_path: str | None = None) -> None:
    """Write vLLM constraints to ``out_path`` (or stdout if omitted)."""
    lines = build_vllm_constraints()
    payload = "\n".join(lines) + ("\n" if lines else "")
    if out_path is None:
        sys.stdout.write(payload)
    else:
        Path(out_path).write_text(payload, encoding="utf-8")
        print(f"Wrote {len(lines)} vLLM constraints to {out_path}")


def parse_freeze(text: str) -> dict[str, str]:
    """Parse ``uv pip freeze`` / ``pip freeze`` output into canonical name -> spec."""
    packages: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            name, version = line.split("==", 1)
            packages[canonicalize_name(name.strip())] = version.strip()
        elif " @ " in line:
            name, url = line.split(" @ ", 1)
            packages[canonicalize_name(name.strip())] = f"@ {url.strip()}"
        else:
            packages[line] = ""
    return packages


def diff_freeze(
    before_text: str,
    after_text: str,
) -> list[tuple[str, str, str]]:
    """Return sorted ``(name, old, new)`` tuples for changed pre-installed packages."""
    before = parse_freeze(before_text)
    after = parse_freeze(after_text)
    changed: list[tuple[str, str, str]] = []
    for name in sorted(before):
        old = before[name]
        new = after.get(name)
        if new != old:
            changed.append((name, old, new if new is not None else "<removed>"))
    return changed


def check_freeze_diff(
    before_text: str,
    after_text: str,
    protected: Iterable[str] = PROTECTED_PACKAGES,
) -> list[tuple[str, str, str]]:
    """Print every changed pre-installed package and fail if a protected one moved."""
    changed = diff_freeze(before_text, after_text)
    if changed:
        print("Changed pre-installed packages:")
        for name, old, new in changed:
            print(f"  {name}: {old} -> {new}")
    else:
        print("Changed pre-installed packages: none")

    protected_set = {canonicalize_name(p) for p in protected}
    moved = [name for name, _, _ in changed if name in protected_set]
    if moved:
        sys.stdout.flush()
        sys.exit(
            "ERROR: shared base packages changed version during omni install: "
            + ", ".join(moved)
        )
    return changed


def check_freeze_files(before_path: str, after_path: str) -> None:
    """Compare two freeze files and fail if a protected package moved."""
    before_text = Path(before_path).read_text(encoding="utf-8")
    after_text = Path(after_path).read_text(encoding="utf-8")
    check_freeze_diff(before_text, after_text)


def _omni_core_requirement() -> str | None:
    """Return ``vllm-omni-torchtpu``'s ``vllm-torchtpu-core`` requirement string."""
    for raw in importlib.metadata.requires("vllm-omni-torchtpu") or []:
        req = Requirement(raw)
        if canonicalize_name(req.name) == "vllm-torchtpu-core":
            return f"{req.name}{req.specifier}"
    return None


def verify_uv_pip_check(
    output: str,
    returncode: int,
    core_req: str | None = None,
    core_version: str | None = None,
) -> None:
    """Fail if ``uv pip check`` reports anything beyond the known 0.0.0 core stamp."""
    if output:
        print(output.rstrip())
    if returncode == 0:
        return

    problems = [
        line.strip()
        for line in output.splitlines()
        if line.strip() and not _UV_CHECK_HEADER_RE.match(line.strip())
    ]

    allowed: str | None = None
    if core_version == "0.0.0" and core_req is not None:
        allowed = (
            f"The package `vllm-omni-torchtpu` requires `{core_req}`, "
            "but `0.0.0` is installed"
        )

    if allowed is not None and problems == [allowed]:
        print(
            "uv pip check: only the known base-image 0.0.0 core stamp "
            "incompatibility was reported; continuing."
        )
        return

    if not problems:
        sys.stdout.flush()
        sys.exit(
            f"ERROR: uv pip check failed with exit code {returncode} "
            "and no recognized incompatibility lines."
        )

    unexpected = [line for line in problems if line != allowed]
    sys.stdout.flush()
    sys.exit(
        "ERROR: uv pip check reported unexpected incompatibilities:\n"
        + "\n".join(f"  {line}" for line in (unexpected or problems))
    )


def run_uv_pip_check() -> None:
    """Run ``uv pip check --system`` and validate its output."""
    env = {**os.environ, "NO_COLOR": "1"}
    proc = subprocess.run(
        ["uv", "pip", "check", "--system"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=False,
    )
    core_version = importlib.metadata.version("vllm-torchtpu-core")
    core_req = _omni_core_requirement()
    verify_uv_pip_check(
        proc.stdout,
        proc.returncode,
        core_req=core_req,
        core_version=core_version,
    )


COMMANDS = {
    "vllm-constraints": write_vllm_constraints,
    "check-freeze": check_freeze_files,
    "check-pip": run_uv_pip_check,
}


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: check_prod_deps.py <command> [args...]")
    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        sys.exit(f"ERROR: unknown command '{cmd}'.")
    COMMANDS[cmd](*sys.argv[2:])


if __name__ == "__main__":
    main()
