"""Local verification and content-bound receipts shared by TEA Data projects.

Receipts are evidence of commands run locally, not signatures or independent
review approvals. Source and log hashes prevent accidental reuse after changes.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, Callable, Generator, Mapping, Sequence
import uuid

if TYPE_CHECKING:
    from teadata.dataset_metadata import NativeSourceRef
    from teadata.provenance import ProvenanceStore
    from teadata.release import DataRelease


SCHEMA_VERSION = 2
MAX_RECEIPT_BYTES = 4 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
DEFAULT_CHECK_TIMEOUTS = {"library": 3600.0, "app": 900.0}
IGNORED_SOURCE_PARTS = frozenset({
    ".git", ".local", ".venv", ".cache", "__pycache__", ".pytest_cache", ".ruff_cache",
})
TEST_ENVIRONMENT = {
    "DATABASE_URL": "", "DEBUG": "0", "SECRET_KEY": "local-verification-only",
    "PYTHON_DOTENV_DISABLED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "TZ": "UTC",
    "PYTHONOPTIMIZE": "0", "PYTHONNOUSERSITE": "1",
}
GIT_LFS_PRE_PUSH = '''#!/bin/sh
command -v git-lfs >/dev/null 2>&1 || { printf >&2 "\\n%s\\n\\n" "This repository is configured for Git LFS but 'git-lfs' was not found on your path. If you no longer wish to use Git LFS, remove this hook by deleting the 'pre-push' file in the hooks directory (set by 'core.hookspath'; usually '.git/hooks')."; exit 2; }
git lfs pre-push "$@"
'''


class ReceiptError(RuntimeError):
    """A receipt cannot establish a passing check of the selected source."""


@dataclass(frozen=True)
class Check:
    name: str
    argv: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "argv": list(self.argv)}


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _git_environment() -> dict[str, str]:
    # Git hooks export repository-local context that overrides an explicit -C.
    # Git owns this list; preserve unrelated transport and global settings.
    local = set(subprocess.check_output(["git", "rev-parse", "--local-env-vars"],
                                       stdin=subprocess.DEVNULL, stderr=subprocess.PIPE).decode().splitlines())
    return {key: value for key, value in os.environ.items() if key not in local}


def _git(root: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *arguments], env=_git_environment(),
                                   stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)


def source_identity(root: Path) -> dict[str, Any]:
    """Hash Git-visible source, including unstaged, staged, deleted, and new files.

    Raw inputs and .cache artifacts are intentionally outside ordinary code
    checks. A release check covers its selected manifest and verified artifacts.
    Output directories never participate, even before ignore rules are installed.
    """
    root = root.resolve()
    names = set(_git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0"))
    files = []
    for raw in sorted(names):
        if not raw:
            continue
        name = os.fsdecode(raw)
        relative = Path(name)
        if (
            any(part in IGNORED_SOURCE_PARTS or part.endswith(".egg-info") for part in relative.parts)
            or relative.parts[0] in {"build", "dist", "data"}
            or relative.parts[:2] in {("teadata", "data"), ("provenance", "objects")}
        ):
            continue
        path = root / relative
        if path.is_symlink():
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ReceiptError(f"Source symlink must resolve to a file inside the repository: {name}")
            identity = {"kind": "symlink", "target_sha256": sha256(os.fsencode(os.readlink(path))).hexdigest(),
                        "sha256": _digest(resolved)}
        elif path.is_file():
            identity = {"kind": "file", "sha256": _digest(path), "executable": bool(path.stat().st_mode & 0o111)}
        elif not path.exists():
            identity = {"kind": "deleted"}
        else:
            raise ReceiptError(f"Unsupported source entry: {name}")
        files.append({"path": relative.as_posix(), **identity})
    lockfile = root / "uv.lock"
    return {
        "head": _git(root, "rev-parse", "HEAD").decode().strip(),
        "content_sha256": sha256(_canonical(files)).hexdigest(),
        "file_count": len(files),
        "lock_sha256": _digest(lockfile) if lockfile.is_file() else None,
    }


def default_checks(
    kind: str, *, release: str | None = None, native_evidence: tuple[Path, str] | None = None,
) -> list[Check]:
    if kind == "library":
        checks = [
            Check("ruff", ("@python", "-m", "ruff", "check", ".")),
            Check("types", ("@python", "-m", "ty", "check", ".")),
            Check("dependencies", ("@python", "-m", "deptry", ".")),
            Check("pytest", ("@python", "-m", "pytest", "--durations=15")),
        ]
    elif kind == "app":
        checks = [
            Check("ruff", ("@python", "-m", "ruff", "check", ".")),
            Check("migrations", ("@python", "manage.py", "makemigrations", "--check", "--dry-run")),
            Check("frontend-javascript", (
                "node", "--test", "static/js/tests/**/*.test.cjs", "frontend/tests/**/*.test.mjs",
            )),
            Check("pytest", ("@python", "-m", "pytest")),
        ]
    else:
        raise ValueError("Project kind must be library or app")
    if release is not None:
        command = ("@python", "-m", "teadata.verification", "--validate-release", release, "--kind", kind)
        if native_evidence is not None:
            path, pin = native_evidence
            command += ("--native-evidence", str(path), "--native-evidence-sha256", pin)
        checks.append(Check("data-release", command))
    return checks


def _environment_identity(python: str, kind: str, root: Path) -> dict[str, Any]:
    script = """import hashlib, importlib.metadata, importlib.util, json, platform
from pathlib import Path
spec = importlib.util.find_spec('teadata')
digest = hashlib.sha256()
if spec and spec.origin:
 root = Path(spec.origin).parent
 for path in sorted(root.rglob('*')):
  if path.is_file() and path.suffix in {'.py', '.yaml', '.md', '.json'} and not any(part in {'data', '.cache', '__pycache__'} for part in path.relative_to(root).parts):
   digest.update(path.relative_to(root).as_posix().encode() + b'\\0' + path.read_bytes())
print(json.dumps({"python": platform.python_version(), "implementation": platform.python_implementation(),
 "system": platform.system(), "release": platform.release(), "architecture": platform.machine(),
 "teadata_source_sha256": digest.hexdigest() if spec else None,
 "packages": sorted((item.metadata.get('Name', '').lower(), item.version)
                    for item in importlib.metadata.distributions())}, sort_keys=True))
"""
    environment = json.loads(subprocess.check_output([python, "-c", script], cwd=root, env=_test_environment(), stdin=subprocess.DEVNULL))
    for name in ("uv", "node") if kind == "app" else ("uv",):
        try:
            environment[name] = subprocess.check_output([name, "--version"], stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT).decode().strip()
        except (OSError, subprocess.CalledProcessError):
            environment[name] = None
    return environment


def _input_identity(
    root: Path, *, kind: str, paired_library: Path | None, release: str | None,
    native_evidence: Path | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "kind": kind, "mode": "paired" if paired_library else "locked",
        "project": source_identity(root), "runner_sha256": _digest(Path(__file__)),
        "test_environment": TEST_ENVIRONMENT,
    }
    if paired_library is not None:
        result["library"] = source_identity(paired_library)
    if native_evidence is not None and release is None:
        raise ReceiptError("Native evidence requires a selected entity release")
    if release is not None:
        path = Path(release).expanduser()
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise ReceiptError("A release check requires a retained local manifest")
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ReceiptError("Release manifest is too large")
        result["release_manifest_sha256"] = _digest(path)
        # Capture bytes as inputs here; the data-release command owns semantic
        # validation of the catalog, processing receipt, and artifact bindings.
        # A later receipt verification must also reject changed artifact bytes.
        document = json.loads(path.read_text())
        if not isinstance(document, dict):
            raise ReceiptError("Release manifest must be a JSON object")
        if document.get("schema_version") == 5:
            raise ReceiptError("The producer qualification check requires the original entity core manifest. "
                               "Verify a pinned composition with DataRelease.verify().")
        artifacts = document.get("artifacts", {})
        if not isinstance(artifacts, dict) or not artifacts:
            raise ReceiptError("Release manifest has no artifacts")
        identities = {}
        for role, artifact in artifacts.items():
            filename = artifact.get("filename") if isinstance(artifact, dict) else None
            if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename in {".", ".."} or "\\" in filename:
                raise ReceiptError("Release artifact names must be portable filenames")
            asset = path.parent / filename
            identities[role] = {"filename": filename, "sha256": _digest(asset), "size_bytes": asset.stat().st_size}
        result["release_artifacts"] = identities
        if native_evidence is not None or document.get("catalog", {}).get("native_sources"):
            from teadata.manifest import ContractError
            from teadata.release import DataRelease

            try:
                parent = DataRelease(path, expected_sha256=result["release_manifest_sha256"], offline=True)
                locations = None
                if native_evidence is None:
                    sources = parent.verify_native_sources()
                    result["native_sources"] = {pin: {name: _digest(asset) for name, asset in files.items()}
                                                for pin, files in sources.items()}
                else:
                    binding = _NativeEvidence.read(native_evidence)
                    locations = binding.for_release(parent)
                    result["native_evidence_map_sha256"] = binding.sha256
                    result["native_sources"] = {}
                evidence = {}
                for ref in parent.catalog.native_sources:
                    with _reviewed_release_child(parent, ref, locations) as (child, store):
                        if locations is not None:
                            result["native_sources"][ref.manifest_sha256] = {
                                "manifest": child.manifest_sha256,
                                **{name: _digest(asset) for name, (asset, _) in child._verified_bytes.items()},
                                **{name: _digest(asset) for name, (asset, _, _) in child._column_schema_data.items()},
                            }
                        review = _native_review(child, store)
                        evidence[ref.manifest_sha256] = {"family": review.label, "records": review.evidence()}
                result["native_evidence"] = evidence
            except (ContractError, OSError, ValueError) as error:
                raise ReceiptError(f"A release check requires verified retained native sources: {error}") from error
    return result


def _write_document(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(_canonical(document))
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def _run_check(check: Check, root: Path, log: Path, replacements: Mapping[str, str], environment: Mapping[str, str], timeout: float) -> dict[str, Any]:
    argv = [replacements.get(item, item) for item in check.argv]
    started = time.monotonic()
    interrupted = timed_out = False
    with log.open("wb") as stream:
        log.chmod(0o600)
        try:
            process = subprocess.Popen(argv, cwd=root, env=dict(environment), stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _stop_process(process)
                returncode = 124
            except KeyboardInterrupt:
                interrupted = True
                _stop_process(process)
                returncode = 130
        except OSError as error:
            stream.write(f"Unable to start check: {type(error).__name__}: {error}\n".encode())
            returncode = 127
    return {
        **check.to_dict(), "returncode": returncode,
        "duration_seconds": round(time.monotonic() - started, 3),
        "timed_out": timed_out, "interrupted": interrupted,
        "log": log.name, "log_sha256": _digest(log),
    }


def _test_environment() -> dict[str, str]:
    excluded = ("TEADATA_", "GOOGLE_", "RESEARCH_GOOGLE_", "EMAIL_", "REPROQ_", "PYTEST_", "PYTHON")
    environment = {
        key: value for key, value in _git_environment().items()
        if not key.startswith(excluded) and key not in {
            "DATABASE_URL", "DJANGO_SETTINGS_MODULE", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV",
            "NODE_OPTIONS", "NODE_PATH",
        }
    }
    return {**environment, **TEST_ENVIRONMENT}


def _try_environment_identity(python: str, kind: str, root: Path) -> dict[str, Any] | None:
    try:
        return _environment_identity(python, kind, root)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return None


def _controller_python_version() -> str:
    return ".".join(str(part) for part in sys.version_info[:3])


def _latest_pointer(
    checks_root: Path, kind: str, *, paired: bool, version: str, release: str | None,
    native_evidence: Path | None = None,
) -> Path:
    mode = "paired" if paired else "locked"
    name = f"latest-{kind}-{mode}-{version}"
    if release is not None:
        name += f"-release-{sha256(os.fsencode(release)).hexdigest()}"
    if native_evidence is not None:
        name += f"-evidence-{sha256(os.fsencode(native_evidence)).hexdigest()}"
    return checks_root / f"{name}.json"


def _check_runtime(root: Path, *, paired: bool) -> tuple[str, str, Path | None, list[Check]]:
    """One interpreter/setup authority for executing and verifying checks."""
    version = _controller_python_version()
    if not paired:
        return version, sys.executable, None, []
    environment = root / ".local" / f"check-env-{version}"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    setup = [
        Check("setup-locked", ("uv", "sync", "--locked", "--python", version)),
        Check("setup-paired", ("uv", "pip", "install", "--python", "@python", "--no-deps", "--editable", "@library")),
        Check("setup-dependencies", ("uv", "pip", "check", "--python", "@python")),
    ]
    return version, str(python), environment, setup


def _resolved_timeout(kind: str, timeout: float | None) -> float:
    selected = DEFAULT_CHECK_TIMEOUTS[kind] if timeout is None else timeout
    if not isfinite(selected) or selected <= 0:
        raise ValueError("--timeout must be finite and positive")
    return selected


def run_checks(
    root: Path,
    *,
    kind: str,
    paired_library: Path | None = None,
    release: str | None = None,
    native_evidence: Path | None = None,
    checks: Sequence[Check] | None = None,
    timeout: float | None = None,
) -> Path:
    timeout = _resolved_timeout(kind, timeout)
    root = root.resolve()
    paired_library = paired_library.resolve() if paired_library is not None else None
    native_evidence = root / native_evidence if native_evidence is not None else None
    before = _input_identity(root, kind=kind, paired_library=paired_library, release=release, native_evidence=native_evidence)
    binding = (native_evidence, before["native_evidence_map_sha256"]) if native_evidence is not None else None
    policy = list(checks) if checks is not None else default_checks(kind, release=release, native_evidence=binding)
    if not policy or len({check.name for check in policy}) != len(policy):
        raise ValueError("Checks must be nonempty and uniquely named")
    checks_root = root / ".local" / "checks"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:12]
    directory = checks_root / run_id
    directory.mkdir(parents=True, mode=0o700)
    environment = _test_environment()
    version, python, project_environment, setup = _check_runtime(root, paired=paired_library is not None)
    if project_environment is not None:
        environment["UV_PROJECT_ENVIRONMENT"] = str(project_environment)
    replacements = {"@python": python, "@library": str(paired_library or "")}
    results = []
    environment_before = None
    for index, check in enumerate([*setup, *policy]):
        if index == len(setup):
            environment_before = _try_environment_identity(python, kind, root)
        print(f"[{check.name}] running", flush=True)
        result = _run_check(check, root, directory / f"{index:02d}-{check.name}.log", replacements, environment, timeout)
        results.append(result)
        print(f"[{check.name}] {'passed' if result['returncode'] == 0 else 'FAILED'} ({result['duration_seconds']}s)", flush=True)
        if result["returncode"] != 0:
            if check.name == "setup-dependencies":
                print("Paired dependency check failed. Coordinate the app lockfile and sibling library metadata before running checks again; inspect the setup-dependencies log.", file=sys.stderr)
            break
    try:
        after = _input_identity(root, kind=kind, paired_library=paired_library, release=release, native_evidence=native_evidence)
    except (OSError, ReceiptError, subprocess.CalledProcessError) as error:
        after = {"unavailable": type(error).__name__}
    actual_environment = _try_environment_identity(python, kind, root)
    passed = len(results) == len(setup) + len(policy) and all(item["returncode"] == 0 for item in results)
    ending_input_digest = sha256(_canonical(after)).hexdigest()
    stable = sha256(_canonical(before)).hexdigest() == ending_input_digest
    receipt = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "python_version": version,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "scope": "code-and-selected-release" if release else "code-only; raw inputs and data artifacts are not certified",
        "policy": [check.to_dict() for check in policy], "setup_policy": [check.to_dict() for check in setup],
        "inputs": before, "inputs_after_sha256": ending_input_digest, "source_stable": stable,
        "environment": environment_before, "environment_after": actual_environment,
        "checks": results,
        "status": "passed" if passed and stable and environment_before is not None and environment_before == actual_environment and environment_before.get("python") == version else "failed",
    }
    document = {**receipt, "record_id": sha256(_canonical(receipt)).hexdigest()}
    path = directory / "receipt.json"
    _write_document(path, document)
    if path.stat().st_size > MAX_RECEIPT_BYTES:
        raise ReceiptError(f"Receipt exceeds the verification size limit. The full record was retained at {path}")
    # Focused callers retain their receipt path; they must not displace the
    # default-policy receipt used by --verify-latest and the push guard.
    if checks is None:
        _write_document(_latest_pointer(checks_root, kind, paired=paired_library is not None,
                                        version=version, release=release, native_evidence=native_evidence),
                        {"receipt": f"{run_id}/receipt.json", "record_id": document["record_id"]})
    print(f"Receipt: {path}", flush=True)
    if not stable:
        print("Source changed during checks; this receipt cannot be used for landing.", file=sys.stderr)
    return path


def verify_receipt(
    path: Path,
    root: Path,
    *,
    kind: str,
    paired_library: Path | None = None,
    release: str | None = None,
    native_evidence: Path | None = None,
    checks: Sequence[Check] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    path = path.resolve()
    if path.stat().st_size > MAX_RECEIPT_BYTES:
        raise ReceiptError("Receipt is too large")
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ReceiptError("Receipt must be a JSON object")
    record = {key: value for key, value in document.items() if key != "record_id"}
    schema = record.get("schema_version")
    if (type(schema) is not int or schema not in (1, SCHEMA_VERSION)
            or document.get("record_id") != sha256(_canonical(record)).hexdigest()):
        raise ReceiptError("Receipt integrity or schema mismatch")
    inputs = record.get("inputs")
    encoded_inputs = _canonical(inputs)
    if schema == 1:
        stable = "inputs_after_sha256" not in record and _canonical(record.get("inputs_after")) == encoded_inputs
    else:
        stable = ("inputs_after" not in record
                  and record.get("inputs_after_sha256") == sha256(encoded_inputs).hexdigest())
    if record.get("status") != "passed" or record.get("source_stable") is not True or not isinstance(inputs, dict) or not stable:
        raise ReceiptError("Receipt does not contain a complete stable passing run")
    version, python, _, setup = _check_runtime(root, paired=paired_library is not None)
    if record.get("python_version") != version:
        raise ReceiptError("Receipt was checked with a different Python runtime")
    native_evidence = root / native_evidence if native_evidence is not None else None
    current = _input_identity(root, kind=kind, paired_library=paired_library, release=release, native_evidence=native_evidence)
    if encoded_inputs != _canonical(current):
        raise ReceiptError("Receipt is stale for this revision, source, lockfile, runner, or release")
    binding = (native_evidence, current["native_evidence_map_sha256"]) if native_evidence is not None else None
    policy = list(checks) if checks is not None else default_checks(kind, release=release, native_evidence=binding)
    if record.get("policy") != [item.to_dict() for item in policy] or record.get("setup_policy") != [item.to_dict() for item in setup]:
        raise ReceiptError("Receipt does not match the current check policy")
    expected = [*setup, *policy]
    results = record.get("checks", [])
    if len(results) != len(expected):
        raise ReceiptError("Receipt is missing required checks")
    for check, result in zip(expected, results):
        if any(result.get(key) != value for key, value in check.to_dict().items()) or result.get("returncode") != 0:
            raise ReceiptError("Receipt contains a failed or different check")
        name = result.get("log")
        if not isinstance(name, str) or Path(name).name != name or "\\" in name:
            raise ReceiptError("Invalid receipt log path")
        log = path.parent / name
        if log.is_symlink() or not log.is_file() or _digest(log) != result.get("log_sha256"):
            raise ReceiptError("Check log is missing or changed")
    current_environment = _environment_identity(python, kind, root)
    if record.get("environment") != current_environment:
        raise ReceiptError("Dependency or tool environment changed since the run")
    if current_environment.get("python") != version:
        raise ReceiptError("Check environment uses a different Python runtime")
    if record.get("environment") != record.get("environment_after"):
        raise ReceiptError("Dependency or tool environment changed during checks")
    return document


def _verify_latest_receipt(
    root: Path, *, kind: str, paired_library: Path | None, release: str | None, native_evidence: Path | None,
) -> dict[str, Any]:
    checks_root = root / ".local/checks"
    pointer_path = _latest_pointer(checks_root, kind, paired=paired_library is not None,
                                   version=_controller_python_version(), release=release,
                                   native_evidence=native_evidence)
    pointer = json.loads(pointer_path.read_text())
    if (not isinstance(pointer, dict) or not isinstance(pointer.get("receipt"), str)
            or not isinstance(pointer.get("record_id"), str)):
        raise ReceiptError("Invalid latest receipt pointer")
    relative = Path(pointer["receipt"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ReceiptError("Invalid latest receipt path")
    document = verify_receipt(checks_root / relative, root, kind=kind, paired_library=paired_library,
                              release=release, native_evidence=native_evidence)
    if pointer["record_id"] != document["record_id"]:
        raise ReceiptError("Latest receipt pointer does not match the verified record")
    return document


def install_pre_push_hook(root: Path, *, kind: str, paired: bool = False) -> Path:
    """Install only over no hook, this exact hook, or Git LFS's generated hook.

    Custom hook paths and custom hooks require their owner to compose the check
    command manually. No existing custom hook is discarded or silently bypassed.
    """
    root = root.resolve()
    configured = subprocess.run(["git", "-C", str(root), "config", "--get", "core.hooksPath"],
                                env=_git_environment(), stdin=subprocess.DEVNULL, capture_output=True)
    if configured.returncode == 0:
        raise ReceiptError("A custom core.hooksPath is configured; retain it and chain scripts/check manually")
    if configured.returncode != 1:
        raise ReceiptError("Could not inspect the Git hook configuration")
    path = Path(_git(root, "rev-parse", "--git-path", "hooks/pre-push").decode().strip())
    if not path.is_absolute():
        path = root / path
    mode = " --paired" if paired else ""
    existing = path.read_text() if path.is_file() and not path.is_symlink() else None
    attributes = root / ".gitattributes"
    uses_lfs = kind == "library" or existing == GIT_LFS_PRE_PUSH or (attributes.is_file() and "filter=lfs" in attributes.read_text())
    body = f'''#!/bin/sh
# TEA Data local verification hook v1
set -eu
project_root=$(git rev-parse --show-toplevel)
head_revision=$(git rev-parse HEAD)
git ls-files -v | while IFS= read -r entry; do
  case "$entry" in
    # Locale collation can put the ordinary uppercase H inside a-z.
    [abcdefghijklmnopqrstuvwxyzS]' '*)
      printf >&2 '%s\\n' 'Hidden index flags prevent committed-source verification; use a clean checkout without assume-unchanged or skip-worktree.'
      exit 1
      ;;
  esac
done
pending_source=$(git status --porcelain --untracked-files=normal)
if [ -n "$pending_source" ]; then
  printf >&2 '%s\\n' 'Commit or isolate pending changes before pushing; local checks must cover the committed revision.'
  exit 1
fi
push_ref_updates=$(mktemp)
trap 'rm -f "$push_ref_updates"' EXIT
cat > "$push_ref_updates"
while read -r local_ref local_sha remote_ref remote_sha; do
  case "$local_sha" in
    *[!0]*)
      pushed_revision=$(git rev-parse --verify "$local_sha^{{}}")
      if [ "$pushed_revision" != "$head_revision" ]; then
        printf >&2 '%s\\n' 'Check out and verify each revision before pushing it; this guard covers HEAD only.'
        exit 1
      fi
      ;;
  esac
done < "$push_ref_updates"
"$project_root/scripts/check"{mode} --verify-latest </dev/null || "$project_root/scripts/check"{mode} </dev/null
test "$head_revision" = "$(git rev-parse HEAD)"
'''
    if uses_lfs:
        body += 'git lfs pre-push "$@" < "$push_ref_updates"\n'
    if path.is_symlink() or (path.exists() and existing not in {body, GIT_LFS_PRE_PUSH}):
        raise ReceiptError("An existing custom pre-push hook is present; retain it and chain scripts/check manually")
    if existing == GIT_LFS_PRE_PUSH:
        backup = root / ".local/checks/pre-push.before-local-checks"
        backup.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not backup.exists():
            with backup.open("xb") as stream:
                stream.write(existing.encode())
            backup.chmod(0o600)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(body)
    try:
        temporary.chmod(0o755)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _publisher_reference() -> dict[str, Any]:
    from importlib.resources import files

    return json.loads(files("teadata").joinpath("reference_cases/publisher_2025.json").read_text())


def _publisher_reference_for_release(datasets: Mapping[str, Any]) -> dict[str, Any]:
    from importlib.resources import files

    reference = _publisher_reference()
    resources = files("teadata").joinpath("reference_cases")
    canonical = json.loads(resources.joinpath("publisher_2025_canonical_stud.json").read_text())
    if all(datasets.get(source["release_input"]["dataset"], {}).get("artifact", {}).get("sha256")
           == source["release_input"]["sha256"] for source in canonical["sources"].values()):
        reference["sources"].update(canonical["sources"])
        for case in reference["cases"]:
            for fact in case.get("facts", []):
                locator = fact["source"]
                labels = canonical["labels"].get(locator["source_id"], {})
                if locator.get("code") in labels:
                    locator["header_row1"] = labels[locator["code"]]
    from teadata.academic_ratings import reference_2026, select_workbook

    edition = reference_2026()
    try:
        workbook = select_workbook(datasets.get("accountability", {}), edition)
    except (ValueError, KeyError, TypeError) as exc:
        raise ReceiptError(f"2026 publisher accountability reference rejected: {exc}") from exc
    if workbook is None:
        return reference

    calendar_year = {"kind": "calendar_year", "year": 2026}
    school_year = {"kind": "school_year", "start_year": 2025, "end_year": 2026}
    for dataset, source, period in (
        ("accountability", workbook, calendar_year),
        ("campus_transfer_reports", edition["campus_transfers"], school_year),
    ):
        entry = datasets.get(dataset, {})
        metadata = entry.get("metadata", {})
        if (entry.get("artifact", {}).get("sha256") != source["sha256"] or entry.get("status") != "loaded"
                or (entry.get("requested_year"), entry.get("resolved_year")) != (2026, 2026)
                or metadata.get("version") != "2026" or metadata.get("period") != period):
            raise ReceiptError(f"2026 publisher reference input differs: {dataset}")
        receipts = {ref["reference_id"]: ref.get("provenance_ids", []) for ref in metadata.get("references", [])}
        if any(receipt not in receipts.get(name, []) for name, receipt in source["references"].items()):
            raise ReceiptError(f"2026 publisher reference input lacks retained source evidence: {dataset}")
    if datasets["accountability"]["metadata"].get("source_qualifiers") != {
        "family": "accountability", "publisher_release_status": workbook["status"], "reference_id": "publication",
    }:
        raise ReceiptError(f"2026 publisher accountability reference requires the {workbook['status']} release status")

    source_id = "accountability_2026"
    reference["sources"][source_id] = {"url": workbook["url"], "sha256": workbook["sha256"],
        "release_input": {"dataset": "accountability", "sha256": workbook["sha256"]}}

    def rating(witness: Mapping[str, Any]) -> dict[str, Any]:
        row, raw = witness["row"], witness["raw_token"]
        return {"field": "overall_rating", "source": {"source_id": source_id, "raw_token": raw,
                    "sheet": workbook["sheet"], "cell": f"G{row}",
                    "identifier_cells": {"district": f"A{row}", "campus": f"C{row}"}},
                "expected": {"metric": "overall_rating", "value": raw, "status": "observed",
                    "period": calendar_year, "unit": "text"}}

    coverage = reference["release_validation"]
    updates = edition["rating_rows"]
    cases = [case for case in reference["cases"] if case["case_id"] in coverage["case_ids"]]
    for case in cases:
        case_id = case["case_id"]
        if case_id in updates:
            case["facts"] = [rating(updates[case_id]) if fact["field"] == "overall_rating" else fact
                             for fact in case["facts"]]
    reporting = edition["reporting_campus"]
    for witness in [reporting, *workbook.get("rating_cases", ())]:
        reference["cases"].append({"case_id": witness["case_id"], "entity": witness["entity"],
                                   "facts": [rating(witness)], "attribute_metrics": {"rating": "overall_rating"}})
    coverage["case_ids"] = [reporting["case_id"] if key == edition["replace_case"] else key
                            for key in coverage["case_ids"]]
    coverage["case_ids"].extend(case["case_id"] for case in workbook.get("rating_cases", ()))
    if workbook["status"] == "final":
        reference["sources"][source_id]["qualification"] = "final_academic_ratings"
        for witness in workbook["enrollment_cases"]:
            raw = witness["raw_token"]
            fact = {
                "field": "campus_enrollment_type",
                "source": {"source_id": source_id, "sheet": "2026 State Summary", "cell": f"AS{witness['row']}",
                           "identifier_cells": {"district": f"A{witness['row']}", "campus": f"C{witness['row']}"},
                           "raw_token": raw},
                "expected": {"metric": "accountability.campus_enrollment_type", "status": "observed",
                             "unit": "text", "period": school_year, "value": raw},
            }
            reference["cases"].append({"case_id": witness["case_id"], "entity": witness["entity"],
                                       "facts": [fact], "attribute_metrics": {}})
            coverage["case_ids"].append(witness["case_id"])
        coverage["unit_metrics"].append("accountability.campus_enrollment_type")
    coverage["uncovered"] += ["2025 Rocketship campus enrollment and membership in the 2026 entity build",
                              "2026 accountability scores and distinctions",
                              "2026 campus transfer values in this scalar gate; use the separate edge readback"]
    return reference


def _validate_publisher_cases(release: DataRelease) -> dict[str, Any]:
    """Compare a small reviewed publisher baseline with actual stored records."""
    from types import SimpleNamespace

    from teadata.entity_store import EntityStore
    from teadata.manifest import ContractError

    datasets = release.catalog.datasets
    reference = _publisher_reference_for_release(datasets)
    checks = {}
    if reference["sources"].get("accountability_2026", {}).get("qualification") == "final_academic_ratings":
        from teadata.academic_ratings import qualify_final_ratings

        try:
            checks["final_academic_ratings"] = qualify_final_ratings(_retained_store(release.path.parent / "provenance"))
        except (OSError, KeyError, ValueError) as exc:
            raise ReceiptError(f"Final academic ratings evidence failed: {exc}") from exc
    coverage = reference["release_validation"]
    selected = {case["case_id"]: case for case in reference["cases"]}
    cases = [selected[key] for key in coverage["case_ids"]]
    if not cases:
        raise ReceiptError("Publisher reference coverage is empty")
    source_ids = {fact["source"]["source_id"] for case in cases for fact in case["facts"]}
    for source_id in sorted(source_ids):
        source = reference["sources"][source_id]
        selected_input = source["release_input"]
        artifact = datasets.get(selected_input["dataset"], {}).get("artifact", {})
        if artifact.get("sha256") != selected_input["sha256"]:
            raise ReceiptError(f"Publisher reference source changed: {selected_input['dataset']}; manually review its cases")
    headers = {}
    for case in cases:
        for fact in case["facts"]:
            locator = fact["source"]
            if "code" not in locator:
                continue
            source = reference["sources"][locator["source_id"]]
            dataset = source["release_input"]["dataset"]
            if dataset not in headers:
                try:
                    headers[dataset] = release.catalog.header_records(dataset)
                except ContractError as error:
                    raise ReceiptError(f"Publisher reference source lineage unavailable: {dataset}") from error
            matches = [row for row in headers[dataset] if row["field"] == fact["field"]]
            if len(matches) != 1:
                raise ReceiptError(f"Publisher reference {case['case_id']} source lineage field missing or ambiguous: {fact['field']}")
            expected_lineage = {"code": locator["code"], "label": locator["header_row1"],
                                "position": locator["column_1_based"], "input_sha256": source["sha256"]}
            for component, expected in expected_lineage.items():
                if matches[0].get(component) != expected:
                    raise ReceiptError(f"Publisher reference {case['case_id']} source lineage {component} differs: {fact['field']}")
    facts_checked = attributes_checked = 0
    with EntityStore(release.artifact("entities"), immutable=True) as store:
        for case in cases:
            scope = case["entity"]["type"]
            getter = store.get_campus if scope == "campus" else store.get_district
            record = getter(case["entity"]["number"], include_meta=True, cache=False)
            if record is None:
                raise ReceiptError(f"Publisher reference entity is absent: {case['case_id']}")
            context = SimpleNamespace(**record)
            expected_by_metric = {fact["expected"]["metric"]: fact["expected"] for fact in case["facts"]}
            # Cases may cover different publisher measures. A race/population
            # case must not invent a rating merely to join this bounded gate.
            attributes = case.get("attribute_metrics", coverage["attribute_metrics"])
            if not isinstance(attributes, dict) or any(metric not in expected_by_metric for metric in attributes.values()):
                raise ReceiptError(f"Publisher reference {case['case_id']} has invalid attribute expectations")
            for attribute, metric in attributes.items():
                expected = expected_by_metric[metric]["value"]
                if record.get(attribute) != expected or type(record.get(attribute)) is not type(expected):
                    raise ReceiptError(f"Publisher reference {case['case_id']} attribute {attribute} differs")
                attributes_checked += 1
            for fact in case["facts"]:
                expected = fact["expected"]
                metric = expected["metric"]
                value = release.catalog.measurement(context, metric, scope=scope)
                origin = value.source or {}
                components = {
                    "value": value.value == expected["value"] and type(value.value) is type(expected["value"]),
                    "status": value.status.value == expected["status"],
                    "raw": value.raw == fact["source"]["raw_token"],
                    "period": origin.get("period") == expected["period"],
                    "dataset": origin.get("dataset") == reference["sources"][fact["source"]["source_id"]]["release_input"]["dataset"],
                    "field": origin.get("field") == fact["field"],
                }
                if metric in coverage["unit_metrics"]:
                    components["unit"] = value.unit == expected["unit"]
                for component in ("reason", "lower", "upper"):
                    if component in expected:
                        components[component] = getattr(value, component) == expected[component]
                for component, matches in components.items():
                    if not matches:
                        raise ReceiptError(f"Publisher reference {case['case_id']} metric {metric} {component} differs")
                facts_checked += 1
    return {**checks, "cases": len(cases), "measurements": facts_checked, "attributes": attributes_checked,
            "uncovered": coverage["uncovered"]}


def _validate_release_provenance(release: DataRelease) -> int:
    """Gate the embedded record graph without opening historical artifact bytes."""
    from teadata.manifest import ContractError
    from teadata.provenance import validate_record_graph

    document = release.catalog.to_dict()
    records = dict(document["provenance"])
    roots = set(records)
    for source in document.get("datasets", {}).values():
        metadata = source["metadata"]
        roots.update(metadata.get("provenance_ids", ()))
        for reference in metadata.get("references", ()):
            roots.update(reference.get("provenance_ids", ()))
    if document["schema_version"] == 2:
        processing = release.processing
        records[processing["record_id"]] = processing["record"]
        roots.add(processing["record_id"])
    try:
        return len(validate_record_graph(records.__getitem__, sorted(roots)))
    except (KeyError, TypeError, ValueError, ContractError) as error:
        raise ReceiptError(f"Release provenance record graph is incomplete or invalid: {error}") from error


def _validate_tefa_cases(release: DataRelease) -> dict[str, Any]:
    """Check the acquired official listing snapshot, not the legacy workbook."""
    from importlib.resources import files
    from types import SimpleNamespace

    from teadata.entity_store import EntityStore
    from teadata.provenance import validate_record_graph

    reference = json.loads(files("teadata").joinpath("reference_cases/tefa_2026_27.json").read_text())
    document = release.catalog.to_dict()
    source = document.get("datasets", {}).get("tefa")
    if source is None:
        if any(entry.get("key", {}).get("dataset") == "tefa" for entry in document.get("editions", {}).values()):
            raise ReceiptError("TEFA private source edition lacks this reviewed scalar acceptance contract")
        return {"status": "not_present", "cases": 0,
                "uncovered": ["No TEFA dataset; private listing acceptance was not checked."]}
    expected = reference["source"]
    metadata = source["metadata"]
    source_fields = {"status": "loaded", "section": "data_sources", "resolved_year": expected["resolved_year"]}
    metadata_fields = {key: expected[key] for key in ("publisher", "source_url", "version", "period")}
    metadata_fields.update(download_url=expected["request_url"], identifiers=["tefa_listing_id"])
    if (any(source.get(key) != value for key, value in source_fields.items())
            or source.get("requested_year") not in (None, expected["requested_year"])
            or any(metadata.get(key) != value for key, value in metadata_fields.items())
            or any(source.get("artifact", {}).get(key) != value for key, value in expected["artifact"].items())):
        raise ReceiptError("TEFA private source metadata or artifact differs from the reviewed official snapshot")
    reads = source.get("reads", [])
    if (source.get("reader", {}).get("columns") != reference["reader_columns"] or not reads
            or any(read.get("columns") != list(reference["reader_columns"]) for read in reads)
            or not any(item.get("role") == "schema" and item.get("status") == "available"
                       and item.get("reviewed_sha256") == expected["column_schema_sha256"]
                       for item in metadata.get("references", []))):
        raise ReceiptError("TEFA private source reader/schema differs from the reviewed 16-field contract")
    try:
        records = document["provenance"]
        closure = validate_record_graph(records.__getitem__, metadata["provenance_ids"])
        observation = closure[expected["acquisition_record_id"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ReceiptError("TEFA private source lacks its verified official HTTP acquisition") from error
    http_fields = {"kind": "acquisition", "method": "download", "dataset": "tefa", "section": "data_sources",
                   "requested_year": expected["requested_year"], "resolved_year": expected["resolved_year"],
                   "requested_url": expected["request_url"], "resolved_url": expected["request_url"]}
    parameters = {"http_method": expected["http_method"], "http_status": 200,
                  "form_url": expected["form_url"], "form_controls": expected["form_controls"]}
    if (any(observation.get(key) != value for key, value in http_fields.items())
            or any(observation.get("parameters", {}).get(key) != value for key, value in parameters.items())
            or any(observation.get("artifact", {}).get(key) != value for key, value in expected["artifact"].items())):
        raise ReceiptError("TEFA private source HTTP acquisition binding differs")

    raw_fields = measurements = 0
    entity_ids = set()
    with EntityStore(release.artifact("entities"), immutable=True) as store:
        for case in reference["cases"]:
            projected, raw = case["expected"], case["raw"]
            record = store.get_campus(projected["lookup_key"], include_meta=True, cache=False)
            if record is None:
                raise ReceiptError(f"TEFA private case is absent: {case['case_id']}")
            core = {key: projected[key] for key in ("lookup_key", "source_namespace", "source_id", "name", "grade_range", "lat", "lon")}
            core.update(source_build_id=release.build_id, is_private=True, is_charter=False,
                        campus_number=None, campus_number_canon=None, district_id=None, district_name=None,
                        district_number=None, district_number_canon=None, enrollment=None, rating=None)
            for key, value in core.items():
                if record.get(key) != value or type(record.get(key)) is not type(value):
                    raise ReceiptError(f"TEFA private {case['case_id']} core {key} differs")
            identity = record.get("id")
            if not isinstance(identity, str) or not identity or identity in entity_ids:
                raise ReceiptError(f"TEFA private {case['case_id']} stored identity is missing or collapsed")
            entity_ids.add(identity)
            meta = record.get("meta", {})
            for field, original in reference["reader_columns"].items():
                if field not in meta or _canonical(meta[field]) != _canonical(raw[original]):
                    raise ReceiptError(f"TEFA private {case['case_id']} raw field {field} differs")
                raw_fields += 1
            derived = {key: projected[key] for key in ("private_listing_location_status", "private_listing_grade_status", "school_full_address")}
            derived.update(private_source_dataset="tefa", private_source_version=expected["version"],
                           school_website=raw["website"], display_grade_range=raw["displayGradeRange"])
            for key, value in derived.items():
                if key not in meta or _canonical(meta[key]) != _canonical(value):
                    raise ReceiptError(f"TEFA private {case['case_id']} presentation {key} differs")
            for metric, dataset in reference["private_metrics"].items():
                value = release.catalog.measurement(SimpleNamespace(**record), metric, scope="campus")
                origin = value.source or {}
                if (value.status.value != "not_applicable" or value.value is not None or value.raw is not None
                        or value.reason != "outside_metric_population" or origin.get("build_id") != release.build_id
                        or origin.get("dataset") != dataset):
                    raise ReceiptError(f"TEFA private {case['case_id']} public metric {metric} is not release-bound N/A")
                measurements += 1
    return {"status": "checked", "cases": len(reference["cases"]), "raw_fields": raw_fields,
            "private_measurements": measurements, "source_acquisition": expected["acquisition_record_id"],
            "uncovered": reference["limits"]}


@dataclass(frozen=True)
class _NativeEvidence:
    sha256: str
    parent_sha256: str
    manifests: Mapping[str, Path]

    @classmethod
    def read(cls, path: Path, expected_sha256: str | None = None) -> _NativeEvidence:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ReceiptError("Duplicate key in native evidence map")
            return result

        limit = 1024 * 1024
        if not path.is_file() or path.is_symlink():
            raise ReceiptError("Native evidence map must be a regular local file")
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ReceiptError("Native evidence map is too large")
        pin = sha256(raw).hexdigest()
        if expected_sha256 is not None and pin != expected_sha256:
            raise ReceiptError("Native evidence map changed since capture")
        document = json.loads(raw, object_pairs_hook=unique)
        if (not isinstance(document, dict) or set(document) != {"schema_version", "parent_sha256", "manifests"}
                or type(document["schema_version"]) is not int or document["schema_version"] != 1
                or not isinstance(document["parent_sha256"], str) or not _SHA256.fullmatch(document["parent_sha256"])
                or not isinstance(document["manifests"], dict) or not document["manifests"]):
            raise ReceiptError("Invalid native evidence map")
        manifests = {}
        for child_pin, location in document["manifests"].items():
            if (not _SHA256.fullmatch(child_pin) or not isinstance(location, str) or not location
                    or "://" in location or "\0" in location or Path(location).anchor):
                raise ReceiptError("Native evidence entries require a child SHA-256 and a relative local manifest path")
            manifests[child_pin] = path.parent / location
        return cls(pin, document["parent_sha256"], manifests)

    def for_release(self, release: DataRelease) -> Mapping[str, Path]:
        if self.parent_sha256 != release.manifest_sha256:
            raise ReceiptError("Native evidence map binds a different parent manifest")
        expected = {ref.manifest_sha256 for ref in release.catalog.native_sources if "://" in ref.location}
        if self.manifests.keys() != expected:
            missing = sorted(expected - self.manifests.keys())
            extra = sorted(self.manifests.keys() - expected)
            raise ReceiptError(f"Native evidence map must bind exactly the parent's remote attachments "
                               f"(missing: {', '.join(missing) or 'none'}; unexpected: {', '.join(extra) or 'none'})")
        return self.manifests


def _validate_release(
    path: str, kind: str, native_evidence: tuple[Path, str] | None = None,
) -> None:
    from teadata.manifest import ContractError
    from teadata.release import DataRelease
    evidence = _NativeEvidence.read(*native_evidence) if native_evidence is not None else None
    manifest = Path(path).expanduser()
    try:
        release = (DataRelease(manifest, offline=True) if evidence is None
                   else DataRelease(manifest, offline=True, expected_sha256=evidence.parent_sha256))
    except ContractError as error:
        raise ReceiptError(str(error)) from error
    if getattr(release, "_core_release", None) is not None:
        raise ReceiptError("The producer qualification check requires the original entity core manifest.")
    if release.catalog.to_dict()["schema_version"] != 2:
        raise ReceiptError("Edition catalogs require --native-release with an exact pin and retained source store")
    provenance_records = _validate_release_provenance(release)
    if evidence is None:
        release.verify()
        locations = None
    else:
        locations = evidence.for_release(release)
        release._verify_artifacts(discard_cached_reads=True)
    publisher_checks = _validate_publisher_cases(release)
    private_checks = _validate_tefa_cases(release)
    if kind == "library":
        from teadata.manifest import processor_identity
        if release.catalog.to_dict()["processor_sha256"] != processor_identity():
            raise ReceiptError("Release was built from different processing code or lockfile; rebuild it")
    for ref in release.catalog.native_sources:
        try:
            with _reviewed_release_child(release, ref, locations) as (child, store):
                review = _native_review(child, store)
                report = review.qualify()
        except (ContractError, ReceiptError) as error:
            raise ReceiptError(f"Attached native source {ref.manifest_sha256} requires reviewed source evidence: {error}") from error
        if report["status"] != "PASS_REVIEWED_NATIVE":
            raise ReceiptError(f"Attached {review.label} source did not pass qualification")
        print(f"Attached {review.label} qualification: " + json.dumps(report, sort_keys=True))
    print(f"Verified data release {release.build_id}")
    print(f"Verified provenance record graph: {provenance_records} records")
    print("Publisher example coverage: " + json.dumps(publisher_checks, sort_keys=True))
    print("TEFA private example coverage: " + json.dumps(private_checks, sort_keys=True))


def _retained_store(path: Path):
    from teadata.provenance import ProvenanceStore

    if not (path / "records").is_dir() or not (path / "objects").is_dir():
        raise ReceiptError("An existing retained provenance store is required")
    return ProvenanceStore(path)


def _open_reviewed_native_evidence(
    release: DataRelease, ref: NativeSourceRef, label: str, local: Path | None = None,
) -> tuple[DataRelease, ProvenanceStore]:
    from teadata.release import DataRelease, _open_native_source

    if local is None:
        child = _open_native_source(ref, release.path, offline=True)
    else:
        if not local.is_file() or local.is_symlink():
            raise ReceiptError(f"Missing regular local native manifest for {ref.manifest_sha256}: {local}")
        child = DataRelease(local, expected_sha256=ref.manifest_sha256, offline=True)
        retained = child.native_source_ref(location=ref.location)
        if retained.build_id != ref.build_id or set(retained.editions) != set(ref.editions):
            raise ReceiptError(f"Retained build or editions differ for native manifest {ref.manifest_sha256}")
    if child.remote:
        raise ReceiptError(f"Stage the exact reviewed {label} attachment locally with its adjacent provenance store for qualification")
    return child, _retained_store(child.path.parent / "provenance")


@contextmanager
def _reviewed_release_child(
    release: DataRelease, ref: NativeSourceRef, locations: Mapping[str, Path] | None,
) -> Generator[tuple[DataRelease, ProvenanceStore]]:
    if locations is None:
        yield _open_reviewed_native_evidence(release, ref, "native")
        return
    child, store = _open_reviewed_native_evidence(release, ref, "native", locations.get(ref.manifest_sha256))
    try:
        child.verify(discard_cached_reads=True)
        yield child, store
    finally:
        child.catalog._clear_edition_caches()
        child._column_schema_data.clear()


@dataclass(frozen=True)
class _NativeReview:
    label: str
    qualify: Callable[[], dict[str, Any]]
    evidence: Callable[[], list[str] | dict[str, list[str]]]


def _native_record_evidence(release: DataRelease, processing_store: ProvenanceStore,
                            publisher_store: ProvenanceStore, publisher_roots: Sequence[str]) -> dict[str, list[str]]:
    """Rehash retained bytes without running parity or semantic qualification."""
    roots = [release.catalog.artifact_ref(identifier).processing_id
             for identifier in release.catalog.to_dict()["artifacts"]]
    return {"processing": sorted(processing_store.verify_record_closure(roots)),
            "publisher": sorted(publisher_store.verify_record_closure(publisher_roots))}


_EDUCATOR_AGGREGATE_PINS = {
    "afdd42feb4380f1716af0ca89daf0e0a7382fcad49bba7e6a1578eaef28b7c68": "retention",
    "a05d1150131ddb067272f43fdffb9c769ab2f46bd34443f14db4bfcb1b45d250": "certification",
}
_EDUCATOR_WITNESS = "60b36d3b53fd124bc7c8428867c57ea3e3159fa1f3f36f9d75f4c070ae5fa4a5"
_EDUCATOR_WITNESS_SHA = "0a1be12bfaa32e09b3affbd65207db17c01dc1cb061812e50f67ccbd17d0e867"


def _educator_aggregate_witness(store: ProvenanceStore, roots: Sequence[str]) -> dict[str, Any]:
    """Read independent source observations, never producer output or a PASS receipt."""
    store.verify_record_closure(roots)
    record = store.read_record(_EDUCATOR_WITNESS)
    if (record.get("kind") != "acquisition" or record.get("method") != "local_observation"
            or record.get("artifact", {}).get("sha256") != _EDUCATOR_WITNESS_SHA
            or set(record.get("parameters", {}).get("source_receipts", [])) != set(roots) - {_EDUCATOR_WITNESS}):
        raise ReceiptError("Educator independent source witness or publisher receipt roots differ")
    proof = json.loads(store.verify_artifact(_EDUCATOR_WITNESS_SHA).read_bytes())
    if (proof.get("status") != "FROZEN_SOURCE_WITNESSES_NOT_MATERIALIZATION"
            or proof.get("schema_version") != 1 or proof.get("source_release_activation") is not False):
        raise ReceiptError("Educator independent source witness scope differs")
    return proof


def _educator_aggregate_rows(proof: Mapping[str, Any], kind: str,
                             fields: Sequence[str]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Apply only the reviewed decoded-scalar raw-text representation."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen = set()
    for item in proof[kind]["rows"]:
        values = item["values"]
        label = values[0]
        if (len(values) != len(fields) or not isinstance(label, str) or len(label) != 7
                or not label[:4].isdigit() or label[4] != "-" or not label[5:].isdigit()):
            raise ReceiptError("Educator witness row width or year label differs")
        year = int(label[:4]) + 1
        if label != f"{year - 1}-{year % 100:02d}":
            raise ReceiptError("Educator witness year label is inconsistent")
        dataset = (item["dataset"] if kind == "retention"
                   else "educator_state_initial_certification_" + values[2].lower())
        if (kind == "retention" and dataset.endswith("_preparation_route") and year == 2018
                or kind == "certification" and (values[1], values[3], values[4]) != ("All", "All", "All")):
            raise ReceiptError("Held retention rows or certification detail cannot be qualified")
        ordinal = item["row"]
        identity = dataset, year, ordinal
        if type(ordinal) is not int or ordinal < 2 or identity in seen:
            raise ReceiptError("Educator witness source coordinates are invalid or repeated")
        seen.add(identity)
        row = dict(zip(fields, values, strict=True))
        row["publisher_worksheet_row"] = ordinal
        for field, original in zip(fields, values, strict=True):
            if field.endswith(("_count", "_ratio")):
                numeric_types = (int, float) if field.endswith("_ratio") else (int,)
                if original is not None and (type(original) not in numeric_types or not isfinite(original)
                                             or original < 0 or field.endswith("_ratio") and original > 1):
                    raise ReceiptError("Educator witness numeric value is invalid")
                row[field] = float(original) if original is not None and field.endswith("_ratio") else original
                row["raw_" + field] = "" if original is None else str(original)
                row["status_" + field] = "missing" if original is None else "observed"
            elif not isinstance(original, str):
                raise ReceiptError("Educator witness identity must be a string")
        grouped.setdefault((dataset, f"state_{year}"), []).append(row)
    return grouped


def _qualify_educator_aggregate(release: DataRelease, processing_store: ProvenanceStore,
                               publisher_store: ProvenanceStore, kind: str,
                               plan: Mapping[str, Any]) -> dict[str, Any]:
    from teadata.dataset_metadata import DataPeriod, EditionKey

    if (release.manifest_sha256 != plan["manifest_sha256"] or release.catalog.to_dict() != plan["catalog"]
            or release.build_id != plan["catalog"]["build_id"]):
        raise ReceiptError("Educator aggregate manifest or complete catalog differs from its reviewed identity")
    release.verify()
    evidence = _native_record_evidence(release, processing_store, publisher_store, plan["publisher_roots"])
    proof = _educator_aggregate_witness(publisher_store, plan["publisher_roots"])
    expected = _educator_aggregate_rows(proof, kind, plan["fields"])
    cases = [EditionKey.from_dict(item["key"]) for item in plan["catalog"]["editions"].values()]
    if (len(cases) != len(expected) or {(key.dataset, key.table) for key in cases} != expected.keys()
            or any(key.scope != "state" for key in cases)
            or sum(len(rows) for rows in expected.values()) != plan["rows"]):
        raise ReceiptError("Educator aggregate witness and edition coverage differ")
    rows_checked = 0
    for key in cases:
        raw = expected[key.dataset, key.table]
        actual = release.table(key).to_arrow().to_pylist()
        def sort(row: Mapping[str, Any]) -> int:
            return row["publisher_worksheet_row"]
        # Canonical JSON distinguishes bool/int, int/float and signed zero; raw
        # text is str(decoded source scalar), not the XML lexical spelling.
        if (any(row.keys() != raw[0].keys() or type(row.get("publisher_worksheet_row")) is not int for row in actual)
                or _canonical(sorted(actual, key=sort)) != _canonical(sorted(raw, key=sort))):
            raise ReceiptError(f"Educator aggregate raw/value/status/source-row parity differs: {key.dataset}/{key.table}")
        year = int(key.table.removeprefix("state_"))
        period = DataPeriod("school_year", year - 1, year).to_dict()
        for field in plan["fields"]:
            if field.endswith(("_count", "_ratio")):
                metadata = release.catalog.field_metadata(field, scope=key.scope, edition=key)
                if metadata is None or metadata.get("period") != period:
                    raise ReceiptError(f"Educator aggregate metric period differs: {key.dataset}/{field}")
        rows_checked += len(raw)
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "build_id": release.build_id, "editions": len(cases), "rows": rows_checked,
            "processing_records": len(evidence["processing"]), "publisher_records": len(evidence["publisher"]),
            "source_witness_receipt": _EDUCATOR_WITNESS, "held_route_rows_excluded": 5,
            "certification_detail_qualified": False,
            "qualification_scope": "pinned_native_family_against_retained_independent_XML_witnesses"}


def _reviewed_educator_aggregate(release: DataRelease, store: ProvenanceStore) -> _NativeReview | None:
    """Select only two reviewed children without opening resources for other pins."""
    kind = _EDUCATOR_AGGREGATE_PINS.get(release.manifest_sha256)
    if kind is None:
        return None
    from importlib.resources import files

    document = json.loads(files("teadata").joinpath("reference_cases/native_educator_aggregates.json").read_text())
    plan = document["children"][kind]
    if (document.get("schema_version") != 1 or plan["manifest_sha256"] != release.manifest_sha256
            or release.catalog.to_dict() != plan["catalog"]
            or release.build_id != plan["catalog"]["build_id"]):
        raise ReceiptError("Educator aggregate differs from the exact reviewed manifest, build or catalog")
    processing_store = _retained_store(release.path.parent / "provenance")
    return _NativeReview("educator " + kind,
        partial(_qualify_educator_aggregate, release, processing_store, store, kind, plan),
        partial(_native_record_evidence, release, processing_store, store, plan["publisher_roots"]))


def _native_review(release: DataRelease, store: ProvenanceStore) -> _NativeReview:
    """Select one reviewed plan for standalone, parent and receipt-reuse gates."""
    from teadata.native_campus_transfers import REVIEWED_CAMPUS_TRANSFERS, qualify_campus_transfers
    from teadata.native_courses import (
        REVIEWED_STATE_DISTRICT_COURSES, qualify_reviewed_state_district_courses, reviewed_course_witnesses,
    )

    from teadata import (
        native_acs_county_participation, native_acs_school_participation, native_early_tapr_membership, native_state_enrollment,
        native_membership_groups, native_tapr_membership, native_tapr_membership_history,
    )

    membership = {
        native_membership_groups.STUD_MEMBERSHIP_2026_SHA256: "TAPR student membership, 2025–26 state, district and campus",
        native_membership_groups.STUD_GRADES_2026_SHA256: "TAPR student membership including grade bands, 2025–26",
    }
    if release.manifest_sha256 in membership:
        retained = _retained_store(release.path.parent / "provenance")
        return _NativeReview(membership[release.manifest_sha256],
            partial(native_membership_groups.qualify_stud_membership_2026, release, retained),
            partial(_native_record_evidence, release, retained, retained,
                    native_membership_groups.stud_membership_publisher_roots()))

    if release.manifest_sha256 == "db7fad0d74da0f9eceedec1cd339cdcc5cfc0695976b0800f475c3de433e6b99":
        retained = _retained_store(release.path.parent / "provenance")
        return _NativeReview("TAPR student membership groups, 2012–13 through 2024–25",
            partial(native_membership_groups.qualify_membership_groups, release, retained),
            partial(_native_record_evidence, release, retained, retained, native_membership_groups.publisher_roots()))

    if native_acs_county_participation.reviewed_county_participation(release.manifest_sha256):
        return _NativeReview("ACS Texas county school participation",
            partial(native_acs_county_participation.qualify_county_participation, release, store),
            partial(_native_record_evidence, release, store, store,
                    native_acs_county_participation.county_witness_roots(release)))

    if native_acs_school_participation.reviewed_acs_participation(release.manifest_sha256):
        retained = _retained_store(release.path.parent / "provenance")
        return _NativeReview("ACS Texas school participation",
            partial(native_acs_school_participation.qualify_acs_participation, release, retained),
            partial(_native_record_evidence, release, retained, retained,
                    native_acs_school_participation.acs_witness_roots(release)))

    if release.manifest_sha256 == native_state_enrollment.MANIFEST:
        retained = _retained_store(release.path.parent / "provenance")
        return _NativeReview("statewide enrollment", partial(native_state_enrollment.qualify_state_enrollment, release, retained, store),
            partial(_native_record_evidence, release, retained, store, [native_state_enrollment.RECEIPT]))

    if release.manifest_sha256 == native_tapr_membership.MANIFEST:
        processing_store = _retained_store(release.path.parent / "provenance")
        return _NativeReview("2023–24 district TAPR membership",
            partial(native_tapr_membership.qualify_tapr_district_membership, release, processing_store, store),
            partial(_native_record_evidence, release, processing_store, store, native_tapr_membership.PUBLISHER_ROOTS))

    if release.manifest_sha256 == "c61fd02a2a9a1d8e78604dc06ce8d1f7cdef2e103903593ea26a47b7ca89f368":
        retained = _retained_store(release.path.parent / "provenance")
        selection = native_tapr_membership_history._CAMPUS_2025
        roots = [selection.acquisition, *selection.witness.values()]
        return _NativeReview("2024–25 campus TAPR membership",
            partial(native_tapr_membership_history.qualify_campus_tapr_membership_2025, release, retained),
            partial(_native_record_evidence, release, retained, retained, roots))

    if release.manifest_sha256 in (native_tapr_membership_history._CAMPUS_HISTORY_ORIGINAL,
                                    native_tapr_membership_history._CAMPUS_HISTORY_EXPANDED):
        retained = _retained_store(release.path.parent / "provenance")
        original = release.manifest_sha256 == native_tapr_membership_history._CAMPUS_HISTORY_ORIGINAL
        roots = sorted({receipt for source in native_tapr_membership_history._campus_history(original=original)
                        for receipt in (source.selection.acquisition, *source.selection.witness.values())})
        return _NativeReview("2014–15 through 2023–24 campus TAPR membership",
            partial(native_tapr_membership_history.qualify_campus_tapr_membership_history, release, retained),
            partial(_native_record_evidence, release, retained, retained, roots))

    if release.manifest_sha256 in (
        native_early_tapr_membership.REVIEWED_MANIFEST, native_early_tapr_membership.special_membership_manifest(),
    ):
        retained = _retained_store(release.path.parent / "provenance")
        roots = native_early_tapr_membership.early_membership_evidence(release)
        label = ("Early TAPR economic disadvantage membership rates"
                 if release.manifest_sha256 == native_early_tapr_membership.REVIEWED_MANIFEST
                 else "Early TAPR published special education membership rates")
        return _NativeReview(label,
            partial(native_early_tapr_membership.qualify_early_tapr_membership, release, retained),
            partial(_native_record_evidence, release, retained, retained, roots))

    if native_tapr_membership_history.reviewed_membership_projection(release.manifest_sha256):
        processing_store = _retained_store(release.path.parent / "provenance")
        roots = native_tapr_membership_history.membership_witness_roots()
        return _NativeReview("historical TAPR district and statewide membership",
            partial(native_tapr_membership_history.qualify_tapr_membership_history, release, processing_store),
            partial(_native_record_evidence, release, processing_store, processing_store, roots))

    if release.manifest_sha256 in REVIEWED_STATE_DISTRICT_COURSES:
        processing_store = _retained_store(release.path.parent / "provenance")
        roots = reviewed_course_witnesses(release.manifest_sha256)
        return _NativeReview("PEIMS courses",
            partial(qualify_reviewed_state_district_courses, release, processing_store, store),
            partial(_native_record_evidence, release, processing_store, store, roots))

    campus = REVIEWED_CAMPUS_TRANSFERS.get(release.manifest_sha256)
    if campus is not None:
        processing_store = _retained_store(release.path.parent / "provenance")
        return _NativeReview("campus transfers", partial(qualify_campus_transfers, release, processing_store, store),
            partial(_native_record_evidence, release, processing_store, store, [campus.district_processing]))

    educator = _reviewed_educator_aggregate(release, store)
    if educator is not None:
        return educator
    from teadata.native_tapr_regional import (
        REVIEWED_MANIFEST as REGIONAL_TAPR_MANIFEST, qualify_tapr_regional, retained_regional_evidence,
    )

    if release.manifest_sha256 == REGIONAL_TAPR_MANIFEST:
        return _NativeReview("regional TAPR", partial(qualify_tapr_regional, release, store),
                             partial(retained_regional_evidence, release, store))

    from teadata.native_tprs_cte import REVIEWED_MANIFEST as CTE_MANIFEST, qualify_tprs_cte, reviewed_cte_roots

    if release.manifest_sha256 == CTE_MANIFEST:
        processing_store = _retained_store(release.path.parent / "provenance")
        return _NativeReview("TPRS CTE Membership", partial(qualify_tprs_cte, release, processing_store, store),
                             partial(_native_record_evidence, release, processing_store, store, reviewed_cte_roots()))

    from teadata.native_staar_rates import QUALIFICATIONS as STAAR_QUALIFICATIONS, qualify_staar_rates

    staar = STAAR_QUALIFICATIONS.get(release.manifest_sha256)
    if staar is not None:
        return _NativeReview(staar.name, partial(qualify_staar_rates, release, store),
                             partial(_native_record_evidence, release, store, store, staar.publisher_roots))

    from teadata.native_tabular_archives import (
        archive_publisher_roots, archive_qualifications, qualify_tabular_archive,
    )

    archive = archive_qualifications().get(release.manifest_sha256)
    if archive is not None:
        return _NativeReview(archive["name"], partial(qualify_tabular_archive, release, store),
                             partial(_native_record_evidence, release, store, store, archive_publisher_roots(archive)))

    from teadata.native_state_ccmr import qualify_state_ccmr, state_ccmr_reference

    state_ccmr = state_ccmr_reference()
    if release.manifest_sha256 == state_ccmr.get("manifest_sha256"):
        processing_store = _retained_store(release.path.parent / "provenance")
        roots = [row["source_receipt"] for row in state_ccmr["reports"]] + [state_ccmr["method_2018"]["receipt"]]
        return _NativeReview("Direct Texas accountability CCMR", partial(qualify_state_ccmr, release, processing_store, store),
                             partial(_native_record_evidence, release, processing_store, store, roots))

    from teadata.native_cte_workbooks import cte_workbook_qualifications, qualify_cte_workbook

    workbook = cte_workbook_qualifications().get(release.manifest_sha256)
    if workbook is not None:
        return _NativeReview(workbook["title"], partial(qualify_cte_workbook, release, store),
                             partial(_native_record_evidence, release, store, store, (workbook["publisher_receipt"],)))

    from teadata.native_facility_usage import (
        qualify_facility_usage, reviewed_facility_usage, validate_facility_identity,
    )

    facility = reviewed_facility_usage(release.manifest_sha256)
    if facility is not None:
        validate_facility_identity(release, facility)
        processing_store = _retained_store(release.path.parent / "provenance")
        return _NativeReview("facility usage", partial(qualify_facility_usage, release, processing_store, store, facility),
                             partial(_native_record_evidence, release, processing_store, store, facility["publisher_roots"]))

    from teadata.native_educator_hiring import (
        qualify_educator_hiring, reviewed_educator_hiring, validate_educator_hiring_identity,
    )

    hiring = reviewed_educator_hiring(release.manifest_sha256)
    if hiring is not None:
        validate_educator_hiring_identity(release, hiring)
        processing_store = _retained_store(release.path.parent / "provenance")
        return _NativeReview("educator hiring", partial(qualify_educator_hiring, release, processing_store, store, hiring),
                             partial(_native_record_evidence, release, processing_store, store, hiring["publisher_roots"]))

    from teadata.dataset_metadata import EditionKey
    from teadata.first_ratings import REVIEWED_MANIFEST as FIRST_MANIFEST, qualify_first_ratings, retained_first_evidence
    from teadata.manifest import canonical_json
    from teadata.native_college_credit import qualify_college_credit, reviewed_college_credit, validate_college_credit_identity
    from teadata.native_finance_staff import REVIEWED_MANIFEST as FINANCE_STAFF_MANIFEST, qualify_finance_staff, retained_finance_staff_evidence
    from teadata.native_financial_accounts import is_reviewed_budget, qualify_budget
    from teadata.native_staff_spp import qualify_staff_spp, reviewed_staff_spp
    from teadata.native_witnesses import (
        reviewed_composed_disability_references,
        reviewed_historical_peims_references,
        reviewed_native_references,
        reviewed_peims_programs_and_geography,
        reviewed_primary_disability_references,
        reviewed_source_additions,
        validate_native_witnesses,
    )
    from teadata.source_parity import validate_source_parity
    from teadata.tprs_class_size_native import REVIEWED_CLASS_SIZE_MANIFEST, qualify_class_sizes, retained_class_size_evidence
    from teadata.tprs_statewide_intake import REVIEWED_STATEWIDE_TPRS_MANIFESTS, qualify_statewide_tprs, retained_tprs_evidence

    for pins, label, qualify, evidence in (
        ({FIRST_MANIFEST}, "FIRST", qualify_first_ratings, retained_first_evidence),
        ({FINANCE_STAFF_MANIFEST}, "finance and staff", qualify_finance_staff, retained_finance_staff_evidence),
        (REVIEWED_STATEWIDE_TPRS_MANIFESTS, "TPRS", qualify_statewide_tprs, retained_tprs_evidence),
        ({REVIEWED_CLASS_SIZE_MANIFEST}, "class size", qualify_class_sizes, retained_class_size_evidence),
    ):
        if release.manifest_sha256 in pins:
            return _NativeReview(label, partial(qualify, release, store), partial(evidence, release, store))
    addition = reviewed_source_additions(release.manifest_sha256)
    if addition is not None and addition[0] == "tprs_continuity":
        from teadata.tprs_student_continuity import qualify_continuity, retained_continuity_evidence

        processing_store = _retained_store(release.path.parent / "provenance")
        pin = release.manifest_sha256

        def continuity_qualification() -> dict[str, Any]:
            result = qualify_continuity(release, processing_store, expected_manifest_sha256=pin)
            if result.get("status") != "PASS_CONTINUITY_SOURCE_REPLAY":
                raise ReceiptError("Continuity source replay did not pass qualification")
            return {**result, "status": "PASS_REVIEWED_NATIVE", "source_replay_status": result["status"]}

        return _NativeReview("TPRS continuity", continuity_qualification,
            partial(retained_continuity_evidence, release, processing_store, expected_manifest_sha256=pin))
    if addition is not None and addition[0] in {"sof_attendance", "sof_dpe", "chronic_absence", "tapr_attendance",
                                                 "geography_enrollment", "historical_enrollment", "enrollment_comparison",
                                                 "longitudinal_enrollment", "named_district_attendance", "current_tprs_attendance",
                                                 "campus_ethnicity", "campus_october_enrollment", "statewide_sof_final", "distinction_attendance"}:
        if addition[0] == "sof_attendance":
            from teadata.sof_attendance import qualify_sof_attendance as qualify, retained_sof_evidence as evidence
        elif addition[0] == "sof_dpe":
            from teadata.sof_dpe import qualify_sof_dpe as qualify, retained_sof_dpe_evidence as evidence
        elif addition[0] == "current_tprs_attendance":
            from teadata.attendance_chronic import retained_attendance_evidence as evidence
            from teadata.current_tprs_attendance import qualify_current_attendance as qualify
        elif addition[0] == "named_district_attendance":
            from teadata.attendance_chronic import retained_attendance_evidence as evidence
            from teadata.named_district_attendance import qualify_named_district_rates as qualify
        elif addition[0] == "distinction_attendance":
            from teadata.attendance_chronic import retained_attendance_evidence as evidence
            from teadata.native_distinction_attendance import qualify_distinction_attendance as qualify
        elif addition[0] == "tapr_attendance":
            from teadata.native_tapr_attendance import qualify_tapr_attendance as qualify, retained_tapr_attendance_evidence as evidence

        elif addition[0] == "enrollment_comparison":
            from teadata.native_enrollment_comparison import qualify_enrollment_comparison as qualify
            from teadata.native_geography_enrollment import retained_geography_enrollment as evidence
        elif addition[0] == "longitudinal_enrollment":
            from teadata.native_geography_enrollment import retained_geography_enrollment as evidence
            from teadata.native_longitudinal_enrollment import qualify_longitudinal_enrollment as qualify
        elif addition[0] == "campus_ethnicity":
            from teadata.native_campus_ethnicity import qualify_campus_ethnicity as qualify
            from teadata.native_geography_enrollment import retained_geography_enrollment as evidence
        elif addition[0] == "campus_october_enrollment":
            from teadata.native_campus_october_enrollment import qualify_campus_october_enrollment as qualify
            from teadata.native_geography_enrollment import retained_geography_enrollment as evidence
        elif addition[0] == "statewide_sof_final":
            from teadata.native_geography_enrollment import retained_geography_enrollment as evidence
            from teadata.native_statewide_refined_ada import qualify_statewide_final_ada as qualify
        elif addition[0] in {"geography_enrollment", "historical_enrollment"}:
            from teadata.native_geography_enrollment import (
                qualify_geography_enrollment,
                retained_geography_enrollment as evidence,
            )

            qualify = partial(qualify_geography_enrollment, historical=addition[0] == "historical_enrollment")
        else:
            from teadata.attendance_chronic import qualify_attendance_chronic as qualify, retained_attendance_evidence as evidence
        processing_store = _retained_store(release.path.parent / "provenance")
        return _NativeReview(addition[0], partial(qualify, release, processing_store),
                             partial(evidence, release, processing_store))
    if is_reviewed_budget(release.manifest_sha256):
        processing_store = _retained_store(release.path.parent / "provenance")

        def budget_evidence() -> dict[str, list[str]]:
            roots = []
            for identifier in release.catalog.to_dict()["artifacts"]:
                key = release.catalog.artifact_ref(identifier).edition
                metadata = release.catalog.metadata(key.dataset, edition=key)
                roots.extend(receipt for reference in metadata.references if reference.reference_id == "budget_pwr"
                             for receipt in reference.provenance_ids)
            return _native_record_evidence(release, processing_store, store, roots)

        return _NativeReview("financial budget", partial(qualify_budget, release, processing_store, store), budget_evidence)
    college_credit = reviewed_college_credit(release.manifest_sha256)
    if college_credit is not None:
        processing_store = _retained_store(release.path.parent / "provenance")
        validate_college_credit_identity(release, college_credit)
        roots = [witness["receipt"] for witness in college_credit["publisher_witnesses"]]
        return _NativeReview("College Credit", partial(qualify_college_credit, release, processing_store, store, college_credit),
                             partial(_native_record_evidence, release, processing_store, store, roots))
    staffing_or_evaluation = reviewed_staff_spp(release.manifest_sha256)
    if staffing_or_evaluation is not None:
        processing_store = _retained_store(release.path.parent / "provenance")
        roots = [witness["receipt"] for cases in staffing_or_evaluation[2].values() for witness in cases]
        return _NativeReview(staffing_or_evaluation[0],
            partial(qualify_staff_spp, release, processing_store, store, staffing_or_evaluation),
            partial(_native_record_evidence, release, processing_store, store, roots))
    primary_disability = reviewed_primary_disability_references(release.manifest_sha256)
    historical_peims = reviewed_historical_peims_references(release.manifest_sha256)
    inline_references = primary_disability if historical_peims is None else historical_peims
    references = (addition[1] if addition is not None and addition[0] == "bound_transfers" else
                  reviewed_native_references() if inline_references is None else inline_references)
    external_peims = reviewed_peims_programs_and_geography(release.manifest_sha256)
    inline_catalog = inline_references is not None and not external_peims
    composed_disability = {} if inline_catalog else reviewed_composed_disability_references(release.manifest_sha256)
    if references.keys() & composed_disability.keys():
        raise ReceiptError("Reviewed native profile constituents have overlapping editions")
    references = references | composed_disability
    index = release.catalog.to_dict()
    if index["schema_version"] != (3 if inline_catalog else 4) or index["editions"].keys() != references.keys():
        raise ReceiptError("Native release does not contain exactly the reviewed editions and leaves")
    routes = ({identifier: EditionKey.from_dict(value["edition"]).identity
               for identifier, value in index["artifacts"].items()} if inline_catalog else index["artifacts"])
    if routes != {entry["artifact"]: edition for edition, entry in references.items()}:
        raise ReceiptError("Native release does not contain exactly the reviewed editions and leaves")
    for edition, entry in references.items():
        artifact = release.catalog.artifact_ref(entry["artifact"])
        metadata = index["editions"][edition]["metadata"]
        if edition in composed_disability:
            # Externalization changes the descriptor identity while preserving the reviewed metadata.
            key = artifact.edition
            metadata = release.catalog.metadata(key.dataset, edition=key).to_dict()
        metadata_sha256 = (sha256(canonical_json(metadata).encode()).hexdigest()
                           if inline_catalog or edition in composed_disability else metadata["sha256"])
        if (artifact.sha256 != entry["sha256"] or artifact.processing_id != entry["processing_id"]
                or metadata_sha256 != entry["metadata_sha256"]):
            raise ReceiptError("Native leaf, metadata or processing receipt differs from the reviewed identity")
    parity_store = _retained_store(release.path.parent / "provenance") if inline_catalog else store

    def qualify_witnesses() -> dict[str, Any]:
        release.verify()
        parity = validate_source_parity(release, parity_store, edition_ids=sorted(references))
        if parity["status"] != "PASS_RAW_PARITY":
            return {"status": "HOLD", "build_id": release.build_id, "manifest_sha256": release.manifest_sha256,
                    "structural_integrity": True, "parity": parity, "publisher_witnesses": None}
        witnesses = validate_native_witnesses(release, store, references)
        return {"status": "PASS_REVIEWED_NATIVE", "build_id": release.build_id, "manifest_sha256": release.manifest_sha256,
                "structural_integrity": True, "parity": parity, "publisher_witnesses": witnesses}

    def witness_evidence() -> dict[str, list[str]]:
        roots = [witness["receipt"] for case in references.values() for witness in case["reports"]]
        return _native_record_evidence(release, parity_store, store, roots)

    return _NativeReview("PEIMS and transfers", qualify_witnesses, witness_evidence)


def _validate_native_release(path: Path, pin: str, source_store: Path) -> dict[str, Any]:
    from teadata.manifest import ContractError
    from teadata.release import DataRelease

    try:
        release = DataRelease(path, expected_sha256=pin, offline=True)
        return _native_review(release, _retained_store(source_store)).qualify()
    except ContractError as error:
        raise ReceiptError(str(error)) from error


def _validate_actual_pwr_controls(path: Path, pin: str, source_store: Path) -> dict[str, Any]:
    from teadata.manifest import ContractError
    from teadata.native_financial_accounts import qualify_actual_pwr
    from teadata.release import DataRelease

    try:
        release = DataRelease(path, expected_sha256=pin, offline=True)
        return qualify_actual_pwr(release, _retained_store(release.path.parent / "provenance"),
                                  _retained_store(source_store))
    except ContractError as error:
        raise ReceiptError(str(error)) from error


def _validate_course_controls(path: Path, pin: str, source_store: Path) -> dict[str, Any]:
    from teadata.manifest import ContractError
    from teadata.native_courses import qualify_courses
    from teadata.release import DataRelease

    try:
        release = DataRelease(path, expected_sha256=pin, offline=True)
        return qualify_courses(release, _retained_store(release.path.parent / "provenance"), _retained_store(source_store))
    except ContractError as error:
        raise ReceiptError(str(error)) from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("library", "app"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--paired-library", type=Path)
    parser.add_argument("--release", help="Retained local release manifest to verify, in addition to code checks")
    parser.add_argument("--native-evidence", type=Path,
                        help="JSON map from a release's remote child pins to retained local manifests")
    parser.add_argument("--verify", type=Path, help="Verify an existing receipt instead of executing checks")
    parser.add_argument("--verify-latest", action="store_true")
    parser.add_argument("--reuse-latest", action="store_true",
                        help="Reuse a complete verified local receipt when its inputs match; run checks on a miss.")
    parser.add_argument("--install-hook", action="store_true", help="Install an optional pre-push code-check hook, preserving Git LFS")
    parser.add_argument("--timeout", type=float, help="Maximum seconds for each check "
                        f"(default: library {DEFAULT_CHECK_TIMEOUTS['library']:g}; app {DEFAULT_CHECK_TIMEOUTS['app']:g})")
    parser.add_argument("--validate-release", help=argparse.SUPPRESS)
    parser.add_argument("--native-evidence-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--source-parity", type=Path, help="Offline raw fidelity check for selected supported native release editions")
    parser.add_argument("--native-release", type=Path, help="Qualify an exact reviewed native bundle offline")
    parser.add_argument("--native-pin", help="Trusted manifest SHA-256 for --native-release")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--actual-pwr-controls", action="store_true",
                          help="Check only the reviewed FY2023–FY2025 district Actual PWR operating-dollar controls")
    controls.add_argument("--course-controls", action="store_true",
                          help="Replay exact unpublished PEIMS course leaves, retaining unresolved campus geography holds")
    parser.add_argument("--source-store", type=Path, help="Existing retained ProvenanceStore for source or native checks")
    parser.add_argument("--source-edition", action="append", default=[], help="Exact edition ID for --source-parity; repeat explicitly")
    parser.add_argument("--verify-export", action="store_true", help="Also compare every restored-header TAPR CSV export cell in source order")
    args = parser.parse_args()
    try:
        args.timeout = _resolved_timeout(args.kind, args.timeout)
    except ValueError as error:
        parser.error(str(error))
    if args.paired_library and args.kind != "app":
        parser.error("Paired mode applies to the app")
    if sum((args.verify is not None, args.verify_latest, args.reuse_latest)) > 1:
        parser.error("Choose --verify, --verify-latest, or --reuse-latest")
    if args.validate_release and (args.verify or args.verify_latest or args.reuse_latest):
        parser.error("Receipt modes run separately from internal release validation")
    if args.native_evidence is not None:
        if not (args.release or args.validate_release):
            parser.error("--native-evidence requires --release")
        args.native_evidence = args.root.resolve() / args.native_evidence.expanduser()
    if ((args.native_evidence_sha256 is not None) !=
            (args.validate_release is not None and args.native_evidence is not None)):
        parser.error("The internal release validator requires a captured native evidence SHA-256")
    if args.actual_pwr_controls and (args.native_release is None or args.source_parity is not None):
        parser.error("Actual PWR controls require --native-release and run separately from source parity")
    if args.course_controls and (args.native_release is None or args.source_parity is not None):
        parser.error("Course controls require --native-release and run separately from source parity")
    if args.verify_export and args.source_parity is None:
        parser.error("Export comparison requires --source-parity")
    if args.install_hook and (args.verify or args.verify_latest or args.reuse_latest or args.release):
        parser.error("Install the hook separately from verification or release checks")
    if args.source_parity or args.native_release:
        if (args.source_store is None or args.validate_release or args.release or args.verify
                or args.verify_latest or args.reuse_latest or args.install_hook or args.paired_library):
            parser.error("Source and native checks require --source-store and run separately from other modes")
        if args.source_parity and (not args.source_edition or args.native_release or args.native_pin):
            parser.error("Source parity requires explicit --source-edition; run separately from native qualification")
        if args.native_release and (not args.native_pin or args.source_edition or args.kind != "library"):
            parser.error("Native qualification requires --kind library and --native-pin and selects its exact reviewed editions")
    elif args.source_store is not None or args.source_edition or args.native_pin:
        parser.error("Source options require --source-parity or --native-release")
    try:
        if args.source_parity:
            from teadata.release import DataRelease
            from teadata.source_parity import validate_source_parity

            report = validate_source_parity(DataRelease(args.source_parity, offline=True),
                _retained_store(args.source_store), edition_ids=args.source_edition, verify_export=args.verify_export)
            print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False))
            if report["status"] != "PASS_RAW_PARITY":
                raise SystemExit(2)
            return
        if args.native_release:
            if args.course_controls:
                from teadata.native_courses import PASS_COURSE_CONTROLS

                report = _validate_course_controls(args.native_release, args.native_pin, args.source_store)
                print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False))
                if report["status"] != PASS_COURSE_CONTROLS:
                    raise SystemExit(2)
                return
            if args.actual_pwr_controls:
                from teadata.native_financial_accounts import PASS_ACTUAL_PWR_CONTROLS

                report = _validate_actual_pwr_controls(args.native_release, args.native_pin, args.source_store)
                print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False))
                if report["status"] != PASS_ACTUAL_PWR_CONTROLS:
                    raise SystemExit(2)
                return
            report = _validate_native_release(args.native_release, args.native_pin, args.source_store)
            print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False))
            if report["status"] != "PASS_REVIEWED_NATIVE":
                raise SystemExit(2)
            return
        if args.validate_release:
            binding = (args.native_evidence, args.native_evidence_sha256) if args.native_evidence is not None else None
            _validate_release(args.validate_release, args.kind, binding)
            return
        if args.install_hook:
            path = install_pre_push_hook(args.root, kind=args.kind, paired=args.paired_library is not None)
            print(f"Installed local check hook: {path}")
            return
        if args.verify_latest or args.reuse_latest:
            try:
                document = _verify_latest_receipt(args.root, kind=args.kind, paired_library=args.paired_library,
                                                  release=args.release, native_evidence=args.native_evidence)
            except (ReceiptError, OSError, ValueError, subprocess.CalledProcessError):
                if args.verify_latest:
                    raise
                print("No matching verified receipt; running the selected checks.", flush=True)
            else:
                action = "Reused" if args.reuse_latest else "Verified"
                print(f"{action} local checks for {document['inputs']['project']['head']}")
                return
        if args.verify:
            document = verify_receipt(args.verify, args.root, kind=args.kind, paired_library=args.paired_library,
                                      release=args.release, native_evidence=args.native_evidence)
            print(f"Verified local checks for {document['inputs']['project']['head']}")
            return
        path = run_checks(args.root, kind=args.kind, paired_library=args.paired_library, release=args.release,
                          native_evidence=args.native_evidence, timeout=args.timeout)
        if json.loads(path.read_text())["status"] != "passed":
            raise SystemExit(1)
    except (ReceiptError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Local verification failed: {error}\n")


if __name__ == "__main__":
    main()
