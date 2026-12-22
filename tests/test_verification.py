import json
from hashlib import sha256
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from teadata.verification import Check, GIT_LFS_PRE_PUSH, ReceiptError, install_pre_push_hook, run_checks, source_identity, verify_receipt
from teadata.verification import _controller_python_version, _environment_identity, _test_environment, main


def test_app_javascript_policy_discovers_both_test_trees_without_shell_expansion():
    from teadata.verification import default_checks

    javascript, = (check for check in default_checks("app") if check.name == "frontend-javascript")
    assert javascript.argv == (
        "node", "--test", "static/js/tests/**/*.test.cjs", "frontend/tests/**/*.test.mjs",
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    # Keep receipt-policy tests independent of concurrent package development.
    # The paired integration smoke exercises the real environment capture.
    monkeypatch.setattr("teadata.verification._environment_identity", lambda *args: {"python": _controller_python_version()})
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Local verification test"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "verification@example.invalid"], check=True)
    (tmp_path / ".gitignore").write_text(".local/\n")
    (tmp_path / "example.py").write_text("VALUE = 1\n")
    (tmp_path / "uv.lock").write_text("version = 1\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "--quiet", "-m", "Test source"], check=True)
    return tmp_path


def passing():
    return [Check("example", ("@python", "-c", "print('checked')"))]


@pytest.mark.parametrize('pin',[
    '373041dfb0eb994ccde4a88f1e7e630e7b395bf9f7a51199655d843788a2b5f6',
    'c96effc9bcbfd01c7cd969082cf701a2dc4e1900b6d6973b23c0ed2d21559f9e',
    '3b07ad9d41ada9d28487d14259be2b6700729e5ed2cca632e77f845f7b0eebaa',
    '8d5362e43c3374b11647592e618a82707794e49a1bc76739d69eea299ad6f131'])
def test_tprs_native_dispatch_uses_same_source_and_evidence_gate(monkeypatch,pin):
    from types import SimpleNamespace
    from teadata import tprs_statewide_intake as intake, verification

    release,store=SimpleNamespace(manifest_sha256=pin),object()
    seen=[]
    def qualify(selected,retained):
        assert selected is release and retained is store
        seen.append('qualify')
        return {'status':'PASS_REVIEWED_NATIVE'}
    def evidence(selected,retained):
        assert selected is release and retained is store
        seen.append('evidence')
        return ['captured-grid-evidence']
    monkeypatch.setattr(intake,'qualify_statewide_tprs',qualify)
    monkeypatch.setattr(intake,'retained_tprs_evidence',evidence)
    review=verification._native_review(release,store)
    assert review.label=='TPRS'
    assert review.qualify()['status']=='PASS_REVIEWED_NATIVE'
    assert review.evidence()==['captured-grid-evidence']
    assert seen==['qualify','evidence']


def test_distinction_attendance_uses_retained_store_for_qualification_and_evidence(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from teadata import attendance_chronic, native_distinction_attendance, verification

    pin = "2552dbe09623432cb8bdef8b4d6091724e83cd646908a59696bb4cb02f6bba4e"
    release = SimpleNamespace(manifest_sha256=pin, path=tmp_path / "release.json")
    retained = tmp_path / "provenance"
    (retained / "records").mkdir(parents=True)
    (retained / "objects").mkdir()
    seen = []

    def qualify(selected, store):
        assert selected is release and store.root == retained
        seen.append("qualify")
        return {"status": "PASS_REVIEWED_NATIVE"}

    def evidence(selected, store):
        assert selected is release and store.root == retained
        seen.append("evidence")
        return ["publisher-evidence"]

    monkeypatch.setattr(native_distinction_attendance, "qualify_distinction_attendance", qualify)
    monkeypatch.setattr(attendance_chronic, "retained_attendance_evidence", evidence)
    review = verification._native_review(release, object())
    assert review.label == "distinction_attendance"
    assert review.qualify()["status"] == "PASS_REVIEWED_NATIVE"
    assert review.evidence() == ["publisher-evidence"]
    assert seen == ["qualify", "evidence"]


@pytest.mark.parametrize("kind,override,expected", [
    ("library", None, 3600), ("app", None, 900), ("library", "42", 42),
])
def test_cli_passes_the_appropriate_runtime_budget_to_checks(tmp_path, monkeypatch, kind, override, expected):
    captured = []
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"status": "passed"}))

    def run(_root, **options):
        captured.append(options["timeout"])
        return receipt

    monkeypatch.setattr("teadata.verification.run_checks", run)
    arguments = ["verification", "--kind", kind, "--root", str(tmp_path)]
    if override is not None:
        arguments.extend(("--timeout", override))
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    assert captured == [expected]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_cli_refuses_unbounded_or_nonpositive_budgets_before_running_checks(tmp_path, monkeypatch, value):
    monkeypatch.setattr("teadata.verification.run_checks", lambda *a, **k: pytest.fail("Started invalid budget"))
    monkeypatch.setattr(sys, "argv", ["verification", "--kind", "library", "--root", str(tmp_path),
                                      "--timeout=" + value])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_real_push_hook_checks_foreign_repositories_without_mutating_owner(tmp_path):
    from teadata import verification

    def git(root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)

    def repository(name):
        root = tmp_path / name
        subprocess.run(["git", "init", "--quiet", str(root)], check=True)
        git(root, "config", "user.name", name)
        git(root, "config", "user.email", f"{name}@example.invalid")
        (root / ".gitignore").write_text(".local/\n")
        (root / "marker.py").write_text(f"ROLE = {name!r}\n")
        (root / "uv.lock").write_text("version = 1\n")
        git(root, "add", ".")
        git(root, "commit", "--quiet", "-m", name)
        return root

    base = repository("hook-base")
    owner = tmp_path / "hook-worktree"
    git(base, "worktree", "add", "--quiet", "--detach", str(owner), "HEAD")
    foreign, library = repository("foreign-app"), repository("paired-library")
    mutation, protected = repository("fixture-mutation"), repository("custom-hook-owner")
    git(protected, "config", "core.hooksPath", "retain-custom-hooks")
    expected = {"project": source_identity(foreign), "library": source_identity(library)}
    destination = tmp_path / "destination.git"
    subprocess.run(["git", "init", "--bare", "--quiet", str(destination)], check=True)
    capture = tmp_path / "hook-result.json"
    probe = tmp_path / "hook-probe.py"
    child = f'''import os, subprocess
assert os.environ['GIT_SSH_COMMAND'] == 'preserved-transport-fixture'
assert os.environ['GIT_LFS_SKIP_SMUDGE'] == '1'
assert os.environ['GIT_CONFIG_GLOBAL'] == {str(tmp_path / 'global-config')!r}
names = subprocess.check_output(['git', 'rev-parse', '--local-env-vars'], text=True).splitlines()
assert not set(names).intersection(os.environ)
for args in [('config', 'user.name', 'owned child fixture'),
             ('config', 'user.email', 'child@example.invalid'),
             ('update-index', '--assume-unchanged', 'marker.py'),
             ('commit', '--quiet', '--allow-empty', '-m', 'owned child mutation')]:
    subprocess.run(['git', '-C', {str(mutation)!r}, *args], check=True)
'''
    probe.write_text(f'''import importlib.util, json, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('hook_verification', {verification.__file__!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
original = dict(os.environ)
assert 'GIT_DIR' in original, 'Git itself must supply the real linked-worktree hook context'
inputs = module._input_identity(Path({str(foreign)!r}), kind='app', paired_library=Path({str(library)!r}), release=None)
checks = [module.Check('foreign-git-fixture', ('@python', '-c', {child!r}))]
receipt = module.run_checks(Path({str(foreign)!r}), kind='library', checks=checks)
result = module.verify_receipt(receipt, Path({str(foreign)!r}), kind='library', checks=checks)
try:
    module.install_pre_push_hook(Path({str(protected)!r}), kind='app')
except module.ReceiptError as error:
    assert 'custom core.hooksPath' in str(error)
else:
    raise AssertionError('Foreign custom-hook protection used the hook owner repository')
assert os.environ == original, 'Sanitization must not change the parent hook context'
Path({str(capture)!r}).write_text(json.dumps({{'inputs': inputs, 'status': result['status'], 'hook_git_dir': original['GIT_DIR']}}))
''')
    hook = Path(git(owner, "rev-parse", "--git-path", "hooks/pre-push").decode().strip())
    uv = shutil.which("uv")
    assert uv is not None
    hook.write_text("#!/bin/sh\nexec " + shlex.join([
        uv, "run", "--no-project", "--offline", "--python", sys.executable,
        sys.executable, str(probe),
    ]) + "\n")
    hook.chmod(0o755)
    guarded = [Path(git(owner, "rev-parse", "--git-path", name).decode().strip())
               for name in ("HEAD", "index", "config")] + [hook]
    before = {path: path.read_bytes() for path in guarded}
    parent_environment = dict(os.environ)
    (tmp_path / "global-config").write_text("")
    environment = {**os.environ, "GIT_CONFIG_GLOBAL": str(tmp_path / "global-config"),
                   "GIT_SSH_COMMAND": "preserved-transport-fixture", "GIT_LFS_SKIP_SMUDGE": "1"}
    result = subprocess.run(["git", "-C", str(owner), "push", str(destination), "HEAD:refs/heads/main"],
                            env=environment, capture_output=True, text=True, timeout=60)
    assert {path: path.read_bytes() for path in guarded} == before, result.stderr
    assert os.environ == parent_environment
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(capture.read_text())
    assert observed["status"] == "passed"
    assert observed["inputs"]["project"] == expected["project"]
    assert observed["inputs"]["library"] == expected["library"]
    assert Path(observed["hook_git_dir"]).resolve() == guarded[0].parent.resolve()
    assert git(mutation, "config", "user.name").strip() == b"owned child fixture"
    assert git(mutation, "ls-files", "-v", "marker.py").startswith(b"h ")


def paired_routing(monkeypatch, version, *, environment_version=None):
    """Capture setup routing without provisioning a product environment."""
    monkeypatch.setattr("teadata.verification._controller_python_version", lambda: version)
    probes = []
    calls = []

    def identity(python, kind, root):
        probes.append(python)
        return {"python": environment_version or version}

    def check(check, root, log, replacements, environment, timeout):
        calls.append((check, replacements.copy(), environment.copy()))
        log.write_text("owned setup-policy fixture\n")
        return {**check.to_dict(), "returncode": 0, "duration_seconds": 0,
                "timed_out": False, "interrupted": False,
                "log": log.name, "log_sha256": sha256(log.read_bytes()).hexdigest()}

    monkeypatch.setattr("teadata.verification._environment_identity", identity)
    monkeypatch.setattr("teadata.verification._run_check", check)
    return calls, probes


@pytest.mark.parametrize("version", ["3.14.9", "3.14.10", "3.15.1"])
def test_paired_setup_and_verification_share_actual_controller_runtime(project, monkeypatch, version):
    calls, probes = paired_routing(monkeypatch, version)
    receipt = run_checks(project, kind="app", paired_library=project, checks=passing())
    result = verify_receipt(receipt, project, kind="app", paired_library=project, checks=passing())
    assert result["status"] == "passed" and result["python_version"] == version
    assert calls[0][0].argv == ("uv", "sync", "--locked", "--python", version)
    environment = project / ".local" / f"check-env-{version}"
    import os
    python = str(environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    assert all(call[1]["@python"] == python for call in calls)
    assert all(call[2]["UV_PROJECT_ENVIRONMENT"] == str(environment) for call in calls)
    assert probes == [python, python, python]
    assert str(project) not in receipt.read_text()
    assert sys.executable not in receipt.read_text()


def test_paired_setup_cannot_pass_when_uv_uses_the_wrong_runtime(project, monkeypatch):
    paired_routing(monkeypatch, "3.15.1", environment_version="3.12.15")
    receipt = run_checks(project, kind="app", paired_library=project, checks=passing())
    result = json.loads(receipt.read_text())
    assert all(check["returncode"] == 0 for check in result["checks"])
    assert result["status"] == "failed"
    with pytest.raises(ReceiptError, match="passing"):
        verify_receipt(receipt, project, kind="app", paired_library=project, checks=passing())


def test_incompatible_paired_dependencies_stop_before_application_checks(project, monkeypatch, capsys):
    from teadata import verification

    calls, _ = paired_routing(monkeypatch, "3.15.1")
    original = verification._run_check

    def incompatible(check, *args, **kwargs):
        result = original(check, *args, **kwargs)
        if check.name == "setup-dependencies":
            result["returncode"] = 1
        return result

    monkeypatch.setattr(verification, "_run_check", incompatible)
    receipt = run_checks(project, kind="app", paired_library=project, checks=passing())
    result = json.loads(receipt.read_text())
    assert result["status"] == "failed"
    assert result["checks"][-1]["name"] == "setup-dependencies"
    assert all(check.name != "example" for check, *_ in calls)
    assert "Coordinate the app lockfile and sibling library metadata" in capsys.readouterr().err
    with pytest.raises(ReceiptError, match="passing"):
        verify_receipt(receipt, project, kind="app", paired_library=project, checks=passing())


def test_a_different_controller_runtime_cannot_reuse_a_paired_receipt(project, monkeypatch):
    paired_routing(monkeypatch, "3.14.9")
    receipt = run_checks(project, kind="app", paired_library=project, checks=passing())
    monkeypatch.setattr("teadata.verification._controller_python_version", lambda: "3.15.1")
    with pytest.raises(ReceiptError, match="different Python runtime"):
        verify_receipt(receipt, project, kind="app", paired_library=project, checks=passing())


def test_passing_receipt_is_bound_to_source_logs_and_policy(project):
    before = source_identity(project)
    receipt = run_checks(project, kind="library", checks=passing())
    assert source_identity(project) == before
    result = verify_receipt(receipt, project, kind="library", checks=passing())
    assert result["status"] == "passed"
    assert result["scope"].startswith("code-only")
    assert result["checks"][0]["returncode"] == 0
    assert str(project) not in receipt.read_text()
    assert receipt.stat().st_mode & 0o777 == 0o600


def test_release_receipt_retains_a_large_inventory_once(project, monkeypatch):
    from teadata import verification

    identity = verification._input_identity
    records = ["a" * 64] * 35000

    def with_native_records(*args, **kwargs):
        return {**identity(*args, **kwargs), "native_evidence": {"source": {"records": records}}}

    monkeypatch.setattr(verification, "_input_identity", with_native_records)
    receipt = run_checks(project, kind="library", checks=passing())
    result = verify_receipt(receipt, project, kind="library", checks=passing())
    assert result["inputs"]["native_evidence"]["source"]["records"] == records
    assert "inputs_after" not in result
    assert result["inputs_after_sha256"] == sha256(verification._canonical(result["inputs"])).hexdigest()
    assert receipt.stat().st_size < verification.MAX_RECEIPT_BYTES < 2 * len(verification._canonical(result["inputs"]))


def test_receipt_requires_the_ending_identity_for_its_schema(project, monkeypatch):
    from teadata import verification

    identity = verification._input_identity
    monkeypatch.setattr(verification, "_input_identity",
                        lambda *args, **kwargs: {**identity(*args, **kwargs), "example_count": 1})
    receipt = run_checks(project, kind="library", checks=passing())
    current = json.loads(receipt.read_text())
    current.pop("record_id")
    legacy = {**current, "schema_version": 1, "inputs_after": current["inputs"]}
    legacy.pop("inputs_after_sha256")

    def persist(record):
        verification._write_document(receipt, {**record,
            "record_id": sha256(verification._canonical(record)).hexdigest()})

    persist(legacy)
    assert verify_receipt(receipt, project, kind="library", checks=passing())["schema_version"] == 1
    for invalid in (
        {**legacy, "inputs_after_sha256": current["inputs_after_sha256"]},
        {**current, "inputs_after": current["inputs"]},
        {**current, "inputs_after_sha256": "0" * 64},
        {**current, "source_stable": 1},
    ):
        persist(invalid)
        with pytest.raises(ReceiptError, match="complete stable passing run"):
            verify_receipt(receipt, project, kind="library", checks=passing())
    changed = {**current["inputs"], "example_count": True}
    persist({**current, "inputs": changed, "inputs_after_sha256": sha256(verification._canonical(changed)).hexdigest()})
    with pytest.raises(ReceiptError, match="stale"):
        verify_receipt(receipt, project, kind="library", checks=passing())


def test_oversized_receipt_keeps_evidence_without_replacing_latest(project, monkeypatch):
    from teadata import verification

    monkeypatch.setattr(verification, "default_checks", lambda *args, **kwargs: passing())
    original = run_checks(project, kind="library")
    checks = original.parent.parent
    pointer, = checks.glob("latest-library-*.json")
    first = pointer.read_bytes()
    monkeypatch.setattr(verification, "MAX_RECEIPT_BYTES", 128)
    with pytest.raises(ReceiptError, match="full record was retained"):
        run_checks(project, kind="library")
    assert pointer.read_bytes() == first
    assert len(list(checks.glob("*/receipt.json"))) == 2


@pytest.mark.parametrize("kind,paired", [("library", False), ("app", False), ("app", True)])
def test_focused_checks_preserve_the_default_policy_pointer(project, monkeypatch, kind, paired):
    # Exercise actual receipt publication and verification without provisioning
    # app dependencies; routing is covered independently above.
    monkeypatch.setattr("teadata.verification.default_checks", lambda *args, **kwargs: passing())
    monkeypatch.setattr("teadata.verification._check_runtime",
                        lambda *args, **kwargs: (_controller_python_version(), sys.executable, None, []))
    library = project if paired else None
    pointer = project / ".local" / "checks" / f"latest-{kind}-{'paired' if paired else 'locked'}-{_controller_python_version()}.json"
    focused = [Check("focused", ("@python", "-c", "print('focused')"))]
    first = run_checks(project, kind=kind, paired_library=library, checks=focused)
    assert not pointer.exists()
    assert verify_receipt(first, project, kind=kind, paired_library=library, checks=focused)["status"] == "passed"

    full = run_checks(project, kind=kind, paired_library=library)
    published = pointer.read_bytes()
    assert (pointer.parent / json.loads(published)["receipt"]).resolve() == full.resolve()
    for checks in (focused, [Check("failure", ("@python", "-c", "raise SystemExit(7)"))]):
        receipt = run_checks(project, kind=kind, paired_library=library, checks=checks)
        assert receipt.is_file()
        assert pointer.read_bytes() == published
    assert verify_receipt(full, project, kind=kind, paired_library=library)["status"] == "passed"


def test_latest_full_checks_keep_runtime_and_release_receipts_separate(project, monkeypatch):
    module = "teadata.verification"
    monkeypatch.setattr(f"{module}.default_checks", lambda *args, **kwargs: passing())
    baseline = run_checks(project, kind="library")
    output = project / ".local"
    (output / "data.bin").write_bytes(b"retained data")
    manifests = [output / name for name in ("first.json", "second.json")]
    for manifest in manifests:
        manifest.write_text(json.dumps({"artifacts": {"data": {"filename": "data.bin"}}}))
        run_checks(project, kind="library", release=str(manifest))

    with monkeypatch.context() as other:
        other.setattr(f"{module}._controller_python_version", lambda: "9.8.7")
        other.setattr(f"{module}._environment_identity", lambda *args: {"python": "9.8.7"})
        other.setattr(f"{module}.default_checks",
                      lambda *args, **kwargs: [Check("failure", ("@python", "-c", "raise SystemExit(7)"))])
        failed = run_checks(project, kind="library")
        assert json.loads(failed.read_text())["status"] == "failed"

    flags = ["verification", "--kind", "library", "--root", str(project), "--verify-latest"]
    for args in ([], *[["--release", str(path)] for path in manifests]):
        monkeypatch.setattr(sys, "argv", [*flags, *args])
        main()
    assert verify_receipt(baseline, project, kind="library")["status"] == "passed"


def test_latest_pointer_requires_the_scoped_file_and_exact_receipt_id(project, monkeypatch, capsys):
    monkeypatch.setattr("teadata.verification.default_checks", lambda *args, **kwargs: passing())
    receipt = run_checks(project, kind="library")
    root = receipt.parent.parent
    current = root / f"latest-library-locked-{_controller_python_version()}.json"
    monkeypatch.setattr(sys, "argv", ["verification", "--kind", "library", "--root", str(project), "--verify-latest"])
    main()
    pointer = json.loads(current.read_text())
    pointer["record_id"] = "0" * 64
    current.write_text(json.dumps(pointer))
    with pytest.raises(SystemExit) as failed:
        main()
    assert failed.value.code == 1
    assert "pointer does not match the verified record" in capsys.readouterr().err

    current.rename(root / "latest-library-locked.json")
    with pytest.raises(SystemExit) as missing:
        main()
    assert missing.value.code == 1
    assert current.name in capsys.readouterr().err


def test_source_and_lockfile_changes_reject_receipt(project):
    receipt = run_checks(project, kind="library", checks=passing())
    (project / "example.py").write_text("VALUE = 2\n")
    with pytest.raises(ReceiptError, match="stale"):
        verify_receipt(receipt, project, kind="library", checks=passing())
    (project / "example.py").write_text("VALUE = 1\n")
    (project / "uv.lock").write_text("version = 2\n")
    with pytest.raises(ReceiptError, match="stale"):
        verify_receipt(receipt, project, kind="library", checks=passing())


def test_new_untracked_source_and_new_commit_reject_receipt(project):
    receipt = run_checks(project, kind="library", checks=passing())
    (project / "new.py").write_text("VALUE = 2\n")
    with pytest.raises(ReceiptError, match="stale"):
        verify_receipt(receipt, project, kind="library", checks=passing())
    (project / "new.py").unlink()
    subprocess.run(["git", "-C", str(project), "commit", "--quiet", "--allow-empty", "-m", "Another revision"], check=True)
    with pytest.raises(ReceiptError, match="stale"):
        verify_receipt(receipt, project, kind="library", checks=passing())


def test_receipt_and_log_tampering_are_rejected(project):
    receipt = run_checks(project, kind="library", checks=passing())
    original = receipt.read_bytes()
    document = json.loads(original)
    document["checks"][0]["returncode"] = 7
    receipt.write_text(json.dumps(document))
    with pytest.raises(ReceiptError, match="integrity"):
        verify_receipt(receipt, project, kind="library", checks=passing())
    receipt.write_bytes(original)
    (receipt.parent / document["checks"][0]["log"]).write_text("different output")
    with pytest.raises(ReceiptError, match="log"):
        verify_receipt(receipt, project, kind="library", checks=passing())


def test_failure_has_durable_evidence_and_never_verifies(project):
    checks = [Check("failure", ("@python", "-c", "import sys; print('evidence'); sys.exit(7)"))]
    receipt = run_checks(project, kind="library", checks=checks)
    result = json.loads(receipt.read_text())
    assert result["status"] == "failed"
    assert result["checks"][0]["returncode"] == 7
    assert (receipt.parent / result["checks"][0]["log"]).read_text() == "evidence\n"
    with pytest.raises(ReceiptError, match="passing"):
        verify_receipt(receipt, project, kind="library", checks=checks)


def test_changing_source_during_checks_invalidates_an_otherwise_passing_run(project):
    checks = [Check("mutation", ("@python", "-c", "from pathlib import Path; Path('example.py').write_text('VALUE = 2\\n')"))]
    receipt = run_checks(project, kind="library", checks=checks)
    result = json.loads(receipt.read_text())
    assert result["checks"][0]["returncode"] == 0
    assert result["status"] == "failed" and not result["source_stable"]


def test_different_check_policy_cannot_reuse_a_passing_receipt(project):
    receipt = run_checks(project, kind="library", checks=passing())
    with pytest.raises(ReceiptError, match="policy"):
        verify_receipt(receipt, project, kind="library", checks=[Check("other", ("@python", "-c", "pass"))])


def test_missing_tool_and_timeout_are_recorded_as_failures(project):
    checks = [Check("missing", ("teadata-nonexistent-check-command",))]
    receipt = run_checks(project, kind="library", checks=checks)
    assert json.loads(receipt.read_text())["checks"][0]["returncode"] == 127
    checks = [Check("timeout", ("@python", "-c", "import time; time.sleep(60)"))]
    receipt = run_checks(project, kind="library", checks=checks, timeout=0.1)
    result = json.loads(receipt.read_text())["checks"][0]
    assert result["returncode"] == 124 and result["timed_out"]


def test_ordinary_code_identity_excludes_raw_and_generated_data(project):
    before = source_identity(project)
    for name in [".local/result.json", ".cache/snapshot.pkl", "teadata/data/source.csv", "provenance/objects/hash"]:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("retained data")
    assert source_identity(project) == before


def test_external_source_symlink_cannot_hide_unverified_code(project, tmp_path_factory):
    external = tmp_path_factory.mktemp("external") / "code.py"
    external.write_text("VALUE = 1\n")
    (project / "linked.py").symlink_to(external)
    with pytest.raises(ReceiptError, match="symlink"):
        source_identity(project)


def test_check_environment_does_not_inherit_live_service_configuration(project, monkeypatch):
    monkeypatch.setenv("TEADATA_RELEASE_URL", "https://example.invalid/private-release")
    monkeypatch.setenv("DATABASE_URL", "production-database")
    checks = [Check("isolated", ("@python", "-c", "import os; assert os.environ['DATABASE_URL'] == ''; assert 'TEADATA_RELEASE_URL' not in os.environ"))]
    receipt = run_checks(project, kind="library", checks=checks)
    assert json.loads(receipt.read_text())["status"] == "passed"


def test_hook_installer_preserves_git_lfs_and_original_stdin(project):
    path = project / ".git/hooks/pre-push"
    path.write_text(GIT_LFS_PRE_PUSH)
    installed = install_pre_push_hook(project, kind="library")
    body = installed.read_text()
    assert '--verify-latest </dev/null' in body
    assert 'git lfs pre-push "$@"' in body
    assert (project / ".local/checks/pre-push.before-local-checks").read_text() == GIT_LFS_PRE_PUSH
    assert install_pre_push_hook(project, kind="library").read_text() == body


def test_hook_installer_refuses_custom_hooks_and_custom_hook_paths(project):
    path = project / ".git/hooks/pre-push"
    path.write_text("#!/bin/sh\nprintf 'custom'\n")
    with pytest.raises(ReceiptError, match="custom pre-push"):
        install_pre_push_hook(project, kind="app")
    assert path.read_text() == "#!/bin/sh\nprintf 'custom'\n"
    path.unlink()
    subprocess.run(["git", "-C", str(project), "config", "core.hooksPath", "custom-hooks"], check=True)
    with pytest.raises(ReceiptError, match="custom core.hooksPath"):
        install_pre_push_hook(project, kind="app")


def test_receipt_rejects_a_changed_dependency_or_tool_environment(project, monkeypatch):
    receipt = run_checks(project, kind="library", checks=passing())
    monkeypatch.setattr("teadata.verification._environment_identity", lambda *args: {"python": "changed-runtime"})
    with pytest.raises(ReceiptError, match="environment changed"):
        verify_receipt(receipt, project, kind="library", checks=passing())


def test_release_receipt_becomes_stale_when_only_an_artifact_changes(project):
    cache = project / ".cache"
    cache.mkdir()
    (cache / "entities.sqlite").write_bytes(b"original artifact")
    manifest = cache / "release.json"
    manifest.write_text(json.dumps({"artifacts": {"entities": {"filename": "entities.sqlite"}}}))
    receipt = run_checks(project, kind="library", checks=passing(), release=".cache/release.json")
    (cache / "entities.sqlite").write_bytes(b"changed artifact")
    with pytest.raises(ReceiptError, match="stale"):
        verify_receipt(receipt, project, kind="library", checks=passing(), release=".cache/release.json")


def test_release_input_cannot_capture_an_artifact_outside_its_directory(project):
    manifest = project / "release.json"
    manifest.write_text(json.dumps({"artifacts": {"entities": {"filename": "../outside"}}}))
    with pytest.raises(ReceiptError, match="portable"):
        run_checks(project, kind="library", checks=passing(), release="release.json")


def test_retained_remote_child_participates_in_release_receipt(project, monkeypatch):
    from types import SimpleNamespace

    from teadata import release, verification
    from test_release_inventory import native

    child = native(project / "retained")
    store = child.path.parent / "provenance"
    assert (store / "objects").is_dir() and (store / "records").is_dir()
    ref = child.native_source_ref(location="https://example.invalid/native.json")
    output = project / ".local"
    output.mkdir(exist_ok=True)
    asset = output / "entities.sqlite"
    asset.write_bytes(b"parent artifact")
    manifest = output / "release.json"
    manifest.write_text(json.dumps({
        "artifacts": {"entities": {"filename": asset.name}}, "catalog": {"native_sources": [ref.to_dict()]},
    }))
    pin = verification._digest(manifest)
    parent = SimpleNamespace(manifest_sha256=pin, path=manifest, build_id="parent",
                             catalog=SimpleNamespace(native_sources=[ref], to_dict=lambda: {"schema_version": 2}),
                             _verify_artifacts=lambda **kwargs: {"entities": asset},
                             verify_native_sources=lambda: pytest.fail("Opened the remote child"))
    ctor = release.DataRelease
    monkeypatch.setattr(release, "DataRelease", lambda path, **kwargs: parent if path == manifest else ctor(path, **kwargs))
    monkeypatch.setattr(verification, "_validate_release_provenance", lambda *args: 1)
    monkeypatch.setattr(verification, "_validate_publisher_cases", lambda *args: {})
    monkeypatch.setattr(verification, "_validate_tefa_cases", lambda *args: {})
    monkeypatch.setattr(verification, "_native_review", lambda selected, raw_store: verification._NativeReview(
        selected.manifest_sha256, lambda: {"status": "PASS_REVIEWED_NATIVE"},
        lambda: [verification._digest(raw_store.root / "witness")],
    ))
    witness = store / "witness"
    witness.write_text("retained bytes")
    selected = output / "evidence.json"
    document = {"schema_version": 1, "parent_sha256": pin,
                "manifests": {child.manifest_sha256: "../retained/" + child.path.name}}
    selected.write_text(json.dumps(document))
    binding = (selected, verification._digest(selected))
    checks = passing()
    receipt = run_checks(project, kind="library", release=str(manifest), native_evidence=selected, checks=checks)

    def recheck():
        return verify_receipt(receipt, project, kind="library", release=str(manifest), native_evidence=selected, checks=checks)

    current = recheck()["inputs"]
    assert current["native_evidence_map_sha256"] == binding[1]
    assert current["native_sources"][child.manifest_sha256]["manifest"] == child.manifest_sha256
    assert len(current["native_sources"][child.manifest_sha256]) > 1
    assert verification.default_checks("app", release=str(manifest), native_evidence=binding)[-1].argv[-1] == binding[1]
    verification._validate_release(str(manifest), "app", binding)
    witness.write_text("changed raw evidence")
    with pytest.raises(ReceiptError, match="stale"):
        recheck()
    selected.write_text(json.dumps(document, indent=2))
    with pytest.raises(ReceiptError, match="changed since capture"):
        verification._validate_release(str(manifest), "app", binding)
    selected.write_text(json.dumps({**document, "manifests": {"b" * 64: "bad.json"}}))
    with pytest.raises(ReceiptError, match="exactly the parent's remote attachments"):
        run_checks(project, kind="library", release=str(manifest), native_evidence=selected, checks=checks)


def test_composed_first_receipt_requires_retained_publisher_evidence(project, monkeypatch):
    from types import SimpleNamespace

    from teadata import first_ratings, release, verification

    pin = first_ratings.REVIEWED_MANIFEST
    asset = project / "entities.sqlite"
    asset.write_bytes(b"snapshot")
    manifest = project / "release.json"
    manifest.write_text(json.dumps({
        "artifacts": {"entities": {"filename": asset.name}},
        "catalog": {"native_sources": [{}]},
    }))
    ref = SimpleNamespace(manifest_sha256=pin)
    parent = SimpleNamespace(catalog=SimpleNamespace(native_sources=[ref]), verify_native_sources=lambda: {pin: {"asset": asset}})
    child, store = SimpleNamespace(manifest_sha256=pin), object()
    monkeypatch.setattr(release, "DataRelease", lambda *a, **k: parent)
    monkeypatch.setattr(verification, "_open_reviewed_native_evidence", lambda *a: (child, store))
    seen = []

    def evidence(received_release, received_store):
        seen.append((received_release, received_store))
        return ["publisher-record"]

    monkeypatch.setattr(first_ratings, "retained_first_evidence", evidence)
    captured = verification._input_identity(project, kind="library", paired_library=None, release=manifest.name)
    assert captured["native_evidence"][pin] == {"family": "FIRST", "records": ["publisher-record"]}
    assert seen == [(child, store)]

    def missing(*args):
        raise FileNotFoundError("archived FIRST roster")

    monkeypatch.setattr(first_ratings, "retained_first_evidence", missing)
    with pytest.raises(ReceiptError, match="archived FIRST roster"):
        verification._input_identity(project, kind="library", paired_library=None, release=manifest.name)


def test_composed_class_size_gate_requires_reviewed_pin_and_evidence(project, monkeypatch, capsys):
    from types import SimpleNamespace

    from teadata import release, tprs_class_size_native, verification

    pin = tprs_class_size_native.REVIEWED_CLASS_SIZE_MANIFEST
    asset = project / "entities.sqlite"
    asset.write_bytes(b"snapshot")
    manifest = project / "release.json"
    manifest.write_text(json.dumps({
        "artifacts": {"entities": {"filename": asset.name}}, "catalog": {"native_sources": [{}]},
    }))
    ref = SimpleNamespace(manifest_sha256=pin)
    parent = SimpleNamespace(build_id="parent", catalog=SimpleNamespace(
        native_sources=[ref], to_dict=lambda: {"schema_version": 2}),
        verify=lambda: None, verify_native_sources=lambda: {pin: {"asset": asset}})
    child, store = SimpleNamespace(manifest_sha256=pin), object()
    monkeypatch.setattr(release, "DataRelease", lambda *a, **k: parent)
    monkeypatch.setattr(verification, "_validate_release_provenance", lambda *args: 1)
    monkeypatch.setattr(verification, "_validate_publisher_cases", lambda *args: {})
    monkeypatch.setattr(verification, "_validate_tefa_cases", lambda *args: {})

    def open_child(selected_parent, selected_ref, label):
        assert (selected_parent, selected_ref, label) == (parent, ref, "native")
        return child, store

    monkeypatch.setattr(verification, "_open_reviewed_native_evidence", open_child)
    monkeypatch.setattr(tprs_class_size_native, "retained_class_size_evidence", lambda *args: ["workbook-record"])
    captured = verification._input_identity(project, kind="app", paired_library=None, release=manifest.name)
    assert captured["native_evidence"][pin] == {"family": "class size", "records": ["workbook-record"]}

    def qualify(selected_child, selected_store):
        assert (selected_child, selected_store) == (child, store)
        return {"status": "PASS_REVIEWED_NATIVE"}

    monkeypatch.setattr(tprs_class_size_native, "qualify_class_sizes", qualify)
    verification._validate_release(str(manifest), "app")
    assert "Attached class size qualification" in capsys.readouterr().out
    monkeypatch.setattr(tprs_class_size_native, "qualify_class_sizes", lambda *args: {"status": "HOLD"})
    with pytest.raises(ReceiptError, match="Attached class size source did not pass qualification"):
        verification._validate_release(str(manifest), "app")
    ref.manifest_sha256 = "f" * 64
    child.manifest_sha256 = ref.manifest_sha256
    child.catalog = SimpleNamespace(to_dict=lambda: {"schema_version": 4, "editions": {}, "artifacts": {}})
    with pytest.raises(ReceiptError, match="requires reviewed source evidence"):
        verification._validate_release(str(manifest), "app")


def test_pytest_environment_cannot_silently_select_a_smaller_suite(project, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k only_the_easy_test")
    monkeypatch.setenv("PYTEST_PLUGINS", "caller_injected_plugin")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    checks = [Check("full-policy", ("@python", "-c", "import os; assert not any(name.startswith('PYTEST_') for name in os.environ)"))]
    receipt = run_checks(project, kind="library", checks=checks)
    assert json.loads(receipt.read_text())["status"] == "passed"


def test_inherited_pytest_filter_cannot_hide_a_failing_required_test(project, monkeypatch):
    (project / "test_required.py").write_text(
        "def test_easy():\n    assert True\n\ndef test_hard():\n    assert False, 'required failure'\n"
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_easy")
    checks = [Check("pytest", ("@python", "-m", "pytest", "-q", "test_required.py"))]
    receipt = run_checks(project, kind="library", checks=checks)
    document = json.loads(receipt.read_text())
    assert document["status"] == "failed"
    assert document["checks"][0]["returncode"] == 1
    assert "1 failed, 1 passed" in (receipt.parent / document["checks"][0]["log"]).read_text()


def test_environment_probe_uses_the_same_python_import_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "unrelated"))
    captured = []
    def output(argv, **kwargs):
        if "-c" in argv:
            captured.append(set(kwargs["env"]))
            return b'{}'
        return b'tool version'
    monkeypatch.setattr(subprocess, "check_output", output)
    _environment_identity(sys.executable, "library", tmp_path)
    assert captured == [set(_test_environment())]
    assert "PYTHONPATH" not in captured[0]


def test_installed_library_schema_bytes_participate_in_environment_identity(tmp_path):
    package = tmp_path / "teadata"
    package.mkdir()
    (package / "__init__.py").write_text("")
    schemas = package / "schemas"
    schemas.mkdir()
    resource = schemas / "columns.json"
    resource.write_text('{"schema_version":1,"columns":["before"]}')
    before = _environment_identity(sys.executable, "app", tmp_path)
    resource.write_text('{"schema_version":1,"columns":["after"]}')
    after = _environment_identity(sys.executable, "app", tmp_path)
    assert before["teadata_source_sha256"] != after["teadata_source_sha256"]


def test_inherited_python_optimization_cannot_disable_required_helper_assertions(project, monkeypatch):
    (project / "required_helper.py").write_text("def check():\n    assert False, 'required invariant'\n")
    (project / "test_required.py").write_text("from required_helper import check\ndef test_required():\n    check()\n")
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    checks = [Check("pytest", ("@python", "-m", "pytest", "-q", "test_required.py"))]
    receipt = run_checks(project, kind="library", checks=checks)
    document = json.loads(receipt.read_text())
    assert document["status"] == "failed"
    assert document["checks"][0]["returncode"] == 1
    assert "required invariant" in (receipt.parent / document["checks"][0]["log"]).read_text()
    monkeypatch.setenv("PYTHONOPTIMIZE", "0")
    with pytest.raises(ReceiptError, match="passing"):
        verify_receipt(receipt, project, kind="library", checks=checks)


def test_runtime_startup_injection_is_removed_and_assertions_enabled(monkeypatch):
    monkeypatch.setenv("DEBUG", "1")
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONWARNINGS", "NODE_OPTIONS", "NODE_PATH"):
        monkeypatch.setenv(name, "caller startup control")
    environment = _test_environment()
    assert environment["PYTHONOPTIMIZE"] == "0"
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert environment["DEBUG"] == "0"
    assert not {"PYTHONPATH", "PYTHONHOME", "PYTHONWARNINGS", "NODE_OPTIONS", "NODE_PATH"} & environment.keys()


def test_push_hook_cannot_certify_uncommitted_fixes_instead_of_the_pushed_revision(project, monkeypatch):
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    scripts = project / "scripts"
    scripts.mkdir()
    checker = scripts / "check"
    checker.write_text("#!/bin/sh\nprintf 'checked committed source\\n'\n")
    checker.chmod(0o755)
    subprocess.run(["git", "-C", str(project), "add", "scripts/check"], check=True)
    subprocess.run(["git", "-C", str(project), "commit", "--quiet", "-m", "Add local checker"], check=True)
    hook = install_pre_push_hook(project, kind="app")
    (project / "uncommitted-fix.py").write_text("VALUE = 'not in pushed commit'\n")
    result = subprocess.run([str(hook)], cwd=project, capture_output=True, text=True)
    assert result.returncode == 1
    assert "committed revision" in result.stderr
    assert "checked committed source" not in result.stdout
    (project / "uncommitted-fix.py").unlink()
    result = subprocess.run([str(hook)], cwd=project, capture_output=True, text=True)
    assert result.returncode == 0
    assert "checked committed source" in result.stdout


def test_push_hook_binds_pushed_refs_and_preserves_exact_git_lfs_input(project, monkeypatch):
    scripts = project / "scripts"
    scripts.mkdir()
    checker = scripts / "check"
    checker.write_text("#!/bin/sh\nexit 0\n")
    checker.chmod(0o755)
    previous = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project).decode().strip()
    subprocess.run(["git", "-C", str(project), "add", "scripts/check"], check=True)
    subprocess.run(["git", "-C", str(project), "commit", "--quiet", "-m", "Add local checker"], check=True)
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project).decode().strip()
    binary = project / ".local" / "bin"
    binary.mkdir(parents=True)
    lfs = binary / "git-lfs"
    lfs.write_text('#!/bin/sh\ncat > "$TEADATA_TEST_LFS_INPUT"\n')
    lfs.chmod(0o755)
    import os
    monkeypatch.setenv("PATH", str(binary) + os.pathsep + os.environ["PATH"])
    captured = project / ".local" / "lfs-input"
    monkeypatch.setenv("TEADATA_TEST_LFS_INPUT", str(captured))
    hook = install_pre_push_hook(project, kind="library")
    refs = f"refs/heads/main {current} refs/heads/main {previous}\n"
    result = subprocess.run([str(hook), "origin", "example.invalid"], cwd=project, input=refs, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert captured.read_text() == refs
    captured.unlink()
    other = f"refs/heads/other {previous} refs/heads/other {'0' * 40}\n"
    result = subprocess.run([str(hook), "origin", "example.invalid"], cwd=project, input=other, capture_output=True, text=True)
    assert result.returncode == 1
    assert "HEAD only" in result.stderr
    assert not captured.exists()


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_push_hook_rejects_hidden_worktree_fixes_without_changing_index_flags(project, flag):
    scripts = project / "scripts"
    scripts.mkdir()
    checker = scripts / "check"
    checker.write_text("#!/bin/sh\nprintf 'checked source\\n'\n")
    checker.chmod(0o755)
    subprocess.run(["git", "add", "scripts/check"], cwd=project, check=True)
    subprocess.run(["git", "commit", "--quiet", "-m", "Add local checker"], cwd=project, check=True)
    subprocess.run(["git", "update-index", flag, "example.py"], cwd=project, check=True)
    (project / "example.py").write_text("VALUE = 'hidden fix not committed'\n")
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=project) == b""
    before = subprocess.check_output(["git", "ls-files", "-v"], cwd=project)
    hook = install_pre_push_hook(project, kind="app")
    result = subprocess.run([str(hook)], cwd=project, capture_output=True, text=True)
    assert result.returncode == 1
    assert "Hidden index flags" in result.stderr
    assert "checked source" not in result.stdout
    assert subprocess.check_output(["git", "ls-files", "-v"], cwd=project) == before


def test_reuse_latest_runs_only_when_the_complete_receipt_matches(project, monkeypatch, capsys):
    monkeypatch.setattr("teadata.verification.default_checks", lambda *args, **kwargs: passing())
    monkeypatch.setattr(sys, "argv", ["verification", "--kind", "library", "--root", str(project), "--reuse-latest"])
    main()
    assert "[example] running" in capsys.readouterr().out
    main()
    output = capsys.readouterr().out
    assert "Reused local checks" in output
    assert "[example] running" not in output
    (project / "example.py").write_text("VALUE = 2\n")
    main()
    assert "[example] running" in capsys.readouterr().out
    logs = sorted((project / ".local/checks").glob("*/00-example.log"))
    assert len(logs) == 2
    for log in logs:
        log.write_text("changed log\n")
    main()
    assert "[example] running" in capsys.readouterr().out


def test_reuse_latest_invalidates_a_changed_release_artifact(project, monkeypatch, capsys):
    monkeypatch.setattr("teadata.verification.default_checks", lambda *args, **kwargs: passing())
    manifest = project / ".local/retained/release.json"
    manifest.parent.mkdir(parents=True)
    artifact = manifest.with_name("data.bin")
    artifact.write_bytes(b"first revision")
    manifest.write_text(json.dumps({"artifacts": {"data": {"filename": artifact.name}}}))
    monkeypatch.setattr(sys, "argv",
        ["verification", "--kind", "library", "--root", str(project), "--reuse-latest", "--release", str(manifest)])
    main()
    capsys.readouterr()
    main()
    assert "Reused local checks" in capsys.readouterr().out
    artifact.write_bytes(b"other revision")
    main()
    output = capsys.readouterr().out
    assert "No matching verified receipt" in output and "[example] running" in output


def test_reuse_latest_rejects_internal_release_validator(project, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv",
                        ["verification", "--kind", "library", "--root", str(project), "--reuse-latest",
                         "--validate-release", "manifest.json"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2
    assert "Receipt modes run separately from internal release validation" in capsys.readouterr().err
