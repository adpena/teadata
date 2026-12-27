"""Plan or resume one bounded batch in the retained attendance journal."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from teadata import campus_attendance_audit as audit
from teadata.acquisition import AcquiredSource, AcquisitionClient, acquire_form
from teadata.attendance_chronic import _NO_CAMPUS_DATA
from teadata.dataset_metadata import DatasetMetadata, ResolvedDataset
from teadata.manifest import ContractError, canonical_json
from teadata.named_district_attendance import _BROKER
from teadata.provenance import ProvenanceStore
from teadata.scripts.acquire_tprs_campuses import (
    MIN_INTERVAL, RATE_LIMIT_COOLDOWN, _broker_deadline, _broker_lock, _download_reports, _save,
)

COHORTS = ("unattempted", "transport_hold", "benchmark_hold")
_PREFIX = "reference:tprs-campus-attendance:2026:"


@dataclass(frozen=True)
class _Target:
    path: Path
    previous: bytes | None
    backup: Path

    def check(self) -> None:
        if (self.path.read_bytes() if self.path.exists() else None) != self.previous:
            raise ContractError(f"Changed campus selection for {self.path.name}")
        if self.backup.exists() and self.backup.read_bytes() != self.previous:
            raise ContractError(f"Conflicting attendance backup for {self.path.name}")

    def record(self, campus: str, receipt: str | None, status: str, failure: str | None = None) -> None:
        self.check()
        if self.previous is not None:
            if status != "benchmarks_match":
                return
            self.backup.parent.mkdir(parents=True, exist_ok=True)
            if not self.backup.exists():
                self.backup.hardlink_to(self.path)
            self.check()
        _save(self.path, {"campus": campus, "edition": "2026", "roster_sha256": audit._ROSTER,
                          "status": status, "receipt": receipt, "failure": failure}, replace=self.previous is not None)


def _targets(evidence: audit._Evidence, journal: Path, pin: str, selected: dict[str, str | None],
             cohort: str, limit: int) -> tuple[dict[str, _Target], list[str]]:
    targets: dict[str, _Target] = {}
    blocked: list[str] = []
    evidence.reference("S")
    if cohort == "unattempted":
        candidates = sorted(evidence.roster - selected.keys())
    elif cohort == "transport_hold":
        # A transport outcome without a receipt requires no report parse.
        candidates = sorted(selected, key=lambda cid: (selected[cid] is not None, cid))
    else:
        candidates = sorted(cid for cid, receipt in selected.items() if receipt is not None)
    for campus in candidates:
        if campus in selected and audit._inspect(evidence, campus, selected[campus])["status"] != cohort:
            continue
        # Missing or masked direct values cannot establish agreement on a new download.
        if evidence.reference(campus[:6]).issue is not None:
            blocked.append(campus)
            continue
        path = journal / "outcomes" / f"2026-{campus}.json"
        previous = path.read_bytes() if campus in selected else None
        target = _Target(path, previous, journal / "superseded" / pin / path.name)
        target.check()
        targets[campus] = target
        if len(targets) == limit:
            break
    return targets, blocked


def _retained(evidence: audit._Evidence, targets: dict[str, _Target],
              selected: dict[str, str | None]) -> dict[str, dict[str, str]]:
    # One metadata scan for the entire batch. Replay raw bytes only for unselected candidates.
    candidates: dict[str, dict[str, str]] = {cid: {} for cid in targets}
    for path in (evidence.campuses.root / "records").iterdir():
        if path.suffix != ".json":
            continue
        record = evidence.campuses.read_record(path.stem)
        dataset = record["dataset"]
        if not dataset.startswith(_PREFIX):
            continue
        campus = dataset.removeprefix(_PREFIX)
        if campus in targets and path.stem != selected.get(campus):
            candidates[campus][path.stem] = audit._inspect(evidence, campus, path.stem)["status"]
    return candidates


def _request(client: AcquisitionClient, campus: str) -> AcquiredSource:
    source = ResolvedDataset(_PREFIX + campus, "reference", 2026, 2026, "", DatasetMetadata(
        title=f"TPRS campus {campus} attendance", version="2026", publisher="Texas Education Agency",
        source_url=_BROKER, notes=f"Campus roster SHA-256 {audit._ROSTER}"))
    return acquire_form(client, _BROKER, source, filename=f"2026-{campus}.html",
                        method="GET", fields=tuple(audit._controls(campus, "C").items()))


def resume_campus_attendance(store: ProvenanceStore, *, intake: Path, intake_sha256: str, journal: Path,
                             cohort: str, limit: int, expected_plan: str | None = None) -> dict[str, Any]:
    """An unpinned call only plans. Under the shared broker lock rederive the entire requested batch."""
    if cohort not in COHORTS or type(limit) is not int or not 1 <= limit <= 50:
        raise ContractError("Choose an eligible attendance cohort and one to 50 requests")
    evidence = audit._evidence(store, intake, intake_sha256, journal)
    campus_store = evidence.campuses
    outcomes = journal / "outcomes"
    with _broker_lock(campus_store) if expected_plan is not None else nullcontext() as pace:
        pin, selected = audit._journal(outcomes, evidence.roster)
        targets, blocked = _targets(evidence, journal, pin, selected, cohort, limit)
        retained = _retained(evidence, targets, selected)
        recover: dict[str, str] = {}
        review: list[str] = []
        for campus, receipts in retained.items():
            # Retain failed attempts for audit, without trapping later retries on the same failed download.
            # An interrupted first response is already an attempt, even if it was a hold.
            eligible = [rid for rid, status in receipts.items()
                        if campus not in selected or status == "benchmarks_match"]
            if len(eligible) > 1:
                raise ContractError(f"Conflicting retained attendance receipts for {campus}")
            if eligible:
                recover[campus] = eligible[0]
            elif any(status in {"publisher_notice", "layout_hold"} for status in receipts.values()):
                review.append(campus)
        pending = sorted(targets.keys() - recover.keys() - set(review))
        plan = {"schema_version": 1, "journal_sha256": pin, "roster_sha256": audit._ROSTER,
                "intake_sha256": intake_sha256, "cohort": cohort, "limit": limit, "retained": retained,
                "recover": recover, "request": pending, "review": review, "unusable_reference": blocked}
        digest = sha256(canonical_json(plan).encode()).hexdigest()
        if audit._journal(outcomes, evidence.roster)[0] != pin:
            raise ContractError("Campus selection changed during planning")
        result: dict[str, Any] = {"plan": plan, "plan_sha256": digest}
        if pace is None:
            return result
        if digest != expected_plan:
            raise ContractError("Stale attendance plan. Review a fresh offline plan before resuming.")
        if review:
            raise ContractError("Review retained campus notices or layout failures before resuming")
        deadline = _broker_deadline(pace)
        for campus, receipt in recover.items():
            targets[campus].record(campus, receipt, retained[campus][receipt])

        # An unattempted target can still be retried after a transient transport failure in this batch.
        attempts: Counter[str] = Counter()

        def request(client: AcquisitionClient, campus: str) -> AcquiredSource:
            attempts[campus] += 1
            return _request(client, campus)

        def select(campus: str, receipt: str) -> str:
            report = audit._inspect(evidence, campus, receipt)
            status = report["status"]
            targets[campus].record(campus, receipt, status)
            if (campus not in selected and attempts[campus] == 1
                    and status == "publisher_notice" and report.get("notice") == _NO_CAMPUS_DATA):
                return status
            if status != "benchmarks_match":
                raise ContractError(f"Campus {campus} requires review ({status})")
            return status

        holds: dict[str, str] = {}
        batch = _download_reports(campus_store, pace, pending, holds, request=request, select=select,
                                  limit=limit - len(recover), interval=MIN_INTERVAL, jobs=1,
                                  not_before=deadline, fallback_wait=RATE_LIMIT_COOLDOWN)
        for campus, attempt in batch["attempts"].items():
            if attempt["attempts"] and "receipt" not in attempt:
                targets[campus].record(campus, None, "transport_hold", attempt["status"])
        result.update(batch=batch, holds=holds, journal_sha256=audit._journal(outcomes, evidence.roster)[0])
        return result
