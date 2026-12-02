"""Replay TEA's statewide October enrollment tables against the retained report."""

from __future__ import annotations

import re
from pathlib import Path
from shutil import which
from subprocess import check_output
from typing import TYPE_CHECKING, Any

from .manifest import ContractError

if TYPE_CHECKING:
    from .provenance import ProvenanceStore
    from .release import DataRelease


DATASET = "tea_statewide_public_school_enrollment"
MANIFEST = "a6d4a151aca58602dcec3b333ac7d8f940cbe091e78e2844478a1f7698926473"
REPORT_SHA = "e9e6dbb4b0f3ba278e5ade56ea962462faf363394b195843105757ec62ac9983"
RECEIPT = "6fd0e29f1b7e83d8d38bbd140400ed0bf40195ba080daf1a9162e480a8330700"
# Field, printed table, PDF page, first measurement school year ending.
TABLES = (
    ("public_school_enrollment_count", 2, 18, 1988),
    ("state_authorized_charter_enrollment_count", 25, 70, 1997),
    ("district_authorized_charter_campus_enrollment_count", 30, 80, 2003),
)


def _count_column(page: str, number: int, first: int) -> dict[int, str]:
    sections = re.split(rf"^Table {number}$", page, flags=re.M)
    if len(sections) != 2:
        raise ContractError(f"Expected one heading for statewide enrollment table {number}")
    block = re.split(r"^Table [0-9]+$", sections[1], maxsplit=1, flags=re.M)[0]
    heading = "Year Number Annual change (%)" if number == 2 else "Year Number"
    found_header = False
    counts = {}
    for line in block.splitlines():
        if line == heading:
            found_header = True
            continue
        # Table 30 wraps its title onto a final line containing only the end year.
        if not found_header and re.fullmatch(r"\d{4}-\d\d", line):
            continue
        if not re.match(r"^\d{4}-\d\d(?:\s|$)", line):
            continue
        cells = line.split()
        if not found_header or len(cells) != (3 if number == 2 else 4):
            raise ContractError(f"Changed header or row width in statewide enrollment table {number}")
        start, end = cells[0].split("-")
        year = int(start) + 1
        if end != f"{year % 100:02d}" or year in counts or not re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})*", cells[1]):
            raise ContractError(f"Invalid or duplicate count row in statewide enrollment table {number}")
        counts[year] = cells[1]
    if sorted(counts) != list(range(first, 2027)):
        raise ContractError(f"Incomplete measurement years in statewide enrollment table {number}")
    return counts


def _pdf_page(tool: str, path: Path, page: int) -> str:
    return check_output([tool, "-raw", "-enc", "UTF-8", "-f", str(page), "-l", str(page), str(path), "-"],
                        encoding="utf-8", timeout=30)


def qualify_state_enrollment(release: DataRelease, processing_store: ProvenanceStore, publisher_store: ProvenanceStore) -> dict[str, Any]:
    """Check every source token, count, status, table locator and observation year."""
    if not release.offline or release.manifest_sha256 != MANIFEST:
        raise ContractError("Select the reviewed offline statewide enrollment manifest")
    tool = which("pdftotext")
    if tool is None:
        raise ContractError("Statewide enrollment qualification requires Poppler pdftotext")
    release.verify()
    report = publisher_store.verify_artifact(REPORT_SHA)
    refs = [release.catalog.artifact_ref(key) for key in release.catalog.to_dict()["artifacts"]]
    records = processing_store.verify_record_closure([ref.processing_id for ref in refs])
    receipt = publisher_store.verify_record_closure([RECEIPT])[RECEIPT]
    if records.get(RECEIPT) != receipt or receipt.get("method") != "download" or receipt["artifact"]["sha256"] != REPORT_SHA:
        raise ContractError("Missing reviewed statewide enrollment report acquisition")
    by_year = {int(ref.edition.edition): ref for ref in refs}
    if len(refs) != 39 or set(by_year) != set(range(1988, 2027)):
        raise ContractError("Expected one statewide enrollment leaf per school year")
    coverage = {}
    for field, table, page, first in TABLES:
        expected = _count_column(_pdf_page(tool, report, page), table, first)
        years = tuple(sorted(expected))
        if release.observation_years(DATASET, field, scope="state") != {field: years}:
            raise ContractError(f"Statewide enrollment years differ for {field}")
        series = release.series(DATASET, field, scope="state", years=years)
        rows = series.to_arrow().to_pylist()
        if [row["measurement_school_year"] for row in rows] != list(years):
            raise ContractError(f"Duplicate or missing observations for {field}")
        for row in rows:
            year = row["measurement_school_year"]
            ref = by_year[year]
            meta = release.catalog.metadata(DATASET, edition=ref.edition)
            locator = {"table": table, "pdf_page": page, "printed_school_year": f"{year-1}-{year%100:02d}",
                       "column": "Number"}
            token = expected[year]
            if (ref.edition.scope != "state" or ref.edition.table != "state" or ref.contract["inputs"] != [REPORT_SHA]
                    or records[ref.processing_id]["parameters"]["recipe"]["source_cells"][field] != locator
                    or meta.metrics[field].unit != "count"
                    or "excludes state-administered school districts" not in (meta.notes or "")
                    or (row[field], row[field + "_raw"], row[field + "_status"])
                    != (int(token.replace(",", "")), token, "observed")):
                raise ContractError(f"Statewide enrollment source or population differs for {field} in {year}")
        coverage[field] = len(years)
    return {"status": "PASS_REVIEWED_NATIVE", "dataset": DATASET, "scope": "state", "counts": coverage,
            "publisher_sha256": REPORT_SHA, "downloaded_at": receipt["downloaded_at"]}
