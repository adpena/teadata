"""Compare PEIMS October enrollment for an entire campus roster in one offline pass."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from enum import IntFlag, StrEnum
import json
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .dataset_metadata import EditionKey
from .identifiers import canonical_source_identifier
from .manifest import ContractError, canonical_json
from .export_provenance import ExportProvenance
from .values import ValuePolicy

if TYPE_CHECKING:
    from .release import DataRelease

DATASET = "peims_student_programs_and_special_populations"
TOTAL = "total_enrollment_count"
STATUS = "peims_status_" + TOTAL
RAW = "peims_raw_" + TOTAL
RECORD = "peims_source_record"


class Hold(IntFlag):
    CLEAR = 0
    ABSENT_START = 1
    ABSENT_END = 2
    SUPPRESSED_START = 4
    SUPPRESSED_END = 8
    ZERO_START = 16
    ROSTER_GAP = 32
    CAMPUS_LABEL_CHANGED = 64
    DISTRICT_LABEL_CHANGED = 128
    COUNTY_CHANGED = 256
    OTHER_END_TOTAL = 512
    INCOMPLETE_IDENTITY = 1024
    NO_TAPR_CONTROL = 2048
    NO_REVIEW = 4096
    DIRECTORY = 8192
    GRADES = 16384

    def reasons(self) -> str:
        return ", ".join(
            flag.name.lower().replace("_", " ") for flag in Hold if flag & self
        )


@dataclass(frozen=True, slots=True)
class Cell:
    value: int | None
    token: str | None
    status: str
    record: int | None

    def __post_init__(self) -> None:
        if self.status == "absent" and self.value is self.record is self.token is None:
            return
        if type(self.record) is int and self.record > 0 and isinstance(self.token, str):
            if (
                self.status == "suppressed"
                and self.value is None
                and self.token.strip()
                and not self.token.isdecimal()
            ):
                return
            if (
                self.status == "observed"
                and type(self.value) is int
                and re.fullmatch(r"[0-9]+", self.token)
                and int(self.token) == self.value
            ):
                return
        raise ContractError("Inconsistent PEIMS count, status or source record")


ABSENT = Cell(None, None, "absent", None)


def change(start: int, end: int) -> Decimal:
    """One decimal percentage, ties to even. Never round the operands."""
    if type(start) is not int or type(end) is not int or start <= 0 or end < 0:
        raise ValueError("Two observed counts and a positive baseline are required")
    with localcontext() as context:
        context.prec = 50  # exact integer inputs are signed 64-bit counts
        return (Decimal((end - start) * 100) / start).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_EVEN
        )


@dataclass(frozen=True, slots=True)
class Comparison:
    start: Cell
    end: Cell
    identity: Hold

    def _holds(self, other_end: int | None) -> Hold:
        hold = self.identity
        a, b = self.start, self.end
        if a.status == "absent":
            hold |= Hold.ABSENT_START
        elif a.status == "suppressed":
            hold |= Hold.SUPPRESSED_START
        elif a.value == 0:
            hold |= Hold.ZERO_START
        if b.status == "absent":
            hold |= Hold.ABSENT_END
        elif b.status == "suppressed":
            hold |= Hold.SUPPRESSED_END
        if other_end is None:
            hold |= Hold.NO_TAPR_CONTROL
        elif type(other_end) is not int or other_end < 0:
            raise ContractError("Invalid independent enrollment control")
        elif b.status == "observed" and b.value != other_end:
            hold |= Hold.OTHER_END_TOTAL
        return hold


@dataclass(frozen=True, slots=True)
class Window:
    first: int
    last: int

    def __post_init__(self) -> None:
        if not (
            type(self.first) is type(self.last) is int
            and 1900 < self.first < self.last < 2200
        ):
            raise ContractError("Expected two increasing four-digit school year ends")

    @classmethod
    def profile(cls, release: DataRelease) -> Window:
        def year(dataset: str) -> int:
            p = release.catalog.metadata(dataset).period
            if (
                p.kind != "school_year"
                or p.end_year is None
                or p.start_year != p.end_year - 1
            ):
                raise ContractError("Invalid historical profile periods")
            return p.end_year

        return cls(
            year("campus_tapr_historical_enrollment"),
            year("campus_tapr_student_staff_profile"),
        )

    @property
    def label(self) -> str:
        return f"{self.first - 1}–{self.first % 100:02d} to {self.last - 1}–{self.last % 100:02d} October enrollment change (%)"


class Grades(StrEnum):
    SAME = "same"
    CHANGED = "changed"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class Review:
    """External continuity evidence and independent TAPR control for exactly one window."""

    manifest: str
    build: str
    window: Window
    campus: str
    tapr_end: int | None
    directory_clear: bool
    grades: Grades
    evidence_sha256: str
    grade_note: str = ""

    def __post_init__(self) -> None:
        if (
            type(self.directory_clear) is not bool
            or not isinstance(self.grades, Grades)
            or not isinstance(self.grade_note, str)
            or (self.grades is Grades.CHANGED) != bool(self.grade_note.strip())
            or not isinstance(self.evidence_sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", self.evidence_sha256)
        ):
            raise ContractError(
                "Expected directory and grade decisions with a review digest"
            )


@dataclass(frozen=True, slots=True)
class Result:
    campus: str
    counts: Comparison
    review: Review | None
    hold: Hold
    percent: Decimal | None


def _number(number: str | int) -> str:
    if type(number) not in (int, str):
        raise ValueError("A public campus number is required")
    key = canonical_source_identifier(number, width=9)
    if not key:
        raise ValueError("A public campus number is required")
    return key[1:]


@dataclass(frozen=True, slots=True)
class Projection:
    """An offline lookup shared across primary, nearby campus and export rows."""

    manifest: str
    build: str
    window: Window
    entries: Mapping[str, Comparison]
    _lineage: str

    @property
    def lineage(self) -> dict[str, Any]:
        return json.loads(self._lineage)

    def lookup(self, number: str | int) -> Comparison:
        return self.entries.get(_number(number), _MISSING)

    def evaluate(self, number: str | int, review: Review | None = None) -> Result:
        """Retain original counts and holds even when a percentage cannot be shown."""
        campus = _number(number)
        pair = self.entries.get(campus, _MISSING)
        if review is None:
            return Result(campus, pair, None, pair._holds(None) | Hold.NO_REVIEW, None)
        if not isinstance(review, Review):
            raise ContractError("Expected a validated campus enrollment Review")
        self.require(review.manifest, review.build, review.window)
        if campus != review.campus:
            raise ContractError("Review belongs to a different campus")
        hold = pair._holds(review.tapr_end)
        if not review.directory_clear:
            hold |= Hold.DIRECTORY
        if review.grades is Grades.UNRESOLVED:
            hold |= Hold.GRADES
        first, last = pair.start.value, pair.end.value
        value = None if hold or first is None or last is None else change(first, last)
        return Result(campus, pair, review, hold, value)

    def require(self, manifest: str, build: str, window: Window) -> None:
        if (self.manifest, self.build, self.window) != (manifest, build, window):
            raise ContractError("Different parent release, build or comparison period")


_MISSING = Comparison(ABSENT, ABSENT, Hold.CLEAR)


def _identity(
    release: DataRelease, selector: dict[str, Any], window: Window
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Compare each year to the first seen exact values. Do not merge by name."""
    import pyarrow as pa
    import pyarrow.compute as arrow_compute

    pc: Any = arrow_compute

    tables = []
    provenance = []
    for item in selector["sources"]:
        year = item["school_year"]
        key = EditionKey.from_dict(item["provenance"]["edition"])
        if key.scope != "campus" or key.dataset != DATASET or key.edition != str(year):
            raise ContractError("Incorrect PEIMS roster scope")
        view = release.table(key).select(
            "campus_name", "district_name", "district_number", "county_number"
        )
        table = view.to_arrow()
        if (
            not len(table)
            or table["school_year"].null_count
            or not pc.all(pc.equal(table["school_year"], f"{year - 1}-{year}")).as_py()
        ):
            raise ContractError("Wrong roster period")
        provenance.append({"year": year, "source": view.provenance().to_dict()})
        tables.append(table)
    if [s["year"] for s in provenance] != list(range(window.first, window.last + 1)):
        raise ContractError("Expected one campus roster per selected school year")
    full = pa.concat_tables(tables)
    ids = full["campus_number"]
    if (
        ids.null_count
        or full["district_number"].null_count
        or not pc.all(pc.match_substring_regex(ids, r"^[0-9]{9}$")).as_py()
        or pc.any(pc.equal(full["district_number"], "000000")).as_py()
        or not pc.all(
            pc.equal(pc.utf8_slice_codeunits(ids, 0, 6), full["district_number"])
        ).as_py()
    ):
        raise ContractError("Invalid campus or operator ID")
    cols = ("campus_name", "district_name", "county_number")
    grouped = full.group_by("campus_number", use_threads=False).aggregate(
        [("school_year", "count"), ("school_year", "count_distinct")]
        + [(c, fn) for c in cols for fn in ("count_distinct", "count")]
    )
    size = grouped["school_year_count"]
    if not pc.all(pc.equal(size, grouped["school_year_count_distinct"])).as_py():
        raise ContractError("Duplicate annual campus record")
    flags = pc.if_else(pc.equal(size, len(tables)), 0, int(Hold.ROSTER_GAP))
    missing = pc.not_equal(size, grouped["campus_name_count"])
    for key_name, flag in zip(
        cols,
        (Hold.CAMPUS_LABEL_CHANGED, Hold.DISTRICT_LABEL_CHANGED, Hold.COUNTY_CHANGED),
        strict=True,
    ):
        missing = pc.or_(missing, pc.not_equal(size, grouped[key_name + "_count"]))
        flags = pc.bit_wise_or(
            flags,
            pc.if_else(
                pc.greater(grouped[key_name + "_count_distinct"], 1), int(flag), 0
            ),
        )
    flags = pc.bit_wise_or(flags, pc.if_else(missing, int(Hold.INCOMPLETE_IDENTITY), 0))
    for col in cols:
        if pc.any(pc.equal(pc.utf8_trim_whitespace(full[col]), "")).as_py():
            raise ContractError("Blank campus identity field")
    return dict(
        zip(grouped["campus_number"].to_pylist(), flags.to_pylist(), strict=True)
    ), provenance


def _verify_counts(paired: Any, prefix: str, policy: ValuePolicy) -> None:
    """Reapply the exact edition's source rules, including its suppression tokens."""
    from .peims_leaves import _count_columns

    present = paired.filter(paired[prefix + "present"])
    try:
        values, statuses = _count_columns(present[prefix + RAW], policy)
    except ValueError as exc:
        raise ContractError("Invalid PEIMS count token") from exc
    if not values.equals(present[prefix + TOTAL]) or not statuses.equals(
        present[prefix + STATUS]
    ):
        raise ContractError("PEIMS raw tokens differ from count or status")


def project(release: DataRelease, window: Window | None = None) -> Projection:
    """Run once offline per parent and window, independent of the number of profiles."""
    if window is None:
        window = Window.profile(release)
    years = range(window.first, window.last + 1)
    series = release.series(DATASET, TOTAL, scope="campus", years=years)
    pair = series.pair_years(from_year=window.first, to_year=window.last)
    paired = pair.to_arrow()
    enrollment = pair.provenance()
    for side in ("from", "to"):
        policy = enrollment["endpoints"][side]["provenance"]["source"]["policy"]
        _verify_counts(paired, side + "_", ValuePolicy.from_dict(policy))
    flags, source = _identity(release, series.provenance(), window)
    columns = ["campus_number"]
    for pre in ("from_", "to_"):
        columns.extend(pre + x for x in ("present", TOTAL, RAW, STATUS, RECORD))
    entries = {}
    for batch in paired.select(columns).to_batches(max_chunksize=512):
        for row in zip(*(c.to_pylist() for c in batch.columns), strict=True):
            number = row[0]
            if number in entries or number not in flags:
                raise ContractError("Invalid or repeated campus comparison")

            def endpoint(start: int) -> Cell:
                present, value, token, status, record = row[start : start + 5]
                if present is False and value is token is status is record is None:
                    return ABSENT
                if present is not True or status not in ("observed", "suppressed"):
                    raise ContractError("Invalid PEIMS endpoint")
                return Cell(value, token, status, record)

            a, b = endpoint(1), endpoint(6)
            reason = (
                Hold(flags[number])
                if a is not ABSENT and b is not ABSENT
                else Hold.CLEAR
            )
            entries[number] = Comparison(a, b, reason)
    expected = {
        "manifest_sha256": release.manifest_sha256,
        "build_id": release.build_id,
    }
    records = [value["provenance"] for value in enrollment["endpoints"].values()]
    records.extend(value["source"] for value in source)
    for record in records:
        ExportProvenance.from_dict(record)
        if record["selector"]["entity_release"] != expected:
            raise ContractError("Different campus enrollment parent")
    return Projection(
        release.manifest_sha256,
        release.build_id,
        window,
        MappingProxyType(entries),
        canonical_json({"enrollment": enrollment, "identity": source}),
    )
