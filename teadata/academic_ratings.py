"""Offline publisher checks for the final 2026 academic accountability workbook.

Only run on a producer's retained evidence. Reading an entity never opens Excel.
"""

from __future__ import annotations

from contextlib import closing
from importlib.resources import files
import json
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from teadata.provenance import ProvenanceStore


def reference_2026() -> dict[str, Any]:
    return json.loads(files("teadata").joinpath("reference_cases/publisher_2026.json").read_text())


def select_workbook(entry: Mapping[str, Any], edition: Mapping[str, Any]) -> dict[str, Any] | None:
    """Select by content, including when a publisher reuses a download URL."""
    original = edition["accountability"]
    final = edition["final_accountability"]
    digest = entry.get("artifact", {}).get("sha256")
    metadata = entry.get("metadata", {})
    if digest in (original["sha256"], final["sha256"]) and metadata.get("field_year", 2026) != 2026:
        raise ValueError("2026 accountability field year differs")

    def required_reference(name: str, receipt: str) -> Mapping[str, Any]:
        refs = [r for r in metadata.get("references", ()) if r["reference_id"] == name]
        if (len(refs) != 1 or refs[0].get("status", "available") != "available"
                or refs[0].get("provenance_ids") != [receipt]):
            raise ValueError(f"Accountability evidence missing or inconsistent for {name}")
        return refs[0]

    if digest == original["sha256"]:
        for name, receipt in original["references"].items():
            required_reference(name, receipt)
        return {**original, "status": "preliminary"}
    if digest != final["sha256"]:
        years = (entry.get("requested_year"), entry.get("resolved_year"), metadata.get("version"),
                 metadata.get("field_year"), (metadata.get("period") or {}).get("year"))
        if any(str(y) == "2026" for y in years):
            raise ValueError("Unreviewed 2026 accountability workbook")
        return None

    if (metadata.get("field_year") != 2026 or metadata.get("download_url") != original["url"]
            or metadata.get("source_url") != final["publication_url"]):
        raise ValueError("Final accountability field year or download URL differs")
    for name, url, sha in (("publication", final["publication_url"], final["publication_sha256"]),
                           ("publisher_workbook", original["url"], digest),
                           ("campus_enrollment_type", final["type_url"], final["type_sha256"])):
        ref = required_reference(name, final["references"][name])
        if ref.get("url") != url or ref.get("reviewed_sha256") != sha:
            raise ValueError(f"Final accountability evidence differs for {name}")
    return {**original, **final, "status": "final"}


_IDENTITY = ("District Number", "District", "Campus Number", "Campus", "Region", "County")
_MINIMUM = "Not Rated: Minimum Size rules"


def _join_summaries(
    previous: Iterable[tuple[Any, ...]], annual: Iterable[tuple[Any, ...]], history: Iterable[tuple[Any, ...]],
    expected: Mapping[str, Any], witnesses: Mapping[int, tuple[str, str]],
    enrollment: Mapping[int, tuple[str, str, str]] | None = None,
) -> dict[str, int]:
    """Stream the three pinned sheets in publisher order. Row numbers are part of each citation."""
    before, current, multi = iter(previous), iter(annual), iter(history)
    headers = [tuple(" ".join(str(v).split()) for v in next(rows, ())) for rows in (before, current, multi)]
    keys, after, historical = headers
    if (keys != after or len(keys) != len(set(keys)) or keys[:6] != _IDENTITY
            or keys[13:15] != ("Overall Rating", "Overall Score")
            or historical[:8] != (*_IDENTITY, "2026 Overall Rating", "2026 Overall Score")):
        raise ValueError("Accountability worksheet headers differ")
    changes: dict[str, dict[str, list[Any]]] = {}
    entities: set[str] = set()
    pending = dict(witnesses)
    types = dict(enrollment or {})
    if types and (keys[9] != "Charter" or keys[44:45] != ("Campus Enrollment Type",)):
        raise ValueError("Campus enrollment type headers differ")
    minimum = unrated = districts = 0
    for line, (old, new, other) in enumerate(zip(before, current, multi, strict=True), start=2):
        district, campus = new[0], new[2]
        key = district if campus is None else campus
        if (not isinstance(district, str) or not isinstance(key, str)
                or not key.isascii() or not key.isdigit() or len(district) != 6
                or len(key) != (6 if campus is None else 9) or not key.startswith(district)
                or key in entities or old[:6] != new[:6] or other[:6] != new[:6]):
            raise ValueError(f"Accountability identity mismatch or duplicate at row {line}")
        entities.add(key)
        districts += campus is None
        letter, score = new[13:15]
        reason, scaled = other[6:8]
        if (letter != ("Not Rated" if reason == _MINIMUM else reason)
                or score != scaled or type(score) is not type(scaled)
                or (letter == "Not Rated" and score != ".")
                or (letter != "Not Rated" and (letter not in ("A", "B", "C", "D", "F") or type(score) is not int))):
            raise ValueError(f"Accountability overall rating or score differs for {key}")
        minimum += reason == _MINIMUM
        unrated += letter == "Not Rated"
        if line in pending and pending.pop(line) != (key, reason):
            raise ValueError(f"Accountability publisher witness differs at row {line}")
        if line in types and types.pop(line) != (key, new[44], new[9]):
            raise ValueError(f"Campus enrollment type or charter flag differs for {key}")
        delta = {name: [left, right] for name, left, right in zip(keys, old, new, strict=True)
                 if type(left) is not type(right) or left != right}
        if delta:
            changes[key] = delta
    if any(key[:6] not in entities for key in entities):
        raise ValueError("Accountability roster lacks a parent district")
    if pending or types or changes != expected:
        raise ValueError("Missing publisher witnesses or unexpected accountability changes")
    return {"districts": districts, "campuses": len(entities) - districts, "not_rated": unrated,
            "minimum_size": minimum, "changed_fields": sum(map(len, changes.values()))}


def qualify_final_ratings(store: ProvenanceStore) -> dict[str, Any]:
    """Check both acquisitions and all 2026 rows before admitting the final scalar cases."""
    from openpyxl import load_workbook

    edition = reference_2026()
    original, final = edition["accountability"], edition["final_accountability"]
    receipts = [*original["references"].values(), *final["references"].values()]
    records = store.verify_record_closure(receipts)
    for source in (original, final):
        book = records[source["references"]["publisher_workbook"]]
        if book["artifact"]["sha256"] != source["sha256"] or book["requested_url"] != original["url"]:
            raise ValueError("Accountability workbook acquisition differs")
    for name, prefix in (("publication", "publication"), ("campus_enrollment_type", "type")):
        record = records[final["references"][name]]
        if (record["artifact"]["sha256"] != final[prefix + "_sha256"]
                or record["requested_url"] != final[prefix + "_url"]):
            raise ValueError(f"Final accountability reference differs for {name}")
    evidence = [edition["reporting_campus"], *final["rating_cases"]]
    checks = {item["row"]: (item["entity"]["number"], item["raw_token"]) for item in evidence}
    enrollment = {item["row"]: (item["entity"]["number"], item["raw_token"], item["charter"])
                  for item in final["enrollment_cases"]}
    # The closure has already checked the content of the addressable objects.
    objects = store.root / "objects"
    with (
        (objects / original["sha256"]).open("rb") as left, (objects / final["sha256"]).open("rb") as right,
        closing(load_workbook(left, read_only=True, data_only=True)) as previous,
        closing(load_workbook(right, read_only=True, data_only=True)) as current,
    ):
        stats = _join_summaries(previous["2026 State Summary"].values, current["2026 State Summary"].values,
                                current[original["sheet"]].values, final["annual_changes"], checks, enrollment)
    if (stats["districts"], stats["campuses"], stats["minimum_size"], stats["not_rated"]) != (1202, 9105, 90, 577):
        raise ValueError("Final accountability population or reporting statuses differ")
    return {**stats, "preliminary_sha256": original["sha256"], "final_sha256": final["sha256"],
            "receipts": receipts}
