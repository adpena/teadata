"""Independently reconstruct the campus ethnicity witnesses from the pinned control release."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from importlib.resources import files
import json
from pathlib import Path

from teadata.manifest import ContractError
from teadata.native_campus_ethnicity import ETHNICITY_FIELDS, _fingerprint
from teadata.native_historical_enrollment import _MASK, _report
from teadata.provenance import ProvenanceStore
from teadata.release import DataRelease


def check_controls(release: DataRelease, store: ProvenanceStore) -> None:
    reference = json.loads(files("teadata").joinpath("reference_cases/campus_ethnicity.json").read_bytes())
    if release.manifest_sha256 != reference["control_manifest_sha256"]:
        raise ContractError("Use the exact campus enrollment control release.")
    for year in range(2013, 2019):
        name = f"campus-enrollment-{year}-ethnicity.csv"
        rows = _report(store.verify_artifact(reference["inputs"][name]["sha256"]), year, "campus", "ethnicity")
        dataset = "peims_campus_october_enrollment" if year <= 2014 else "peims_student_programs_and_special_populations"
        series = release.series(dataset, "total_enrollment_count", scope="campus", years=(year,))
        totals = []
        roster = []
        children = defaultdict(list)
        with closing(series.iter_batches()) as batches:
            for batch in batches:
                for number, total in zip(batch["campus_number"].to_pylist(),
                                         batch["total_enrollment_count"].to_pylist(), strict=True):
                    roster.append(number)
                    children[number[:6]].append(rows[number])
                    if rows[number].cells.keys() == ETHNICITY_FIELDS.keys() and rows[number].total is not None:
                        totals.append((number, total))
        districts = release.series("district_peims_historical_ethnicity", *ETHNICITY_FIELDS.values(),
                                   scope="district", years=(year,))
        source, = districts.provenance()["sources"]
        primary, = (r for r in source["provenance"]["source"]["references"] if r["reference_id"] == "input_1")
        if primary["reviewed_sha256"] != reference["district_report_sha256"][str(year)]:
            raise ContractError(f"District report identity differs for {year}.")
        groups = []
        with closing(districts.iter_batches()) as batches:
            for batch in batches:
                for row in batch.to_pylist():
                    district = row["district_number"]
                    campuses = children.get(district)
                    if campuses:
                        for label, field in ETHNICITY_FIELDS.items():
                            if all(label in c.cells and c.cells[label][0] != _MASK for c in campuses):
                                groups.append((district, label, row[field]))
        controls = {"campuses": len(roster), "roster_sha256": _fingerprint(roster),
                    "campus_totals": len(totals), "campus_totals_sha256": _fingerprint(totals),
                    "district_groups": len(groups), "district_groups_sha256": _fingerprint(groups)}
        if controls != reference["controls"][str(year)]:
            raise ContractError(f"Independent PEIMS controls differ for {year}.")
        print(year, len(roster), len(totals), len(groups))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("provenance", type=Path)
    args = parser.parse_args()
    pins = json.loads(files("teadata").joinpath("reference_cases/campus_ethnicity.json").read_bytes())
    control = DataRelease("https://github.com/adpena/teadata/releases/download/v0.0.215/release.json",
                          expected_sha256=pins["control_manifest_sha256"], offline=True, cache_dir=args.cache)
    check_controls(control, ProvenanceStore(args.provenance))
