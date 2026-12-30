"""Prepare reviewed retained attendance inputs for normal native-source composition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from teadata.tapr_attendance import ARCHIVE_EDITION_BY_YEAR, CHRONIC_ARCHIVE_EDITION_BY_YEAR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("sof", "statewide-sof-final", "chronic", "tapr", "district-rate",
                                           "current-tprs", "campus-distinction", "audit-campus-tprs",
                                           "resume-campus-tprs"))
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--dictionary-origin", type=Path)
    sof = parser.add_mutually_exclusive_group()
    sof.add_argument("--sof-latest-year", type=int, help="Latest retained SOF recipient workbook by school year ending. May be on hold.")
    sof.add_argument("--sof-revision", help="Select an exact reviewed SOF workbook revision.")
    parser.add_argument("--intake", type=Path)
    parser.add_argument("--intake-sha256")
    parser.add_argument("--witness-store", type=Path)
    parser.add_argument("--journal", type=Path, help="Retained campus attendance journal")
    parser.add_argument("--check-local-cells", action="store_true",
                        help="Check campus values, disclosures and coordinates against both printed school years")
    parser.add_argument("--tapr-input-root", type=Path,
                        help="Compare retained 2024–25 campus rates using the directory containing 2026-C-DROP_ATT.csv")
    parser.add_argument("--cohort", help="Choose unattempted (default), transport_hold or benchmark_hold")
    parser.add_argument("--limit", type=int, help="Campus work budget, 1 to 50 (default 1)")
    parser.add_argument("--acquire", action="store_true", help="Resume one planned batch after access is restored")
    parser.add_argument("--expected-plan-sha256", help="Require this exact offline plan when acquiring")
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument("--expand-tapr-coverage", action="store_true",
                          help="Select the six additional reviewed TAPR edition and geography combinations.")
    coverage.add_argument("--tapr-archive-year", type=int, choices=tuple(ARCHIVE_EDITION_BY_YEAR),
                          help="Select a reviewed attendance measurement school year from a TAPR download.")
    coverage.add_argument("--tapr-chronic-year", type=int, choices=tuple(CHRONIC_ARCHIVE_EDITION_BY_YEAR),
                          help="Select a reviewed chronic absence measurement school year from a TAPR download.")
    args = parser.parse_args(argv)
    if (args.expand_tapr_coverage or args.tapr_archive_year is not None
            or args.tapr_chronic_year is not None) and args.family != "tapr":
        parser.error("TAPR coverage options apply only to TAPR")
    if args.check_local_cells:
        if args.family != "audit-campus-tprs":
            parser.error("--check-local-cells applies only to audit-campus-tprs")
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output file for the campus audit")
    if args.tapr_input_root is not None:
        if args.family != "audit-campus-tprs":
            parser.error("--tapr-input-root applies only to audit-campus-tprs")
        if args.output.resolve().is_relative_to(args.tapr_input_root.resolve()):
            parser.error("Keep the audit outside the TAPR input directory")
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output file for the campus audit")
    if args.sof_latest_year is not None and args.family != "sof":
        parser.error("--sof-latest-year applies only to SOF")
    if args.sof_revision is not None and args.family != "sof":
        parser.error("--sof-revision applies only to SOF")
    from teadata.provenance import ProvenanceStore

    store = ProvenanceStore(args.store)
    if args.family in {"audit-campus-tprs", "resume-campus-tprs"}:
        if args.journal is None:
            parser.error("Campus attendance requires --journal")
        if any(args.output.resolve().is_relative_to(path.resolve()) for path in (args.journal, args.store)):
            parser.error("Keep campus results outside the source journal and direct store")
    elif args.journal is not None:
        parser.error("--journal applies only to campus TPRS attendance")
    if args.family == "resume-campus-tprs":
        if args.acquire != (args.expected_plan_sha256 is not None):
            parser.error("Use --acquire and --expected-plan-sha256 together, or omit both for an offline plan")
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output file for each attendance plan or run")
    elif args.acquire or any(v is not None for v in (args.cohort, args.limit, args.expected_plan_sha256)):
        parser.error("Campus recovery options apply only to resume-campus-tprs")
    if args.family == "tapr":
        if args.witness_store is None or any(value is not None for value in (
            args.dictionary, args.dictionary_origin, args.intake, args.intake_sha256,
        )):
            parser.error("TAPR requires --store, --witness-store and a separate output")
        from teadata.native_tapr_attendance import materialize_tapr_attendance

        result = materialize_tapr_attendance(store, witness_store=ProvenanceStore(args.witness_store),
                                             output=args.output, expand_coverage=args.expand_tapr_coverage,
                                             archive_year=args.tapr_archive_year, chronic_year=args.tapr_chronic_year)
    elif args.witness_store is not None:
        parser.error("--witness-store applies only to TAPR")
    elif args.family == "statewide-sof-final":
        if any(value is not None for value in (args.dictionary, args.dictionary_origin, args.intake, args.intake_sha256)):
            parser.error("Archived Final statewide SOF uses the retained store and a separate output")
        from teadata.native_statewide_refined_ada import prepare_statewide_final_ada

        result = {"prepared": str(prepare_statewide_final_ada(store, args.output))}
    elif args.family == "sof":
        if args.dictionary is None or args.dictionary_origin is None or args.intake is not None or args.intake_sha256 is not None:
            parser.error("SOF requires --dictionary, --dictionary-origin and a separate output")
        from teadata.sof_attendance import SOFAttendanceRevision, materialize_sof_attendance

        try:
            if args.sof_latest_year is not None:
                revision = SOFAttendanceRevision.latest(args.sof_latest_year)
            elif args.sof_revision is not None:
                revision = SOFAttendanceRevision(args.sof_revision)
            else:
                revision = SOFAttendanceRevision.NOVEMBER_2026
        except ValueError as error:
            if args.sof_latest_year is not None:
                parser.error(str(error))
            parser.error(f"Choose a reviewed SOF revision: {', '.join(SOFAttendanceRevision)}")

        result = materialize_sof_attendance(store, dictionary=args.dictionary, dictionary_origin=args.dictionary_origin,
                                           output=args.output, revision=revision)
    else:
        if args.intake is None or args.intake_sha256 is None or args.dictionary is not None or args.dictionary_origin is not None:
            parser.error("This attendance family requires --intake and --intake-sha256")
        if args.family == "audit-campus-tprs":
            from teadata.campus_attendance_audit import audit_campus_attendance
            from teadata.scripts.acquire_tprs_campuses import _save

            audit = audit_campus_attendance(store, intake=args.intake, intake_sha256=args.intake_sha256,
                                            journal=args.journal, tapr_input_root=args.tapr_input_root,
                                            check_local_cells=args.check_local_cells)
            result = {"audit_sha256": _save(args.output, audit), "summary": audit["summary"]}
        elif args.family == "resume-campus-tprs":
            from teadata.scripts.acquire_tprs_campuses import _save
            from teadata.scripts.resume_campus_attendance import resume_campus_attendance

            run = resume_campus_attendance(store, intake=args.intake, intake_sha256=args.intake_sha256,
                                           journal=args.journal, cohort="unattempted" if args.cohort is None else args.cohort,
                                           limit=1 if args.limit is None else args.limit,
                                           expected_plan=args.expected_plan_sha256)
            batch = run.get("batch", {})
            result = {"output_sha256": _save(args.output, run), "plan_sha256": run["plan_sha256"],
                      "planned": len(run["plan"]["request"]), "recoverable": len(run["plan"]["recover"]),
                      "review": run["plan"]["review"], "unusable_reference": len(run["plan"]["unusable_reference"]),
                      "requested": batch.get("requested", 0), "stop": batch.get("stop")}
            print(json.dumps(result, sort_keys=True))
            return 1 if result["stop"] else 0
        elif args.family == "current-tprs":
            from teadata.current_tprs_attendance import materialize_current_attendance

            result = materialize_current_attendance(store, intake=args.intake, intake_sha256=args.intake_sha256,
                                                    output=args.output)
        elif args.family == "district-rate":
            from teadata.named_district_attendance import materialize_named_district_rates

            manifest = materialize_named_district_rates(store, args.intake, args.intake_sha256, args.output)
            result = {"prepared": str(manifest)}
        elif args.family == "campus-distinction":
            from teadata.native_distinction_attendance import prepare_distinction_attendance

            result = prepare_distinction_attendance(store, intake=args.intake, intake_sha256=args.intake_sha256,
                                                   output=args.output)
        else:
            from teadata.attendance_chronic import materialize_attendance_chronic

            result = materialize_attendance_chronic(store, intake=args.intake, intake_sha256=args.intake_sha256,
                                                    output=args.output)
    print(json.dumps(result, sort_keys=True))
    return 1 if args.family == "sof" and result.get("status") == "HOLD_SOF_RECONCILIATION" else 0


if __name__ == "__main__":
    raise SystemExit(main())
