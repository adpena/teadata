"""Materialize a historical TAPR membership child from retained offline inputs."""

import argparse
from pathlib import Path

from teadata.manifest import canonical_json, file_identity
from teadata.native_early_tapr_membership import EARLY_MEMBERSHIP_PARENT, REVIEWED_MANIFEST, materialize_early_tapr_membership
from teadata.native_tapr_membership_history import (
    materialize_campus_tapr_membership_2025,
    materialize_campus_tapr_membership_history,
    materialize_tapr_membership_history,
)
from teadata.provenance import ProvenanceStore
from teadata.release import DataRelease


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-sha256")
    campus = parser.add_mutually_exclusive_group()
    campus.add_argument("--campus-2025", action="store_true", help="Build the 2024–25 campus edition from retained publisher sources.")
    campus.add_argument("--campus-history", action="store_true", help="Build the 2014–15 through 2023–24 campus editions.")
    parser.add_argument("--source-store", type=Path, action="append", required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    stores = [ProvenanceStore(path) for path in args.source_store]
    if args.campus_2025 or args.campus_history:
        if args.source_manifest is not None or args.source_sha256 is not None or args.cache_dir is not None:
            parser.error("Use --source-store for the campus bulk downloads and named publisher reports.")
        build = materialize_campus_tapr_membership_2025 if args.campus_2025 else materialize_campus_tapr_membership_history
        result = build(sources=stores, output=args.output)
        print(canonical_json({"path": str(result), **file_identity(result)}))
        return
    if args.source_manifest is None or args.source_sha256 is None:
        parser.error("Pass the retained source manifest and --source-sha256.")
    source = DataRelease(args.source_manifest, expected_sha256=args.source_sha256, offline=True, cache_dir=args.cache_dir)
    if source.manifest_sha256 in (EARLY_MEMBERSHIP_PARENT, REVIEWED_MANIFEST):
        if len(stores) != 1:
            parser.error("Pass the original early TAPR projection's retained provenance store.")
        result = materialize_early_tapr_membership(source, stores[0], args.output)
    else:
        result = materialize_tapr_membership_history(source, sources=stores, output=args.output)
    print(canonical_json({"path": str(result), **file_identity(result)}))


if __name__ == "__main__":
    main()
