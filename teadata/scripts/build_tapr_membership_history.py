"""Materialize a historical TAPR membership child from retained offline inputs."""

import argparse
from pathlib import Path

from teadata.manifest import canonical_json, file_identity
from teadata.native_tapr_membership_history import materialize_tapr_membership_history
from teadata.provenance import ProvenanceStore
from teadata.release import DataRelease


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--source-store", type=Path, action="append", required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    source = DataRelease(args.source_manifest, expected_sha256=args.source_sha256, offline=True, cache_dir=args.cache_dir)
    result = materialize_tapr_membership_history(source, sources=[ProvenanceStore(path) for path in args.source_store],
                                                 output=args.output)
    print(canonical_json({"path": str(result), **file_identity(result)}))


if __name__ == "__main__":
    main()
