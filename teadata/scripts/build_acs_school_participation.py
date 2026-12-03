"""Compile the reviewed offline Texas ACS school participation source."""

import argparse
from pathlib import Path

from teadata.manifest import canonical_json, file_identity
from teadata.native_acs_school_participation import materialize_acs_participation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publisher_inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = materialize_acs_participation(args.publisher_inputs, args.output)
    print(canonical_json({"path": str(result), **file_identity(result)}))


if __name__ == "__main__":
    main()
