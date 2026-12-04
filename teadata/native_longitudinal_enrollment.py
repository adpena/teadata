"""Build and verify the publisher-bound longitudinal enrollment source family."""

import argparse
from importlib.resources import files
import json
from pathlib import Path

from .manifest import canonical_json, file_identity
from .native_district_type import replay_district_type
from .native_geography_enrollment import _inputs, prepare_projection_bundle, qualify_projection_bundle
from .native_historical_demographics import historical_demographics
from .provenance import ProvenanceStore
from .release import DataRelease


def _registry():
    return json.loads(files("teadata").joinpath("reference_cases/longitudinal_enrollment.json").read_bytes())


def _projections(paths, registry):
    return (*historical_demographics(paths), *replay_district_type(paths, registry["district_type_data_sheets"]))


def prepare_longitudinal_enrollment(inputs: Path, output: Path) -> Path:
    registry = _registry()
    paths = _inputs(inputs, registry["inputs"])
    return prepare_projection_bundle(paths, output, registry["inputs"], _projections(paths, registry), publisher_replay=True)


def qualify_longitudinal_enrollment(release: DataRelease, store: ProvenanceStore) -> dict:
    registry = _registry()
    paths = {name: store.verify_artifact(source["sha256"]) for name, source in registry["inputs"].items()}
    return qualify_projection_bundle(release, store, registry["inputs"], _projections(paths, registry), publisher_replay=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(canonical_json(file_identity(prepare_longitudinal_enrollment(args.inputs.resolve(), args.output.resolve()))))


if __name__ == "__main__":
    main()
