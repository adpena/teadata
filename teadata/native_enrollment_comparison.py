"""Materialize and qualify the reviewed enrollment and funding comparison sources."""

import argparse
from importlib.resources import files
import json
from pathlib import Path

from .manifest import canonical_json, file_identity
from .native_area_ada import replay_area_ada
from .native_economic_status import replay_economic_status
from .native_geography_enrollment import (
    _inputs,
    prepare_projection_bundle,
    qualify_projection_bundle,
)
from .provenance import ProvenanceStore
from .release import DataRelease


def _registry() -> dict:
    return json.loads(files("teadata").joinpath("reference_cases/enrollment_comparison.json").read_bytes())["inputs"]


def prepare_enrollment_comparison(inputs: Path, output: Path) -> Path:
    registry = _registry()
    paths = _inputs(inputs, registry)
    return prepare_projection_bundle(paths, output, registry,
        (*replay_economic_status(paths), *replay_area_ada(paths)), publisher_replay=True)


def qualify_enrollment_comparison(release: DataRelease, store: ProvenanceStore) -> dict:
    registry = _registry()
    paths = {name: store.verify_artifact(source["sha256"]) for name, source in registry.items()}
    return qualify_projection_bundle(release, store, registry,
        (*replay_economic_status(paths), *replay_area_ada(paths)), publisher_replay=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(canonical_json(file_identity(prepare_enrollment_comparison(args.inputs.resolve(), args.output.resolve()))))


if __name__ == "__main__":
    main()
