"""Domain entities (District, Campus) and collection helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property, singledispatchmethod
from typing import TYPE_CHECKING, Any, Literal, Optional, Tuple, cast
import sys
import uuid

from .geometry import (
    GeoField,
    SHAPELY,
    ShapelyPoint,
    euclidean,
    point_in_polygon,
    polygon_area,
)
from .grades import coerce_grade_spans, spans_to_bounds
from .identifiers import EntityIdentityError, campus_lookup_key, canonical_entity_identifier

if TYPE_CHECKING:
    from .dataset_metadata import NativeSourceRef
    from .manifest import _SQLMetadataOrigin
    from .persistence.sqlalchemy_store import LazyMetaDict
    from .source_series import ObservationSeries
    from .source_views import DatasetFields, TPRSFields

__all__ = [
    "District",
    "Campus",
    "EntityMap",
    "EntityList",
    "ReadOnlyEntityView",
    "is_charter",
    "is_private",
]


def _intern_key(k: Any) -> Any:
    """Intern string keys to reduce memory overhead in large entity maps."""
    return sys.intern(k) if isinstance(k, str) else k


def _check_identity_assignment(entity: District | Campus, name: str, value: Any) -> None:
    try:
        repo = object.__getattribute__(entity, "_repo")
        current = object.__getattribute__(entity, name)
    except AttributeError:
        return
    if repo is not None and current != value:
        raise EntityIdentityError(f"Cannot change registered {type(entity).__name__}.{name} for {entity.id}")


def validate_non_empty_str(name: str):
    """Decorator factory: enforce non-empty string attribute on __post_init__."""

    def deco(cls):
        orig_post = getattr(cls, "__post_init__", None)

        def post(self):
            if not getattr(self, name) or not isinstance(getattr(self, name), str):
                raise ValueError(f"{cls.__name__}.{name} must be a non-empty string")
            if orig_post:
                orig_post(self)

        cls.__post_init__ = post
        return cls

    return deco


def is_charter(obj: Any) -> bool:
    flag = getattr(obj, "is_charter", None)
    if flag is None and hasattr(obj, "meta"):
        try:
            return bool(obj.meta.get("is_charter"))
        except Exception:  # pragma: no cover - defensive
            return False
    return bool(flag)


def is_private(obj: Any) -> bool:
    flag = getattr(obj, "is_private", None)
    if flag is None and hasattr(obj, "meta"):
        try:
            return bool(obj.meta.get("is_private"))
        except Exception:  # pragma: no cover - defensive
            return False
    return bool(flag)


_is_charter = is_charter
_is_private = is_private


class _SQLMetadataOwner:
    # An unset slot keeps ordinary release entities' pickle and dataclass state.
    __slots__ = ("_sql_metadata_origin",)
    _sql_metadata_origin: _SQLMetadataOrigin

    def _source_owner(self):
        from .engine import DataEngine
        from .manifest import ContractError

        repo = object.__getattribute__(self, "_repo")
        if not isinstance(self, (District, Campus)) or not isinstance(repo, DataEngine):
            raise ContractError(
                "Dataset access requires an entity registered in a release-bound DataEngine. "
                "Use DataEngine.from_snapshot() or engine.bind_release(release); "
                "for standalone or SQL entities, use release.for_entity(entity, edition=...)."
            )
        return repo

    def available_datasets(self) -> tuple[str, ...]:
        """List attached source names for this scope without opening source data."""
        return self._source_owner()._entity_datasets(self)

    def dataset(self, name: str) -> DatasetFields:
        """Select a lazy source namespace explicitly, bypassing metadata name collisions."""
        return self._source_owner()._entity_dataset(self, name)

    def _metadata_names(self, *, require_complete: bool = False) -> tuple[str, ...]:
        meta = object.__getattribute__(self, "meta")
        if not isinstance(meta, Mapping):
            return ()
        keys: Iterable[object]
        lazy = cast("LazyMetaDict", meta)
        if getattr(type(meta), "_supports_lazy_keys", False) is True and not lazy._loaded:
            reader = lazy._strict_read_keys or lazy._read_keys
            if reader is None and not require_complete:
                # Completion can show sparse known names without fetching values.
                # These names cannot establish absence for namespace collisions.
                known = set(lazy._payload)
                known.difference_update(lazy._removed or ())
                known.update(lazy._overrides or ())
                keys = known
            else:
                keys = lazy.iter_keys(require_lazy=True)
        else:
            keys = meta.keys()
        return tuple(key for key in keys if isinstance(key, str))

    def _attribute_value(self, name: str):
        # Python completion/copy protocols probe dunders such as __dict__.
        # Missing protocol hooks are never measurement or metadata requests.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if namespace := self._dataset_attribute(name):
            return namespace
        meta = object.__getattribute__(self, "meta")
        if isinstance(meta, Mapping):
            # Keep default mappings' __missing__ out of attribute resolution.
            if name in meta:
                return meta[name]
            names = self._metadata_names()
            matches = [key for key in names if key.casefold() == name.casefold()]
            if len(matches) == 1:
                return meta[matches[0]]
            if matches:
                raise AttributeError(f"Ambiguous metadata attribute {name!r}. "
                                     f"Use entity.meta[key] with exact spelling: {sorted(matches)!r}.")
        else:
            names = ()
        from .source_views import _unknown_source_name

        error = _unknown_source_name(name, (*names, *self._directory_names(include_meta=False)),
                                     f"{type(self).__name__} attribute", "dir(entity) and entity.meta")
        raise AttributeError(*error.args)

    def _directory_names(self, *, include_meta: bool = True) -> list[str]:
        names = set(object.__dir__(self))
        if include_meta:
            names.update(self._metadata_names())
        scope = "district" if isinstance(self, District) else "campus"
        if not (isinstance(self, Campus) and self.is_private):
            names.update(key.dataset for source in self._attached_sources() for key in source.editions
                         if key.scope == scope)
        return sorted(names)

    def _attached_sources(self) -> tuple[NativeSourceRef, ...]:
        try:
            repo = object.__getattribute__(self, "_repo")
        except AttributeError:
            return ()
        release = getattr(repo, "_source_release", None)
        if release is not None:
            return release.native_sources
        return getattr(getattr(repo, "catalog", None), "native_sources", ())

    def _check_namespace_collision(self, name: str) -> None:
        from .manifest import ContractError

        collision = next((key for key in self._metadata_names(require_complete=True)
                          if key.casefold() == name.casefold()), None)
        if collision is not None:
            raise ContractError(f"Metadata key {collision!r} conflicts with the source namespace. "
                                f"Use entity.meta[{collision!r}] for the metadata value "
                                f"or entity.dataset({name!r}) for source data.")

    def _dataset_attribute(self, name: str) -> DatasetFields | None:
        if name.startswith("_"):
            return None
        # Only attached descriptor names are inspected; no unrelated field payloads.
        if not any(key.dataset.casefold() == name.casefold()
                   for source in self._attached_sources() for key in source.editions):
            return None
        self._check_namespace_collision(name)
        return self.dataset(name)

    @property
    def tprs(self) -> TPRSFields:
        """Access qualified TPRS fields through the owning engine's pinned release."""
        self._check_namespace_collision("tprs")
        repo = self._source_owner()
        return repo._entity_tprs(self)


@validate_non_empty_str("name")
@dataclass(slots=True)
class District(_SQLMetadataOwner):
    id: uuid.UUID
    name: str
    enrollment: Optional[int] = None
    district_number: str = ""
    aea: Optional[bool] = None
    aea_raw: Optional[str] = None
    rating: Optional[str] = None

    _district_number_canon: str = field(init=False, repr=False, compare=False)

    boundary: Any = field(default=None, repr=False)
    _polygon: Any = field(init=False, repr=False, default=None)
    _prepared: Any = field(default=None, init=False, repr=False, compare=False)

    polygon = GeoField("polygon")

    meta: MutableMapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    _repo: Any = field(default=None, repr=False, compare=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "district_number":
            try:
                value = canonical_entity_identifier(value, width=6) or ""
            except (TypeError, ValueError, OverflowError) as error:
                raise EntityIdentityError("Invalid district number") from error
            _check_identity_assignment(self, name, value)
            object.__setattr__(self, name, value)
            object.__setattr__(self, "_district_number_canon", value[1:])
            return
        if name in {"id", "_district_number_canon"}:
            _check_identity_assignment(self, name, value)
        object.__setattr__(self, name, value)

    def __post_init__(self):
        self.name = self.name.upper()
        if self.boundary is not None:
            self.polygon = self.boundary

    def __contains__(self, campus: "Campus") -> bool:
        if self.polygon is None or campus.point is None:
            return False
        if SHAPELY:
            return self.polygon.contains(campus.point)
        return point_in_polygon(campus.point, list(self.polygon))

    def __and__(self, other: "District") -> float:
        if self.polygon is None or other.polygon is None:
            return 0.0
        if SHAPELY:
            return self.polygon.intersection(other.polygon).area
        return (
            polygon_area(list(self.polygon)) if self.polygon == other.polygon else 0.0
        )

    def __or__(self, other: "District") -> float:
        if self.polygon is None or other.polygon is None:
            return 0.0
        if SHAPELY:
            return self.polygon.union(other.polygon).area
        if self.polygon == other.polygon:
            return polygon_area(list(self.polygon))
        return polygon_area(list(self.polygon)) + polygon_area(list(other.polygon))

    def __matmul__(self, campus: "Campus") -> float:
        if self.polygon is None or campus.point is None:
            return float("inf")
        if SHAPELY:
            return self.polygon.distance(campus.point)
        if campus in self:
            return 0.0
        verts = list(self.polygon)
        return min(euclidean(campus.point, v) for v in verts)

    def __format__(self, spec: str) -> str:
        if spec == "brief":
            enrollment = f"{self.enrollment:,}" if self.enrollment is not None else "unknown"
            return f"{self.name} (enr={enrollment}, rating={self.rating or '-'})"
        return f"District<{self.name}>"

    __match_args__ = ("name", "enrollment")

    @property
    def district_number_canon(self) -> str:
        return self.district_number[1:]

    @property
    def total_transfers_out(self) -> int | None:
        """Read the latest published outbound total for this residency district."""
        from .manifest import ContractError
        from .transfer_sources import publisher_total_query

        predicate, parameters = publisher_total_query("out")
        view = self.dataset("district_transfer_reports").select("student_transfer_count")
        rows = view.query(predicate, params=parameters, record=True).to_arrow()
        if rows.num_rows != 1:
            problem = "No" if rows.num_rows == 0 else "Multiple"
            raise ContractError(f"{problem} published outbound transfer total for district {self.district_number_canon}. "
                                "Check the selected edition's reporting roster or use district_transfer_totals for provenance.")
        return rows["student_transfer_count"][0].as_py()

    def transfer_totals(self, *, years: Sequence[int | str],
                        direction: Literal["out", "in"] = "out") -> ObservationSeries:
        """Plan this district's published transfer totals for explicit years."""
        from .transfer_sources import publisher_total_query

        predicate, parameters = publisher_total_query(direction)
        return (self.dataset("district_transfer_reports").series("student_transfer_count", years=years)
                .query(predicate, params=parameters, record=True))

    @cached_property
    def area(self) -> float:
        if self.polygon is None:
            return 0.0
        if SHAPELY:
            return self.polygon.area
        return polygon_area(list(self.polygon))

    @property
    def campuses(self) -> "EntityList":
        repo = getattr(self, "_repo", None)
        if repo is None:
            return EntityList()
        ids = repo._campuses_by_district.get(self.id, [])
        return EntityList([repo._campuses[cid] for cid in ids])

    if SHAPELY:
        from shapely.prepared import prep as _shapely_prep

        shapely_prep = staticmethod(_shapely_prep)

    @property
    def prepared(self):
        if not SHAPELY or self.polygon is None:
            return None
        if self._prepared is not None:
            return self._prepared
        try:
            self._prepared = self.shapely_prep(self.polygon)
        except Exception:  # pragma: no cover - shapely failure path
            self._prepared = None
        return self._prepared

    def __getattr__(self, name: str):
        if name == "_sql_metadata_origin":
            raise AttributeError(name)
        return self._attribute_value(name)

    def __dir__(self):
        return self._directory_names()

    def to_dict(
        self, *, include_meta: bool = True, include_geometry: bool = False
    ) -> dict:
        out: dict[str, object] = {
            sys.intern("id"): str(self.id),
            sys.intern("name"): self.name,
            sys.intern("enrollment"): self.enrollment,
            sys.intern("district_number"): self.district_number,
            sys.intern("aea"): self.aea,
            sys.intern("aea_raw"): self.aea_raw,
            sys.intern("rating"): self.rating,
        }
        if include_meta and isinstance(self.meta, Mapping):
            for k, v in self.meta.items():
                ik = _intern_key(k)
                if ik not in out:
                    out[ik] = v

        if include_geometry:
            poly = getattr(self, "polygon", None)
            try:
                if poly is not None:
                    b = poly.bounds if hasattr(poly, "bounds") else None
                    out["geometry_bounds"] = tuple(b) if b else None
                    if hasattr(poly, "wkt"):
                        out["geometry_wkt"] = poly.wkt
            except Exception:  # pragma: no cover - defensive
                out["geometry_bounds"] = None
        return out


@validate_non_empty_str("name")
@dataclass(slots=True)
class Campus(_SQLMetadataOwner):
    id: uuid.UUID
    district_id: uuid.UUID | None
    name: str
    charter_type: str
    is_charter: bool
    is_private: bool = False
    is_magnet: Optional[str] = None
    enrollment: Optional[int] = None
    rating: Optional[str] = None

    aea: Optional[bool] = None
    aea_raw: Optional[str] = None
    grade_range: Optional[str] = None
    school_type: Optional[str] = None
    school_status_date: Optional[date] = None
    update_date: Optional[date] = None

    grade_range_code_spans: tuple[tuple[Optional[int], Optional[int]], ...] = field(
        init=False, repr=False, default=(), compare=False
    )
    grade_range_low_code: Optional[int] = field(
        init=False, repr=False, default=None, compare=False
    )
    grade_range_high_code: Optional[int] = field(
        init=False, repr=False, default=None, compare=False
    )

    district_number: Optional[str] = None
    campus_number: Optional[str] = None
    source_namespace: str | None = None
    source_id: str | None = None

    _district_number_canon: Optional[str] = field(init=False, repr=False, compare=False)
    _campus_number_canon: Optional[str] = field(init=False, repr=False, compare=False)

    _repo: Any = field(default=None, repr=False, compare=False)

    location: Any = field(default=None, repr=False)
    _point: Any = field(init=False, repr=False, default=None)

    point = GeoField("point")

    meta: MutableMapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"id", "campus_number", "source_namespace", "source_id", "is_private", "district_id", "district_number", "_campus_number_canon", "_district_number_canon"}:
            _check_identity_assignment(self, name, value)
        if name == "grade_range":
            object.__setattr__(self, name, value)
            spans = tuple(coerce_grade_spans(value))
            object.__setattr__(self, "grade_range_code_spans", spans)
            low, high = spans_to_bounds(spans)
            object.__setattr__(self, "grade_range_low_code", low)
            object.__setattr__(self, "grade_range_high_code", high)
            return
        object.__setattr__(self, name, value)
        if name in {"_point", "location", "school_type", "is_charter"}:
            try:
                repo = object.__getattribute__(self, "_repo")
            except AttributeError:
                return
            registry = getattr(repo, "_campuses", None)
            if registry is not None and registry.get(self.id) is self:
                repo._clear_spatial_indexes()

    def __post_init__(self):
        self.name = self.name.upper()
        self.is_charter = bool(self.is_charter)
        self.is_private = bool(self.is_private)
        if self.is_private:
            # Reject private public-affiliation fields before normalizing any
            # optional values, including an explicitly provided blank.
            self.lookup_key
            district_number = campus_number = None
        else:
            if self.source_namespace is not None or self.source_id is not None:
                raise ValueError("Public campuses use their real TEA campus number")
            try:
                campus_number = canonical_entity_identifier(self.campus_number, width=9)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Public campus identity requires a real TEA campus number") from error
            try:
                district_number = canonical_entity_identifier(self.district_number, width=6)
            except (TypeError, ValueError, OverflowError) as error:
                raise EntityIdentityError("Invalid district number") from error
        # Derive both stored spellings from each admitted value. Do not parse
        # the raw object's display representation after validating its identity.
        self.district_number = district_number
        self._district_number_canon = district_number[1:] if district_number is not None else None
        self.campus_number = campus_number
        self._campus_number_canon = campus_number[1:] if campus_number is not None else None

        if self.location is not None:
            self.point = self.location

        spans = tuple(coerce_grade_spans(self.grade_range))
        object.__setattr__(self, "grade_range_code_spans", spans)
        low, high = spans_to_bounds(spans)
        object.__setattr__(self, "grade_range_low_code", low)
        object.__setattr__(self, "grade_range_high_code", high)

    def __getattr__(self, name: str):
        if name == "_sql_metadata_origin":
            raise AttributeError(name)
        if name in {"lookup_key", "source_namespace", "source_id", "campus_number", "district_id", "district_number", "district_name"}:
            raise AttributeError(f"Missing explicit campus identity field: {name}")
        return self._attribute_value(name)

    def __dir__(self):
        return self._directory_names()

    def to_dict(
        self, *, include_meta: bool = True, include_geometry: bool = False
    ) -> dict:
        lookup_key = self.lookup_key
        out = {
            sys.intern("id"): str(self.id),
            sys.intern("district_id"): str(self.district_id) if self.district_id is not None else None,
            sys.intern("district_name"): self.district_name,
            sys.intern("lookup_key"): lookup_key,
            sys.intern("source_namespace"): object.__getattribute__(self, "source_namespace"),
            sys.intern("source_id"): object.__getattribute__(self, "source_id"),
            sys.intern("name"): self.name,
            sys.intern("charter_type"): self.charter_type,
            sys.intern("is_charter"): bool(self.is_charter),
            sys.intern("is_private"): bool(self.is_private),
            sys.intern("is_magnet"): self.is_magnet,
            sys.intern("enrollment"): self.enrollment,
            sys.intern("rating"): self.rating,
            sys.intern("aea"): self.aea,
            sys.intern("aea_raw"): self.aea_raw,
            sys.intern("grade_range"): self.grade_range,
            sys.intern("school_type"): self.school_type,
            sys.intern("school_status_date"): self.school_status_date,
            sys.intern("update_date"): self.update_date,
            sys.intern("district_number"): self.district_number,
            sys.intern("campus_number"): self.campus_number,
        }
        if include_meta and isinstance(self.meta, Mapping):
            for k, v in self.meta.items():
                ik = _intern_key(k)
                if ik not in out:
                    out[ik] = v

        percent_change: Optional[float]
        try:
            percent_change = self.enrollment_percent_change()
            if percent_change is not None:
                percent_change = round(float(percent_change) * 100.0, 1)
        except ValueError:
            percent_change = None
        except Exception:  # pragma: no cover - defensive
            percent_change = None

        derived_attrs = {
            "percent_enrollment_change": (
                percent_change if percent_change is not None else "N/A"
            ),
            "num_charter_transfer_destinations": self.num_charter_transfer_destinations,
            "num_charter_transfer_destinations_masked": self.num_charter_transfer_destinations_masked,
            "total_unmasked_charter_transfers_out": self.total_unmasked_charter_transfers_out,
        }
        for key, value in derived_attrs.items():
            if key not in out:
                out[key] = value

        if include_geometry:
            pt = getattr(self, "point", None)
            try:
                if pt is not None:
                    out["geometry_point"] = (float(pt.x), float(pt.y))
            except Exception:  # pragma: no cover - defensive
                out["geometry_point"] = None
        return out

    def to_flat_dict(self) -> dict:
        return self.to_dict(include_meta=True, include_geometry=True)

    def __lt__(self, other: "Campus") -> bool:
        return (self.enrollment or 0) > (other.enrollment or 0)

    def __sub__(self, other: "Campus | Tuple[float, float]") -> float:
        return self.distance_to(other)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        attrs = [f"name={self.name!r}", f"district_number={self.district_number!r}"]
        return f"Campus({', '.join(attrs)})"

    def __hash__(self):
        return hash(self.id)

    @property
    def coords(self) -> tuple[float, float] | None:
        if self.point is None:
            return None
        try:
            return (self.point.x, self.point.y)
        except Exception:  # pragma: no cover - shapely fallback
            return None

    @property
    def district_name(self) -> str | None:
        from .attributes import campus_district_name

        return campus_district_name(self)

    @property
    def district(self) -> Optional[District]:
        if self.is_private:
            self.lookup_key  # Refuse a mutated invalid governing relation.
            return None
        if self._repo is None:
            return None
        return self._repo._districts.get(self.district_id)

    @property
    def lookup_key(self) -> str | None:
        if self.is_private and (self.district_id is not None or self.district_number is not None):
            raise ValueError("Private schools have no governing public district; preserve directory claims separately")
        try:
            namespace = object.__getattribute__(self, "source_namespace")
            identifier = object.__getattribute__(self, "source_id")
        except AttributeError as error:
            raise ValueError("Legacy campus identity requires a source-bound rebuild") from error
        return campus_lookup_key(campus_number=self.campus_number,
            source_namespace=namespace, source_id=identifier, is_private=self.is_private)

    def distance_to(self, other: Any) -> float:
        return self._distance_to(other)

    @singledispatchmethod
    def _distance_to(self, other: Any) -> float:
        raise TypeError(f"Cannot compute distance to {type(other)!r}")

    def _distance_to_campus(self, other: "Campus") -> float:
        if self.point is None or other.point is None:
            return float("inf")
        if (
            SHAPELY
            and ShapelyPoint is not None
            and isinstance(self.point, ShapelyPoint)
            and isinstance(other.point, ShapelyPoint)
        ):
            return self.point.distance(other.point)
        return euclidean((self.point.x, self.point.y), (other.point.x, other.point.y))

    @_distance_to.register
    def _(self, other: tuple) -> float:
        if self.point is None:
            return float("inf")
        if SHAPELY and ShapelyPoint is not None and isinstance(self.point, ShapelyPoint):
            return self.point.distance(ShapelyPoint(*other))
        return euclidean((self.point.x, self.point.y), other)

    @property
    def dataset_catalog(self):
        from .manifest import ContractError
        catalog = getattr(self._repo, "catalog", None)
        if catalog is None:
            raise ContractError("Entity is not bound to a data release")
        return catalog

    def metric(self, name: str):
        return self.dataset_catalog.measurement(self, name, scope="campus")

    def enrollment_percent_change(self) -> float:
        current = self.metric("tapr.student_enrollment_all_students_count").numeric
        baseline = self.metric("baseline.student_enrollment_all_students_count").numeric
        if current is None or baseline is None or baseline <= 0:
            raise ValueError("Enrollment change requires observed current and positive baseline enrollment")
        return (current - baseline) / baseline

    @property
    def num_charter_transfer_destinations(self) -> int:
        from .transfer_summary import charter_transfer_observations
        return charter_transfer_observations(self).destination_count

    @property
    def num_charter_transfer_destinations_masked(self) -> int:
        from .transfer_summary import charter_transfer_observations
        return charter_transfer_observations(self).aggregate.suppressed_count

    @property
    def total_unmasked_charter_transfers_out(self) -> int:
        from .transfer_summary import charter_transfer_observations
        return int(charter_transfer_observations(self).aggregate.observed_sum)


class EntityMap(dict):
    def to_dicts(
        self, *, include_meta: bool = True, include_geometry: bool = False
    ) -> list[dict]:
        rows = []
        for obj in self.values():
            if hasattr(obj, "to_dict"):
                rows.append(
                    obj.to_dict(
                        include_meta=include_meta, include_geometry=include_geometry
                    )
                )
            else:
                try:
                    rows.append(dict(vars(obj)))
                except Exception:
                    rows.append({"value": obj})
        return rows

    def to_df(
        self,
        columns: list[str] | None = None,
        *,
        include_meta: bool = True,
        include_geometry: bool = False,
    ):
        try:
            import pandas as pd
        except Exception as exc:
            raise ImportError(
                "pandas is required for .to_df(); install pandas to use this feature"
            ) from exc
        data = self.to_dicts(
            include_meta=include_meta, include_geometry=include_geometry
        )
        df = pd.DataFrame(data)
        if columns is not None:
            cols = [c for c in columns if c in df.columns]
            df = df[cols]
        return df

    def unique(self, attr, *, dropna: bool = True, sort: bool = True):
        if callable(attr):
            getter = attr
        else:
            def getter(obj, name=attr):
                return getattr(obj, name, None)

        vals: set[Any] = set()
        for obj in self.values():
            try:
                v = getter(obj)
            except Exception:
                v = None
            if v is None and dropna:
                continue
            vals.add(v)
        out = list(vals)
        if sort:
            try:
                out.sort()
            except Exception:
                pass
        return out

    def value_counts(
        self, attr, *, dropna: bool = True, sort: bool = True, descending: bool = True
    ):
        if callable(attr):
            getter = attr
        else:
            def getter(obj, name=attr):
                return getattr(obj, name, None)

        counts: dict[object, int] = {}
        for obj in self.values():
            try:
                v = getter(obj)
            except Exception:
                v = None
            if v is None and dropna:
                continue
            counts[v] = counts.get(v, 0) + 1

        if sort:
            items = list(counts.items())
            items.sort(key=lambda kv: (-(kv[1]) if descending else kv[1], kv[0]))
            return items
        return counts


class EntityList(list):
    def to_dicts(
        self, *, include_meta: bool = True, include_geometry: bool = False
    ) -> list[dict]:
        rows = []
        for obj in self:
            if hasattr(obj, "to_dict"):
                rows.append(
                    obj.to_dict(
                        include_meta=include_meta, include_geometry=include_geometry
                    )
                )
            else:
                try:
                    d = dict(vars(obj))
                except Exception:
                    d = {"value": obj}
                rows.append(d)
        return rows

    def to_df(
        self,
        columns: list[str] | None = None,
        *,
        include_meta: bool = True,
        include_geometry: bool = False,
    ):
        try:
            import pandas as pd
        except Exception as exc:
            raise ImportError(
                "pandas is required for .to_df(); install pandas to use this feature"
            ) from exc
        data = self.to_dicts(
            include_meta=include_meta, include_geometry=include_geometry
        )
        df = pd.DataFrame(data)
        if columns is not None:
            cols = [c for c in columns if c in df.columns]
            df = df[cols]
        return df

    def unique(self, attr):
        if callable(attr):
            getter = attr
        else:
            def getter(obj, name=attr):
                return getattr(obj, name, None)
        values = [getter(obj) for obj in self]
        return sorted(set(v for v in values if v is not None))

    def value_counts(
        self, attr, *, dropna: bool = True, sort: bool = True, descending: bool = True
    ):
        if callable(attr):
            getter = attr
        else:
            def getter(obj, name=attr):
                return getattr(obj, name, None)

        counts: dict[object, int] = {}
        for obj in self:
            try:
                v = getter(obj)
            except Exception:
                v = None
            if v is None and dropna:
                continue
            counts[v] = counts.get(v, 0) + 1

        if sort:
            items = list(counts.items())
            items.sort(key=lambda kv: (-(kv[1]) if descending else kv[1], kv[0]))
            return items
        return counts

    def head(self, n=5):
        return self[:n]

    def sample(self, n=5, seed=None):
        import random

        rng = random.Random(seed)
        return rng.sample(self, min(n, len(self)))


class ReadOnlyEntityView:
    __slots__ = ("_m",)

    def __init__(self, backing: EntityMap):
        self._m = backing

    def __len__(self):
        return len(self._m)

    def __iter__(self):
        return iter(self._m)

    def __getitem__(self, k):
        return self._m[k]

    def keys(self):
        return self._m.keys()

    def values(self):
        return self._m.values()

    def items(self):
        return self._m.items()

    def unique(self, *args, **kwargs):
        return self._m.unique(*args, **kwargs)

    def value_counts(self, *args, **kwargs):
        return self._m.value_counts(*args, **kwargs)

    def __dir__(self):
        base = set(type(self).__dict__.keys())
        base.update(
            ["unique", "value_counts", "keys", "values", "items", "to_df", "to_dicts"]
        )
        return sorted(base)

    def to_dicts(self, *args, **kwargs):
        return self._m.to_dicts(*args, **kwargs)

    def to_df(self, *args, **kwargs):
        return self._m.to_df(*args, **kwargs)


# Register the Campus-specific overload after class creation to avoid forward references
Campus.__dict__["_distance_to"].register(Campus)(Campus._distance_to_campus)
