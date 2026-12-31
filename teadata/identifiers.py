"""Strict source identifiers; interactive lookup normalization is separate."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
import numbers
from operator import index
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, unquote_to_bytes


MAX_CAMPUS_LOOKUP_KEY_BYTES = 1024

# These namespaces describe native reporting keys, not school entities.
GEOGRAPHIC_SOURCE_KEYS = {"county": "county_fips", "region": "region_number"}


class EntityIdentityError(ValueError):
    """An entity or its source rows have an ambiguous or inconsistent identity."""


def stored_district_number(raw: str | None, canonical: str | None) -> str | None:
    """Read a padded district ID from the two historical SQL spellings."""
    codes = [value.removeprefix("'") for value in (raw, canonical) if value]
    if not codes:
        return None
    key = codes[0]
    if key == "000000" or re.fullmatch(r"[0-9]{6}", key) is None or any(code != key for code in codes):
        raise EntityIdentityError(f"Inconsistent district number {raw!r}, {canonical!r}")
    return key


def validate_stored_district_numbers(rows: Iterable[tuple[str | None, str | None]]) -> None:
    numbers: set[str] = set()
    for raw, canonical in rows:
        key = stored_district_number(raw, canonical)
        if key is not None:
            if key in numbers:
                raise EntityIdentityError(f"Duplicate district number {key!r}")
            numbers.add(key)


def _canonical_entity_number(value: Any, *, width: int, extension_missing: bool) -> str | None:
    # Admit numeric identity from known scalar representations, not from
    # arbitrary user-defined Real/Integral conversion hooks. Base descriptors
    # read the actual built-in value even when a subclass overrides conversion.
    scalar_type = type(value)
    if value is None:
        return None
    if scalar_type is bool:
        raise ValueError("Boolean is not an entity identifier")
    if issubclass(scalar_type, str):
        value = str.__str__(value)
    elif issubclass(scalar_type, int):
        value = int.__int__(value)
    elif issubclass(scalar_type, float):
        value = float.__float__(value)
    elif scalar_type is Fraction:
        if value.denominator != 1:
            raise ValueError("Entity identifier must be an integer")
        value = value.numerator
    elif issubclass(scalar_type, numbers.Real):
        import numpy as np

        # Only NumPy's genuine integer/float scalar classes, not durations,
        # custom registered Real implementations, or user-defined subclasses.
        if scalar_type is np.timedelta64:
            if extension_missing and np.isnat(value):
                return None
            raise ValueError("Duration is not an entity identifier")
        if not issubclass(scalar_type, (np.integer, np.floating)) or np.dtype(scalar_type).type is not scalar_type:
            raise ValueError("Unsupported entity identifier type")
    elif extension_missing:
        import numpy as np
        import pandas as pd

        # Only explicit, recognized nullable scalars, not arbitrary objects
        # that implement a conversion or comparison protocol.
        if value is pd.NA or value is pd.NaT or (
            scalar_type is np.datetime64 and np.isnat(value)
        ) or (scalar_type is Decimal and value.is_qnan()):
            return None
        raise ValueError("Unsupported entity identifier type")
    else:
        raise ValueError("Unsupported entity identifier type")
    return canonical_source_identifier(value, width=width)


def canonical_entity_identifier(value: Any, *, width: int) -> str | None:
    """Canonicalize an optional school entity ID from its actual scalar value.

    Unlike publisher-cell normalization, entity IDs cannot be timestamps or
    durations. Genuine nullable source scalars remain missing. Malformed and
    unsupported nonmissing inputs fail without consulting custom conversions.
    """
    if type(width) is not int or width < 1:
        raise ValueError("Identifier width must be a positive integer")
    return _canonical_entity_number(value, width=width, extension_missing=True)


def district_lookup_aliases(value: Any) -> tuple[str, ...]:
    """Resolve a district lookup without guessing an identifier from other text.

    Store readers treat missing or malformed caller input as no match. The
    valid canonical ID has a deterministic set of historical SQL spellings;
    arbitrary raw input is never itself a lookup key.
    """
    try:
        # Missing and invalid lookups share an empty result; avoid importing
        # extension machinery just to distinguish those two no-match cases.
        canonical = _canonical_entity_number(value, width=6, extension_missing=False)
    except (TypeError, ValueError, OverflowError):
        return ()
    if canonical is None:
        return ()
    bare = canonical[1:]
    short = bare.lstrip("0")
    return tuple(dict.fromkeys((canonical, bare, short, "'" + short)))


def normalize_campus_lookup_key(value: str | None) -> str | None:
    """Canonicalize a public TEA lookup or an explicitly qualified private key.

    Private IDs retain case and prefixes. Percent encoding is URI-component
    encoding, never an entity-resolution rule. The encoded ASCII key is bounded
    for transport and indexed storage independently of today's ID lengths.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("Campus lookup keys must be strings")
    if ":" in value:
        namespace, encoded = value.split(":", 1)
        if namespace != "tefa":
            raise ValueError("Unsupported private campus identity namespace")
        if re.search(r"%(?![0-9a-fA-F]{2})", encoded):
            raise ValueError("Malformed percent encoding in campus lookup key")
        try:
            identifier = unquote_to_bytes(encoded).decode("utf-8", errors="strict")
        except UnicodeError as error:
            raise ValueError("Private campus identity must be valid UTF-8") from error
        return campus_lookup_key(source_namespace=namespace, source_id=identifier, is_private=True)
    try:
        number = canonical_source_identifier(value, width=9)
    except ValueError:
        return None
    return number[1:] if number is not None else None


def campus_lookup_key(
    *, campus_number: Any = None, source_namespace: str | None = None,
    source_id: str | None = None, is_private: bool = False,
) -> str | None:
    """Build the sole lookup identity from explicit entity fields.

    Public in-memory entities may lack a TEA number; released stores require a
    nonempty key. Private entities require a supported, exact source identity.
    """
    if not is_private:
        if source_namespace is not None or source_id is not None:
            raise ValueError("Public campuses use their real TEA campus number")
        try:
            number = canonical_source_identifier(campus_number, width=9)
        except ValueError as error:
            raise ValueError("Public campus identity requires a real TEA campus number") from error
        return number[1:] if number is not None else None
    if campus_number is not None:
        raise ValueError("Private schools cannot have a fabricated TEA campus number")
    if source_namespace != "tefa" or not isinstance(source_id, str) or not source_id or "\x00" in source_id:
        raise ValueError("Private schools require a supported namespace and exact source ID")
    try:
        key = source_namespace + ":" + quote(source_id, safe="", encoding="utf-8", errors="strict")
    except UnicodeError as error:
        raise ValueError("Private campus identity must be valid UTF-8") from error
    if len(key.encode("ascii")) > MAX_CAMPUS_LOOKUP_KEY_BYTES:
        raise ValueError("Campus lookup key exceeds the shared 1024-byte bound")
    return key


def canonical_geographic_source_identifier(value: int | str, *, scope: str) -> str:
    """Normalize an exact native Texas geography key, without school-ID aliases.

    County accepts five-digit Census FIPS, not TEA/Comptroller county numbers.
    Region accepts ESC 1–20 as integers or one/two ASCII digits. Unlike legacy
    school publisher tokens, geographic keys do not accept Excel apostrophes,
    fractional spellings, whitespace, or a missing identifier.
    """
    if scope not in GEOGRAPHIC_SOURCE_KEYS:
        raise ValueError(f"Unsupported geographic identifier scope: {scope!r}.")
    if isinstance(value, bool) or not isinstance(value, (numbers.Integral, str)):
        raise ValueError(f"Invalid {scope} ID: {value!r}.")
    # Obtain the actual builtin string content even for NumPy or a subclass,
    # not an overridden display conversion or subclass string operations.
    if isinstance(value, str):
        text = str.__str__(value)
    elif isinstance(value, int):
        text = str(int.__int__(value))
    else:
        try:
            # NumPy timedelta64 is registered as Integral but is not an
            # index value. Require the actual integer-index protocol.
            text = str(index(value))
        except TypeError as error:
            raise ValueError(f"Invalid {scope} ID: {value!r}.") from error
    if not text.isascii() or not text.isdecimal():
        raise ValueError(f"Invalid {scope} ID: {value!r}.")
    if scope == "county":
        if len(text) != 5 or not text.startswith("48"):
            raise ValueError(f"Invalid county FIPS ID: {value!r}. Use the five-digit Texas Census FIPS.")
        county = int(text[2:])
        if not 1 <= county <= 507 or county % 2 == 0:
            raise ValueError(f"Invalid county FIPS ID: {value!r}. Use the five-digit Texas Census FIPS.")
        return text
    if len(text) > 2 or not 1 <= int(text) <= 20:
        raise ValueError(f"Invalid ESC region ID: {value!r}. Use a region from 1 to 20.")
    return text.zfill(2)


def canonical_geographic_publisher_identifier(value: str, *, scope: str) -> str:
    """Resolve the reviewed native publisher spellings without rewriting source rows.

    County FIPS is always five digits. Regional STAAR and CTE historical
    editions additionally use one literal spreadsheet apostrophe before NN.
    Domain validation and exact width are independent of source alias handling.
    """
    if not isinstance(value, str):
        raise ValueError(f"Invalid {scope} publisher identifier: {value!r}.")
    raw = str.__str__(value)
    bare = raw.removeprefix("'") if scope == "region" else raw
    canonical = canonical_geographic_source_identifier(bare, scope=scope)
    if bare != canonical:
        raise ValueError(f"Noncanonical {scope} publisher identifier: {value!r}.")
    return canonical


def canonical_source_identifier(value: Any, *, width: int) -> str | None:
    """Normalize a scalar source code without extracting digits from bad data.

    Blank cells and genuine scalar NA values are missing. Nonblank malformed,
    fractional, Boolean, overlong, negative, and all-zero codes are invalid.
    Excel text apostrophes, omitted leading zeros, and integral float cells are
    accepted without converting an integer/string through floating point.
    Builtin numeric and string IDs do not import pandas; nullable third-party
    scalars retain its missing-value interpretation.
    """
    if type(width) is not int or width < 1:
        raise ValueError("Identifier width must be a positive integer")
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a source identifier")
    scalar_type = type(value)
    if not isinstance(value, str) and scalar_type is not int and scalar_type is not float:
        # Numeric extension types can include nullable time-like scalars, such
        # as NumPy timedelta64 NaT. Preserve their original missingness checks.
        import pandas as pd

        if not pd.api.types.is_scalar(value):
            raise ValueError("Source identifier must be a scalar")
        try:
            absent = pd.isna(value)
            if not isinstance(absent, bool):
                absent = bool(absent)
            if absent:
                return None
        except (TypeError, ValueError):
            raise ValueError("Source identifier must be a scalar") from None
    if isinstance(value, numbers.Integral):
        text = str(int.__int__(value) if isinstance(value, int) else int(value))
    elif isinstance(value, numbers.Real):
        if math.isnan(value):
            return None
        if not math.isfinite(value) or value != int(value):
            raise ValueError("Source identifier must be a finite integer")
        text = str(int(value))
    elif isinstance(value, str):
        text = str.__str__(value).strip()
        if not text:
            return None
        if text.startswith("'"):
            text = text[1:].strip()
        if not re.fullmatch(r"\d+(?:\.0+)?", text):
            raise ValueError("Malformed source identifier")
        text = text.partition(".")[0]
    else:
        raise ValueError("Unsupported source identifier type")
    if len(text) > width or not text.isascii() or not text.isdigit() or int(text) == 0:
        raise ValueError("Source identifier has invalid width or value")
    return "'" + text.zfill(width)


def canonical_source_identifiers(values: Any, *, width: int):
    """Vectorize the scalar source-string contract without changing raw tokens.

    This explicit native boundary accepts Arrow string arrays only. Missing
    strings remain null; malformed nonblank identifiers fail rather than being
    extracted from notes, rounded, or silently discarded.
    """
    import pyarrow as pa
    import pyarrow.compute as arrow_compute
    from .arrow_io import primitive_scalar

    # Arrow registers most compute kernels dynamically at import time.
    pc: Any = arrow_compute

    if type(width) is not int or width < 1:
        raise ValueError("Identifier width must be a positive integer")
    if not isinstance(values, (pa.Array, pa.ChunkedArray)) or not (
        pa.types.is_string(values.type) or pa.types.is_large_string(values.type)
    ):
        raise ValueError("Source identifier batches require Arrow strings")
    # Exact characters accepted by Python's str.strip, shared with the scalar
    # contract (including the four ASCII information separators).
    whitespace = " \t\n\r\v\f\x1c\x1d\x1e\x1f\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
    blank = primitive_scalar("", values.type)
    false = primitive_scalar(False, pa.bool_())
    text = pc.utf8_trim(values, characters=whitespace)
    missing = pc.or_(pc.is_null(text), pc.fill_null(pc.equal(text, blank), false))
    text = pc.replace_substring_regex(text, pattern="^'", replacement="")
    text = pc.utf8_trim(text, characters=whitespace)
    valid = pc.match_substring_regex(text, pattern=rf"^[0-9]{{1,{width}}}(?:\.0+)?$")
    digits = pc.replace_substring_regex(text, pattern=r"\.0+$", replacement="")
    valid = pc.and_(valid, pc.invert(pc.match_substring_regex(digits, pattern="^0+$")))
    bad = pc.and_(pc.invert(missing), pc.invert(pc.fill_null(valid, false)))
    if pc.any(bad).as_py():
        position = pc.index(bad, primitive_scalar(True, pa.bool_())).as_py()
        raise ValueError(f"Invalid source identifier at batch row {position + 1}: {values[position].as_py()!r}")
    normalized = pc.binary_join_element_wise(primitive_scalar("'", values.type),
        pc.utf8_lpad(digits, width=width, padding="0"), blank)
    return pc.if_else(missing, primitive_scalar(None, values.type), normalized)
