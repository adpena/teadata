"""Golden scalar IDs retain precision without importing dataframe machinery."""

import builtins
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from teadata.identifiers import canonical_source_identifier


def test_standard_scalar_ids_do_not_import_pandas(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "pandas" or name.startswith("pandas."):
            raise AssertionError("Normalizing a standard scalar must not import pandas")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for value in (12345, 12345.0, "12345", "'012345", "12345.000"):
        assert canonical_source_identifier(value, width=6) == "'012345"
    assert canonical_source_identifier(1902001, width=9) == "'001902001"
    for value in (None, "", "  ", float("nan")):
        assert canonical_source_identifier(value, width=6) is None
    for value in (True, False, 0, -1, 1234567, 123.5, float("inf"), "12 345", "１２３"):
        with pytest.raises(ValueError):
            canonical_source_identifier(value, width=6)


@pytest.mark.parametrize("value", [np.int32(12345), np.int64(12345), np.uint64(12345), np.float32(12345),
                                  np.float64(12345), np.timedelta64(12345, "ns"), Fraction(12345, 1)])
def test_extended_numeric_ids_keep_the_same_canonical_identity(value):
    assert canonical_source_identifier(value, width=6) == "'012345"


@pytest.mark.parametrize("value", [pd.NA, pd.NaT, np.datetime64("NaT", "ns"), np.timedelta64("NaT", "ns"),
                                  Decimal("NaN"), np.float32("nan")])
def test_nullable_scalars_keep_missing_separate_from_zero(value):
    assert canonical_source_identifier(value, width=6) is None


@pytest.mark.parametrize("value", [np.bool_(True), Decimal("12345"), [12345], {"id": 12345}, complex(12345, 0)])
def test_nonmissing_unsupported_scalars_still_fail(value):
    with pytest.raises(ValueError):
        canonical_source_identifier(value, width=6)


def test_source_identifier_uses_exact_text_and_integral_value_not_subclass_display():
    from teadata.identifiers import canonical_geographic_source_identifier

    class DisplayText(str):
        def __str__(self):
            return "999999"

        def strip(self, chars=None):
            return "999999"

    class DisplayInt(int):
        def __int__(self):
            return 999999

    assert canonical_source_identifier(DisplayText("  '012345.0 "), width=6) == "'012345"
    assert canonical_source_identifier(DisplayInt(12345), width=6) == "'012345"
    assert canonical_geographic_source_identifier(DisplayText("48453"), scope="county") == "48453"
    assert canonical_geographic_source_identifier(DisplayInt(13), scope="region") == "13"
    assert type(canonical_geographic_source_identifier(np.str_("48001"), scope="county")) is str


@pytest.mark.parametrize("width", [2, 6, 9])
def test_seeded_scalar_arrow_publisher_identity_parity(width):
    import random
    import re

    import pyarrow as pa

    from teadata.identifiers import canonical_source_identifiers

    rng = random.Random(20261231 + width)
    whitespace = ["", " ", "\t\n", "\x1c", "\xa0", "\u2003", "\u2028", "\ufeff"]
    strange = ["'", '"', "\\", ",", ";", ".", "_", "\x00", "\u200b", "\u202e", "é", "１", "١"]
    valid = [str(rng.randint(1, 10**width-1)).zfill(rng.randrange(1, width+1)) for _ in range(400)]
    tokens = [None, "", "  ", "'", "' ", "0", "0.0", "0"*width, "0"*(width+1), "１", "١"]
    tokens.extend(wl + prefix + value + suffix + wr for value in valid
                  for wl, wr in [rng.sample(whitespace, 2)]
                  for prefix in ("", "'") for suffix in ("", ".0", ".00"))
    tokens.extend(value[:1] + char + value[1:] for value in valid[:30] for char in strange)
    accepted, expected, rejected = [], [], []
    for token in tokens:
        if token is None or not token.strip():
            expected_value = None
        else:
            text = token.strip()
            if text.startswith("'"):
                text = text[1:].strip()
            match = re.fullmatch(r"[0-9]{1,%d}(?:\.0+)?" % width, text)
            if match is None or int(text.partition(".")[0]) == 0:
                rejected.append(token)
                with pytest.raises(ValueError):
                    canonical_source_identifier(token, width=width)
                continue
            expected_value = "'" + text.partition(".")[0].zfill(width)
        assert canonical_source_identifier(token, width=width) == expected_value
        accepted.append(token)
        expected.append(expected_value)
    for dtype in (pa.string(), pa.large_string()):
        assert canonical_source_identifiers(pa.array(accepted, type=dtype), width=width).to_pylist() == expected
        chunks = pa.chunked_array([pa.array(accepted[:123], type=dtype), pa.array(accepted[123:], type=dtype)])
        assert canonical_source_identifiers(chunks, width=width).to_pylist() == expected
        for token in rejected:
            with pytest.raises(ValueError):
                canonical_source_identifiers(pa.array(["1", token], type=dtype), width=width)


def test_private_campus_namespace_roundtrip_with_escaped_text():
    from teadata.identifiers import campus_lookup_key, normalize_campus_lookup_key

    ids = ['O\'Brien "school", A&B', 'Café 中 🐈', 'a\\b/c?x=y#z', '%2F literal', 'line\nfeed']
    encodings = []
    for raw in ids:
        encoded = campus_lookup_key(source_namespace="tefa", source_id=raw, is_private=True)
        assert encoded is not None and encoded.startswith("tefa:")
        assert normalize_campus_lookup_key(encoded) == encoded
        encodings.append(encoded)
    assert len(set(encodings)) == len(ids)
    for malformed in ("other:123", "tefa:%", "tefa:%GG", "tefa:%FF", "tefa:%00", "tefa:"):
        with pytest.raises(ValueError):
            normalize_campus_lookup_key(malformed)
    assert normalize_campus_lookup_key("tefa:000000001") != normalize_campus_lookup_key("000000001")
