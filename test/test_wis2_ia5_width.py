# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real WMO WIS2 surface messages that use the CCITT IA5 width operator 2-08-YYY.

The three messages are WMO core data from the WIS2 global cache, exchanged free and
without restriction under the WMO Unified Data Policy (Resolution 1 (Cg-Ext(2021))).
Each is one uncompressed edition 4 message with one subset:

- ``synop_2_08_040``: land SYNOP (centre 215, master table 31); 2-08-040 widens the
  long station name 0-01-019 to 40 characters.
- ``synop_2_08_032``: land SYNOP (centre 177, master table 32); 2-08-032 inside the
  template sets a 32-character identifier.
- ``buoy_2_08_016``: buoy (centre 195, master table 31) with the template
  ``3-01-150, 2-08-016, 0-01-051, 2-08-000, 3-08-014``.

earth2bufr 0.1.2 rejected all three with ``Unsupported operator 2-08-YYY``.
"""

from __future__ import annotations

import base64
import math
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.rust]

MESSAGES = {
    "synop_2_08_040": (
        "QlVGUgAA+gQAABYAANcAAAAAAAcKHwAH6gseCAAAAAALAAABgMGWx1wAAM0ABOIAAAMDY3ODUAAAAAAAAAAAAAAP////////////"
        "//////////////8NiKCpJ6mggAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/VbyAGhdUSQtq6WPwASyCjf//v9v/"
        "///////Caf//goGAQDI+N//+06///7TI////////ee///4AABA+gT+w3//7x///AH+N///////wDf//v7Df//gAv7Df/////////"
        "//////////8AB4///AAZv/////8ANzc3Nw=="
    ),
    "synop_2_08_032": (
        "QlVGUgAAugQAABYAALEAAAAAARkCIAAH6gwDBwoEAAAMAAABgMGWyA4AAACMAAVfAAAFJZTUhHWFQgICAgICAgICAJSWU1IR1hUI"
        "CD//+P1YGcAtSOcN//8If3//////////////////////////////////////////gnhJ67////////////////////3KNf//////"
        "////////////////////////9////4A/D////+f/+AA3Nzc3"
    ),
    "buoy_2_08_016": (
        "QlVGUgABJgQAABYAAMMAAAAAH/8AHwAH6gseCAAAAAARAAABgMGWiBABM4gAyA4AAPMABV8AAATU5ONVdNQQAAAAAAAAAAADMwMD"
        "UzNDA2MDAxMTg0MAAIgAAAAAAAAAAAAABv1W8gA+yOqT/////////////////////////////////////////////////nXZ156X"
        "//////////////////3gJf///////++/////////////////////////////////////////gH//////////////////v///////"
        "//////////n//v////////////Af//////4AAD+E5gQf//////f////////////////////wA/////////////43Nzc3"
    ),
}

# CCITT IA5 values whose width 2-08-YYY sets, checked against ecCodes keys of the same elements.
IA5_STRINGS = {
    "synop_2_08_040": {"B001019": ("longStationName", "AROSA")},
    "synop_2_08_032": {"B001011": ("shipOrMobileLandStationIdentifier", "RYMHGXT")},
    "buoy_2_08_016": {"B001051": ("platformTransmitterIdNumber", "300534060011840")},
}


def _write(tmp_path: Path, name: str, payload: bytes) -> Path:
    path = tmp_path / f"{name}.bufr"
    path.write_bytes(payload)
    return path


def _text(value: Any) -> Any:
    """Normalize a CCITT IA5 value: all-ones is missing, padding is dropped."""
    if isinstance(value, bytes):
        if value and all(byte == 0xFF for byte in value):
            return None
        value = value.decode("latin-1")
    return value.strip(" \x00")


def _earth2bufr_values(column, row: int, name: str, out: list[tuple[str, Any]]) -> None:
    """Append one row's values in template order, walking children by index (struct field names repeat)."""
    import pyarrow as pa

    kind = column.type
    if pa.types.is_list(kind):
        start, end = column.offsets[row].as_py(), column.offsets[row + 1].as_py()
        out.append((name[1:7], end - start))  # the delayed replication factor; repeated names carry a suffix
        for item in range(start, end):
            _earth2bufr_values(column.values, item, name, out)
    elif pa.types.is_struct(kind):
        for index in range(kind.num_fields):
            _earth2bufr_values(column.field(index), row, kind.field(index).name, out)
    else:
        value = column[row].as_py()
        out.append(("A" if name.startswith("A") else name[1:], _text(value) if isinstance(value, str) else value))


def _decode_earth2bufr(path: Path) -> list[list[tuple[str, Any]]]:
    import earth2bufr

    rows = []
    with earth2bufr.open_bufr(path) as source:
        for batch in source.iter_batches():
            for row in range(batch.num_rows):
                values: list[tuple[str, Any]] = []
                for name, column in zip(batch.schema.names, batch.columns, strict=True):
                    if not name.startswith("_"):
                        _earth2bufr_values(column, row, name, values)
                rows.append(values)
    return rows


def _decode_pybufrkit(path: Path) -> list[list[tuple[str, Any]]]:
    from pybufrkit.decoder import Decoder, generate_bufr_message

    rows = []
    for message in generate_bufr_message(Decoder(), path.read_bytes()):
        template_data = message.template_data.value
        for descriptors, values in zip(
            template_data.decoded_descriptors_all_subsets, template_data.decoded_values_all_subsets, strict=True
        ):
            row = []
            for descriptor, value in zip(descriptors, values, strict=True):
                kind = type(descriptor).__name__
                if kind == "ElementDescriptor":
                    row.append((str(descriptor), _text(value) if isinstance(value, bytes) else value))
                elif kind == "AssociatedDescriptor":
                    row.append(("A", value))
            rows.append(row)
    return rows


def _decode_eccodes_strings(path: Path, keys: list[str]) -> dict[str, str]:
    eccodes = pytest.importorskip("eccodes")
    with path.open("rb") as handle:
        bufr = eccodes.codes_bufr_new_from_file(handle)
        try:
            eccodes.codes_set(bufr, "unpack", 1)
            return {key: eccodes.codes_get_string(bufr, key) for key in keys}
        finally:
            eccodes.codes_release(bufr)


def _same(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None or isinstance(expected, str):
        return actual == expected
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.parametrize("name", list(MESSAGES))
def test_wis2_ia5_width_messages_match_pybufrkit(tmp_path: Path, name: str):
    """Every element, associated field and replication factor matches PyBufrKit, in template order."""
    pytest.importorskip("pybufrkit")
    path = _write(tmp_path, name, base64.b64decode(MESSAGES[name]))
    actual, expected = _decode_earth2bufr(path), _decode_pybufrkit(path)
    assert len(actual) == len(expected) == 1
    assert [descriptor for descriptor, _ in actual[0]] == [descriptor for descriptor, _ in expected[0]]
    mismatches = [
        (index, descriptor, value, reference)
        for index, ((descriptor, value), (_, reference)) in enumerate(zip(actual[0], expected[0], strict=True))
        if not _same(value, reference)
    ]
    assert mismatches == []


@pytest.mark.parametrize("name", list(MESSAGES))
def test_wis2_ia5_width_strings_match_eccodes(tmp_path: Path, name: str):
    """The strings read with the 2-08-YYY width match ecCodes."""
    import earth2bufr

    path = _write(tmp_path, name, base64.b64decode(MESSAGES[name]))
    (batch,) = earth2bufr.read_bufr(path)
    keys = IA5_STRINGS[name]
    reference = _decode_eccodes_strings(path, [key for key, _ in keys.values()])
    for column, (key, text) in keys.items():
        assert batch.column(column).to_pylist() == [text]
        assert _text(reference[key]) == text


def test_wis2_ia5_width_messages_decode_together(tmp_path: Path):
    """Messages with different IA5 widths share one file; their string columns stay Arrow strings."""
    import pyarrow as pa

    import earth2bufr

    payloads = [base64.b64decode(message) for message in MESSAGES.values()]
    path = _write(tmp_path, "mixed", b"".join(payloads * 2))
    names = list(MESSAGES)
    decoded = []
    with earth2bufr.open_bufr(path) as source:
        batches = list(source.iter_batches())
    for batch in batches:
        for row, message in enumerate(batch.column("_source_message_index").to_pylist()):
            decoded.append(message)
            for column, (_, text) in IA5_STRINGS[names[message % len(names)]].items():
                assert batch.schema.field(column).type == pa.string()
                assert batch.column(column)[row].as_py() == text
    assert decoded == list(range(6))
