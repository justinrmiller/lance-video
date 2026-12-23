"""Verify that the segments table is using LanceDB blob columns (Blob V2 or V1).

Run against an existing lance-video DB:

    uv run python scripts/verify_blob.py --db-path ./lance-video.db

Supports both encodings:

- **Blob V2** (Lance file format 2.2+, `lancedb` 0.42+ default): fields use the
  `lance.blob.v2` Arrow extension type (`extension<lance.blob.v2<BlobType>>`).
- **Blob V1** (legacy Lance file format <= 2.1): `large_binary` fields carry
  the `lance-encoding:blob = true` field metadata.

Checks performed:

1. The `clip_bytes` and `keyframe_jpeg` fields on the segments table use either
   Blob V2 (`lance.blob.v2`) or Blob V1 (`lance-encoding:blob = true`).
2. The underlying Lance dataset exposes `take_blobs`, the blob read API.
3. We can fetch the bytes of one row's `clip_bytes` and `keyframe_jpeg` via
   `take_blobs` and they're non-empty.

Exits 0 with `"Blob V2 OK"` (or `"Blob V1 OK"` for legacy stores) on success,
non-zero with the failing assertion otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow as pa

from lance_video import store

EXPECTED_BLOB_COLUMNS = ("clip_bytes", "keyframe_jpeg")
BLOB_V2_EXTENSION_NAME = "lance.blob.v2"
BLOB_METADATA_KEY = b"lance-encoding:blob"
BLOB_METADATA_VALUE = b"true"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=str, default="./lance-video.db")
    args = parser.parse_args()

    db_target = store.normalize_db_path(args.db_path)
    if isinstance(db_target, Path) and not db_target.exists():
        print(f"error: no database at {db_target}", file=sys.stderr)
        return 2

    db = store.connect(db_target)
    tables = store.ensure_tables(db)
    ds = tables.segments.to_lance()

    # 1. Schema blob opt-in (Blob V2 extension type or legacy Blob V1 metadata).
    schema = ds.schema
    detected_versions: set[str] = set()
    for column in EXPECTED_BLOB_COLUMNS:
        field = schema.field(column)
        meta = field.metadata or {}
        if (
            isinstance(field.type, pa.ExtensionType)
            and field.type.extension_name == BLOB_V2_EXTENSION_NAME
        ):
            detected_versions.add("V2")
            print(f"  ✓ {column}: Blob V2 (extension<{BLOB_V2_EXTENSION_NAME}>)")
        elif meta.get(BLOB_METADATA_KEY) == BLOB_METADATA_VALUE:
            detected_versions.add("V1")
            print(f"  ✓ {column}: Blob V1 (lance-encoding:blob=true)")
        else:
            print(
                f"FAIL: field {column!r} is neither Blob V2 "
                f"({BLOB_V2_EXTENSION_NAME}) nor Blob V1 "
                f"(`lance-encoding:blob=true`) "
                f"(type={field.type}, metadata={dict(meta)!r})",
                file=sys.stderr,
            )
            return 1

    ok_label = f"Blob {sorted(detected_versions)[-1]} OK"
    if len(detected_versions) > 1:
        ok_label = f"Blob {'+'.join(sorted(detected_versions))} OK"

    # 2/3. Blob read path against a real row.
    if not hasattr(ds, "take_blobs"):
        print("FAIL: lance dataset has no take_blobs — blob read API missing", file=sys.stderr)
        return 1

    row_arrow = ds.to_table(columns=[], limit=1, with_row_id=True)
    row_ids = row_arrow.column("_rowid").to_pylist()
    if not row_ids:
        print("warn: segments table is empty — schema check passed but no rows to read")
        print(ok_label)
        return 0

    rid = row_ids[0]
    for column in EXPECTED_BLOB_COLUMNS:
        blobs = ds.take_blobs(column, ids=[rid])
        blob = blobs[0] if blobs else None
        if blob is None:
            print(f"FAIL: take_blobs returned no blob for {column} row {rid}", file=sys.stderr)
            return 1
        data = bytes(blob.read())
        if not data:
            print(f"FAIL: blob for {column} row {rid} is empty", file=sys.stderr)
            return 1
        print(f"  ✓ {column}: take_blobs returned {len(data)} bytes")

    print(ok_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
