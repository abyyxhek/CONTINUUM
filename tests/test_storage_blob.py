"""Tests for out-of-band blob storage and refusal arms in storage/blob.py (#2537)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from continuum.events import EventType
from continuum.models import Run
from continuum.storage import CorruptedRecord, SQLiteStorage, StorageError
from continuum.storage.blob import (
    OFFLOAD_KEY,
    PAYLOAD_OFFLOAD_ENV_VAR,
    audit_blob_descriptor,
    create_offload_descriptor,
    get_blob_dir,
    get_blob_path,
    get_payload_offload_threshold,
    is_offload_descriptor,
    load_blob_payload,
    maybe_offload_payload,
    maybe_rehydrate_payload,
    read_blob,
    rehydrate_for_index,
    write_blob,
)


def test_get_payload_offload_threshold_env_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PAYLOAD_OFFLOAD_ENV_VAR, raising=False)
    assert get_payload_offload_threshold() == 0

    monkeypatch.setenv(PAYLOAD_OFFLOAD_ENV_VAR, "  ")
    assert get_payload_offload_threshold() == 0

    monkeypatch.setenv(PAYLOAD_OFFLOAD_ENV_VAR, "2048")
    assert get_payload_offload_threshold() == 2048

    monkeypatch.setenv(PAYLOAD_OFFLOAD_ENV_VAR, "-10")
    assert get_payload_offload_threshold() == 0

    monkeypatch.setenv(PAYLOAD_OFFLOAD_ENV_VAR, "not-an-int")
    assert get_payload_offload_threshold() == 0


def test_blob_paths_and_descriptor_helpers(tmp_path: Path) -> None:
    digest = "A" * 64
    assert get_blob_dir(tmp_path) == tmp_path / "blobs"
    assert get_blob_path(tmp_path, digest) == tmp_path / "blobs" / f"{'a' * 64}.blob"

    desc = create_offload_descriptor(digest, 128, ["alpha", "beta"])
    assert desc == {OFFLOAD_KEY: "a" * 64, "size_bytes": 128, "keys": ["alpha", "beta"]}
    assert is_offload_descriptor(desc) is True
    assert is_offload_descriptor(["not", "a", "mapping"]) is False
    assert is_offload_descriptor({OFFLOAD_KEY: "short", "size_bytes": 10}) is False
    assert is_offload_descriptor({OFFLOAD_KEY: "a" * 64, "size_bytes": "10"}) is False


def test_write_blob_is_idempotent_and_raises_storage_error_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b'{"hello":"world"}'
    path1 = write_blob(tmp_path, data)
    assert path1.read_bytes() == data
    stat_before = path1.stat()

    def fail_replace(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    # Identical bytes return the existing path early without rewriting or replacing.
    with monkeypatch.context() as m:
        m.setattr(Path, "replace", fail_replace)
        path2 = write_blob(tmp_path, data, sha256_hex=hashlib.sha256(data).hexdigest().upper())
    assert path2 == path1
    assert path2.stat().st_mtime_ns == stat_before.st_mtime_ns

    # Failure after tmp_path is assigned cleans up the temp file and raises StorageError.
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(StorageError, match="failed to write blob"):
        write_blob(tmp_path, b'{"other":1}')
    assert list(get_blob_dir(tmp_path).glob("*.tmp.*")) == []


def test_write_blob_mkdir_failure_pins_unbound_local_error(tmp_path: Path) -> None:
    """Pin current behaviour when mkdir raises before tmp_path is assigned (#2537)."""
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(UnboundLocalError, match="tmp_path"):
        write_blob(blocker, b'{"hello":"world"}')


def test_maybe_offload_payload_arms(tmp_path: Path) -> None:
    assert maybe_offload_payload(None, storage_dir=tmp_path, threshold=10) == ({}, False)

    existing_desc = create_offload_descriptor("b" * 64, 999, ["big"])
    assert maybe_offload_payload(existing_desc, storage_dir=tmp_path, threshold=10) == (
        existing_desc,
        False,
    )

    small = {"k": "v"}
    assert maybe_offload_payload(small, storage_dir=tmp_path, threshold=0) == (small, False)
    assert maybe_offload_payload(small, storage_dir=tmp_path, threshold=1000) == (small, False)

    large = {"blob": "x" * 200}
    desc, offloaded = maybe_offload_payload(large, storage_dir=tmp_path, threshold=32)
    assert offloaded is True
    assert is_offload_descriptor(desc) is True
    assert maybe_rehydrate_payload(desc, storage_dir=tmp_path) == large
    assert maybe_rehydrate_payload(small, storage_dir=tmp_path) == small


def test_read_blob_missing_unreadable_and_corrupted_refusals(tmp_path: Path) -> None:
    missing_hex = "0" * 64
    with pytest.raises(CorruptedRecord, match="missing blob"):
        read_blob(tmp_path, missing_hex)

    # A directory at the blob path causes read_bytes() to raise OSError -> unreadable blob.
    dir_hex = "1" * 64
    dir_blob = get_blob_path(tmp_path, dir_hex)
    dir_blob.parent.mkdir(parents=True, exist_ok=True)
    dir_blob.mkdir()
    with pytest.raises(CorruptedRecord, match="unreadable blob"):
        read_blob(tmp_path, dir_hex)

    # Tampered content fails SHA-256 verification.
    data = b'{"ok":true}'
    expected_hex = hashlib.sha256(data).hexdigest()
    blob_path = write_blob(tmp_path, data, sha256_hex=expected_hex)
    blob_path.write_bytes(b'{"ok":false}')
    with pytest.raises(CorruptedRecord, match="corrupted blob"):
        read_blob(tmp_path, expected_hex)


def test_load_blob_payload_and_rehydrate_for_index_refusals(tmp_path: Path) -> None:
    with pytest.raises(CorruptedRecord, match=f"missing {OFFLOAD_KEY}"):
        load_blob_payload(tmp_path, {OFFLOAD_KEY: 123})

    # Valid blob containing a JSON list instead of an object.
    list_bytes = b"[1, 2, 3]"
    list_hex = hashlib.sha256(list_bytes).hexdigest()
    write_blob(tmp_path, list_bytes, sha256_hex=list_hex)
    with pytest.raises(CorruptedRecord, match="does not deserialize to a JSON object"):
        load_blob_payload(tmp_path, {OFFLOAD_KEY: list_hex})

    # Valid SHA-256 over invalid UTF-8 / invalid JSON.
    bad_bytes = b"\xff\xfe{not-json"
    bad_hex = hashlib.sha256(bad_bytes).hexdigest()
    write_blob(tmp_path, bad_bytes, sha256_hex=bad_hex)
    with pytest.raises(CorruptedRecord, match="failed to decode"):
        load_blob_payload(tmp_path, {OFFLOAD_KEY: bad_hex})

    # rehydrate_for_index suppresses missing/corrupt blobs and passes non-descriptors through.
    plain = {"k": "v"}
    assert rehydrate_for_index(plain, storage_dir=tmp_path) is plain
    broken_desc = create_offload_descriptor("f" * 64, 10, ["k"])
    assert rehydrate_for_index(broken_desc, storage_dir=tmp_path) is broken_desc

    good_bytes = json.dumps({"k": "rehydrated"}).encode("utf-8")
    good_hex = hashlib.sha256(good_bytes).hexdigest()
    write_blob(tmp_path, good_bytes, sha256_hex=good_hex)
    good_desc = create_offload_descriptor(good_hex, len(good_bytes), ["k"])
    assert rehydrate_for_index(good_desc, storage_dir=tmp_path) == {"k": "rehydrated"}


def test_audit_blob_descriptor_covers_missing_unreadable_digest_and_size_arms(
    tmp_path: Path,
) -> None:
    assert (
        audit_blob_descriptor(tmp_path, {"plain": 1}, run_id="r1", sequence=1, event_id="e1")
        is None
    )

    # Missing blob
    missing = create_offload_descriptor("2" * 64, 5, ["a"])
    v_missing = audit_blob_descriptor(
        tmp_path, missing, run_id="r1", sequence=1, event_id="e1", prefix="archive"
    )
    assert v_missing is not None
    assert v_missing.kind == "BLOB_MISSING"
    assert v_missing.detail.startswith("archive: missing blob")

    # Unreadable blob (directory)
    dir_hex = "3" * 64
    get_blob_path(tmp_path, dir_hex).mkdir(parents=True)
    v_unreadable = audit_blob_descriptor(
        tmp_path,
        create_offload_descriptor(dir_hex, 5, ["a"]),
        run_id="r1",
        sequence=2,
        event_id="e2",
    )
    assert v_unreadable is not None
    assert v_unreadable.kind == "BLOB_MISSING"
    assert "unreadable blob" in v_unreadable.detail

    # Digest mismatch
    data = b'{"x":1}'
    good_hex = hashlib.sha256(data).hexdigest()
    p = write_blob(tmp_path, data, sha256_hex=good_hex)
    p.write_bytes(b'{"x":2}')
    v_digest = audit_blob_descriptor(
        tmp_path,
        create_offload_descriptor(good_hex, len(data), ["x"]),
        run_id="r1",
        sequence=3,
        event_id="e3",
    )
    assert v_digest is not None
    assert v_digest.kind == "BLOB_DIGEST_MISMATCH"
    assert "computed digest" in v_digest.detail

    # Size mismatch with matching digest
    p.write_bytes(data)
    v_size = audit_blob_descriptor(
        tmp_path,
        create_offload_descriptor(good_hex, len(data) + 10, ["x"]),
        run_id="r1",
        sequence=4,
        event_id="e4",
    )
    assert v_size is not None
    assert v_size.kind == "BLOB_DIGEST_MISMATCH"
    assert "size" in v_size.detail

    # Clean match
    assert (
        audit_blob_descriptor(
            tmp_path,
            create_offload_descriptor(good_hex, len(data), ["x"]),
            run_id="r1",
            sequence=5,
            event_id="e5",
        )
        is None
    )


def test_sqlite_storage_offload_round_trip_and_missing_blob_refusal(tmp_path: Path) -> None:
    db_path = str(tmp_path / "blob_roundtrip.db")
    big_payload = {"summary": "y" * 200, "evidence_id": "ev_big"}

    with SQLiteStorage(db_path, storage_dir=tmp_path, payload_offload_bytes=32) as store:
        store.create_run_started(Run(run_id="run_blobs", goal="Offload big payload"))
        store.create_run_started(Run(run_id="run_empty", goal="No offloaded blobs"))
        store.append_event("run_blobs", EventType.EVIDENCE_ADDED, big_payload)

        # Rehydrated on read; second run has no offloaded events.
        events = store.read_events("run_blobs")
        assert events[-1].payload == big_payload
        assert len(store.read_events("run_empty")) == 1

        blob_files = list(get_blob_dir(tmp_path).glob("*.blob"))
        assert len(blob_files) == 1
        assert store.verify_events("run_blobs", deep=True).ok is True

        # Removing the blob file causes verify_events(deep=True) and read_events to fail closed.
        blob_files[0].unlink()
        report = store.verify_events("run_blobs", deep=True)
        assert report.ok is False
        assert any(v.kind == "BLOB_MISSING" for v in report.violations)
        with pytest.raises(CorruptedRecord, match="missing or corrupt blob"):
            store.read_events("run_blobs")
