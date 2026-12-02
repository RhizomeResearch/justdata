# Offline inventory admission, caching, and replay

`justdata` v2.0 separates two distinct local Arrow IPC storage mechanisms built on `justdata.core._storage`:

- **`AdmittedInventory` (`justdata.inventory.v2`):** An **immutable, standalone source-of-truth snapshot** created by
  `justdata.admit_inventory`. It verifies full SHA-256 digests of local assets, runs caller-supplied decoding, optional
  adaptation, and domain validation, applies optional post-decode `InventoryFilter` selection with full reporting, and
  remains self-contained after original upstream files are removed.
- **`CachePolicy` (`justdata.cache.v2`):** An **ephemeral, stage-keyed acceleration cache** on local SSD that avoids
  repeating deterministic decode, resample, crop, or acoustic frontend computation across epochs and invalidates
  automatically when upstream inputs or stage configs change.

Both formats use uncompressed Arrow IPC (`metadata.arrow` + `records.arrow` + `manifest.json`, plus `report.json` for
inventories). Opening legacy v1 artifacts (`records.tfrecord`, `justdata.inventory.v1`, `justdata.cache.v1`, or
`justdata.replay.v1`) fails immediately with `"unsupported_v1_format"`.

______________________________________________________________________

## Inventory admission inputs and ordering

All inventory types and functions below are exported from `justdata.core` (`admit_inventory` and `open_inventory` are
also lazily re-exported at top-level `justdata`; `load_inventory` and `load_replay_epoch` live in `justdata.jax` and are
lazily re-exported at top-level `justdata`):

| Interface                                                                                                | Contract                                                                                                                                  |
| :------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `InventoryAsset(path, sha256)`                                                                           | Local file and its expected full 64-char SHA-256 hexadecimal digest.                                                                      |
| `InventoryRecord(record_id, assets={}, metadata={})`                                                     | Nonempty opaque string ID, named assets, and JSON-compatible reader metadata. IDs must be unique across all requested sources and splits. |
| `InventorySource(splits, reader, adapter=None, validate=None)`                                           | Explicit split mappings to finite record sequences; reader `(bytes_map, metadata) -> dict`; optional callable `adapter` and `validate`.   |
| `InventoryFilter(name, version, predicate)`                                                              | Named, versioned post-decode selection filter returning a scalar boolean for each canonical sample.                                       |
| `admit_inventory(sources, splits_info, *, inventory_id, snapshot_dir, output_signature, selection=None)` | Validate all requested records and atomically publish an Arrow IPC v2 `AdmittedInventory`.                                                |
| `open_inventory(snapshot_dir, *, mmap=True, verify_sha256=True)`                                         | Verify a completed snapshot in the main process and open it lazily without original sources or callbacks.                                 |
| `load_inventory(admitted, spec, *, loader_options, topology=None, cache=None, sidecar=None)`             | Compile an `AdmittedInventory` with a `PipelineSpec` into a `PipelineBundle` (post-admission `pre_filter` is forbidden).                  |

`sources` maps names to `InventorySource` objects, and `splits_info` is an ordered mapping of required source names to
nonempty split lists. Admission preserves source order, split order, and per-split record order. Missing sources,
missing splits, empty split declarations, duplicate requested splits, and duplicate `record_id`s fail. A declared split
containing an empty record sequence is intentionally empty and succeeds; an `output_signature` is required even for
empty inventories.

The `reader(payloads, metadata)` callback receives verified `bytes` keyed by asset role and a detached copy of the
record's metadata, and returns one NumPy sample dictionary. It must decode content from `payloads` rather than reopening
filesystem paths. `adapter` accepts a callable or `None` only (global string adapter registration was removed in v2.0).

`output_signature` is a `BatchSchema` or nested mapping of `ArraySpec(shape, dtype)` leaves (dimensions may be `None`
for variable-shape arrays). Supported array dtypes are `"bool"`, `"uint8"`, `"uint16"`, `"int16"`, `"int32"`, `"int64"`,
`"float16"`, `"float32"`, `"float64"`, `"complex64"`, and `"complex128"`; `"string"` is restricted to scalar `shape=()`
metadata leaves. Admission automatically adds `metadata.example_id: ArraySpec((), "string")` and fails if a reader or
adapter emits a conflicting `example_id`. The optional `validate(sample)` callback runs after adaptation and schema
validation; it must return `None` and raise on domain errors.

______________________________________________________________________

## Runnable offline image/mask example

This example creates synthetic local PNG files, admits them into a verified Arrow IPC v2 snapshot, reopens the snapshot
without the original reader, and loads a `PipelineBundle`:

```python
import hashlib
import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import justdata
import justdata.vision
from justdata.core import (
    ArraySpec,
    InventoryAsset,
    InventoryRecord,
    InventorySource,
    LoaderOptions,
)
from justdata.vision import DenseGeometryConfig, VisionSegmentationSpec
from justdata.vision.host.decode import decode_mask_png, decode_rgb_bytes


def read_pair(payloads, metadata):
    return {
        "image": decode_rgb_bytes(payloads["rgb"]),
        "mask": decode_mask_png(payloads["annotation"], dtype=np.uint8)[:, :, 0],
    }


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    assets = {}
    for role, array in {
        "rgb": np.ones((32, 32, 3), dtype=np.uint8),
        "annotation": np.zeros((32, 32), dtype=np.uint8),
    }.items():
        buf = io.BytesIO()
        Image.fromarray(array).save(buf, format="PNG")
        content = buf.getvalue()
        path = root / f"{role}.png"
        path.write_bytes(content)
        assets[role] = InventoryAsset(path, hashlib.sha256(content).hexdigest())

    source = InventorySource(
        splits={"validation": [InventoryRecord("frame/revision-1", assets)]},
        reader=read_pair,
    )
    admitted = justdata.admit_inventory(
        {"reviewed-local": source},
        {"reviewed-local": ["validation"]},
        inventory_id="synthetic-inventory-v2",
        snapshot_dir=root / "admitted",
        output_signature={
            "image": ArraySpec((None, None, 3), "uint8"),
            "mask": ArraySpec((None, None), "uint8"),
        },
    )
    reopened = justdata.open_inventory(admitted.path)
    spec = VisionSegmentationSpec(
        recorded_geometry=True,
        geometry=DenseGeometryConfig(
            class_values=(0, 1, 2),
            ignore_value=255,
            eval_long_side=32,
            patch_size=16,
        ),
        eval_canvas=(32, 32),
    )
    bundle = justdata.load_inventory(
        reopened,
        spec,
        loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
    )
    with bundle.iter_ready() as batches:
        batch = next(iter(batches))
    assert bundle.cardinality == 1
    assert batch["padding_mask"].tolist() == [True, False]
    assert reopened.report["retained_count"] == 1
```

______________________________________________________________________

## Selection, evidence, and failure codes

Pass `selection=InventoryFilter(name, version, predicate)` (or a sequence of `InventoryFilter`s) to declare intentional
filtering. Every requested record is read, SHA-256-checked, decoded, adapted, and schema/domain-validated **before**
selection; exclusion cannot hide corrupt or missing records. A filter raising an exception or returning a non-boolean
fails admission (`filter_failed`). Retaining zero records is a valid, explicitly empty snapshot.

`admitted.report` (also written to `report.json`) is JSON-serializable and includes:

- `schema` (`"justdata.inventory.v2"`), `inventory_id`, `complete`, and `selection` (`name` and `version` per filter);
- `requested_count`, `retained_count`, `excluded_count`, `excluded_counts` per filter name, and ordered `splits`
  entries;
- ordered `records` evidence with `disposition` (`"retained"` / `"excluded"`), `source`, `split`, `record_id`,
  `metadata`, and verified `assets` (`role`, `path`, `sha256`, `size_bytes`);
- `snapshot` digests for `records.arrow` and `metadata.arrow`, and `failures`.

`InventoryLoadError` exposes a structured `.issue` dictionary (with `.issue["code"]` and attribution context) and a
detached partial `.report` (`complete=False`); `error.to_dict()` returns both. Stable issue codes are
`invalid_declaration`, `invalid_splits`, `missing_source`, `missing_split`, `duplicate_id`, `invalid_schema`,
`invalid_record`, `asset_read`, `digest_mismatch`, `reader_failed`, `adapter_failed`, `filter_failed`,
`snapshot_exists`, `snapshot_io`, `snapshot_digest_mismatch`, `invalid_snapshot`, and `unsupported_v1_format`.

`AdmittedInventory` implements `RecordSource`. To preserve strict declared-population accounting, `load_inventory`
exposes no `pre_filter` parameter (passing `pre_filter=` raises `TypeError`), and `load` and `load_replay_epoch` reject
`pre_filter` with `ValueError` whenever any input source is an `AdmittedInventory`.

______________________________________________________________________

## Arrow IPC v2 storage layout

Both `justdata.inventory.v2` snapshots and `justdata.cache.v2` caches share the uncompressed Arrow IPC layout managed by
`justdata.core._storage`:

- **`manifest.json`:** Canonical JSON manifest recording `schema`, `count`, byte sizes, SHA-256 digests, `fingerprint`,
  `metadata_columns`, and positional `columns` with `list[str]` PyTree paths.
- **`metadata.arrow`:** Single-RecordBatch uncompressed Arrow IPC file storing scalar `metadata` leaves (`large_utf8`,
  `bool`, `int64`, `float64`) for fast vectorized scans and $O(1)$ main-process `get_record_metadata(idx)` joins without
  opening `records.arrow`.
- **`records.arrow`:** Uncompressed Arrow IPC file (`record_batch_size=256`) storing non-`metadata` ndarray leaves under
  positional columns (`col_0`, `col_1`, ...) of type `struct<data: large_binary, shape: list<item: int64>>` holding
  C-contiguous little-endian raw bytes.
- **`report.json`:** Written and SHA-256-bound into `manifest.json` for `justdata.inventory.v2` snapshots;
  `open_inventory` requires that binding and raises `InventoryLoadError` (`"invalid_snapshot"`) when the manifest
  `fingerprint` is empty, independent of `verify_sha256`.

Storage safety rules:

- **Atomic publishing:** Writers stage into a sibling temp directory under non-blocking `filelock` and publish via
  atomic `os.replace`. In-place mutation of `records.arrow` is forbidden (protecting memory-mapped workers from
  `SIGBUS`). `admit_inventory` fails with `snapshot_exists` if `snapshot_dir` already exists.
- **Main-process verification & lazy worker `mmap`:** `open_inventory` (default `verify_sha256=True`) and
  `inspect_cache` perform full byte-size and SHA-256 verification once in the main process before spawning workers.
  `CachePolicy` opens run fast manifest, byte-size, Arrow magic/footer, and Arrow schema checks plus first/last
  `records.arrow` `RecordBatch` row-count checks, without re-hashing payloads. `ArrowRecordStore` pickles only
  `(path, manifest, mmap)` and `AdmittedInventory` pickles `(path, report, manifest, schema.to_dict(), mmap)`, opening
  memory-mapped readers lazily inside each worker. Pass `mmap=False` on network filesystems where memory mapping is
  unsafe.
- **Fail-fast v1 rejection:** Opening a `records.tfrecord` file, or a directory holding `records.tfrecord` or a
  `manifest.json` whose `schema` is `justdata.inventory.v1`, `justdata.cache.v1`, or any other `justdata.*.v1` name
  raises `InventoryLoadError` (`issue["code"] == "unsupported_v1_format"`) or `CacheError`
  (`code == "unsupported_v1_format"`), and `inspect_cache(path)` returns `{"state": "unsupported_v1_format", ...}`.

______________________________________________________________________

## Stage-typed Arrow IPC caches

`CachePolicy` configures eager, quota-bounded local-SSD caching in `justdata.load`, `justdata.load_inventory`, and
`justdata.load_replay_epoch`:

```python
from pathlib import Path

import justdata
from justdata.core import CachePolicy, LoaderOptions, inspect_cache

policy = CachePolicy(
    Path("/local_ssd/justdata-cache/cifar-eval"),
    cutpoint="auto",
    max_bytes=4 * 1024**3,
    max_examples=100_000,
    mmap=True,
    allow_stochastic_freeze=False,
)

bundle = justdata.load_inventory(
    admitted,
    spec,
    loader_options=LoaderOptions(global_batch_size=64, mode="eval"),
    cache=policy,
)
assert inspect_cache(policy.path)["state"] == "complete"
```

Cutpoint resolution (`cutpoint="auto"` selects the latest deterministic boundary automatically):

| Cutpoint            | Materialized output                                                                                                              | Auto-selected when                                                                                                               |
| :------------------ | :------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------- |
| `host_preprocessed` | Output of `HostStage.preprocess` (decoded RGB images, resampled audio).                                                          | `HostStage.augment` contains any `is_stochastic=True` op (typical training pipelines).                                           |
| `host_ready`        | Output of full `HostStage` (still compact `uint8` for vision).                                                                   | Deterministic vision pipelines, or deterministic-host acoustic pipelines with pre-STFT mixing (`WavMix` or `ASTMixWaveformsOp`). |
| `device_frontend`   | Output of `DeviceStage` prefix through `"device_frontend"` (unbatched, `padding_mask == False` stripped via `justdata.jax.etl`). | Deterministic-host acoustic pipelines without pre-STFT mixing (`WavMix` or `ASTMixWaveformsOp`).                                 |

Key caching contracts:

- **Eager canonical materialization:** All caches materialize eagerly in canonical `0..N-1` per-sample order before
  shuffled/sharded iteration begins. Reloading a cache still performs dynamic shuffling, block-interleaved sharding,
  batching, and tail padding.
- **Narrow upstream fingerprints:** Cache fingerprints hash only
  `(schema, source_digest, pre_filter_digest, upstream_stage_plan_json, upstream_backend_versions, cutpoint)` — changing
  training seed, `num_workers`, `global_batch_size`, device count, or downstream device augmentations (`Mixup`,
  `SpecAugment`) never invalidates an upstream deterministic cache.
- **Stochastic freeze guard:** Requesting a cutpoint downstream of any `is_stochastic=True` op raises
  `CacheError(code="stochastic_upstream")` unless `allow_stochastic_freeze=True`. When frozen, eager materialization
  binds `"stochastic_freeze": {"run_seed": run_seed, "epoch": 0, "view": view}` into the cache fingerprint and
  `iter_*(epoch != 0)` raises `ValueError`. A frozen stochastic `host_preprocess` at `"host_preprocessed"` leaves
  `host_augment` on its full-pipeline host `op_index` (`HostStage.op_index_offset`), so epoch 0 of the cached bundle
  reproduces the uncached run exactly.
- **Multi-host behavior:** Every cutpoint, `"device_frontend"` included, can build independently on node-local SSD (each
  host materializes the full cache) or reuse pre-materialized shared caches; simultaneous misses from multiple hosts on
  the same shared cache path fail fast with `CacheError(code="concurrent_multihost_build")`. Build caches on node-local
  SSD or pre-materialize once before launching multi-host jobs.
- **Structured error codes (`CacheError.code`):** `"unsupported_v1_format"`, `"stochastic_upstream"`, `"incompatible"`,
  `"quota_exceeded"`, `"concurrent_multihost_build"`, `"invalid_cutpoint"`, `"invalid_path"`, and `"corrupt"`.

______________________________________________________________________

## Deterministic epoch replay

`justdata.load_replay_epoch` binds any random-access `RecordSource` (including `AdmittedInventory`, `hf:`, `hf_audio:`,
`dcase2025:`, `wilds:`, `zenodo:`, or local file sources) to an explicit committed-batch cursor in $O(1)$ time via
block-interleaved global-batch sharding:

```python
import justdata
from justdata.core import (
    LoaderOptions,
    MetadataSidecar,
    ReplayState,
    count_real_examples,
)

admitted = justdata.open_inventory(snapshot_dir)
# Use None at epoch start.
saved_state = ReplayState.from_json(saved_checkpoint["data_state"])

replay = justdata.load_replay_epoch(
    admitted,
    None,
    spec,
    loader_options=LoaderOptions(
        global_batch_size=32,
        mode="train",
        seed=17,
        view=saved_state.view,
        metadata_mode="numeric_only",
    ),
    epoch=saved_state.epoch,
    state=saved_state,
    sidecar=MetadataSidecar.from_inventory(admitted),
)
bundle = replay.bundle
state = replay.state

with bundle.iter_device(sharding=sharding) as batches:
    for raw_batch in batches:
        batch = train_step(raw_batch, bundle.run_key)  # caller-owned fused update
        real_rows = count_real_examples(raw_batch)
        state = state.with_next_batch(state.next_batch + 1)
        save_checkpoint(model, optimizer, data_state=state.to_json())
```

Replay invariants:

- **Bound epoch and cursor:** `ReplayEpoch(bundle, state, remaining_batches, remaining_examples)` binds `bundle` to
  `(state.epoch, start_batch=state.next_batch)`. `bundle.cardinality` remains `total_batches`, resumed
  `batch["batch_index"]` starts at `state.next_batch`, and `iter_*(epoch=None)` uses `state.epoch` (passing a different
  `epoch` raises `ReplayError(status="invalid_replay_cursor", reason="epoch_mismatch")`).
- **Self-contained PRNG:** Because host `PCG64` and device Threefry RNGs are coordinate-addressed from
  `(run_seed, epoch, view, ...)` and `bundle.run_key`, `ReplayState` v2 reproduces identical host and device streams on
  resume without checkpointing running JAX keys.
- **Compatibility contract (`schema="justdata.replay.v2"`):** `ReplayState` binds `source_digest` (cryptographic
  manifest digest for `AdmittedInventory`, cache/metadata fingerprint for unadmitted sources), `config_digest`,
  `run_seed`, `epoch`, `view`, `global_batch_size`, `drop_remainder`, `total_batches`, `next_batch`, `mixing_scope`,
  `data_shards`, and `backend_versions`. Every field except `next_batch` must match on resume or `load_replay_epoch`
  raises `ReplayError(status="incompatible_replay", reason="state_mismatch")`.
- **Unsupported configurations & v1 rejection:** `load_replay_epoch` rejects `CachePolicy(allow_stochastic_freeze=True)`
  (`reason="stochastic_cache_freeze"`) and mutable streaming sidecars (`reason="streaming_sidecar"`; use an immutable
  `MetadataSidecar.from_inventory` / `from_metadata`). Loading a `justdata.replay.v1` JSON/dict raises
  `ReplayError(status="incompatible_replay", reason="unsupported_v1_format")`.
- **Tail batches:** Evaluation (`drop_remainder=False`) retains all real rows in the final padded batch
  (`padding_mask=True`); `count_real_examples(batch)` counts real rows across NumPy and JAX batches, and
  `ReplayEpoch.remaining_examples` reports exact unconsumed real examples.
