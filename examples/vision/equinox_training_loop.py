"""Idiomatic JAX/Equinox vision training loop with fused device transforms and replay resume.

Demonstrates:
- Loading a replayable training epoch via ``justdata.load_replay_epoch`` and a preset spec
  (``VisionClassificationSpec.from_preset("cifar10").replace(num_classes=...)``).
- Explicit ``NamedSharding`` data parallelism (``jax.make_mesh`` + ``PartitionSpec("data")``)
  paired with ``topology_from_jax`` and ``epoch.bundle.iter_device(sharding=...)``.
- Fusing ``epoch.bundle.device_transform(batch, run_key)`` inside ``@eqx.filter_jit``
  (with an equivalent pure-JAX ``@jax.jit`` fallback when ``equinox`` is not installed).
- ``padding_mask``-weighted cross-entropy loss supporting both soft Mixup/CutMix targets
  and hard integer labels.
- Deterministic mid-epoch checkpointing and resume via ``ReplayState``
  (``state.with_next_batch(...)``, ``state.to_json()`` -> ``ReplayState.from_json(...)``).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np

import justdata
from justdata.core.replay import ReplayState
from justdata.core.specs import LoaderOptions
import justdata.vision  # noqa: F401
from justdata.vision.specs import VisionClassificationSpec

if TYPE_CHECKING:
    import jax


class _SyntheticVisionSource:
    """Picklable deterministic RGB image source for offline training demos."""

    def __init__(
        self,
        num_examples: int = 18,
        *,
        image_size: int = 32,
        num_classes: int = 10,
    ) -> None:
        self._num_examples = int(num_examples)
        self._image_size = int(image_size)
        self._num_classes = int(num_classes)

    def __len__(self) -> int:
        return self._num_examples

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        if not 0 <= index < self._num_examples:
            raise IndexError(index)
        return {
            "example_id": f"synthetic-{index:04d}",
            "split": "train",
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < self._num_examples:
            raise IndexError(index)
        rng = np.random.default_rng(10_000 + index)
        image = rng.integers(
            0, 256, size=(self._image_size, self._image_size, 3), dtype=np.uint8
        )
        return {
            "image": image,
            "label": np.int64(index % self._num_classes),
            "metadata": dict(self.get_record_metadata(index)),
        }

    def source_digest(self) -> str:
        payload = (
            f"synthetic_vision:{self._num_examples}:"
            f"{self._image_size}:{self._num_classes}"
        )
        return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _masked_cross_entropy(
    logits: jax.Array,
    targets: jax.Array,
    padding_mask: jax.Array,
) -> jax.Array:
    """Compute cross-entropy weighted by ``padding_mask`` for soft or hard labels."""
    import jax
    import jax.numpy as jnp

    log_probs = jax.nn.log_softmax(logits, axis=-1)
    if targets.ndim == 2:
        per_example = -jnp.sum(targets * log_probs, axis=-1)
    else:
        per_example = -log_probs[jnp.arange(logits.shape[0]), targets.astype(jnp.int32)]
    weights = padding_mask.astype(jnp.float32)
    return jnp.sum(per_example * weights) / jnp.maximum(jnp.sum(weights), 1.0)


def _init_linear_params(
    key: jax.Array,
    in_channels: int,
    num_classes: int,
) -> dict[str, jax.Array]:
    import jax
    import jax.numpy as jnp

    w_key, _ = jax.random.split(key)
    weight = jax.random.normal(w_key, (in_channels, num_classes), dtype=jnp.float32) * (
        1.0 / jnp.sqrt(float(in_channels))
    )
    bias = jnp.zeros((num_classes,), dtype=jnp.float32)
    return {"weight": weight, "bias": bias}


def _build_model_and_step(
    *,
    device_transform: Any,
    in_channels: int,
    num_classes: int,
    learning_rate: float,
    init_key: jax.Array,
):
    """Build an Equinox model + ``@eqx.filter_jit`` step, or pure-JAX fallback."""
    import jax
    import jax.numpy as jnp

    try:
        import equinox as eqx
    except ImportError:  # pragma: no cover - optional dependency
        eqx = None  # type: ignore[assignment]

    if eqx is not None:

        class PooledLinearClassifier(eqx.Module):
            weight: jax.Array
            bias: jax.Array

            def __init__(self, key: jax.Array) -> None:
                params = _init_linear_params(key, in_channels, num_classes)
                self.weight = params["weight"]
                self.bias = params["bias"]

            def __call__(self, images_nchw: jax.Array) -> jax.Array:
                pooled = jnp.mean(images_nchw, axis=(2, 3))
                return pooled @ self.weight + self.bias

        model: Any = PooledLinearClassifier(init_key)

        def loss_fn(
            curr_model: PooledLinearClassifier,
            ready: dict[str, Any],
        ) -> jax.Array:
            logits = curr_model(ready["image"])
            return _masked_cross_entropy(logits, ready["label"], ready["padding_mask"])

        @eqx.filter_jit
        def train_step(
            curr_model: PooledLinearClassifier,
            batch: dict[str, Any],
            run_key: jax.Array,
        ) -> tuple[PooledLinearClassifier, jax.Array]:
            ready = device_transform(batch, run_key)
            loss, grads = eqx.filter_value_and_grad(loss_fn)(curr_model, ready)
            updates = jax.tree_util.tree_map(
                lambda g: None if g is None else -learning_rate * g,
                grads,
            )
            return eqx.apply_updates(curr_model, updates), loss

        def extract_arrays(curr_model: PooledLinearClassifier) -> list[np.ndarray]:
            return [np.asarray(curr_model.weight), np.asarray(curr_model.bias)]

        return "equinox", model, train_step, extract_arrays

    model = _init_linear_params(init_key, in_channels, num_classes)

    def loss_fn(params: dict[str, jax.Array], ready: dict[str, Any]) -> jax.Array:
        pooled = jnp.mean(ready["image"], axis=(2, 3))
        logits = pooled @ params["weight"] + params["bias"]
        return _masked_cross_entropy(logits, ready["label"], ready["padding_mask"])

    @jax.jit
    def train_step(
        params: dict[str, jax.Array],
        batch: dict[str, Any],
        run_key: jax.Array,
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        ready = device_transform(batch, run_key)
        loss, grads = jax.value_and_grad(loss_fn)(params, ready)
        updated = jax.tree_util.tree_map(
            lambda p, g: p - learning_rate * g,
            params,
            grads,
        )
        return updated, loss

    def extract_arrays(params: dict[str, jax.Array]) -> list[np.ndarray]:
        return [np.asarray(params["weight"]), np.asarray(params["bias"])]

    return "jax-fallback", model, train_step, extract_arrays


def main() -> None:
    # Keep JAX and justdata.jax imports inside main() so spawned Grain CPU workers
    # unpickling _SyntheticVisionSource from __main__ stay isolated from device modules.
    import jax
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from justdata.jax.topology import topology_from_jax

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Optional catalog URI whose records carry an 'image' key, such as "
            "tfds:cifar10 (defaults to a synthetic offline source). Build Hub "
            "datasets with other column names via justdata.sources.from_hf(..., "
            "columns={'image': '<column>'})."
        ),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-examples", type=int, default=18)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()

    device_count = jax.device_count()
    global_batch_size = args.batch_size
    if global_batch_size % device_count != 0:
        global_batch_size = ((global_batch_size + device_count - 1) // device_count) * (
            device_count
        )

    # Use GSPMD Auto sharding so fused DeviceStage ops propagate batch-axis sharding.
    mesh = jax.make_mesh((device_count,), ("data",), axis_types=(AxisType.Auto,))
    data_sharding = NamedSharding(mesh, PartitionSpec("data"))
    topology = topology_from_jax(mesh, data_axis="data")

    source: Any = (
        args.dataset
        if args.dataset is not None
        else _SyntheticVisionSource(
            num_examples=args.num_examples,
            image_size=32,
            num_classes=args.num_classes,
        )
    )
    split = args.split if args.dataset is not None else None
    spec = VisionClassificationSpec.from_preset("cifar10").replace(
        num_classes=args.num_classes,
    )
    # Use drop_remainder=False so the final batch exercises padding_mask-weighted loss.
    loader_options = LoaderOptions(
        global_batch_size=global_batch_size,
        mode="train",
        seed=args.seed,
        num_workers=args.num_workers,
        drop_remainder=False,
        metadata_mode="numeric_only",
    )

    epoch = justdata.load_replay_epoch(
        source,
        spec,
        split=split,
        loader_options=loader_options,
        epoch=0,
        topology=topology,
    )
    init_key = jax.random.key(args.seed)
    backend, model, train_step, extract_arrays = _build_model_and_step(
        device_transform=epoch.bundle.device_transform,
        in_channels=3,
        num_classes=args.num_classes,
        learning_rate=args.learning_rate,
        init_key=init_key,
    )

    pause_after = max(1, epoch.bundle.cardinality // 2)
    state = epoch.state
    resumed_losses: list[float] = []

    with epoch.bundle.iter_device(sharding=data_sharding) as batches:
        for batch in batches:
            model, loss = train_step(model, batch, epoch.bundle.run_key)
            resumed_losses.append(float(loss))
            state = state.with_next_batch(state.next_batch + 1)
            if state.next_batch >= pause_after:
                break

    # Persist and restore the committed-batch ReplayState mid-epoch.
    checkpoint_json = state.to_json()
    restored_state = ReplayState.from_json(checkpoint_json)
    resumed_epoch = justdata.load_replay_epoch(
        source,
        spec,
        split=split,
        loader_options=loader_options,
        epoch=0,
        state=restored_state,
        topology=topology,
    )
    state = resumed_epoch.state
    with resumed_epoch.bundle.iter_device(sharding=data_sharding) as batches:
        for batch in batches:
            model, loss = train_step(model, batch, resumed_epoch.bundle.run_key)
            resumed_losses.append(float(loss))
            state = state.with_next_batch(state.next_batch + 1)

    # Verify the paused+resumed epoch matches an uninterrupted epoch bit-for-bit.
    ref_epoch = justdata.load_replay_epoch(
        source,
        spec,
        split=split,
        loader_options=loader_options,
        epoch=0,
        topology=topology,
    )
    _, ref_model, ref_step, _ = _build_model_and_step(
        device_transform=ref_epoch.bundle.device_transform,
        in_channels=3,
        num_classes=args.num_classes,
        learning_rate=args.learning_rate,
        init_key=init_key,
    )
    ref_losses: list[float] = []
    with ref_epoch.bundle.iter_device(sharding=data_sharding) as batches:
        for batch in batches:
            ref_model, loss = ref_step(ref_model, batch, ref_epoch.bundle.run_key)
            ref_losses.append(float(loss))

    for arr_resumed, arr_ref in zip(
        extract_arrays(model), extract_arrays(ref_model), strict=True
    ):
        np.testing.assert_allclose(arr_resumed, arr_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(resumed_losses, ref_losses, rtol=1e-6, atol=1e-6)

    print(
        f"backend={backend} devices={device_count} batches={state.total_batches} "
        f"paused_at={pause_after} final_cursor={state.next_batch} "
        f"final_loss={resumed_losses[-1]:.4f} replay_verified=True"
    )


if __name__ == "__main__":
    main()
