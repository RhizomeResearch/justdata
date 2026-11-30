"""v2.0 Equinox/JAX end-to-end training step benchmarks.

Run from the repository root:

    uv run python benchmarks/benchmark_training.py --json-out v2_report.json

Keep top-level imports strictly host-safe so spawned Grain workers unpickling
``__mp_main__`` never load ``jax``, ``equinox``, ``justdata.jax``, or device modules.

Measures isolated input throughput, host-wait latency, H2D-wait latency, device
transform latency, and fused end-to-end training step latency across:
- ``imagenet_rsb_a2_resnet50``: ImageNet-224 RSB A2 (host CPU Pillow RA/TA +
  JAX Mixup/CutMix/RandomErasing) with ResNet-50
- ``imagenet_classification_vit_b16``: ImageNet-224 classification with ViT-B/16
- ``imagenet_rsb_a2_vit_b16``: ImageNet-224 RSB A2 with ViT-B/16
- ``dinov2_10crop_vits16``: DINOv2 10-crop SSL (JAX 9x9 separable ``GaussianBlur``)
  with ViT-S/16 student+teacher
- ``dcase_32k_efficientat``: DCASE 32 kHz acoustic (JAX ``Precision.HIGHEST``
  EfficientAT STFT/LogMel + SpecAugment) with lightweight EfficientAT-MobileNet

Uses ``equinox`` (``eqx.Module`` + ``@eqx.filter_jit`` + ``eqx.filter_value_and_grad``)
when installed and falls back to an equivalent pure-JAX parameter PyTree implementation
so the benchmark also executes cleanly in the base development environment.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import gc
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from benchmark_performance import (  # noqa: E402
    READ_MODE_CHOICES,
    benchmark_input_workload,
    build_v2_bundle,
    collect_hardware_info,
    generate_jpeg_fixtures,
    generate_wav_fixtures,
    open_timed_prefetcher,
    snapshot_dev_shm,
    summarize_ms,
    wait_shm_clean,
)

TRAINING_WORKLOADS: dict[str, dict[str, Any]] = {
    "imagenet_rsb_a2_resnet50": {
        "model": "resnet50",
        "num_classes": 1000,
        "input_workload": "imagenet_rsb_a2",
    },
    "imagenet_classification_vit_b16": {
        "model": "vit_b16",
        "num_classes": 1000,
        "input_workload": "imagenet_classification",
    },
    "imagenet_rsb_a2_vit_b16": {
        "model": "vit_b16",
        "num_classes": 1000,
        "input_workload": "imagenet_rsb_a2",
    },
    "dinov2_10crop_vits16": {
        "model": "dinov2_vits16",
        "num_classes": 1024,
        "input_workload": "dinov2_10crop",
    },
    "dcase_32k_efficientat": {
        "model": "efficientat_mn",
        "num_classes": 10,
        "input_workload": "dcase_32k_efficientat",
    },
}

DEFAULT_TRAINING_WORKLOADS: tuple[str, ...] = (
    "imagenet_rsb_a2_resnet50",
    "imagenet_classification_vit_b16",
    "dinov2_10crop_vits16",
    "dcase_32k_efficientat",
)


def _resolve_precision(requested: str, hardware: dict[str, Any]) -> str:
    if requested != "auto":
        return requested
    backend = hardware.get("jax_backend", "cpu")
    if backend == "tpu":
        return "bf16"
    if backend == "gpu":
        gpu_name = str(hardware.get("gpu_nvidia_smi", "")).upper()
        if any(tag in gpu_name for tag in ("T4", "V100", "P100")):
            return "fp16"
        return "bf16"
    return "fp32"


# ---------------------------------------------------------------------------
# Minimal fused AdamW + Equinox / Pure-JAX Model Factories (lazy JAX imports)
# ---------------------------------------------------------------------------


def _build_training_step(
    model_name: str,
    *,
    device_transform: Callable[..., Any] | None,
    precision: str,
    num_classes: int,
    seed: int = 0,
) -> tuple[Any, Any, Callable[..., Any], int, str]:
    import jax
    import jax.numpy as jnp

    dtype_map = {
        "bf16": jnp.bfloat16,
        "fp16": jnp.float16,
        "fp32": jnp.float32,
    }
    if precision not in dtype_map:
        raise ValueError(f"Unsupported precision: {precision!r}")
    compute_dtype = dtype_map[precision]

    def init_adamw(params: Any) -> tuple[Any, Any, jax.Array]:
        m = jax.tree_util.tree_map(jnp.zeros_like, params)
        v = jax.tree_util.tree_map(jnp.zeros_like, params)
        return m, v, jnp.int32(0)

    def adamw_update(
        params: Any, grads: Any, opt_state: tuple[Any, Any, jax.Array]
    ) -> tuple[Any, tuple[Any, Any, jax.Array]]:
        m, v, step = opt_state
        step = step + 1
        b1, b2, eps, lr, wd = 0.9, 0.999, 1e-8, 1e-4, 1e-2
        bc1 = 1.0 - b1 ** step.astype(jnp.float32)
        bc2 = 1.0 - b2 ** step.astype(jnp.float32)
        new_m = jax.tree_util.tree_map(lambda mi, g: b1 * mi + (1.0 - b1) * g, m, grads)
        new_v = jax.tree_util.tree_map(
            lambda vi, g: b2 * vi + (1.0 - b2) * (g * g), v, grads
        )
        new_p = jax.tree_util.tree_map(
            lambda p, mi, vi: (
                p * (1.0 - lr * wd) - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + eps)
            ),
            params,
            new_m,
            new_v,
        )
        return new_p, (new_m, new_v, step)

    def group_norm_nchw(
        x: jax.Array, w: jax.Array, b: jax.Array, groups: int = 32
    ) -> jax.Array:
        n, c, h, wd = x.shape
        g = min(groups, c)
        xf = x.astype(jnp.float32).reshape(n, g, c // g, h, wd)
        mean = jnp.mean(xf, axis=(2, 3, 4), keepdims=True)
        var = jnp.mean((xf - mean) ** 2, axis=(2, 3, 4), keepdims=True)
        xf = (xf - mean) * jax.lax.rsqrt(var + 1e-5)
        out = xf.reshape(n, c, h, wd) * w[None, :, None, None] + b[None, :, None, None]
        return out.astype(x.dtype)

    def max_pool2d_3x3_s2_p1(x: jax.Array) -> jax.Array:
        return jax.lax.reduce_window(
            x,
            -jnp.inf,
            jax.lax.max,
            window_dimensions=(1, 1, 3, 3),
            window_strides=(1, 1, 2, 2),
            padding=((0, 0), (0, 0), (1, 1), (1, 1)),
        )

    def layer_norm(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
        return ((xf - mean) * jax.lax.rsqrt(var + 1e-6) * w + b).astype(x.dtype)

    use_equinox = importlib.util.find_spec("equinox") is not None
    if use_equinox:
        import equinox as eqx

        class _TransformerBlock(eqx.Module):
            norm1_w: jax.Array
            norm1_b: jax.Array
            qkv_w: jax.Array
            qkv_b: jax.Array
            proj_w: jax.Array
            proj_b: jax.Array
            norm2_w: jax.Array
            norm2_b: jax.Array
            fc1_w: jax.Array
            fc1_b: jax.Array
            fc2_w: jax.Array
            fc2_b: jax.Array
            num_heads: int = eqx.field(static=True)
            head_dim: int = eqx.field(static=True)

            def __init__(self, dim: int, num_heads: int, mlp_ratio: int, key: Any):
                k1, k2, k3, k4 = jax.random.split(key, 4)
                self.num_heads = num_heads
                self.head_dim = dim // num_heads
                self.norm1_w = jnp.ones((dim,), dtype=jnp.float32)
                self.norm1_b = jnp.zeros((dim,), dtype=jnp.float32)
                self.qkv_w = jax.random.normal(k1, (dim, dim * 3), jnp.float32) * 0.02
                self.qkv_b = jnp.zeros((dim * 3,), dtype=jnp.float32)
                self.proj_w = jax.random.normal(k2, (dim, dim), jnp.float32) * 0.02
                self.proj_b = jnp.zeros((dim,), dtype=jnp.float32)
                self.norm2_w = jnp.ones((dim,), dtype=jnp.float32)
                self.norm2_b = jnp.zeros((dim,), dtype=jnp.float32)
                mlp_dim = dim * mlp_ratio
                self.fc1_w = jax.random.normal(k3, (dim, mlp_dim), jnp.float32) * 0.02
                self.fc1_b = jnp.zeros((mlp_dim,), dtype=jnp.float32)
                self.fc2_w = jax.random.normal(k4, (mlp_dim, dim), jnp.float32) * 0.02
                self.fc2_b = jnp.zeros((dim,), dtype=jnp.float32)

            def __call__(self, x: jax.Array) -> jax.Array:
                dt = x.dtype
                b, n, d = x.shape
                h = layer_norm(x, self.norm1_w, self.norm1_b)
                qkv = jnp.matmul(h, self.qkv_w.astype(dt)) + self.qkv_b.astype(dt)
                qkv = qkv.reshape(b, n, 3, self.num_heads, self.head_dim)
                attn = jax.nn.dot_product_attention(
                    qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                ).reshape(b, n, d)
                x = x + (
                    jnp.matmul(attn, self.proj_w.astype(dt)) + self.proj_b.astype(dt)
                )
                h2 = layer_norm(x, self.norm2_w, self.norm2_b)
                m = jax.nn.gelu(
                    jnp.matmul(h2, self.fc1_w.astype(dt)) + self.fc1_b.astype(dt)
                )
                m = jnp.matmul(m, self.fc2_w.astype(dt)) + self.fc2_b.astype(dt)
                return x + m

        class _ViT(eqx.Module):
            patch_w: jax.Array
            patch_b: jax.Array
            cls_token: jax.Array
            pos_embed: jax.Array
            blocks: tuple[_TransformerBlock, ...]
            norm_w: jax.Array
            norm_b: jax.Array
            head_w: jax.Array
            head_b: jax.Array
            patch_size: int = eqx.field(static=True)
            dim: int = eqx.field(static=True)
            grid_size: int = eqx.field(static=True)

            def __init__(
                self,
                *,
                image_size: int,
                patch_size: int,
                dim: int,
                depth: int,
                num_heads: int,
                num_classes: int,
                key: Any,
            ):
                self.patch_size = patch_size
                self.dim = dim
                self.grid_size = image_size // patch_size
                n_patches = self.grid_size * self.grid_size
                keys = jax.random.split(key, depth + 4)
                self.patch_w = (
                    jax.random.normal(
                        keys[0], (dim, 3, patch_size, patch_size), jnp.float32
                    )
                    * 0.02
                )
                self.patch_b = jnp.zeros((dim,), dtype=jnp.float32)
                self.cls_token = (
                    jax.random.normal(keys[1], (1, 1, dim), jnp.float32) * 0.02
                )
                self.pos_embed = (
                    jax.random.normal(keys[2], (1, n_patches + 1, dim), jnp.float32)
                    * 0.02
                )
                self.blocks = tuple(
                    _TransformerBlock(dim, num_heads, 4, keys[3 + i])
                    for i in range(depth)
                )
                self.norm_w = jnp.ones((dim,), dtype=jnp.float32)
                self.norm_b = jnp.zeros((dim,), dtype=jnp.float32)
                self.head_w = (
                    jax.random.normal(keys[-1], (dim, num_classes), jnp.float32) * 0.02
                )
                self.head_b = jnp.zeros((num_classes,), dtype=jnp.float32)

            def __call__(self, x_nchw: jax.Array) -> jax.Array:
                x = x_nchw.astype(compute_dtype)
                b = x.shape[0]
                tok = jax.lax.conv_general_dilated(
                    x,
                    self.patch_w.astype(compute_dtype),
                    window_strides=(self.patch_size, self.patch_size),
                    padding="VALID",
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                tok = tok + self.patch_b.astype(compute_dtype)[None, :, None, None]
                gh, gw = tok.shape[2], tok.shape[3]
                tok = jnp.transpose(tok.reshape(b, self.dim, gh * gw), (0, 2, 1))
                cls = jnp.broadcast_to(
                    self.cls_token.astype(compute_dtype), (b, 1, self.dim)
                )
                if gh == self.grid_size and gw == self.grid_size:
                    pos = self.pos_embed.astype(compute_dtype)
                else:
                    cls_pos = self.pos_embed[:, :1, :]
                    grid_pos = self.pos_embed[:, 1:, :].reshape(
                        1, self.grid_size, self.grid_size, self.dim
                    )
                    grid_pos = jax.image.resize(
                        grid_pos, (1, gh, gw, self.dim), method="bilinear"
                    ).reshape(1, gh * gw, self.dim)
                    pos = jnp.concatenate([cls_pos, grid_pos], axis=1).astype(
                        compute_dtype
                    )
                seq = jnp.concatenate([cls, tok], axis=1) + pos
                for blk in self.blocks:
                    seq = blk(seq)
                cls_out = layer_norm(
                    seq[:, 0, :].astype(jnp.float32), self.norm_w, self.norm_b
                )
                return jnp.matmul(cls_out, self.head_w) + self.head_b

        class _Bottleneck(eqx.Module):
            w1: jax.Array
            gn1_w: jax.Array
            gn1_b: jax.Array
            w2: jax.Array
            gn2_w: jax.Array
            gn2_b: jax.Array
            w3: jax.Array
            gn3_w: jax.Array
            gn3_b: jax.Array
            ds_w: jax.Array | None
            ds_gn_w: jax.Array | None
            ds_gn_b: jax.Array | None
            stride: int = eqx.field(static=True)

            def __init__(
                self, in_ch: int, mid_ch: int, out_ch: int, stride: int, key: Any
            ):
                k1, k2, k3, k4 = jax.random.split(key, 4)
                self.stride = stride
                self.w1 = (
                    jax.random.normal(k1, (mid_ch, in_ch, 1, 1), jnp.float32) * 0.02
                )
                self.gn1_w = jnp.ones((mid_ch,), jnp.float32)
                self.gn1_b = jnp.zeros((mid_ch,), jnp.float32)
                self.w2 = (
                    jax.random.normal(k2, (mid_ch, mid_ch, 3, 3), jnp.float32) * 0.02
                )
                self.gn2_w = jnp.ones((mid_ch,), jnp.float32)
                self.gn2_b = jnp.zeros((mid_ch,), jnp.float32)
                self.w3 = (
                    jax.random.normal(k3, (out_ch, mid_ch, 1, 1), jnp.float32) * 0.02
                )
                self.gn3_w = jnp.ones((out_ch,), jnp.float32)
                self.gn3_b = jnp.zeros((out_ch,), jnp.float32)
                if stride != 1 or in_ch != out_ch:
                    self.ds_w = (
                        jax.random.normal(k4, (out_ch, in_ch, 1, 1), jnp.float32) * 0.02
                    )
                    self.ds_gn_w = jnp.ones((out_ch,), jnp.float32)
                    self.ds_gn_b = jnp.zeros((out_ch,), jnp.float32)
                else:
                    self.ds_w = None
                    self.ds_gn_w = None
                    self.ds_gn_b = None

            def __call__(self, x: jax.Array) -> jax.Array:
                dt = x.dtype
                h = jax.lax.conv_general_dilated(
                    x,
                    self.w1.astype(dt),
                    (1, 1),
                    "VALID",
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                h = jax.nn.relu(group_norm_nchw(h, self.gn1_w, self.gn1_b))
                h = jax.lax.conv_general_dilated(
                    h,
                    self.w2.astype(dt),
                    (self.stride, self.stride),
                    ((1, 1), (1, 1)),
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                h = jax.nn.relu(group_norm_nchw(h, self.gn2_w, self.gn2_b))
                h = jax.lax.conv_general_dilated(
                    h,
                    self.w3.astype(dt),
                    (1, 1),
                    "VALID",
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                h = group_norm_nchw(h, self.gn3_w, self.gn3_b)
                if (
                    self.ds_w is not None
                    and self.ds_gn_w is not None
                    and self.ds_gn_b is not None
                ):
                    sc = jax.lax.conv_general_dilated(
                        x,
                        self.ds_w.astype(dt),
                        (self.stride, self.stride),
                        "VALID",
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    )
                    sc = group_norm_nchw(sc, self.ds_gn_w, self.ds_gn_b)
                else:
                    sc = x
                return jax.nn.relu(h + sc)

        class _ResNet50(eqx.Module):
            stem_w: jax.Array
            stem_gn_w: jax.Array
            stem_gn_b: jax.Array
            blocks: tuple[_Bottleneck, ...]
            head_w: jax.Array
            head_b: jax.Array

            def __init__(self, key: Any, n_classes: int):
                keys = jax.random.split(key, 20)
                self.stem_w = (
                    jax.random.normal(keys[0], (64, 3, 7, 7), jnp.float32) * 0.02
                )
                self.stem_gn_w = jnp.ones((64,), jnp.float32)
                self.stem_gn_b = jnp.zeros((64,), jnp.float32)
                stages = [(64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)]
                blocks: list[_Bottleneck] = []
                in_ch = 64
                k_idx = 1
                for mid_ch, count, first_stride in stages:
                    out_ch = mid_ch * 4
                    for i in range(count):
                        blocks.append(
                            _Bottleneck(
                                in_ch,
                                mid_ch,
                                out_ch,
                                first_stride if i == 0 else 1,
                                keys[k_idx],
                            )
                        )
                        in_ch = out_ch
                        k_idx += 1
                self.blocks = tuple(blocks)
                self.head_w = (
                    jax.random.normal(keys[-1], (2048, n_classes), jnp.float32) * 0.02
                )
                self.head_b = jnp.zeros((n_classes,), jnp.float32)

            def __call__(self, x_nchw: jax.Array) -> jax.Array:
                x = x_nchw.astype(compute_dtype)
                h = jax.lax.conv_general_dilated(
                    x,
                    self.stem_w.astype(compute_dtype),
                    (2, 2),
                    ((3, 3), (3, 3)),
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                h = jax.nn.relu(group_norm_nchw(h, self.stem_gn_w, self.stem_gn_b))
                h = max_pool2d_3x3_s2_p1(h)
                for blk in self.blocks:
                    h = blk(h)
                pooled = jnp.mean(h.astype(jnp.float32), axis=(2, 3))
                return jnp.matmul(pooled, self.head_w) + self.head_b

        class _MBConv(eqx.Module):
            exp_w: jax.Array | None
            dw_w: jax.Array
            proj_w: jax.Array
            gn_w: jax.Array
            gn_b: jax.Array
            stride: tuple[int, int] = eqx.field(static=True)
            kernel: int = eqx.field(static=True)
            use_res: bool = eqx.field(static=True)
            mid_ch: int = eqx.field(static=True)

            def __init__(
                self,
                in_ch: int,
                mid_ch: int,
                out_ch: int,
                kernel: int,
                stride: tuple[int, int],
                key: Any,
            ):
                k1, k2, k3 = jax.random.split(key, 3)
                self.stride = stride
                self.kernel = kernel
                self.mid_ch = mid_ch
                self.use_res = stride == (1, 1) and in_ch == out_ch
                self.exp_w = (
                    jax.random.normal(k1, (mid_ch, in_ch, 1, 1), jnp.float32) * 0.02
                    if mid_ch != in_ch
                    else None
                )
                self.dw_w = (
                    jax.random.normal(k2, (mid_ch, 1, kernel, kernel), jnp.float32)
                    * 0.02
                )
                self.proj_w = (
                    jax.random.normal(k3, (out_ch, mid_ch, 1, 1), jnp.float32) * 0.02
                )
                self.gn_w = jnp.ones((out_ch,), jnp.float32)
                self.gn_b = jnp.zeros((out_ch,), jnp.float32)

            def __call__(self, x: jax.Array) -> jax.Array:
                dt = x.dtype
                h = x
                if self.exp_w is not None:
                    h = jax.nn.hard_swish(
                        jax.lax.conv_general_dilated(
                            h,
                            self.exp_w.astype(dt),
                            (1, 1),
                            "VALID",
                            dimension_numbers=("NCHW", "OIHW", "NCHW"),
                        )
                    )
                pad = self.kernel // 2
                h = jax.nn.hard_swish(
                    jax.lax.conv_general_dilated(
                        h,
                        self.dw_w.astype(dt),
                        self.stride,
                        ((pad, pad), (pad, pad)),
                        feature_group_count=self.mid_ch,
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    )
                )
                h = jax.lax.conv_general_dilated(
                    h,
                    self.proj_w.astype(dt),
                    (1, 1),
                    "VALID",
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                h = group_norm_nchw(h, self.gn_w, self.gn_b, groups=8)
                return x + h if self.use_res else h

        class _EfficientATMobileNet(eqx.Module):
            stem_w: jax.Array
            stem_gn_w: jax.Array
            stem_gn_b: jax.Array
            blocks: tuple[_MBConv, ...]
            conv_head_w: jax.Array
            fc_w: jax.Array
            fc_b: jax.Array

            def __init__(self, key: Any, n_classes: int):
                cfg = [
                    (16, 16, 16, 3, (1, 1)),
                    (16, 64, 24, 3, (2, 2)),
                    (24, 72, 24, 3, (1, 1)),
                    (24, 72, 40, 5, (2, 2)),
                    (40, 120, 40, 5, (1, 1)),
                    (40, 120, 40, 5, (1, 1)),
                    (40, 240, 80, 3, (2, 2)),
                    (80, 200, 80, 3, (1, 1)),
                    (80, 184, 80, 3, (1, 1)),
                    (80, 184, 80, 3, (1, 1)),
                    (80, 480, 112, 3, (1, 1)),
                    (112, 672, 112, 3, (1, 1)),
                    (112, 672, 160, 5, (2, 2)),
                    (160, 960, 160, 5, (1, 1)),
                    (160, 960, 160, 5, (1, 1)),
                ]
                keys = jax.random.split(key, len(cfg) + 4)
                self.stem_w = (
                    jax.random.normal(keys[0], (16, 1, 3, 3), jnp.float32) * 0.02
                )
                self.stem_gn_w = jnp.ones((16,), jnp.float32)
                self.stem_gn_b = jnp.zeros((16,), jnp.float32)
                self.blocks = tuple(
                    _MBConv(ic, mc, oc, k, s, keys[1 + i])
                    for i, (ic, mc, oc, k, s) in enumerate(cfg)
                )
                self.conv_head_w = (
                    jax.random.normal(keys[-2], (960, 160, 1, 1), jnp.float32) * 0.02
                )
                self.fc_w = (
                    jax.random.normal(keys[-1], (960, n_classes), jnp.float32) * 0.02
                )
                self.fc_b = jnp.zeros((n_classes,), jnp.float32)

            def __call__(self, x_bcft: jax.Array) -> jax.Array:
                x = x_bcft.astype(compute_dtype)
                h = jax.lax.conv_general_dilated(
                    x,
                    self.stem_w.astype(compute_dtype),
                    (2, 2),
                    ((1, 1), (1, 1)),
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
                h = jax.nn.hard_swish(
                    group_norm_nchw(h, self.stem_gn_w, self.stem_gn_b, groups=8)
                )
                for blk in self.blocks:
                    h = blk(h)
                h = jax.nn.hard_swish(
                    jax.lax.conv_general_dilated(
                        h,
                        self.conv_head_w.astype(compute_dtype),
                        (1, 1),
                        "VALID",
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    )
                )
                pooled = jnp.mean(h.astype(jnp.float32), axis=(2, 3))
                return jnp.matmul(pooled, self.fc_w) + self.fc_b

        key = jax.random.key(seed)
        if model_name == "dinov2_vits16":
            k1, k2 = jax.random.split(key)
            student = _ViT(
                image_size=224,
                patch_size=16,
                dim=384,
                depth=12,
                num_heads=6,
                num_classes=num_classes,
                key=k1,
            )
            teacher = _ViT(
                image_size=224,
                patch_size=16,
                dim=384,
                depth=12,
                num_heads=6,
                num_classes=num_classes,
                key=k2,
            )
            params, static = eqx.partition(student, eqx.is_array)
            opt_state = init_adamw(params)

            @eqx.filter_jit
            def dinov2_step(p, opt, batch, step_key):
                if device_transform is not None:
                    batch = device_transform(batch, step_key)
                gc_x = batch["global_crops"]
                lc_x = batch["local_crops"]
                b, ng = gc_x.shape[:2]
                nl = lc_x.shape[1]
                gc_flat = gc_x.reshape(b * ng, *gc_x.shape[2:])
                lc_flat = lc_x.reshape(b * nl, *lc_x.shape[2:])
                t_logits = jax.lax.stop_gradient(teacher(gc_flat).reshape(b, ng, -1))
                t_probs = jax.nn.softmax(t_logits.astype(jnp.float32) / 0.04, axis=-1)
                t_mean = jnp.mean(t_probs, axis=1, keepdims=True)

                def loss_fn(cur_p):
                    s_model = eqx.combine(cur_p, static)
                    s_g = s_model(gc_flat).reshape(b, ng, -1)
                    s_l = s_model(lc_flat).reshape(b, nl, -1)
                    s_all = jnp.concatenate([s_g, s_l], axis=1)
                    s_logp = jax.nn.log_softmax(
                        s_all.astype(jnp.float32) / 0.1, axis=-1
                    )
                    return -jnp.mean(jnp.sum(t_mean * s_logp, axis=-1))

                loss, grads = eqx.filter_value_and_grad(loss_fn)(p)
                p, opt = adamw_update(p, grads, opt)
                return p, opt, loss

            n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
            return params, opt_state, dinov2_step, n_params, "equinox"

        if model_name == "vit_b16":
            model: Any = _ViT(
                image_size=224,
                patch_size=16,
                dim=768,
                depth=12,
                num_heads=12,
                num_classes=num_classes,
                key=key,
            )
        elif model_name == "resnet50":
            model = _ResNet50(key, num_classes)
        elif model_name == "efficientat_mn":
            model = _EfficientATMobileNet(key, num_classes)
        else:
            raise ValueError(f"Unknown model: {model_name!r}")

        params, static = eqx.partition(model, eqx.is_array)
        opt_state = init_adamw(params)

        @eqx.filter_jit
        def cls_step(p, opt, batch, step_key):
            if device_transform is not None:
                batch = device_transform(batch, step_key)
            x = batch["image"] if "image" in batch else batch["features"]
            y = batch["label"]

            def loss_fn(cur_p):
                m = eqx.combine(cur_p, static)
                logits = m(x)
                log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
                if y.ndim == 2:
                    return -jnp.mean(
                        jnp.sum(y.astype(jnp.float32) * log_probs, axis=-1)
                    )
                oh = jax.nn.one_hot(y.astype(jnp.int32), num_classes)
                return -jnp.mean(jnp.sum(oh * log_probs, axis=-1))

            loss, grads = eqx.filter_value_and_grad(loss_fn)(p)
            p, opt = adamw_update(p, grads, opt)
            return p, opt, loss

        n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
        return params, opt_state, cls_step, n_params, "equinox"

    # Pure-JAX fallback with identical parameter shapes and computation when equinox is absent.
    key = jax.random.key(seed)

    def _init_vit_params(
        dim: int, depth: int, n_cls: int, k: Any, image_size: int = 224, patch: int = 16
    ) -> dict[str, Any]:
        grid = image_size // patch
        ks = jax.random.split(k, depth * 4 + 4)
        blocks = []
        for i in range(depth):
            b0 = 3 + i * 4
            blocks.append(
                {
                    "n1w": jnp.ones((dim,), jnp.float32),
                    "n1b": jnp.zeros((dim,), jnp.float32),
                    "qkv_w": jax.random.normal(ks[b0], (dim, dim * 3), jnp.float32)
                    * 0.02,
                    "qkv_b": jnp.zeros((dim * 3,), jnp.float32),
                    "proj_w": jax.random.normal(ks[b0 + 1], (dim, dim), jnp.float32)
                    * 0.02,
                    "proj_b": jnp.zeros((dim,), jnp.float32),
                    "n2w": jnp.ones((dim,), jnp.float32),
                    "n2b": jnp.zeros((dim,), jnp.float32),
                    "fc1_w": jax.random.normal(ks[b0 + 2], (dim, dim * 4), jnp.float32)
                    * 0.02,
                    "fc1_b": jnp.zeros((dim * 4,), jnp.float32),
                    "fc2_w": jax.random.normal(ks[b0 + 3], (dim * 4, dim), jnp.float32)
                    * 0.02,
                    "fc2_b": jnp.zeros((dim,), jnp.float32),
                }
            )
        return {
            "patch_w": jax.random.normal(ks[0], (dim, 3, patch, patch), jnp.float32)
            * 0.02,
            "patch_b": jnp.zeros((dim,), jnp.float32),
            "cls": jax.random.normal(ks[1], (1, 1, dim), jnp.float32) * 0.02,
            "pos": jax.random.normal(ks[2], (1, grid * grid + 1, dim), jnp.float32)
            * 0.02,
            "blocks": tuple(blocks),
            "nw": jnp.ones((dim,), jnp.float32),
            "nb": jnp.zeros((dim,), jnp.float32),
            "hw": jax.random.normal(ks[-1], (dim, n_cls), jnp.float32) * 0.02,
            "hb": jnp.zeros((n_cls,), jnp.float32),
        }

    def _apply_vit(
        p: dict[str, Any],
        x_nchw: jax.Array,
        *,
        dim: int,
        num_heads: int,
        patch: int = 16,
        grid: int = 14,
    ) -> jax.Array:
        x = x_nchw.astype(compute_dtype)
        b = x.shape[0]
        tok = jax.lax.conv_general_dilated(
            x,
            p["patch_w"].astype(compute_dtype),
            (patch, patch),
            "VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
        tok = tok + p["patch_b"].astype(compute_dtype)[None, :, None, None]
        gh, gw = tok.shape[2], tok.shape[3]
        tok = jnp.transpose(tok.reshape(b, dim, gh * gw), (0, 2, 1))
        cls = jnp.broadcast_to(p["cls"].astype(compute_dtype), (b, 1, dim))
        if gh == grid and gw == grid:
            pos = p["pos"].astype(compute_dtype)
        else:
            cls_pos = p["pos"][:, :1, :]
            grid_pos = jax.image.resize(
                p["pos"][:, 1:, :].reshape(1, grid, grid, dim),
                (1, gh, gw, dim),
                method="bilinear",
            ).reshape(1, gh * gw, dim)
            pos = jnp.concatenate([cls_pos, grid_pos], axis=1).astype(compute_dtype)
        seq = jnp.concatenate([cls, tok], axis=1) + pos
        hd = dim // num_heads
        for blk in p["blocks"]:
            dt = seq.dtype
            h = layer_norm(seq, blk["n1w"], blk["n1b"])
            qkv = jnp.matmul(h, blk["qkv_w"].astype(dt)) + blk["qkv_b"].astype(dt)
            qkv = qkv.reshape(b, seq.shape[1], 3, num_heads, hd)
            attn = jax.nn.dot_product_attention(
                qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            ).reshape(b, seq.shape[1], dim)
            seq = seq + (
                jnp.matmul(attn, blk["proj_w"].astype(dt)) + blk["proj_b"].astype(dt)
            )
            h2 = layer_norm(seq, blk["n2w"], blk["n2b"])
            m = jax.nn.gelu(
                jnp.matmul(h2, blk["fc1_w"].astype(dt)) + blk["fc1_b"].astype(dt)
            )
            seq = seq + (
                jnp.matmul(m, blk["fc2_w"].astype(dt)) + blk["fc2_b"].astype(dt)
            )
        cls_out = layer_norm(seq[:, 0, :].astype(jnp.float32), p["nw"], p["nb"])
        return jnp.matmul(cls_out, p["hw"]) + p["hb"]

    if model_name == "dinov2_vits16":
        k1, k2 = jax.random.split(key)
        s_params = _init_vit_params(384, 12, num_classes, k1)
        t_params = _init_vit_params(384, 12, num_classes, k2)
        opt_state = init_adamw(s_params)

        @jax.jit
        def dinov2_jax_step(p, opt, batch, step_key):
            if device_transform is not None:
                batch = device_transform(batch, step_key)
            gc_x = batch["global_crops"]
            lc_x = batch["local_crops"]
            b, ng = gc_x.shape[:2]
            nl = lc_x.shape[1]
            gc_flat = gc_x.reshape(b * ng, *gc_x.shape[2:])
            lc_flat = lc_x.reshape(b * nl, *lc_x.shape[2:])
            t_logits = jax.lax.stop_gradient(
                _apply_vit(t_params, gc_flat, dim=384, num_heads=6).reshape(b, ng, -1)
            )
            t_mean = jnp.mean(
                jax.nn.softmax(t_logits.astype(jnp.float32) / 0.04, axis=-1),
                axis=1,
                keepdims=True,
            )

            def loss_fn(cur_p):
                s_g = _apply_vit(cur_p, gc_flat, dim=384, num_heads=6).reshape(
                    b, ng, -1
                )
                s_l = _apply_vit(cur_p, lc_flat, dim=384, num_heads=6).reshape(
                    b, nl, -1
                )
                s_all = jnp.concatenate([s_g, s_l], axis=1)
                s_logp = jax.nn.log_softmax(s_all.astype(jnp.float32) / 0.1, axis=-1)
                return -jnp.mean(jnp.sum(t_mean * s_logp, axis=-1))

            loss, grads = jax.value_and_grad(loss_fn)(p)
            p, opt = adamw_update(p, grads, opt)
            return p, opt, loss

        n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(s_params))
        return s_params, opt_state, dinov2_jax_step, n_params, "jax"

    if model_name == "vit_b16":
        params: Any = _init_vit_params(768, 12, num_classes, key)

        def forward_fn(p: Any, x: jax.Array) -> jax.Array:
            return _apply_vit(p, x, dim=768, num_heads=12)

    elif model_name == "resnet50":
        keys = jax.random.split(key, 80)
        stages = [(64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)]
        blocks = []
        block_meta = []
        in_ch = 64
        ki = 1
        for mid_ch, count, first_stride in stages:
            out_ch = mid_ch * 4
            for i in range(count):
                s = first_stride if i == 0 else 1
                has_ds = s != 1 or in_ch != out_ch
                blk: dict[str, Any] = {
                    "w1": jax.random.normal(
                        keys[ki], (mid_ch, in_ch, 1, 1), jnp.float32
                    )
                    * 0.02,
                    "gn1_w": jnp.ones((mid_ch,), jnp.float32),
                    "gn1_b": jnp.zeros((mid_ch,), jnp.float32),
                    "w2": jax.random.normal(
                        keys[ki + 1], (mid_ch, mid_ch, 3, 3), jnp.float32
                    )
                    * 0.02,
                    "gn2_w": jnp.ones((mid_ch,), jnp.float32),
                    "gn2_b": jnp.zeros((mid_ch,), jnp.float32),
                    "w3": jax.random.normal(
                        keys[ki + 2], (out_ch, mid_ch, 1, 1), jnp.float32
                    )
                    * 0.02,
                    "gn3_w": jnp.ones((out_ch,), jnp.float32),
                    "gn3_b": jnp.zeros((out_ch,), jnp.float32),
                }
                if has_ds:
                    blk["ds_w"] = (
                        jax.random.normal(
                            keys[ki + 3], (out_ch, in_ch, 1, 1), jnp.float32
                        )
                        * 0.02
                    )
                    blk["ds_gn_w"] = jnp.ones((out_ch,), jnp.float32)
                    blk["ds_gn_b"] = jnp.zeros((out_ch,), jnp.float32)
                blocks.append(blk)
                block_meta.append((s, has_ds))
                in_ch = out_ch
                ki += 4
        params = {
            "stem_w": jax.random.normal(keys[0], (64, 3, 7, 7), jnp.float32) * 0.02,
            "stem_gn_w": jnp.ones((64,), jnp.float32),
            "stem_gn_b": jnp.zeros((64,), jnp.float32),
            "blocks": tuple(blocks),
            "hw": jax.random.normal(keys[-1], (2048, num_classes), jnp.float32) * 0.02,
            "hb": jnp.zeros((num_classes,), jnp.float32),
        }

        def forward_fn(p: Any, x: jax.Array) -> jax.Array:
            h = jax.lax.conv_general_dilated(
                x.astype(compute_dtype),
                p["stem_w"].astype(compute_dtype),
                (2, 2),
                ((3, 3), (3, 3)),
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            h = jax.nn.relu(group_norm_nchw(h, p["stem_gn_w"], p["stem_gn_b"]))
            h = max_pool2d_3x3_s2_p1(h)
            for blk, (s, has_ds) in zip(p["blocks"], block_meta, strict=True):
                dt = h.dtype
                y = jax.nn.relu(
                    group_norm_nchw(
                        jax.lax.conv_general_dilated(
                            h,
                            blk["w1"].astype(dt),
                            (1, 1),
                            "VALID",
                            dimension_numbers=("NCHW", "OIHW", "NCHW"),
                        ),
                        blk["gn1_w"],
                        blk["gn1_b"],
                    )
                )
                y = jax.nn.relu(
                    group_norm_nchw(
                        jax.lax.conv_general_dilated(
                            y,
                            blk["w2"].astype(dt),
                            (s, s),
                            ((1, 1), (1, 1)),
                            dimension_numbers=("NCHW", "OIHW", "NCHW"),
                        ),
                        blk["gn2_w"],
                        blk["gn2_b"],
                    )
                )
                y = group_norm_nchw(
                    jax.lax.conv_general_dilated(
                        y,
                        blk["w3"].astype(dt),
                        (1, 1),
                        "VALID",
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    ),
                    blk["gn3_w"],
                    blk["gn3_b"],
                )
                sc = (
                    group_norm_nchw(
                        jax.lax.conv_general_dilated(
                            h,
                            blk["ds_w"].astype(dt),
                            (s, s),
                            "VALID",
                            dimension_numbers=("NCHW", "OIHW", "NCHW"),
                        ),
                        blk["ds_gn_w"],
                        blk["ds_gn_b"],
                    )
                    if has_ds
                    else h
                )
                h = jax.nn.relu(y + sc)
            pooled = jnp.mean(h.astype(jnp.float32), axis=(2, 3))
            return jnp.matmul(pooled, p["hw"]) + p["hb"]

    elif model_name == "efficientat_mn":
        cfg = [
            (16, 16, 16, 3, (1, 1)),
            (16, 64, 24, 3, (2, 2)),
            (24, 72, 24, 3, (1, 1)),
            (24, 72, 40, 5, (2, 2)),
            (40, 120, 40, 5, (1, 1)),
            (40, 120, 40, 5, (1, 1)),
            (40, 240, 80, 3, (2, 2)),
            (80, 200, 80, 3, (1, 1)),
            (80, 184, 80, 3, (1, 1)),
            (80, 184, 80, 3, (1, 1)),
            (80, 480, 112, 3, (1, 1)),
            (112, 672, 112, 3, (1, 1)),
            (112, 672, 160, 5, (2, 2)),
            (160, 960, 160, 5, (1, 1)),
            (160, 960, 160, 5, (1, 1)),
        ]
        keys = jax.random.split(key, len(cfg) * 3 + 4)
        mb_blocks = []
        mb_meta = []
        for idx, (ic, mc, oc, ksz, st) in enumerate(cfg):
            b0 = 1 + idx * 3
            blk = {
                "dw_w": jax.random.normal(keys[b0 + 1], (mc, 1, ksz, ksz), jnp.float32)
                * 0.02,
                "proj_w": jax.random.normal(keys[b0 + 2], (oc, mc, 1, 1), jnp.float32)
                * 0.02,
                "gn_w": jnp.ones((oc,), jnp.float32),
                "gn_b": jnp.zeros((oc,), jnp.float32),
            }
            if mc != ic:
                blk["exp_w"] = (
                    jax.random.normal(keys[b0], (mc, ic, 1, 1), jnp.float32) * 0.02
                )
            mb_blocks.append(blk)
            mb_meta.append((mc, ksz, st, st == (1, 1) and ic == oc, mc != ic))
        params = {
            "stem_w": jax.random.normal(keys[0], (16, 1, 3, 3), jnp.float32) * 0.02,
            "stem_gn_w": jnp.ones((16,), jnp.float32),
            "stem_gn_b": jnp.zeros((16,), jnp.float32),
            "blocks": tuple(mb_blocks),
            "head_w": jax.random.normal(keys[-2], (960, 160, 1, 1), jnp.float32) * 0.02,
            "fc_w": jax.random.normal(keys[-1], (960, num_classes), jnp.float32) * 0.02,
            "fc_b": jnp.zeros((num_classes,), jnp.float32),
        }

        def forward_fn(p: Any, x: jax.Array) -> jax.Array:
            h = jax.nn.hard_swish(
                group_norm_nchw(
                    jax.lax.conv_general_dilated(
                        x.astype(compute_dtype),
                        p["stem_w"].astype(compute_dtype),
                        (2, 2),
                        ((1, 1), (1, 1)),
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    ),
                    p["stem_gn_w"],
                    p["stem_gn_b"],
                    groups=8,
                )
            )
            for blk, (mc, ksz, st, use_res, has_exp) in zip(
                p["blocks"], mb_meta, strict=True
            ):
                dt = h.dtype
                y = (
                    jax.nn.hard_swish(
                        jax.lax.conv_general_dilated(
                            h,
                            blk["exp_w"].astype(dt),
                            (1, 1),
                            "VALID",
                            dimension_numbers=("NCHW", "OIHW", "NCHW"),
                        )
                    )
                    if has_exp
                    else h
                )
                pad = ksz // 2
                y = jax.nn.hard_swish(
                    jax.lax.conv_general_dilated(
                        y,
                        blk["dw_w"].astype(dt),
                        st,
                        ((pad, pad), (pad, pad)),
                        feature_group_count=mc,
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    )
                )
                y = group_norm_nchw(
                    jax.lax.conv_general_dilated(
                        y,
                        blk["proj_w"].astype(dt),
                        (1, 1),
                        "VALID",
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                    ),
                    blk["gn_w"],
                    blk["gn_b"],
                    groups=8,
                )
                h = h + y if use_res else y
            h = jax.nn.hard_swish(
                jax.lax.conv_general_dilated(
                    h,
                    p["head_w"].astype(compute_dtype),
                    (1, 1),
                    "VALID",
                    dimension_numbers=("NCHW", "OIHW", "NCHW"),
                )
            )
            pooled = jnp.mean(h.astype(jnp.float32), axis=(2, 3))
            return jnp.matmul(pooled, p["fc_w"]) + p["fc_b"]

    else:
        raise ValueError(f"Unknown model: {model_name!r}")

    opt_state = init_adamw(params)

    @jax.jit
    def cls_jax_step(p, opt, batch, step_key):
        if device_transform is not None:
            batch = device_transform(batch, step_key)
        x = batch["image"] if "image" in batch else batch["features"]
        y = batch["label"]

        def loss_fn(cur_p):
            logits = forward_fn(cur_p, x)
            log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
            if y.ndim == 2:
                return -jnp.mean(jnp.sum(y.astype(jnp.float32) * log_probs, axis=-1))
            oh = jax.nn.one_hot(y.astype(jnp.int32), num_classes)
            return -jnp.mean(jnp.sum(oh * log_probs, axis=-1))

        loss, grads = jax.value_and_grad(loss_fn)(p)
        p, opt = adamw_update(p, grads, opt)
        return p, opt, loss

    n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    return params, opt_state, cls_jax_step, n_params, "jax"


def benchmark_training_workload(
    workload: str,
    *,
    read_mode: str,
    batch_size: int,
    warmup: int,
    steps: int,
    num_workers: int,
    precision: str,
    jpeg_paths: Sequence[str],
    wav_paths: Sequence[str],
    cache_root: Path,
    audio_duration_s: float = 10.0,
) -> dict[str, Any]:
    """Run isolated input metrics + fused Equinox/JAX end-to-end training step."""
    import jax

    meta = TRAINING_WORKLOADS[workload]
    input_workload = meta["input_workload"]

    # Measure isolated input throughput, host/H2D wait latencies, and /dev/shm usage.
    result = benchmark_input_workload(
        input_workload,
        read_mode=read_mode,
        batch_size=batch_size,
        warmup=warmup,
        steps=steps,
        num_workers=num_workers,
        jpeg_paths=jpeg_paths,
        wav_paths=wav_paths,
        cache_root=cache_root,
        audio_duration_s=audio_duration_s,
    )
    result["workload"] = workload
    result["model"] = meta["model"]
    result["precision"] = precision

    # Measure fused device_transform + Equinox/JAX forward/backward + AdamW step latency.
    total_batches = warmup + steps
    eff_prefetch = 1 if (batch_size >= 128 or "dinov2" in workload) else 2
    _, shm_before = snapshot_dev_shm()
    bundle, _ = build_v2_bundle(
        input_workload,
        read_mode=read_mode,
        batch_size=batch_size,
        total_batches=total_batches,
        num_workers=num_workers,
        jpeg_paths=jpeg_paths,
        wav_paths=wav_paths,
        cache_root=cache_root,
        audio_duration_s=audio_duration_s,
    )

    params = opt_state = train_step = dev_batch = loss = None
    peak_shm_e2e_mib = 0.0
    try:
        params, opt_state, train_step, n_params, framework = _build_training_step(
            meta["model"],
            device_transform=bundle.device_transform,
            precision=precision,
            num_classes=meta["num_classes"],
        )
        step_key = jax.random.key(0)
        step_ms: list[float] = []
        t_step_start = 0.0
        with open_timed_prefetcher(bundle, prefetch=eff_prefetch, epoch=0) as pref:
            for idx in range(total_batches):
                if idx == warmup:
                    t_step_start = time.perf_counter()
                t0 = time.perf_counter()
                dev_batch = next(pref)
                params, opt_state, loss = train_step(
                    params, opt_state, dev_batch, jax.random.fold_in(step_key, idx)
                )
                loss.block_until_ready()
                t1 = time.perf_counter()
                if idx >= warmup:
                    step_ms.append((t1 - t0) * 1000.0)
            t_step_end = time.perf_counter()
            peak_shm_e2e_mib = round(pref.peak_shm_bytes / (1024 * 1024), 2)
            e2e_host_wait = summarize_ms(
                pref.exposed_host_wait_ms[warmup : warmup + steps]
            )
            e2e_h2d_wait = summarize_ms(
                pref.exposed_h2d_wait_ms[warmup : warmup + steps]
            )
            e2e_prefetch_wait = summarize_ms(
                pref.consumer_prefetch_wait_ms[warmup : warmup + steps]
            )
            e2e_producer_host = summarize_ms(
                pref.producer_host_wait_ms[warmup : warmup + steps]
            )
            e2e_h2d_dma = summarize_ms(pref.h2d_dma_ms[warmup : warmup + steps])

        e2e_elapsed = max(t_step_end - t_step_start, 1e-9)
        result["framework"] = framework
        result["n_params"] = n_params
        result["step_samples_per_sec"] = round((steps * batch_size) / e2e_elapsed, 2)
        result["step_time"] = summarize_ms(step_ms)
        result["e2e_host_wait"] = e2e_host_wait
        result["e2e_h2d_wait"] = e2e_h2d_wait
        result["e2e_prefetch_wait"] = e2e_prefetch_wait
        result["e2e_producer_host_wait"] = e2e_producer_host
        result["e2e_h2d_dma"] = e2e_h2d_dma
    except Exception as exc:
        result["step_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    finally:
        result["peak_dev_shm_mib"] = max(result["peak_dev_shm_mib"], peak_shm_e2e_mib)
        bundle = params = opt_state = train_step = dev_batch = loss = None
        jax.clear_caches()
        gc.collect()
        leaked_e2e = wait_shm_clean(shm_before)
        result["leaked_shm_segments"] = int(result["leaked_shm_segments"]) + leaked_e2e

    return result


def _parse_int_list(raw: list[str]) -> list[int]:
    out: list[int] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    return out


def _merge_resources_report(report: dict[str, Any], res_data: dict[str, Any]) -> None:
    if res_data.get("multihost_scaling") is not None:
        report["multihost_scaling"] = res_data["multihost_scaling"]
    if res_data.get("dense_profiles"):
        report["dense_profiles"] = res_data["dense_profiles"]
    if res_data.get("cache_check") is not None:
        report["cache_check"] = res_data["cache_check"]
    res_shm = res_data.get("shm_audit", {})
    report["shm_audit"]["total_leaked_segments"] = int(
        report["shm_audit"]["total_leaked_segments"]
    ) + int(res_shm.get("total_leaked_segments", 0))
    report["shm_audit"]["peak_dev_shm_mib"] = round(
        max(
            float(report["shm_audit"]["peak_dev_shm_mib"]),
            float(res_shm.get("peak_dev_shm_mib", 0.0)),
        ),
        2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads",
        nargs="+",
        default=list(DEFAULT_TRAINING_WORKLOADS),
        choices=list(TRAINING_WORKLOADS.keys()),
    )
    parser.add_argument(
        "--read-modes",
        nargs="+",
        default=list(READ_MODE_CHOICES),
        choices=list(READ_MODE_CHOICES),
    )
    parser.add_argument("--batch-sizes", nargs="+", default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"]
    )
    parser.add_argument("--num-images", type=int, default=512)
    parser.add_argument("--num-wavs", type=int, default=128)
    parser.add_argument("--audio-duration", type=float, default=10.0)
    parser.add_argument("--fixture-dir", type=Path, default=None)
    parser.add_argument("--keep-fixtures", action="store_true")
    parser.add_argument("--merge-resources-json", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    hw = collect_hardware_info()
    is_accel = hw["jax_backend"] in ("gpu", "tpu")
    precision = _resolve_precision(args.precision, hw)
    batch_sizes = (
        _parse_int_list(args.batch_sizes)
        if args.batch_sizes is not None
        else ([64] if is_accel else [4])
    )
    num_workers = (
        args.workers
        if args.workers is not None
        else min(4, max(1, (hw["cpu_count"] or 2)))
    )

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="justdata-train-bench-")
        if args.fixture_dir is None
        else None
    )
    root_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.fixture_dir
    assert root_dir is not None
    root_dir.mkdir(parents=True, exist_ok=True)
    cache_root = root_dir / "v2_caches"
    cache_root.mkdir(parents=True, exist_ok=True)

    try:
        need_images = any(w != "dcase_32k_efficientat" for w in args.workloads)
        need_wavs = "dcase_32k_efficientat" in args.workloads
        jpeg_paths = (
            generate_jpeg_fixtures(root_dir, num_images=args.num_images, size=256)
            if need_images
            else []
        )
        wav_paths = (
            generate_wav_fixtures(
                root_dir,
                num_clips=args.num_wavs,
                sample_rate=32000,
                duration_s=args.audio_duration,
            )
            if need_wavs
            else []
        )

        entries: list[dict[str, Any]] = []
        for workload in args.workloads:
            for read_mode in args.read_modes:
                for batch_size in batch_sizes:
                    res = benchmark_training_workload(
                        workload,
                        read_mode=read_mode,
                        batch_size=batch_size,
                        warmup=args.warmup,
                        steps=args.steps,
                        num_workers=num_workers,
                        precision=precision,
                        jpeg_paths=jpeg_paths,
                        wav_paths=wav_paths,
                        cache_root=cache_root,
                        audio_duration_s=args.audio_duration,
                    )
                    entries.append(res)
                    step_msg = (
                        f"step={res['step_time']['mean_ms']:.2f}ms "
                        f"({res['step_samples_per_sec']:.1f} samp/s, "
                        f"e2e_host={res['e2e_host_wait']['mean_ms']:.2f}ms, "
                        f"e2e_h2d={res['e2e_h2d_wait']['mean_ms']:.2f}ms)"
                        if "step_time" in res
                        else f"step=ERR({res.get('step_error', 'unknown')[:70]})"
                    )
                    print(
                        f"[train] {workload} | {read_mode} | B={batch_size}: "
                        f"in={res['input_samples_per_sec']:.1f} samp/s | {step_msg} | "
                        f"shm={res['peak_dev_shm_mib']:.1f} MiB (leaked={res['leaked_shm_segments']})",
                        flush=True,
                    )

        total_leaked = sum(int(e["leaked_shm_segments"]) for e in entries)
        peak_shm = max((float(e["peak_dev_shm_mib"]) for e in entries), default=0.0)
        report: dict[str, Any] = {
            "schema_version": 2,
            "benchmark": "training",
            "justdata_version": hw["packages"].get("justdata", "unknown"),
            "tensorflow_installed": hw["tensorflow_installed"],
            "hardware": hw,
            "config": {
                "workloads": args.workloads,
                "read_modes": args.read_modes,
                "batch_sizes": batch_sizes,
                "warmup": args.warmup,
                "steps": args.steps,
                "num_workers": num_workers,
                "precision": precision,
                "audio_duration_s": args.audio_duration,
            },
            "workloads": entries,
            "shm_audit": {
                "total_leaked_segments": total_leaked,
                "peak_dev_shm_mib": round(peak_shm, 2),
            },
        }

        if args.merge_resources_json is not None:
            _merge_resources_report(
                report,
                json.loads(args.merge_resources_json.read_text(encoding="utf-8")),
            )

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Wrote training report to {args.json_out}", flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        elif not args.keep_fixtures:
            shutil.rmtree(cache_root, ignore_errors=True)


if __name__ == "__main__":
    main()
