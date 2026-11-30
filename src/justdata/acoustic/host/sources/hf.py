"""Lazy-mmap Hugging Face audio RecordSource forcing ``Audio(decode=False)``.

Keeps ``soundfile``, ``soxr``, and ``av`` imports strictly deferred to record-decode
and resample calls so importing ``justdata.acoustic.host.sources.hf`` in an
``[hf]``-only environment requires only ``datasets`` (and zero ``jax``, ``jaxlib``,
``scipy``, ``tensorflow``, ``torch``, ``torchcodec``, ``soundfile``, or ``soxr``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import operator
import os
from pathlib import Path
from typing import Any

import numpy as np

from justdata.acoustic.host.adapters import LayoutHint
from justdata.acoustic.host.sources import source_cache_dir
from justdata.core.executed_config import canonical_config_json

_HF_AUDIO_PREFIX = "hf_audio:"


def _import_datasets() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required for hf_audio: source loading. "
            "Install justdata with the hf extra."
        ) from exc
    return datasets


def _normalize_index(index: Any, length: int) -> int:
    if isinstance(index, (bool, np.bool_)):
        raise TypeError("Record index must be an integer, not bool.")
    try:
        idx = operator.index(index)
    except TypeError as exc:
        raise TypeError(
            f"Record index must be an integer; got {type(index).__name__}."
        ) from exc
    if idx < 0:
        idx += length
    if idx < 0 or idx >= length:
        raise IndexError(
            f"Record index {index} out of range for source of length {length}."
        )
    return idx


def _force_undecoded_audio_column(
    ds_hf: Any,
    audio_column: str,
    *,
    datasets_mod: Any | None = None,
) -> Any:
    """Cast the HF audio column to ``Audio(decode=False)`` so ``torchcodec`` is never invoked."""
    cast_column = getattr(ds_hf, "cast_column", None)
    if not callable(cast_column):
        return ds_hf

    if datasets_mod is None:
        try:
            datasets_mod = _import_datasets()
        except ImportError:
            return ds_hf

    audio_feature_cls = getattr(datasets_mod, "Audio", None)
    if audio_feature_cls is None:
        return ds_hf

    features = getattr(ds_hf, "features", None)
    if features is not None:
        if audio_column not in features:
            return ds_hf
        feat = features[audio_column]
        if isinstance(feat, audio_feature_cls):
            if getattr(feat, "decode", True):
                return ds_hf.cast_column(audio_column, audio_feature_cls(decode=False))
        return ds_hf

    col_names = getattr(ds_hf, "column_names", None) or ()
    if audio_column in col_names:
        return ds_hf.cast_column(audio_column, audio_feature_cls(decode=False))
    return ds_hf


def _hf_example_id(raw_id: Any, idx: int) -> str:
    """Use the row index for missing or null ids so worker and sidecar row ids agree."""
    return str(idx) if raw_id is None else str(raw_id)


def _extract_hf_metadata_without_decode(
    ds_hf: Any,
    audio_column: str,
    idx: int,
) -> tuple[str, str]:
    """Read ``(example_id, filename)`` from an Arrow table or decode=False row without decoding audio."""
    table = getattr(ds_hf, "data", None)
    if table is not None and hasattr(table, "column_names"):
        col_names = table.column_names
        example_id = str(idx)
        filename = ""
        if "id" in col_names:
            try:
                example_id = _hf_example_id(table.column("id")[idx].as_py(), idx)
            except Exception:
                pass
        if audio_column in col_names:
            try:
                cell = table.column(audio_column)[idx].as_py()
                if isinstance(cell, Mapping):
                    raw_path = cell.get("path")
                    if raw_path:
                        filename = Path(str(raw_path).replace("\\", "/")).name
                elif isinstance(cell, str):
                    filename = Path(cell.replace("\\", "/")).name
            except Exception:
                pass
        return example_id, filename

    try:
        row = ds_hf[idx]
    except Exception:
        return str(idx), ""
    if not isinstance(row, Mapping):
        return str(idx), ""
    example_id = _hf_example_id(row.get("id"), idx)
    raw_audio = row.get(audio_column)
    filename = ""
    if isinstance(raw_audio, Mapping) and raw_audio.get("path"):
        filename = Path(str(raw_audio["path"]).replace("\\", "/")).name
    elif isinstance(raw_audio, (str, os.PathLike)):
        filename = Path(os.fspath(raw_audio).replace("\\", "/")).name
    return example_id, filename


def _normalize_hf_label(value: Any) -> Any:
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value)
        if np.issubdtype(arr.dtype, np.integer):
            return np.ascontiguousarray(arr, dtype=np.int64)
        if np.issubdtype(arr.dtype, np.floating):
            return np.ascontiguousarray(arr, dtype=np.float32)
        return np.asarray(arr, dtype=str)
    if isinstance(value, (bool, np.bool_, int, np.integer)):
        return np.int64(int(value))
    if isinstance(value, (float, np.floating)):
        return np.float32(float(value))
    return str(value)


def _decode_hf_audio_value(
    audio_value: Any,
    *,
    max_samples: int | None,
    allow_ffmpeg: bool,
    source: str,
) -> tuple[np.ndarray, np.int32, str | None]:
    """Decode one HF audio cell with lazy ``soundfile``/``av`` imports."""
    path: str | None = None
    contents: bytes | bytearray | memoryview | None = None
    sample_rate: Any = None
    array: Any = None
    layout_hint: LayoutHint = "auto"

    if isinstance(audio_value, Mapping):
        raw_path = audio_value.get("path")
        path = os.fspath(raw_path) if raw_path is not None else None
        contents = audio_value.get("bytes")
        sample_rate = audio_value.get("sampling_rate", audio_value.get("sample_rate"))
        array = audio_value.get("array", audio_value.get("waveform"))
    elif isinstance(audio_value, (bytes, bytearray, memoryview)):
        contents = audio_value
    elif isinstance(audio_value, (str, os.PathLike)):
        path = os.fspath(audio_value)
    elif not isinstance(audio_value, np.ndarray):
        try:
            array = audio_value["array"]
        except (KeyError, TypeError, IndexError):
            array = audio_value
        else:
            layout_hint = "ct"
            try:
                sample_rate = audio_value["sampling_rate"]
            except (KeyError, TypeError, IndexError):
                pass
    else:
        array = audio_value

    if contents is not None:
        from justdata.acoustic.host.decoding import (
            MAX_DECODED_AUDIO_SAMPLES,
            AudioDecoder,
        )

        hint = Path(path).suffix if path else None
        decoder = AudioDecoder(
            max_samples=max_samples
            if max_samples is not None
            else MAX_DECODED_AUDIO_SAMPLES,
            allow_ffmpeg=allow_ffmpeg,
        )
        waveform, sr = decoder.decode_bytes(contents, format_hint=hint, source=source)
        return waveform, sr, path

    if array is None and path is not None:
        from justdata.acoustic.host.decoding import (
            MAX_DECODED_AUDIO_SAMPLES,
            AudioDecoder,
        )

        decoder = AudioDecoder(
            max_samples=max_samples
            if max_samples is not None
            else MAX_DECODED_AUDIO_SAMPLES,
            allow_ffmpeg=allow_ffmpeg,
        )
        waveform, sr = decoder.decode_file(path)
        return waveform, sr, path

    if array is None:
        raise ValueError(
            f"{source} Hugging Face audio record contains neither bytes, path, nor array."
        )
    if sample_rate is None:
        raise ValueError("Hugging Face audio records must provide a sampling_rate.")

    from justdata.acoustic.host.adapters import (
        standardize_waveform_layout,
        to_float32_waveform,
    )
    from justdata.acoustic.host.decoding import MAX_DECODED_AUDIO_SAMPLES

    raw_arr = np.asarray(array)
    limit = MAX_DECODED_AUDIO_SAMPLES if max_samples is None else int(max_samples)
    if int(raw_arr.size) > limit:
        raise ValueError(
            f"{source} audio array has {int(raw_arr.size)} samples, exceeding the "
            f"budget of {limit} samples."
        )
    waveform = to_float32_waveform(raw_arr, input_dtype=raw_arr.dtype)
    waveform = standardize_waveform_layout(waveform, layout_hint=layout_hint)
    return waveform, np.int32(int(sample_rate)), path


class HFAudioRecordSource:
    """Picklable lazy-mmap Arrow ``RecordSource`` over a Hugging Face audio split."""

    def __init__(
        self,
        dataset: Any,
        *,
        dataset_name: str,
        split: str,
        audio_column: str = "audio",
        label_column: str | None = "label",
        target_sample_rate: int | None = None,
        max_samples: int | None = None,
        allow_ffmpeg: bool = True,
        _datasets_mod: Any | None = None,
    ) -> None:
        if target_sample_rate is not None and (
            isinstance(target_sample_rate, bool)
            or not isinstance(target_sample_rate, int)
            or target_sample_rate <= 0
        ):
            raise ValueError(
                f"target_sample_rate must be a positive integer or None; got {target_sample_rate!r}."
            )
        from justdata.acoustic.host.decoding import _resolve_max_samples

        _resolve_max_samples(max_samples)

        self._dataset = _force_undecoded_audio_column(
            dataset, audio_column, datasets_mod=_datasets_mod
        )
        self._dataset_name = str(dataset_name)
        self._split = str(split)
        self._audio_column = str(audio_column)
        self._label_column = None if label_column is None else str(label_column)
        self._target_sample_rate = target_sample_rate
        self._max_samples = max_samples
        self._allow_ffmpeg = bool(allow_ffmpeg)
        self._length = len(self._dataset)

    @property
    def dataset(self) -> Any:
        return self._dataset

    def __len__(self) -> int:
        return self._length

    def get_record_metadata(self, index: int) -> Mapping[str, Any]:
        idx = _normalize_index(index, self._length)
        example_id, filename = _extract_hf_metadata_without_decode(
            self._dataset, self._audio_column, idx
        )
        return {
            "dataset": self._dataset_name,
            "split": self._split,
            "example_id": example_id,
            "filename": filename,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = _normalize_index(index, self._length)
        row = self._dataset[idx]
        if not isinstance(row, Mapping):
            raise TypeError(
                f"Expected mapping row from HF dataset; got {type(row).__name__}."
            )

        source_label = f"{self._dataset_name}:{self._split}[{idx}]"
        waveform, original_sr, path = _decode_hf_audio_value(
            row[self._audio_column],
            max_samples=self._max_samples,
            allow_ffmpeg=self._allow_ffmpeg,
            source=source_label,
        )
        sample_rate = original_sr
        if (
            self._target_sample_rate is not None
            and int(sample_rate) != self._target_sample_rate
        ):
            # Defer soxr import strictly until resampling is actually required.
            from justdata.acoustic.host.resampling import resample_waveform

            waveform = resample_waveform(
                waveform,
                int(sample_rate),
                self._target_sample_rate,
                method="soxr",
            )
            sample_rate = np.int32(self._target_sample_rate)

        filename = Path(path.replace("\\", "/")).name if path else ""
        example_id = _hf_example_id(row.get("id"), idx)
        duration = (
            np.float32(np.float32(waveform.shape[0]) / np.float32(int(sample_rate)))
            if int(sample_rate) > 0
            else np.float32(0.0)
        )

        record: dict[str, Any] = {
            "waveform": waveform,
            "sample_rate": sample_rate,
            "duration": duration,
            "metadata": {
                "dataset": self._dataset_name,
                "split": self._split,
                "example_id": example_id,
                "filename": filename,
                "original_sample_rate": original_sr,
                "duration": duration,
            },
        }
        if self._label_column is not None and self._label_column in row:
            raw_label = row[self._label_column]
            if raw_label is not None:
                record["label"] = _normalize_hf_label(raw_label)
        return record

    def source_digest(self) -> str:
        fingerprint = getattr(self._dataset, "_fingerprint", None)
        col_names = list(getattr(self._dataset, "column_names", ()) or ())
        payload = canonical_config_json(
            {
                "kind": "hf_audio",
                "dataset": self._dataset_name,
                "split": self._split,
                "length": self._length,
                "fingerprint": str(fingerprint) if fingerprint is not None else None,
                "columns": col_names,
                "audio_column": self._audio_column,
                "label_column": self._label_column,
                "target_sample_rate": self._target_sample_rate,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_huggingface_audio_splits(
    dataset_name: str,
    splits: Sequence[str],
    data_dir: str | os.PathLike[str] | None = None,
    *,
    audio_column: str = "audio",
    label_column: str | None = "label",
    target_sample_rate: int | None = None,
    hf_audio_sampling_rate: int | None = None,
    max_samples: int | None = None,
    allow_ffmpeg: bool = True,
) -> list[HFAudioRecordSource]:
    """Load Hugging Face audio splits as lazy ``HFAudioRecordSource`` instances.

    Always forces ``Audio(decode=False)`` so ``torchcodec`` is never triggered;
    decoding uses ``justdata.acoustic.host.decoding.AudioDecoder`` and optional
    resampling uses ``soxr`` inside record reads.
    """
    if not dataset_name.startswith(_HF_AUDIO_PREFIX):
        raise ValueError(
            f"Expected dataset name to start with {_HF_AUDIO_PREFIX!r}; "
            f"got {dataset_name!r}."
        )
    hf_name = dataset_name[len(_HF_AUDIO_PREFIX) :]
    if not hf_name:
        raise ValueError("Hugging Face audio dataset name cannot be empty.")

    effective_target_sr = (
        target_sample_rate if target_sample_rate is not None else hf_audio_sampling_rate
    )
    datasets_mod = _import_datasets()
    cache_dir = os.fspath(source_cache_dir(data_dir, "hf", "acoustic"))
    loaded: list[HFAudioRecordSource] = []

    for split in splits:
        ds_hf = datasets_mod.load_dataset(
            hf_name,
            split=split,
            cache_dir=cache_dir,
        )
        col_names = getattr(ds_hf, "column_names", None) or ()
        if audio_column not in col_names:
            raise ValueError(
                f"Hugging Face audio dataset '{hf_name}' must contain audio column "
                f"{audio_column!r}. Found columns: {list(col_names)}."
            )
        if label_column is not None and label_column not in col_names:
            raise ValueError(
                f"Hugging Face audio dataset '{hf_name}' must contain label column "
                f"{label_column!r}. Found columns: {list(col_names)}."
            )
        loaded.append(
            HFAudioRecordSource(
                ds_hf,
                dataset_name=hf_name,
                split=split,
                audio_column=audio_column,
                label_column=label_column,
                target_sample_rate=effective_target_sr,
                max_samples=max_samples,
                allow_ffmpeg=allow_ffmpeg,
                _datasets_mod=datasets_mod,
            )
        )
    return loaded


__all__ = [
    "HFAudioRecordSource",
    "load_huggingface_audio_splits",
]
