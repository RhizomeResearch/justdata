"""Main-process tokenizer resolution, framing probes, and per-PID buffer cache (JAX-free).

All ``tokenizers`` and ``huggingface_hub`` imports remain strictly function-local so
importing ``xylax.text`` or unpickling host transforms never triggers Rust Rayon
initialization before Grain's ``_WorkerInitFn`` clamps ``RAYON_NUM_THREADS=1``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
from typing import TYPE_CHECKING, Any

from xylax.core.sources import source_cache_dir
from xylax.core.specs import ResolvedArtifacts

if TYPE_CHECKING:
    from xylax.text.specs import TokenizerConfig

MAX_TOKENIZER_BYTES = 128 * 1024 * 1024
MAX_TOKENIZER_CONFIG_BYTES = 1 * 1024 * 1024

_PINNED_HEX_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_FRAME_PROBES: tuple[str, ...] = ("a", "hello world", "xylax probe 123")

_CACHE_LOCK = threading.Lock()
_CACHE_PID: int | None = None
_TOKENIZER_CACHE: dict[tuple[int, str, int | None, str | None], Any] = {}


@dataclass(frozen=True)
class _ResolvedTokenizerRuntime:
    """Frozen, picklable tokenizer runtime passed privately via ``ResolvedArtifacts.runtime``."""

    local_path: str
    expected_sha256: str
    provenance: tuple[tuple[str, Any], ...]
    pad_token_id: int
    lowercase: bool
    add_special_tokens: bool
    prefix_ids: tuple[int, ...] = ()
    suffix_ids: tuple[int, ...] = ()
    prefix_type_ids: tuple[int, ...] = ()
    suffix_type_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        normalized = tuple(sorted((str(k), v) for k, v in self.provenance))
        object.__setattr__(self, "provenance", normalized)

    def provenance_dict(self) -> dict[str, Any]:
        return dict(self.provenance)


def _import_tokenizers() -> Any:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ImportError(
            "Text tokenization requires the 'tokenizers' package; install it with "
            "pip install 'xylax[text]'."
        ) from exc
    return Tokenizer


def _import_huggingface_hub() -> Any:
    try:
        import huggingface_hub
        import huggingface_hub.constants  # noqa: F401
        import huggingface_hub.errors  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Loading Hugging Face tokenizers requires the 'huggingface-hub' package; "
            "install it with pip install 'xylax[text]'."
        ) from exc
    return huggingface_hub


def _read_bounded_file(path: Path, *, max_bytes: int, label: str) -> bytes:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {os.fspath(path)!r}.")
    if not path.is_file():
        raise ValueError(f"{label} must be a regular file: {os.fspath(path)!r}.")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"{label} size ({size} bytes) exceeds maximum allowed limit ({max_bytes} bytes)."
        )
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(
            f"{label} exceeded maximum allowed limit ({max_bytes} bytes) while reading."
        )
    return raw


def _is_hf_hub_offline(hf_hub: Any) -> bool:
    env_flag = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    constants = getattr(hf_hub, "constants", None)
    return bool(getattr(constants, "HF_HUB_OFFLINE", False))


def _http_status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return int(status) if isinstance(status, int) else None


def _hf_not_found_error(repo_id: str, filename: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"Tokenizer file {filename!r} was not found in Hugging Face "
        f"repository {repo_id!r} (HTTP 404). For SentencePiece-only or "
        "custom-tokenizer models (such as DeBERTa-v3), tokenize via "
        "xylax.sources.wrap(..., adapter=..., fingerprint=...) and "
        "TokenizerConfig.pretokenized(...)."
    )


def _hf_auth_error(
    repo_id: str, filename: str, *, status: int | None = None
) -> PermissionError:
    detail = f"HTTP {status}" if status is not None else "gated repository"
    return PermissionError(
        f"Access to Hugging Face tokenizer {filename!r} in {repo_id!r} was denied "
        f"({detail}); accept the repository license on Hugging Face and set HF_TOKEN, "
        "or pass TokenizerConfig.from_file(local_path) for an exported local tokenizer.json."
    )


def _resolve_hf_paths(
    config: TokenizerConfig,
    *,
    data_dir: str | os.PathLike[str] | None,
) -> tuple[Path, Path | None]:
    assert config.repo_id is not None and config.filename is not None
    hf_hub = _import_huggingface_hub()
    cache_dir = os.fspath(source_cache_dir(data_dir, "tokenizers"))

    filename_posix = PurePosixPath(config.filename)
    config_filename: str | None = None
    if filename_posix.name == "tokenizer.json":
        parent = filename_posix.parent
        config_filename = (
            "tokenizer_config.json"
            if str(parent) in ("", ".")
            else f"{parent.as_posix()}/tokenizer_config.json"
        )

    errors_mod = getattr(hf_hub, "errors", hf_hub)

    def _exc_tuple(attr: str) -> tuple[type[BaseException], ...]:
        cls = getattr(errors_mod, attr, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            return (cls,)
        return ()

    entry_not_found = _exc_tuple("EntryNotFoundError")
    local_not_found = _exc_tuple("LocalEntryNotFoundError")
    gated_error = _exc_tuple("GatedRepoError")
    http_error = _exc_tuple("HfHubHTTPError")
    cached_no_exist = getattr(hf_hub, "_CACHED_NO_EXIST", object())

    is_pinned_sha = bool(config.revision and _PINNED_HEX_RE.match(config.revision))
    if is_pinned_sha:
        cached_tok = hf_hub.try_to_load_from_cache(
            repo_id=config.repo_id,
            filename=config.filename,
            revision=config.revision,
            cache_dir=cache_dir,
        )
        if isinstance(cached_tok, str) and os.path.isfile(cached_tok):
            cfg_path: Path | None = None
            if config_filename is not None:
                cached_cfg = hf_hub.try_to_load_from_cache(
                    repo_id=config.repo_id,
                    filename=config_filename,
                    revision=config.revision,
                    cache_dir=cache_dir,
                )
                if isinstance(cached_cfg, str) and os.path.isfile(cached_cfg):
                    cfg_path = Path(cached_cfg)
                elif cached_cfg is cached_no_exist:
                    cfg_path = None
                else:
                    try:
                        local_cfg = hf_hub.hf_hub_download(
                            repo_id=config.repo_id,
                            filename=config_filename,
                            revision=config.revision,
                            cache_dir=cache_dir,
                            local_files_only=True,
                        )
                        cfg_path = Path(local_cfg)
                    except (FileNotFoundError, *local_not_found, *entry_not_found):
                        cfg_path = None
            return Path(cached_tok), cfg_path

    try:
        tok_file = hf_hub.hf_hub_download(
            repo_id=config.repo_id,
            filename=config.filename,
            revision=config.revision,
            cache_dir=cache_dir,
        )
    except gated_error as exc:
        raise _hf_auth_error(config.repo_id, config.filename) from exc
    except local_not_found:
        raise
    except entry_not_found as exc:
        raise _hf_not_found_error(config.repo_id, config.filename) from exc
    except http_error as exc:
        status = _http_status_code(exc)
        if status in (401, 403):
            raise _hf_auth_error(
                config.repo_id, config.filename, status=status
            ) from exc
        if status == 404:
            raise _hf_not_found_error(config.repo_id, config.filename) from exc
        raise

    cfg_path = None
    if config_filename is not None:
        offline = _is_hf_hub_offline(hf_hub)
        try:
            cfg_file = hf_hub.hf_hub_download(
                repo_id=config.repo_id,
                filename=config_filename,
                revision=config.revision,
                cache_dir=cache_dir,
            )
            cfg_path = Path(cfg_file)
        except local_not_found:
            if offline:
                cfg_path = None
            else:
                raise
        except entry_not_found:
            cfg_path = None
        except http_error as exc:
            if _http_status_code(exc) == 404:
                cfg_path = None
            else:
                raise

    return Path(tok_file), cfg_path


def _parse_tokenizer_config(
    raw: bytes | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if raw is None:
        return None, None
    config_sha = hashlib.sha256(raw).hexdigest()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt tokenizer_config.json: {exc}.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            "Corrupt tokenizer_config.json: expected a JSON object at top level."
        )
    for flag in ("add_bos_token", "add_eos_token", "do_lower_case"):
        if (
            flag in parsed
            and parsed[flag] is not None
            and not isinstance(parsed[flag], bool)
        ):
            raise ValueError(
                f"tokenizer_config.json field {flag!r} must be a bool; "
                f"got {type(parsed[flag]).__name__}."
            )
    return parsed, config_sha


def _extract_token_string(config: Mapping[str, Any], key: str) -> str | None:
    value = config.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return value if value else None
    if isinstance(value, Mapping) and isinstance(value.get("content"), str):
        content = value["content"]
        return content if content else None
    raise ValueError(
        f"tokenizer_config.json field {key!r} must be a string, AddedToken dict, "
        f"or None; got {type(value).__name__}."
    )


def _lookup_required_special_id(
    tok: Any, tok_cfg: Mapping[str, Any], key: str, flag_name: str
) -> int:
    token_str = _extract_token_string(tok_cfg, key)
    if token_str is None:
        raise ValueError(
            f"tokenizer_config.json sets {flag_name}=True, but {key!r} is missing or None."
        )
    token_id = tok.token_to_id(token_str)
    if token_id is None:
        raise ValueError(
            f"tokenizer_config.json {key!r} ({token_str!r}) is not in the tokenizer vocabulary."
        )
    return int(token_id)


def _lookup_optional_special_id(
    tok: Any, tok_cfg: Mapping[str, Any], key: str
) -> int | None:
    token_str = _extract_token_string(tok_cfg, key)
    if token_str is None:
        return None
    token_id = tok.token_to_id(token_str)
    return None if token_id is None else int(token_id)


def _probe_single_text_frame(
    tok: Any,
    *,
    add_special_tokens: bool,
    tok_cfg: Mapping[str, Any] | None,
    max_length: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if not add_special_tokens:
        return (), (), (), ()

    candidates: (
        set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]]
        | None
    ) = None
    for probe in _FRAME_PROBES:
        bare = tok.encode(probe, add_special_tokens=False)
        full = tok.encode(probe, add_special_tokens=True)
        bare_ids = list(bare.ids)
        bare_types = list(bare.type_ids)
        full_ids = list(full.ids)
        full_types = list(full.type_ids)
        if not bare_ids:
            raise ValueError(
                f"Tokenizer encoded non-empty probe {probe!r} to zero bare tokens; "
                "cannot verify affine special-token framing."
            )
        if bare_types != [0] * len(bare_ids):
            raise ValueError(
                "Tokenizer produced non-zero bare token_type_ids on single-text input; "
                "non-affine post-processors are not supported."
            )
        probe_matches: set[
            tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]
        ] = set()
        span = len(bare_ids)
        for start in range(len(full_ids) - span + 1):
            if (
                full_ids[start : start + span] == bare_ids
                and full_types[start : start + span] == bare_types
            ):
                probe_matches.add(
                    (
                        tuple(int(x) for x in full_ids[:start]),
                        tuple(int(x) for x in full_ids[start + span :]),
                        tuple(int(x) for x in full_types[:start]),
                        tuple(int(x) for x in full_types[start + span :]),
                    )
                )
        if not probe_matches:
            raise ValueError(
                "Tokenizer post-processor is not affine: bare token IDs do not appear "
                "contiguously inside add_special_tokens=True output."
            )
        candidates = (
            probe_matches if candidates is None else (candidates & probe_matches)
        )
        if not candidates:
            raise ValueError(
                "Tokenizer post-processor is not affine: special-token framing varies "
                "across probe inputs."
            )

    assert candidates is not None
    if len(candidates) != 1:
        raise ValueError(
            "Tokenizer special-token framing is ambiguous across probe inputs."
        )
    prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids = next(iter(candidates))

    if tok_cfg is not None:
        add_bos = tok_cfg.get("add_bos_token")
        if add_bos is True:
            bos_id = _lookup_required_special_id(
                tok, tok_cfg, "bos_token", "add_bos_token"
            )
            if not prefix_ids or prefix_ids[0] != bos_id:
                prefix_ids = (bos_id, *prefix_ids)
                prefix_type_ids = (0, *prefix_type_ids)
        elif add_bos is False:
            bos_id = _lookup_optional_special_id(tok, tok_cfg, "bos_token")
            if bos_id is not None and prefix_ids and prefix_ids[0] == bos_id:
                prefix_ids = prefix_ids[1:]
                prefix_type_ids = prefix_type_ids[1:]

        add_eos = tok_cfg.get("add_eos_token")
        if add_eos is True:
            eos_id = _lookup_required_special_id(
                tok, tok_cfg, "eos_token", "add_eos_token"
            )
            if not suffix_ids or suffix_ids[-1] != eos_id:
                suffix_ids = (*suffix_ids, eos_id)
                suffix_type_ids = (*suffix_type_ids, 0)
        elif add_eos is False:
            eos_id = _lookup_optional_special_id(tok, tok_cfg, "eos_token")
            if eos_id is not None and suffix_ids and suffix_ids[-1] == eos_id:
                suffix_ids = suffix_ids[:-1]
                suffix_type_ids = suffix_type_ids[:-1]

    if max_length - len(prefix_ids) - len(suffix_ids) < 1:
        raise ValueError(
            f"max_length ({max_length}) leaves no content token budget after "
            f"{len(prefix_ids)} prefix and {len(suffix_ids)} suffix special tokens."
        )
    return prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids


def _probe_text_pair(
    tok: Any,
    *,
    add_special_tokens: bool,
    tok_cfg: Mapping[str, Any] | None,
    max_length: int,
) -> None:
    tok.enable_truncation(max_length=max_length, strategy="longest_first")
    enc = tok.encode("a", "b", add_special_tokens=add_special_tokens)
    ids = list(enc.ids)
    if len(ids) > max_length or not ids:
        raise ValueError(
            f"Tokenizer pair encoding probe produced invalid length {len(ids)} for "
            f"max_length={max_length}."
        )
    if add_special_tokens:
        empty_pair = tok.encode("", "", add_special_tokens=True)
        if len(empty_pair.ids) >= max_length:
            raise ValueError(
                f"max_length ({max_length}) leaves no content budget for text_pair "
                f"special tokens ({len(empty_pair.ids)} special tokens)."
            )
        if tok_cfg is not None:
            add_bos = tok_cfg.get("add_bos_token")
            if add_bos is True:
                bos_id = _lookup_required_special_id(
                    tok, tok_cfg, "bos_token", "add_bos_token"
                )
                if ids[0] != bos_id:
                    raise ValueError(
                        "tokenizer_config.json sets add_bos_token=True, but text_pair "
                        "encoding does not start with bos_token."
                    )
            elif add_bos is False:
                bos_id = _lookup_optional_special_id(tok, tok_cfg, "bos_token")
                if bos_id is not None and ids[0] == bos_id:
                    raise ValueError(
                        "tokenizer_config.json sets add_bos_token=False, but text_pair "
                        "encoding still prepends bos_token."
                    )

            add_eos = tok_cfg.get("add_eos_token")
            if add_eos is True:
                eos_id = _lookup_required_special_id(
                    tok, tok_cfg, "eos_token", "add_eos_token"
                )
                if ids[-1] != eos_id:
                    raise ValueError(
                        "tokenizer_config.json sets add_eos_token=True, but text_pair "
                        "encoding does not end with eos_token."
                    )
            elif add_eos is False:
                eos_id = _lookup_optional_special_id(tok, tok_cfg, "eos_token")
                if eos_id is not None and ids[-1] == eos_id:
                    raise ValueError(
                        "tokenizer_config.json sets add_eos_token=False, but text_pair "
                        "encoding still appends eos_token."
                    )


def resolve_tokenizer(
    config: TokenizerConfig,
    *,
    max_length: int,
    text_pair: bool = False,
    data_dir: str | os.PathLike[str] | None = None,
) -> ResolvedArtifacts:
    """Resolve a ``TokenizerConfig`` once in the main process into ``ResolvedArtifacts``."""
    if config.kind == "pretokenized":
        return ResolvedArtifacts()

    if config.kind == "file":
        assert config.path is not None
        # Preserve symlink path name and directory so HF snapshot symlinks
        # (snapshots/<sha>/tokenizer.json -> ../../blobs/<hash>) still discover
        # sibling tokenizer_config.json and report source="tokenizer.json".
        local_tok_path = Path(config.path).expanduser().absolute()
        local_cfg_path: Path | None = None
        if local_tok_path.name == "tokenizer.json":
            sibling = local_tok_path.parent / "tokenizer_config.json"
            if sibling.exists() or sibling.is_symlink():
                local_cfg_path = sibling
    elif config.kind == "hf":
        local_tok_path, local_cfg_path = _resolve_hf_paths(config, data_dir=data_dir)
    else:
        raise ValueError(f"Unsupported TokenizerConfig.kind: {config.kind!r}.")

    raw_tok = _read_bounded_file(
        local_tok_path, max_bytes=MAX_TOKENIZER_BYTES, label="tokenizer.json"
    )
    tokenizer_sha256 = hashlib.sha256(raw_tok).hexdigest()
    raw_cfg = (
        None
        if local_cfg_path is None
        else _read_bounded_file(
            local_cfg_path,
            max_bytes=MAX_TOKENIZER_CONFIG_BYTES,
            label="tokenizer_config.json",
        )
    )
    tok_cfg, config_sha256 = _parse_tokenizer_config(raw_cfg)

    tokenizer_cls = _import_tokenizers()
    tok = tokenizer_cls.from_buffer(raw_tok)
    padding_info = tok.padding
    baked_pad_id = (
        padding_info.get("pad_id") if isinstance(padding_info, Mapping) else None
    )
    tok.no_truncation()
    tok.no_padding()

    vocab_size = int(tok.get_vocab_size(with_added_tokens=True))
    pad_token_id: int | None = config.pad_token_id
    if (
        pad_token_id is None
        and isinstance(baked_pad_id, int)
        and not isinstance(baked_pad_id, bool)
    ):
        pad_token_id = int(baked_pad_id)
    if pad_token_id is None and tok_cfg is not None:
        pad_token_id = _lookup_optional_special_id(tok, tok_cfg, "pad_token")
    if pad_token_id is None:
        raise ValueError(
            "Could not resolve pad_token_id from tokenizer.json padding or "
            "tokenizer_config.json['pad_token']; pass pad_token_id=... explicitly on "
            "TokenizerConfig."
        )
    if not (0 <= pad_token_id < vocab_size):
        raise ValueError(
            f"Resolved pad_token_id ({pad_token_id}) must satisfy "
            f"0 <= pad_token_id < vocab_size ({vocab_size})."
        )

    if text_pair:
        _probe_text_pair(
            tok,
            add_special_tokens=config.add_special_tokens,
            tok_cfg=tok_cfg,
            max_length=max_length,
        )
        prefix_ids: tuple[int, ...] = ()
        suffix_ids: tuple[int, ...] = ()
        prefix_type_ids: tuple[int, ...] = ()
        suffix_type_ids: tuple[int, ...] = ()
    else:
        prefix_ids, suffix_ids, prefix_type_ids, suffix_type_ids = (
            _probe_single_text_frame(
                tok,
                add_special_tokens=config.add_special_tokens,
                tok_cfg=tok_cfg,
                max_length=max_length,
            )
        )

    provenance: dict[str, Any] = {
        "add_special_tokens": config.add_special_tokens,
        "config_sha256": config_sha256,
        "kind": config.kind,
        "lowercase": config.lowercase,
        "pad_token_id": pad_token_id,
        "revision": config.revision,
        "sha256": tokenizer_sha256,
        "source": config.repo_id if config.kind == "hf" else local_tok_path.name,
        "vocab_size": vocab_size,
    }
    runtime = _ResolvedTokenizerRuntime(
        local_path=os.fspath(local_tok_path),
        expected_sha256=tokenizer_sha256,
        provenance=tuple(sorted(provenance.items())),
        pad_token_id=pad_token_id,
        lowercase=config.lowercase,
        add_special_tokens=config.add_special_tokens,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
        prefix_type_ids=prefix_type_ids,
        suffix_type_ids=suffix_type_ids,
    )
    return ResolvedArtifacts(
        provenance={"tokenizer": provenance},
        runtime={"tokenizer": runtime},
    )


def load_cached_tokenizer(
    local_path: str,
    expected_sha256: str,
    *,
    max_length: int | None = None,
    strategy: str | None = None,
) -> Any:
    """Load an immutable per-PID Rust ``Tokenizer`` from verified bounded buffer bytes."""
    global _CACHE_PID
    pid = os.getpid()
    key = (pid, expected_sha256, max_length, strategy)
    if _CACHE_PID == pid:
        cached = _TOKENIZER_CACHE.get(key)
        if cached is not None:
            return cached

    with _CACHE_LOCK:
        if _CACHE_PID != pid:
            _TOKENIZER_CACHE.clear()
            _CACHE_PID = pid
        cached = _TOKENIZER_CACHE.get(key)
        if cached is not None:
            return cached

        raw = _read_bounded_file(
            Path(local_path), max_bytes=MAX_TOKENIZER_BYTES, label="tokenizer.json"
        )
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Tokenizer file {local_path!r} checksum mismatch: expected "
                f"{expected_sha256}, got {actual_sha}."
            )
        tokenizer_cls = _import_tokenizers()
        tok = tokenizer_cls.from_buffer(raw)
        tok.no_padding()
        if max_length is not None and strategy is not None:
            tok.enable_truncation(max_length=max_length, strategy=strategy)
        else:
            tok.no_truncation()
        _TOKENIZER_CACHE[key] = tok
        return tok


__all__ = [
    "MAX_TOKENIZER_BYTES",
    "MAX_TOKENIZER_CONFIG_BYTES",
    "_ResolvedTokenizerRuntime",
    "load_cached_tokenizer",
    "resolve_tokenizer",
]
