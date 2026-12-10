"""Thread-safe exact-key registries for presets, datasets, and corruptions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import threading
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar, get_args

if TYPE_CHECKING:
    from xylax.core.specs import PipelineSpec

T = TypeVar("T")
CorruptionModality = Literal["vision", "acoustic"]
Modality = Literal["vision", "acoustic", "text", "multimodal"]


def qualified_name(fn: object) -> str:
    """Name a registered callable, including partials and callable instances."""
    return f"{fn.__module__}.{getattr(fn, '__qualname__', type(fn).__qualname__)}"


class Registry(Generic[T]):
    """Thread-safe, duplicate-rejecting exact-key registry with explicit aliases."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Registry name must be a non-empty string.")
        self.name = name
        self._lock = threading.Lock()
        self._entries: dict[str, T] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        key: str,
        value: T,
        *,
        aliases: Sequence[str] = (),
    ) -> T:
        if not isinstance(key, str) or not key:
            raise ValueError(f"{self.name} key must be a non-empty string.")
        alias_list = list(aliases)
        seen_aliases: set[str] = set()
        for alias in alias_list:
            if not isinstance(alias, str) or not alias:
                raise ValueError(f"{self.name} alias must be a non-empty string.")
            if alias == key or alias in seen_aliases:
                raise ValueError(
                    f"{self.name}: duplicate or self-referential alias '{alias}' for '{key}'."
                )
            seen_aliases.add(alias)

        with self._lock:
            if key in self._entries:
                existing = self._entries[key]
                owner = (
                    qualified_name(existing)
                    if callable(existing)
                    else type(existing).__name__
                )
                raise ValueError(
                    f"{self.name} '{key}' is already registered by {owner}."
                )
            if key in self._aliases:
                raise ValueError(
                    f"{self.name} '{key}' is already registered as an alias for "
                    f"'{self._aliases[key]}'."
                )
            for alias in alias_list:
                if alias in self._entries:
                    raise ValueError(
                        f"{self.name} alias '{alias}' conflicts with registered entry '{alias}'."
                    )
                if alias in self._aliases:
                    raise ValueError(
                        f"{self.name} alias '{alias}' is already registered for "
                        f"'{self._aliases[alias]}'."
                    )
            self._entries[key] = value
            for alias in alias_list:
                self._aliases[alias] = key
        return value

    def register_alias(self, alias: str, target: str) -> None:
        if not isinstance(alias, str) or not alias:
            raise ValueError(f"{self.name} alias must be a non-empty string.")
        if not isinstance(target, str) or not target:
            raise ValueError(f"{self.name} target key must be a non-empty string.")

        with self._lock:
            canonical = self._aliases.get(target, target)
            if canonical not in self._entries:
                available = ", ".join(sorted(self._entries)) or "<none>"
                raise ValueError(
                    f"{self.name} target '{target}' not found. Available: {available}"
                )
            if alias in self._entries:
                raise ValueError(
                    f"{self.name} alias '{alias}' conflicts with registered entry '{alias}'."
                )
            if alias in self._aliases:
                raise ValueError(
                    f"{self.name} alias '{alias}' is already registered for "
                    f"'{self._aliases[alias]}'."
                )
            self._aliases[alias] = canonical

    def resolve_name(self, key: str) -> str:
        with self._lock:
            if key in self._entries:
                return key
            if key in self._aliases:
                return self._aliases[key]
            available = ", ".join(sorted(self._entries)) or "<none>"
        raise ValueError(f"{self.name} '{key}' not found. Available: {available}")

    def get(self, key: str) -> T:
        with self._lock:
            canonical = self._aliases.get(key, key)
            if canonical in self._entries:
                return self._entries[canonical]
            available = ", ".join(sorted(self._entries)) or "<none>"
        raise ValueError(f"{self.name} '{key}' not found. Available: {available}")

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._entries or key in self._aliases

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.has(key)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def list(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._entries))

    def aliases(self) -> dict[str, str]:
        with self._lock:
            return dict(sorted(self._aliases.items()))

    def items(self) -> tuple[tuple[str, T], ...]:
        with self._lock:
            return tuple((k, self._entries[k]) for k in sorted(self._entries))


@dataclass(frozen=True)
class DatasetInfo:
    """Immutable dataset metadata registered in ``DATASET_REGISTRY``.

    ``builder`` is the dotted path of the ``from_<dataset>`` function that reads a
    release the user downloaded; datasets loaded by URI leave it ``None``.
    """

    name: str
    modality: Modality
    task_type: str
    default_preset: str
    builder: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("DatasetInfo.name must be a non-empty string.")
        if self.modality not in get_args(Modality):
            raise ValueError(
                f"DatasetInfo.modality must be one of {get_args(Modality)}; "
                f"got {self.modality!r}."
            )
        if not isinstance(self.task_type, str) or not self.task_type:
            raise ValueError("DatasetInfo.task_type must be a non-empty string.")
        if not isinstance(self.default_preset, str) or not self.default_preset:
            raise ValueError("DatasetInfo.default_preset must be a non-empty string.")
        if self.builder is not None and (
            not isinstance(self.builder, str) or "." not in self.builder
        ):
            raise ValueError("DatasetInfo.builder must be a dotted function path.")


PRESET_REGISTRY: Registry[PipelineSpec] = Registry("Preset")
DATASET_REGISTRY: Registry[DatasetInfo] = Registry("Dataset")
VISION_CORRUPTION_REGISTRY: Registry[Any] = Registry("Vision corruption")
ACOUSTIC_CORRUPTION_REGISTRY: Registry[Any] = Registry("Acoustic corruption")
CORRUPTION_REGISTRIES: Mapping[CorruptionModality, Registry[Any]] = MappingProxyType(
    {
        "vision": VISION_CORRUPTION_REGISTRY,
        "acoustic": ACOUSTIC_CORRUPTION_REGISTRY,
    }
)


def get_corruption_registry(modality: CorruptionModality) -> Registry[Any]:
    """Return the versioned corruption registry scoped to ``modality``."""
    if modality not in get_args(CorruptionModality):
        raise ValueError(
            f"Unsupported corruption modality {modality!r}; "
            f"supported corruption modalities: {get_args(CorruptionModality)}."
        )
    return CORRUPTION_REGISTRIES[modality]


__all__ = [
    "ACOUSTIC_CORRUPTION_REGISTRY",
    "CORRUPTION_REGISTRIES",
    "CorruptionModality",
    "DATASET_REGISTRY",
    "DatasetInfo",
    "Modality",
    "PRESET_REGISTRY",
    "Registry",
    "VISION_CORRUPTION_REGISTRY",
    "get_corruption_registry",
    "qualified_name",
]
