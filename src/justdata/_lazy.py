"""Stdlib-only PEP 562 lazy export helper preserving package import isolation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib
from typing import Any


def bind_lazy_exports(
    package_name: str,
    package_globals: dict[str, Any],
    *,
    exports: Mapping[str, tuple[str, str]] | None = None,
    submodule_exports: Mapping[str, Sequence[str]] | None = None,
    submodules: Sequence[str] = (),
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Build cached ``(__getattr__, __dir__)`` hooks for PEP 562 lazy barrels."""
    mapping: dict[str, tuple[str, str]] = dict(exports) if exports else {}
    if submodule_exports:
        for submodule, attr_names in submodule_exports.items():
            target_module = (
                submodule
                if submodule.startswith("justdata.")
                else f"{package_name}.{submodule}"
            )
            for attr_name in attr_names:
                mapping[attr_name] = (target_module, attr_name)
    lazy_submodules = frozenset(submodules)
    all_names = package_globals.get("__all__")

    def __getattr__(name: str) -> Any:
        if name in lazy_submodules:
            value = importlib.import_module(f"{package_name}.{name}")
            package_globals[name] = value
            return value
        target = mapping.get(name)
        if target is None:
            raise AttributeError(f"module {package_name!r} has no attribute {name!r}")
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        package_globals[name] = value
        return value

    def __dir__() -> list[str]:
        names = set(package_globals) | set(mapping) | set(lazy_submodules)
        if all_names is not None:
            names.update(all_names)
        return sorted(names)

    return __getattr__, __dir__


__all__ = ["bind_lazy_exports"]
