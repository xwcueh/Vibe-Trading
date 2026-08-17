"""Defensive field extraction shared by every broker connector.

Broker SDKs return either mappings or attribute objects, sometimes a bare
object where a list is documented, and they rename the same field between
API versions. Every connector needs the same three primitives to read those
payloads without raising, so they live here instead of being re-implemented
per connector.

These helpers never raise and never validate: a missing field yields the
caller's default so the connector — not the parser — decides whether a
payload is usable.
"""

from __future__ import annotations

from typing import Any, Mapping


def as_iter(value: Any) -> list[Any]:
    """Return ``value`` as a list, tolerating ``None`` and single objects.

    Args:
        value: A list/tuple, a single object, or ``None``.

    Returns:
        ``[]`` for ``None``, a shallow copy for a list/tuple, otherwise a
        one-element list wrapping ``value``.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def obj_get(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` off a mapping or an attribute object.

    Args:
        obj: Mapping, arbitrary object, or ``None``.
        name: Key or attribute name.
        default: Returned when ``obj`` is ``None`` or ``name`` is absent.

    Returns:
        The field value, or ``default``.
    """
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def first(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    """Return the first non-``None`` field among ``names``.

    Used where an SDK renamed a field across versions and both spellings must
    be accepted.

    Args:
        obj: Mapping, arbitrary object, or ``None``.
        names: Candidate keys in priority order.
        default: Returned when every candidate is absent or ``None``.

    Returns:
        The first non-``None`` value, or ``default``.
    """
    for name in names:
        value = obj_get(obj, name, None)
        if value is not None:
            return value
    return default
