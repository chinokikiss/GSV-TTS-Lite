"""Optional INT8 attention backend discovery.

No optional backend is imported unless the caller explicitly requests
``use_kitchen=True`` or ``use_kitchen="auto"``.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
from types import ModuleType
from typing import Optional


_MODULE_NAMES = ("kitchen", "comfy_kitchen")
_KITCHEN_MODULE: Optional[ModuleType] = None
_KITCHEN_MODULE_NAME: Optional[str] = None
_KITCHEN_ERROR: Optional[str] = None
_KITCHEN_CHECKED = False
_KITCHEN_LOCK = threading.RLock()


def _supports_int8_attention(module: ModuleType) -> tuple[bool, Optional[str]]:
    kernel = getattr(module, "int8_attention", None)
    if not callable(kernel):
        return False, "missing int8_attention()"

    availability = getattr(module, "int8_attention_is_available", None)
    if callable(availability):
        try:
            if not availability():
                return False, "INT8 attention kernel is unavailable on this runtime"
        except Exception as exc:
            return False, f"INT8 attention capability probe failed: {exc}"
    return True, None


def load_kitchen(strict: bool = False) -> Optional[ModuleType]:
    """Load a compatible optional kitchen / comfy_kitchen backend.

    strict=False returns None when no compatible backend is installed.
    The result (including a failed probe) is cached for the process lifetime.
    """
    global _KITCHEN_MODULE, _KITCHEN_MODULE_NAME, _KITCHEN_ERROR, _KITCHEN_CHECKED

    with _KITCHEN_LOCK:
        if not _KITCHEN_CHECKED:
            _KITCHEN_CHECKED = True
            errors = []
            for module_name in _MODULE_NAMES:
                try:
                    spec = importlib.util.find_spec(module_name)
                except (ImportError, ValueError, AttributeError) as exc:
                    errors.append(f"{module_name}: discovery failed ({exc})")
                    continue
                if spec is None:
                    continue

                try:
                    module = importlib.import_module(module_name)
                except Exception as exc:
                    errors.append(f"{module_name}: import failed ({exc})")
                    continue

                supported, reason = _supports_int8_attention(module)
                if supported:
                    _KITCHEN_MODULE = module
                    _KITCHEN_MODULE_NAME = module_name
                    break
                errors.append(f"{module_name}: {reason}")

            if _KITCHEN_MODULE is None:
                _KITCHEN_ERROR = "; ".join(errors) if errors else "module not installed"

        if _KITCHEN_MODULE is None and strict:
            raise ImportError(
                "A compatible optional kitchen backend was requested, but no usable "
                "`kitchen` or `comfy_kitchen` INT8-attention backend is available. "
                "Install/configure it manually, or set use_kitchen='auto' / False. "
                f"Probe details: {_KITCHEN_ERROR}"
            )
        return _KITCHEN_MODULE


def kitchen_backend_name() -> Optional[str]:
    """Return the imported optional module name, if any."""
    return _KITCHEN_MODULE_NAME
