import inspect
import os
import threading
from dataclasses import dataclass
from collections import OrderedDict
from functools import wraps

import torch


def model_path(path):
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def model_generation(model):
    estimator = getattr(getattr(getattr(model, "vq_model", None), "cfm", None), "estimator", None)
    return getattr(estimator, "runtime_generation", 0)


class ModelMap(dict):
    def __init__(self, values=()):
        super().__init__()
        self.update(values)

    def __getitem__(self, key):
        return super().__getitem__(model_path(key))

    def __setitem__(self, key, value):
        super().__setitem__(model_path(key), value)

    def __delitem__(self, key):
        super().__delitem__(model_path(key))

    def __contains__(self, key):
        return super().__contains__(model_path(key))

    def get(self, key, default=None):
        return super().get(model_path(key), default)

    def pop(self, key, *default):
        return super().pop(model_path(key), *default)

    def setdefault(self, key, default=None):
        return super().setdefault(model_path(key), default)

    def update(self, values=(), **kwargs):
        for key, value in dict(values, **kwargs).items():
            self[key] = value


def serialized(method):
    def lock(engine):
        return engine.__dict__.setdefault("_infer_lock", threading.RLock())

    if inspect.isgeneratorfunction(inspect.unwrap(method)):
        @wraps(method)
        def generate(self, *args, **kwargs):
            with lock(self):
                yield from method(self, *args, **kwargs)
        return generate

    @wraps(method)
    def call(self, *args, **kwargs):
        with lock(self):
            return method(self, *args, **kwargs)
    return call


class TensorCache:
    """Thread-safe tensor LRU bounded by entries and retained tensor bytes."""

    _TENSOR_KEYS = ()

    def __init__(self, max_entries=32, max_bytes=32 * 1024 * 1024):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("Cache limits must be non-negative")
        self.max_entries, self.max_bytes = int(max_entries), int(max_bytes)
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self.hits = self.misses = self.evictions = 0

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return entry[0]

    def put(self, key, value):
        with self._lock:
            if key is None or not self.max_entries or not self.max_bytes:
                return False
            if not all(name in value for name in self._TENSOR_KEYS):
                raise ValueError(f"Cache requires {', '.join(self._TENSOR_KEYS)} tensors")
            stored = {
                name: item.detach().contiguous() if isinstance(item, torch.Tensor) else item
                for name, item in value.items()
            }
            size = sum(item.numel() * item.element_size() for item in stored.values() if isinstance(item, torch.Tensor))
            if size > self.max_bytes:
                return False
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= previous[1]
            self._entries[key] = stored, size
            self._bytes += size
            while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
                _, (_, removed) = self._entries.popitem(last=False)
                self._bytes -= removed
                self.evictions += 1
            return True

    def invalidate(self, predicate):
        with self._lock:
            keys = [key for key in self._entries if predicate(key)]
            for key in keys:
                _, size = self._entries.pop(key)
                self._bytes -= size
            return len(keys)

    def clear(self, reset_stats=False):
        with self._lock:
            self._entries.clear()
            self._bytes = 0
            if reset_stats:
                self.hits = self.misses = self.evictions = 0

    def info(self):
        with self._lock:
            return {
                "entries": len(self._entries), "bytes": self._bytes,
                "max_entries": self.max_entries, "max_bytes": self.max_bytes,
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
            }


@dataclass(frozen=True)
class RefFeatureCacheKey:
    """Identity for reusable reference-audio features across model generations."""

    audio_path: str
    audio_signature: tuple
    prompt_audio_text: str
    prompt_language: str
    sovits_model: str
    model_identity: int
    model_version: str
    sampling_rate: int
    filter_length: int
    hop_length: int
    win_length: int
    device: str
    dtype: str
    model_generation: int = 0

    def __post_init__(self):
        object.__setattr__(self, "sovits_model", model_path(self.sovits_model))


class RefFeatureCache(TensorCache):
    """Thread-safe LRU for encoded reference conditioning tensors."""

    _TENSOR_KEYS = ("features", "ge", "mel")

    def invalidate_audio(self, audio_path):
        try:
            path = os.path.normcase(os.path.realpath(os.fspath(audio_path)))
        except (TypeError, ValueError):
            return 0
        return self.invalidate(lambda key: key.audio_path == path)

    def invalidate_model(self, path):
        path = model_path(path)
        return self.invalidate(lambda key: key.sovits_model == path)
