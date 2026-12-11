import math
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager

import torch


def release_graph_tensors(model):
    """Keep derived weights and attention state from retaining graph-pool storage."""
    for module in model.modules():
        if hasattr(module, "weight_g"):
            for hook in module._forward_pre_hooks.values():
                if getattr(hook, "name", None) == "weight" and hasattr(hook, "compute_weight"):
                    module.weight = hook.compute_weight(module)
        if isinstance(getattr(module, "attn", None), torch.Tensor):
            module.attn = None


class StaticBuffers:
    """Aligned fields with contiguous, overlapping bucket views."""

    def __init__(self, fields, device):
        self.fields = {}
        offset = 0
        for name, (shape, dtype) in fields.items():
            offset = (offset + 255) // 256 * 256
            size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            self.fields[name] = (offset, size, dtype)
            offset += size
        self.storage = torch.zeros(offset, device=device, dtype=torch.uint8)

    def view(self, name, shape):
        offset, size, dtype = self.fields[name]
        return self.storage[offset:offset + size].view(dtype)[:math.prod(shape)].view(shape)


class GraphEntry:
    def __init__(self, forward, inputs, runtime):
        self.inputs = tuple(value.clone() for value in inputs)
        for _ in range(3):
            values = forward(*self.inputs)
        self.outputs = tuple(torch.empty_like(value) for value in values)
        outputs = self.outputs

        def run():
            for target, value in zip(outputs, forward(*self.inputs)):
                target.copy_(value)

        self.graph = runtime.capture(run)
        self.buffers = self.inputs + self.outputs

    def run(self, inputs):
        for target, value in zip(self.inputs, inputs):
            target.copy_(value)
        self.graph.replay()
        return tuple(value.clone() for value in self.outputs)


class GraphRuntime:
    """Serialize shared buffers and bound the retained CUDA graph pool."""

    def __init__(self):
        self.entries = OrderedDict()
        self.slabs = {}
        self.pool = self.stream = self.event = self.device = None
        self.dtype = None
        self.frame_capacity, self.batch_capacity = 1000, 1
        self.max_entries, self.max_bytes = 16, 256 * 2**20
        self.pool_bytes = self.buffer_bytes = self.workspace_bytes = 0
        self._last_stream = None
        self._transient = False
        self._lock = threading.RLock()

    @contextmanager
    def use(self, device, dtype, max_entries, max_bytes):
        with self._lock:
            device = torch.device(device)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if self.device is not None and (device != self.device or dtype != self.dtype):
                self.clear()
            self.device, self.dtype = device, dtype
            self.max_entries, self.max_bytes = max_entries, max_bytes
            if self.entries and (len(self.entries) > max_entries or self.info()["bytes"] > max_bytes):
                self.clear()
                self.device, self.dtype = device, dtype
            current = torch.cuda.current_stream(device)
            if self.event is not None and self._last_stream != current.cuda_stream:
                current.wait_event(self.event)
            try:
                yield self
            except BaseException:
                current.synchronize()
                self.clear()
                raise
            finally:
                if self.pool is not None:
                    if self.event is None:
                        self.event = torch.cuda.Event()
                    self.event.record(current)
                    self._last_stream = current.cuda_stream
                if self._transient:
                    self.clear()

    def synchronize(self):
        if self.event is not None:
            self.event.synchronize()
        if self.stream is not None:
            self.stream.synchronize()

    def watch(self, module):
        reference = weakref.ref(self)
        def invalidate(module, *args):
            runtime = reference()
            if runtime is not None:
                runtime.clear()
        module.register_load_state_dict_pre_hook(invalidate)

    def clear(self):
        with self._lock:
            self.synchronize()
            self.entries.clear()
            self.slabs.clear()
            self.pool = self.stream = self.event = self.device = None
            self.dtype = self._last_stream = None
            self.pool_bytes = self.buffer_bytes = self.workspace_bytes = 0
            self.frame_capacity, self.batch_capacity = 1000, 1
            self._transient = False

    def info(self):
        with self._lock:
            return {
                "entries": len(self.entries),
                "bytes": self.pool_bytes + self.buffer_bytes + self.workspace_bytes,
                "pool_bytes": self.pool_bytes,
                "buffer_bytes": self.buffer_bytes,
                "workspace_bytes": self.workspace_bytes,
                "max_bytes": self.max_bytes,
                "stages": {name: sum(key[0] == name for key in self.entries) for name in ("encoder", "cfm", "vocoder")},
            }

    def _measure(self):
        storages = {}
        def collect(value):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    collect(item)
        for slab in self.slabs.values():
            collect(slab.storage)
        for entry in self.entries.values():
            collect(entry if isinstance(entry, dict) else entry.buffers)
        self.buffer_bytes = sum(storages.values())
        segments = [segment for segment in torch.cuda.memory_snapshot() if segment["device"] == self.device.index]
        identified = all("segment_pool_id" in segment for segment in segments)
        self.pool_bytes = sum(segment["total_size"] for segment in segments if tuple(segment.get("segment_pool_id", (0, 0))) == self.pool)
        self.workspace_bytes = sum(
            block["size"] for segment in segments
            if tuple(segment.get("segment_pool_id", (0, 0))) == (0, 0) and segment["stream"] == self.stream.cuda_stream
            for block in segment["blocks"] if block["state"] == "active_allocated" and block.get("address") not in storages
        )
        if not identified:
            self.pool_bytes = max(0, sum(segment["total_size"] for segment in segments if segment["stream"] == self.stream.cuda_stream) - self.workspace_bytes)

    def _initialize(self):
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
            self.stream = torch.cuda.Stream(device=self.device)

    def capture(self, forward):
        self._initialize()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                forward()
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
            forward()
        self.stream.synchronize()
        return graph

    def get(self, key, factory):
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
            return entry
        device, dtype = self.device, self.dtype
        if self.entries and len(self.entries) >= max(1, self.max_entries):
            self.synchronize()
            self.entries.popitem(last=False)
        for attempt in range(2):
            self._initialize()
            self.entries[key] = factory()
            self._measure()
            if self.info()["bytes"] <= self.max_bytes or attempt:
                break
            self.clear()
            self.device, self.dtype = device, dtype
        self._transient = self.max_entries == 0 or self.info()["bytes"] > self.max_bytes
        return self.entries[key]

    def call(self, key, forward, inputs, cleanup=None):
        def factory():
            try:
                return GraphEntry(forward, inputs, self)
            finally:
                if cleanup is not None:
                    cleanup()
        return self.get(key, factory).run(inputs)

    def cfm_buffers(self, batch, frames, channels=100, features=512):
        if batch > self.batch_capacity or frames > self.frame_capacity:
            device, dtype = self.device, self.dtype
            self.clear()
            self.device, self.dtype = device, dtype
            self.batch_capacity = batch
            self.frame_capacity = max(1000, frames)
        size, count, dtype = self.frame_capacity, self.batch_capacity, self.dtype
        if "cfm" not in self.slabs:
            fields = {
                "positions": ((size,), torch.int64),
                "noise": ((count, channels, size), dtype),
                "features": ((count, features, size), dtype),
                "prompt_x": ((count, channels, size), dtype),
                "valid_mask": ((count, size), torch.bool),
                "target_mask": ((count, 1, size), torch.bool),
                "cfg_scale": ((1,), torch.float32),
                "output": ((count, channels, size), dtype),
            }
            self.slabs["cfm"] = StaticBuffers(fields, self.device)
            torch.arange(size, device=self.device, out=self.slabs["cfm"].view("positions", (size,)))
        shapes = {"positions": (frames,), "noise": (batch, channels, frames), "features": (batch, features, frames), "prompt_x": (batch, channels, frames), "valid_mask": (batch, frames), "target_mask": (batch, 1, frames), "cfg_scale": (1,), "output": (batch, channels, frames)}
        return {name: self.slabs["cfm"].view(name, shape) for name, shape in shapes.items()}

    def taylor_buffers(self, frames, dim, depth, modulation_dim):
        size, dtype = self.frame_capacity, self.dtype
        fields = {name: ((2, size, dim), dtype) for name in ("condition", "first", "last", "first_value", "first_slope", "first_prediction", "last_value", "last_slope", "last_prediction", "norm_input")}
        fields.update(invalid_hidden=((1, size, 1), torch.bool), attention_mask=((2, size), torch.bool), first_modulation=((1, modulation_dim), dtype), body_modulation=((depth - 1, 1, modulation_dim), dtype), final_modulation=((1, dim * 2), dtype))
        if "taylor" not in self.slabs:
            self.slabs["taylor"] = StaticBuffers(fields, self.device)
        shapes = {name: ((2, frames, dim) if shape == (2, size, dim) else shape) for name, (shape, _) in fields.items()}
        shapes.update(invalid_hidden=(1, frames, 1), attention_mask=(2, frames))
        return {name: self.slabs["taylor"].view(name, shape) for name, shape in shapes.items()}
