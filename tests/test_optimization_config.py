import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import importlib

import torch
from torch.nn import functional as F

from gsv_tts import TTSOptimizationConfig
from gsv_tts.TTS import TTS, _resolve_kitchen_backend
from gsv_tts.runtime import RefFeatureCache
from gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching import CFM


class TTSOptimizationConfigTests(unittest.TestCase):
    def test_defaults_preserve_optional_backend_and_executor_off(self):
        config = TTSOptimizationConfig()
        self.assertTrue(config.enable_ref_cache)
        self.assertEqual(config.ref_cache_max_entries, 32)
        self.assertEqual(config.ref_cache_max_bytes, 32 * 1024 * 1024)
        self.assertIs(config.use_kitchen, False)
        self.assertFalse(config.enable_async)
        self.assertFalse(config.enable_flash_attn)
        self.assertFalse(config.enable_torch_compile)
        self.assertEqual(config.async_max_workers, 1)

    def test_invalid_limits_and_kitchen_mode_are_rejected(self):
        with self.assertRaises(ValueError):
            TTSOptimizationConfig(ref_cache_max_entries=-1)
        with self.assertRaises(ValueError):
            TTSOptimizationConfig(async_max_workers=0)
        with self.assertRaises(ValueError):
            TTSOptimizationConfig(graph_bucket_multiple=0)
        with self.assertRaises(ValueError):
            TTSOptimizationConfig(use_kitchen="always")

    def test_false_kitchen_mode_does_not_probe_or_import_backend(self):
        with patch("gsv_tts.TTS.load_kitchen") as loader:
            self.assertIsNone(_resolve_kitchen_backend(False, torch.device("cuda")))
            loader.assert_not_called()

    def test_optional_kitchen_loader_strict_and_auto_modes(self):
        kitchen_module = importlib.import_module("gsv_tts.runtime.kitchen")
        with patch.object(kitchen_module, "_KITCHEN_CHECKED", False), \
             patch.object(kitchen_module, "_KITCHEN_MODULE", None), \
             patch.object(kitchen_module.importlib.util, "find_spec", return_value=None):
            self.assertIsNone(kitchen_module.load_kitchen(strict=False))
            with self.assertRaises(ImportError):
                kitchen_module.load_kitchen(strict=True)

    def test_cfm_receives_explicit_runtime_budgets_and_fallback_flags(self):
        class DummyEstimator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.modulation_budget = None
                self.kitchen_backend = None
                self.use_int8 = None

            def set_modulation_cache_max_bytes(self, value):
                self.modulation_budget = value

            def set_kitchen_backend(self, backend):
                self.kitchen_backend = backend

            def optimize_for_inference(self, use_int8=True):
                self.use_int8 = use_int8

        estimator = DummyEstimator()
        cfm = CFM(estimator)
        config = TTSOptimizationConfig(
            enable_cfm_static_cache=False,
            enable_modulation_cache=False,
            modulation_cache_max_bytes=1234,
            enable_parallel_cfg=True,
            enable_cuda_graph=True,
            enable_cg_taylor=True,
            cg_taylor_threshold=0.02,
            graph_cache_max_entries=3,
            graph_cache_max_bytes=4096,
            graph_bucket_multiple=64,
        )
        cfm.enable_v5_optimizations(optimization_config=config)
        self.assertFalse(cfm.use_static_cache)
        self.assertFalse(cfm.use_nomask)
        self.assertFalse(cfm.use_parallel_cfg)
        self.assertFalse(cfm.use_cuda_graph)
        self.assertFalse(cfm.use_cg_taylor)
        self.assertFalse(cfm.use_modulation_cache)
        self.assertEqual(cfm.taylor_threshold, 0.02)
        self.assertEqual(cfm.graph_cache_max_bytes, 4096)
        self.assertEqual(cfm._graph_cache_max, 3)
        self.assertEqual(cfm.graph_bucket_multiple, 64)
        self.assertEqual(estimator.modulation_budget, 1234)
        self.assertTrue(estimator.use_int8)

        cfm_without_graphs = CFM(DummyEstimator())
        cfm_without_graphs.enable_v5_optimizations(
            optimization_config=TTSOptimizationConfig(enable_cuda_graph=False)
        )
        self.assertFalse(cfm_without_graphs.use_cg_taylor)

    def test_dit_attention_dispatches_to_optional_kitchen_backend(self):
        try:
            from gsv_tts.GPT_SoVITS.SoVITS.module.dit_modules import Attention
        except ImportError as exc:
            self.skipTest(f"INT8 ops package is not present in this checkout: {exc}")
        attention = Attention(dim=8, heads=2, dim_head=4, dropout=0.0).eval()
        backend = Mock()
        backend.int8_attention.side_effect = lambda q, k, v, attn_mask=None: (
            F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
        )
        attention.kitchen_backend = backend
        x = torch.randn(2, 4, 8)
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
        output = attention(x, mask=mask)
        self.assertEqual(tuple(output.shape), tuple(x.shape))
        self.assertTrue(torch.equal(output[~mask], torch.zeros_like(output[~mask])))
        backend.int8_attention.assert_called_once()

    def test_runtime_reconfiguration_updates_reference_cache_limits(self):
        engine = TTS.__new__(TTS)
        engine.opt = TTSOptimizationConfig()
        engine.tts_config = SimpleNamespace(device=torch.device("cpu"))
        engine._infer_lock = threading.RLock()
        engine._kitchen_backend = None
        engine._async_executor = None
        engine._async_executor_workers = None
        engine.ref_feature_cache = RefFeatureCache(max_entries=32, max_bytes=1024)
        engine.sovits_models = {}

        disabled = engine.configure_optimizations(enable_ref_cache=False)
        self.assertFalse(disabled.enable_ref_cache)
        self.assertEqual(engine.ref_feature_cache.max_entries, 0)
        self.assertEqual(engine.ref_feature_cache.max_bytes, 0)

        enabled = engine.configure_optimizations(
            enable_ref_cache=True, ref_cache_max_entries=3, ref_cache_max_bytes=4096
        )
        self.assertTrue(enabled.enable_ref_cache)
        self.assertEqual(engine.ref_feature_cache.max_entries, 3)
        self.assertEqual(engine.ref_feature_cache.max_bytes, 4096)

        compiled = engine.configure_optimizations(enable_torch_compile=True)
        self.assertTrue(compiled.enable_torch_compile)
        self.assertTrue(engine.tts_config.use_torch_compile)

    def test_managed_async_executor_can_be_enabled_and_closed(self):
        engine = TTS.__new__(TTS)
        engine.opt = TTSOptimizationConfig()
        engine.tts_config = SimpleNamespace(device=torch.device("cpu"))
        engine._infer_lock = threading.RLock()
        engine._kitchen_backend = None
        engine._async_executor = None
        engine._async_executor_workers = None
        engine.ref_feature_cache = RefFeatureCache()
        engine.sovits_models = {}

        engine.configure_optimizations(enable_async=True, async_max_workers=2)
        self.assertIsNotNone(engine._async_executor)
        self.assertEqual(engine._async_executor_workers, 2)
        asyncio.run(engine.aclose())
        self.assertIsNone(engine._async_executor)


if __name__ == "__main__":
    unittest.main()
