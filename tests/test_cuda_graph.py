import unittest

import torch

from gsv_tts.GPT_SoVITS.SoVITS.module.cuda_graph import GraphRuntime, StaticBuffers, release_graph_tensors
from gsv_tts.GPT_SoVITS.SoVITS.module.dit import DiT
from gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching import CFM


class StaticBufferTests(unittest.TestCase):
    def test_bucket_views_are_contiguous_and_fields_do_not_overlap(self):
        buffers = StaticBuffers({"x": ((2, 4, 16), torch.float16), "mask": ((2, 16), torch.bool)}, "cpu")
        long = buffers.view("x", (2, 4, 16))
        short = buffers.view("x", (2, 4, 8))
        mask = buffers.view("mask", (2, 16))
        long.fill_(9)
        short.fill_(3)
        mask.fill_(True)
        self.assertEqual(long.data_ptr(), short.data_ptr())
        self.assertTrue(short.is_contiguous())
        self.assertTrue(torch.equal(long.flatten()[:64], torch.full((64,), 3, dtype=torch.float16)))
        self.assertTrue(torch.equal(long.flatten()[64:], torch.full((64,), 9, dtype=torch.float16)))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaGraphTests(unittest.TestCase):
    def setUp(self):
        self.runtime = GraphRuntime()

    def tearDown(self):
        self.runtime.clear()

    def call(self, value, name="encoder", budget=64 * 2**20, entries=4):
        with self.runtime.use(value.device, value.dtype, entries, budget):
            return self.runtime.call((name, tuple(value.shape)), lambda x: (x.square() + 1,), (value,))[0]

    @torch.inference_mode()
    def test_graphs_share_pool_and_return_owned_results(self):
        saved = self.call(torch.ones(8, device="cuda"))
        for length in (32, 16, 8, 32):
            value = torch.arange(length, device="cuda", dtype=torch.float32)
            torch.testing.assert_close(self.call(value, "vocoder"), value.square() + 1, rtol=0, atol=0)
        self.assertEqual(len({entry.graph.pool() for entry in self.runtime.entries.values()}), 1)
        self.assertTrue(torch.equal(saved, torch.full_like(saved, 2)))
        self.assertGreater(self.runtime.info()["pool_bytes"], 0)

    @torch.inference_mode()
    def test_dtype_changes_replace_graphs_without_mutating_outputs(self):
        saved = self.call(torch.ones(8, device="cuda", dtype=torch.float16))
        result = self.call(torch.full((8,), 2., device="cuda", dtype=torch.float32))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.equal(result, torch.full_like(result, 5)))
        self.assertTrue(torch.equal(saved, torch.full_like(saved, 2)))
        self.assertEqual(self.runtime.dtype, torch.float32)
        self.assertEqual(len(self.runtime.entries), 1)

    @torch.inference_mode()
    def test_derived_weights_and_attention_do_not_pin_released_pool(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.utils.weight_norm(torch.nn.Linear(4, 4, device="cuda"))
                self.attn = None
            def forward(self, x):
                self.attn = x.sin()
                return self.linear(x) + self.attn
        model = Encoder().eval()
        value = torch.randn(2, 4, device="cuda")
        expected = model(value)
        with self.runtime.use(value.device, value.dtype, 4, 64 * 2**20):
            result = self.runtime.call(("encoder", "weight_norm"), lambda x: (model(x),), (value,), lambda: release_graph_tensors(model))[0]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertIsNone(model.attn)
        pool = self.runtime.pool
        self.runtime.clear()
        torch.cuda.empty_cache()
        self.assertFalse(any(tuple(segment["segment_pool_id"]) == pool for segment in torch.cuda.memory_snapshot()))

    @torch.inference_mode()
    def test_cross_stream_replay_waits_for_shared_buffers(self):
        self.call(torch.zeros(4096, device="cuda"))
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        values = []
        for index in range(10):
            with torch.cuda.stream(streams[index % 2]):
                value = torch.full((4096,), float(index), device="cuda")
                values.append((self.call(value), index * index + 1))
        for output, expected in values:
            self.assertTrue(torch.equal(output.cpu(), torch.full((4096,), expected)))

    @torch.inference_mode()
    def test_zero_and_small_budgets_do_not_retain_graphs(self):
        value = torch.ones(16, device="cuda")
        for budget, entries in ((0, 4), (1, 4), (64 * 2**20, 0)):
            result = self.call(value, budget=budget, entries=entries)
            torch.testing.assert_close(result, torch.full_like(value, 2), rtol=0, atol=0)
            self.assertEqual(self.runtime.info()["entries"], 0)
            self.assertEqual(self.runtime.info()["bytes"], 0)

    @torch.inference_mode()
    def test_lru_and_reload_invalidate_cached_graphs(self):
        for size in (8, 16, 32):
            self.call(torch.ones(size, device="cuda"), entries=2)
        self.assertEqual(len(self.runtime.entries), 2)
        self.assertNotIn(("encoder", (8,)), self.runtime.entries)
        module = torch.nn.Linear(2, 2, device="cuda")
        self.runtime.watch(module)
        module.load_state_dict(module.state_dict())
        self.assertFalse(self.runtime.entries)
        self.assertIsNone(self.runtime.pool)

    @torch.inference_mode()
    def test_capture_failure_and_budget_reduction_release_pool(self):
        value = torch.ones(16, device="cuda")
        self.call(value)
        with self.assertRaisesRegex(ValueError, "bad shape"):
            with self.runtime.use(value.device, value.dtype, 4, 64 * 2**20):
                def fail(x):
                    raise ValueError("bad shape")
                self.runtime.call(("encoder", "failure"), fail, (value,))
        self.assertEqual(self.runtime.info()["bytes"], 0)
        with self.assertRaisesRegex(ValueError, "capture failed"):
            with self.runtime.use(value.device, value.dtype, 4, 64 * 2**20):
                def fail_capture(x):
                    if torch.cuda.is_current_stream_capturing():
                        raise ValueError("capture failed")
                    return (x + 1,)
                self.runtime.call(("encoder", "capture_failure"), fail_capture, (value,))
        self.assertEqual(self.runtime.info()["bytes"], 0)
        self.call(value)
        result = self.call(value, budget=1)
        self.assertTrue(torch.equal(result, torch.full_like(value, 2)))
        self.assertEqual(self.runtime.info()["bytes"], 0)

    @torch.inference_mode()
    def test_cfm_full_and_taylor_reuse_contiguous_bucket_buffers(self):
        model = DiT(dim=16, depth=2, heads=1).eval().cuda().half()
        model.optimize_for_inference(use_int8=False)
        cfm = CFM(model)
        cfm.use_cuda_graph = cfm.use_parallel_cfg = cfm.use_nomask = True
        cfm.graph_bucket_multiple = 8
        noise = torch.randn(1, 100, 32, device="cuda", dtype=torch.float16)
        features = torch.randn(1, 512, 32, device="cuda", dtype=torch.float16)
        prompt = torch.randn(1, 100, 3, device="cuda", dtype=torch.float16)
        for taylor in (False, True):
            cfm.use_cg_taylor = taylor
            expected = {}
            for size in (12, 20, 32, 20, 12, 32):
                output = cfm._run_graph(noise[..., :size], features[..., :size], prompt, 8, 1.3)
                key = size
                if key in expected:
                    torch.testing.assert_close(output, expected[key], rtol=0, atol=0)
                else:
                    expected[key] = output.clone()
            values = [entry for key, entry in cfm._graph_cache.items() if key[8] == taylor]
            self.assertEqual(len({(entry.noise if taylor else entry["noise"]).data_ptr() for entry in values}), 1)
        pools = []
        for entry in cfm._graph_cache.values():
            pools.append(entry.initialize.graph.pool() if hasattr(entry, "initialize") else entry["graph"].pool())
        self.assertEqual(len(set(pools)), 1)
        cfm.clear_runtime_cache()
        self.assertEqual(cfm.runtime_cache_info()["bytes"], 0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
