import unittest
import weakref

import torch

from gsv_tts.GPT_SoVITS.SoVITS.module.cg_taylor import TaylorCache, TaylorCFMStage
from gsv_tts.GPT_SoVITS.SoVITS.module.dit import DiT
from gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching import CFM


class TaylorTests(unittest.TestCase):
    def test_nonuniform_full_steps_and_reset(self):
        cache = TaylorCache((2,), torch.device("cpu"), torch.float32)
        cache.update(torch.tensor([1., 2.]), 0)
        cache.update(torch.tensor([7., 14.]), 3)
        torch.testing.assert_close(cache.predict(5), torch.tensor([11., 22.]), rtol=0, atol=0)
        cache.predict(6).zero_()
        torch.testing.assert_close(cache.value, torch.tensor([7., 14.]), rtol=0, atol=0)
        cache.reset()
        cache.update(torch.tensor([4., 9.]), 0)
        torch.testing.assert_close(cache.predict(5), torch.tensor([4., 9.]), rtol=0, atol=0)

    @torch.inference_mode()
    def test_stage_resets_between_requests_and_has_no_reference_cycle(self):
        torch.manual_seed(7)
        model = DiT(dim=16, depth=2, heads=1).eval()
        stage = TaylorCFMStage(model, 8, 8, torch.device("cpu"), torch.float32, False, False)
        noise, features, prompt = torch.randn(1, 100, 8), torch.randn(1, 512, 8), torch.randn(1, 100, 3)
        observed = []
        expected = stage.run(noise, features, prompt, 1000, observe=lambda *row: observed.append(row))
        self.assertTrue(any(row[1] for row in observed))
        activated = [row[0] for row in observed if not row[1]]
        self.assertEqual(activated[:3], [0, 1, 2])
        self.assertEqual(activated[-1], 7)
        stage.run(noise + 1, features + 1, prompt + 1, 1000)
        actual = stage.run(noise, features, prompt, 1000)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        observed.clear()
        stage.run(noise, features, prompt, 0, observe=lambda *row: observed.append(row))
        self.assertEqual(len(observed), 8)
        self.assertFalse(any(row[1] for row in observed))
        reference = weakref.ref(stage)
        del stage
        self.assertIsNone(reference())

    def test_turbo_and_unconditional_fallback(self):
        cfm = CFM(DiT(dim=16, depth=2, heads=1))
        cfm.use_cg_taylor = cfm.use_parallel_cfg = True
        self.assertTrue(cfm._use_taylor(1, 32, True))
        self.assertFalse(cfm._use_taylor(1, 4, True))
        self.assertFalse(cfm._use_taylor(1, 32, False))
        self.assertFalse(cfm._use_taylor(2, 32, True))

    @torch.inference_mode()
    def test_padded_bucket_masks_and_resets_different_lengths(self):
        model = DiT(dim=16, depth=2, heads=1).eval()
        stage = TaylorCFMStage(model, 16, 8, torch.device("cpu"), torch.float32, True, False)
        noise, features, prompt = torch.randn(1, 100, 12), torch.randn(1, 512, 12), torch.randn(1, 100, 3)
        expected = stage.run(noise, features, prompt, 1000)
        stage.run(noise[..., :10], features[..., :10], prompt[..., :2], 1000)
        actual = stage.run(noise, features, prompt, 1000)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(actual[..., :3], torch.zeros_like(actual[..., :3])))
        self.assertTrue(torch.equal(stage.x[..., 12:], torch.zeros_like(stage.x[..., 12:])))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
