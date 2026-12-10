import unittest

import torch
from torch import nn

from gsv_tts.GPT_SoVITS.SoVITS.module.dit import DiT
from gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching import CFM


class ZeroVelocityEstimator(nn.Module):
    def forward(
        self, x, condition, lengths, time, features,
        text_cache=None, static_cache=None, negative=False,
    ):
        velocity = torch.zeros(
            x.shape[0], x.shape[2], x.shape[1],
            device=x.device, dtype=x.dtype,
        )
        return velocity, text_cache


class CFMTemperatureTests(unittest.TestCase):
    def test_temperature_scales_initial_noise(self):
        cfm = CFM(ZeroVelocityEstimator())
        cfm.use_static_cache = False
        mu = torch.zeros(1, 4, 8)
        lengths = torch.tensor([4])
        prompt = torch.zeros(1, 100, 0)

        torch.manual_seed(1234)
        low = cfm.inference(mu, lengths, prompt, n_timesteps=2, temperature=0.25)
        torch.manual_seed(1234)
        high = cfm.inference(mu, lengths, prompt, n_timesteps=2, temperature=0.75)

        torch.testing.assert_close(high, low * 3, rtol=0, atol=0)

    def test_default_temperature_matches_explicit_default(self):
        cfm = CFM(ZeroVelocityEstimator())
        cfm.use_static_cache = False
        mu = torch.zeros(1, 4, 8)
        lengths = torch.tensor([4])
        prompt = torch.zeros(1, 100, 0)

        torch.manual_seed(5678)
        default = cfm.inference(mu, lengths, prompt, n_timesteps=2)
        torch.manual_seed(5678)
        explicit = cfm.inference(mu, lengths, prompt, n_timesteps=2, temperature=0.875)

        torch.testing.assert_close(default, explicit, rtol=0, atol=0)


class AdaLNModulationCacheTests(unittest.TestCase):
    def make_cfm(self):
        dit = DiT(dim=16, depth=2, heads=1).eval()
        cfm = CFM(dit)
        cfm.use_static_cache = True
        cfm.use_modulation_cache = True
        return cfm

    def test_cached_and_uncached_cfm_are_bitwise_equal(self):
        torch.manual_seed(17)
        cfm = self.make_cfm()
        mu = torch.randn(1, 8, 512)
        lengths = torch.tensor([8])
        prompt = torch.randn(1, 100, 3)

        cfm.use_modulation_cache = False
        torch.manual_seed(2026)
        eager = cfm.inference(
            mu, lengths, prompt, n_timesteps=3, inference_cfg_rate=1.3
        )

        cfm.use_modulation_cache = True
        torch.manual_seed(2026)
        cached = cfm.inference(
            mu, lengths, prompt, n_timesteps=3, inference_cfg_rate=1.3
        )
        torch.testing.assert_close(cached, eager, rtol=0, atol=0)

        info = cfm.estimator.modulation_cache_info()
        self.assertEqual(info["misses"], 1)
        self.assertEqual(info["entries"], 1)

        torch.manual_seed(2026)
        warm = cfm.inference(
            mu, lengths, prompt, n_timesteps=3, inference_cfg_rate=1.3
        )
        torch.testing.assert_close(warm, eager, rtol=0, atol=0)
        self.assertEqual(cfm.estimator.modulation_cache_info()["hits"], 1)

    def test_cache_parity_without_static_conditioning_cache(self):
        torch.manual_seed(29)
        cfm = self.make_cfm()
        cfm.use_static_cache = False
        mu = torch.randn(1, 6, 512)
        lengths = torch.tensor([6])
        prompt = torch.randn(1, 100, 2)

        cfm.use_modulation_cache = False
        torch.manual_seed(31415)
        eager = cfm.inference(
            mu, lengths, prompt, n_timesteps=3, inference_cfg_rate=1.3
        )

        cfm.use_modulation_cache = True
        torch.manual_seed(31415)
        cached = cfm.inference(
            mu, lengths, prompt, n_timesteps=3, inference_cfg_rate=1.3
        )
        torch.testing.assert_close(cached, eager, rtol=0, atol=0)

    def test_schedule_lru_eviction_and_weight_invalidation(self):
        dit = DiT(dim=16, depth=2, heads=1).eval()
        first = dit.prepare_modulation_schedule(
            (0.0, 1 / 3, 2 / 3), 1, torch.device("cpu"), torch.float32
        )
        first_info = dit.modulation_cache_info()
        self.assertEqual(first_info["entries"], 1)
        self.assertGreater(first_info["bytes"], 0)

        dit._modulation_cache_max_bytes = first_info["bytes"]
        second = dit.prepare_modulation_schedule(
            (0.0, 0.25, 0.5), 1, torch.device("cpu"), torch.float32
        )
        second_info = dit.modulation_cache_info()
        self.assertEqual(second_info["entries"], 1)
        self.assertEqual(second_info["evictions"], 1)
        self.assertIsNot(first, second)

        previous_misses = second_info["misses"]
        with torch.no_grad():
            dit.time_embed.time_mlp[0].weight.add_(0.001)
        dit.prepare_modulation_schedule(
            (0.0, 0.25, 0.5), 1, torch.device("cpu"), torch.float32
        )
        invalidated = dit.modulation_cache_info()
        self.assertEqual(invalidated["misses"], previous_misses + 1)
        self.assertEqual(invalidated["entries"], 1)

        dit.load_state_dict(dit.state_dict())
        self.assertEqual(dit.modulation_cache_info()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
