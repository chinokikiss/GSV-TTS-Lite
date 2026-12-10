import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from gsv_tts import TTS
from gsv_tts.Loader import Sovits
from gsv_tts.runtime import RefFeatureCache, RefFeatureCacheKey


def make_key(audio_path, model="v5", text="hello", language="en"):
    normalized = os.path.normcase(os.path.realpath(os.fspath(audio_path)))
    return RefFeatureCacheKey(
        audio_path=normalized,
        audio_signature=(normalized, 1, 2, 3, 4, 5),
        prompt_audio_text=text,
        prompt_language=language,
        sovits_model=model,
        model_identity=123,
        model_version="v5turbo",
        sampling_rate=32000,
        filter_length=1280,
        hop_length=320,
        win_length=1280,
        device="cpu",
        dtype="torch.float32",
    )


def make_entry(scale=1.0):
    return {
        "features": torch.full((1, 2, 3), scale, dtype=torch.float16),
        "ge": torch.full((1, 2, 1), scale, dtype=torch.float16),
        "mel": torch.full((1, 3, 3), scale, dtype=torch.float16),
    }


class RefFeatureCacheTests(unittest.TestCase):
    def test_put_get_stats_and_tensor_bytes(self):
        cache = RefFeatureCache(max_entries=4, max_bytes=4096)
        key = make_key("reference.wav")

        self.assertIsNone(cache.get(key))
        entry = make_entry()
        self.assertTrue(cache.put(key, entry))
        cached = cache.get(key)

        self.assertIsNotNone(cached)
        for name in ("features", "ge", "mel"):
            torch.testing.assert_close(cached[name], entry[name])
        info = cache.info()
        self.assertEqual(info["entries"], 1)
        self.assertEqual(info["bytes"], 34)
        self.assertEqual(info["hits"], 1)
        self.assertEqual(info["misses"], 1)

    def test_lru_entry_eviction(self):
        cache = RefFeatureCache(max_entries=2, max_bytes=4096)
        first, second, third = (
            make_key("first.wav"), make_key("second.wav"), make_key("third.wav")
        )
        cache.put(first, make_entry(1))
        cache.put(second, make_entry(2))
        self.assertIsNotNone(cache.get(first))  # first becomes most recently used
        cache.put(third, make_entry(3))

        self.assertIsNone(cache.get(second))
        self.assertIsNotNone(cache.get(first))
        self.assertIsNotNone(cache.get(third))
        self.assertEqual(cache.info()["evictions"], 1)
        self.assertEqual(cache.info()["entries"], 2)

    def test_byte_budget_and_oversized_entry(self):
        cache = RefFeatureCache(max_entries=8, max_bytes=40)
        first, second = make_key("first.wav"), make_key("second.wav")
        self.assertTrue(cache.put(first, make_entry(1)))
        self.assertTrue(cache.put(second, make_entry(2)))
        self.assertIsNone(cache.get(first))
        self.assertEqual(cache.info()["bytes"], 34)
        self.assertEqual(cache.info()["evictions"], 1)

        oversized = {
            "features": torch.zeros(1, 100, dtype=torch.float32),
            "ge": torch.zeros(1, 1, dtype=torch.float32),
            "mel": torch.zeros(1, 1, dtype=torch.float32),
        }
        self.assertFalse(cache.put(make_key("large.wav"), oversized))
        self.assertEqual(cache.info()["entries"], 1)

    def test_replacing_key_updates_byte_accounting(self):
        cache = RefFeatureCache(max_entries=4, max_bytes=4096)
        key = make_key("reference.wav")
        cache.put(key, make_entry(1))
        cache.put(key, make_entry(2))
        self.assertEqual(cache.info()["entries"], 1)
        self.assertEqual(cache.info()["bytes"], 34)
        self.assertEqual(cache.get(key)["features"][0, 0, 0].item(), 2)

    def test_audio_model_invalidation_and_clear(self):
        cache = RefFeatureCache(max_entries=8, max_bytes=4096)
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            audio_path = handle.name
        try:
            cache.put(make_key(audio_path, model="v5a"), make_entry())
            cache.put(make_key(audio_path, model="v5b"), make_entry(2))
            self.assertEqual(cache.invalidate_model("v5a"), 1)
            self.assertEqual(cache.invalidate_audio(audio_path), 1)
            self.assertEqual(cache.info()["entries"], 0)
            cache.put(make_key(audio_path), make_entry())
            cache.clear(reset_stats=True)
            self.assertEqual(cache.info()["entries"], 0)
            self.assertEqual(cache.info()["bytes"], 0)
            self.assertEqual(cache.info()["hits"], 0)
            self.assertEqual(cache.info()["misses"], 0)
            self.assertEqual(cache.info()["evictions"], 0)
        finally:
            os.unlink(audio_path)

    def test_invalid_cache_limits_and_missing_tensors(self):
        with self.assertRaises(ValueError):
            RefFeatureCache(max_entries=-1)
        cache = RefFeatureCache()
        with self.assertRaises(ValueError):
            cache.put(make_key("bad.wav"), {"features": torch.zeros(1)})


class V5ReferenceEncodingTests(unittest.TestCase):
    def test_reference_encoder_compacts_exactly_like_flow_path(self):
        features = torch.arange(600, dtype=torch.float32).view(1, 1, 600)
        ge = torch.ones(1, 4, 1)
        model = SimpleNamespace(decode_encp=Mock(return_value=(features, ge)))
        hps = SimpleNamespace(model=SimpleNamespace(version="v5turbo"))
        sovits = Sovits(model, hps)
        mel = torch.arange(700, dtype=torch.float32).view(1, 1, 700)

        encoded = sovits.encode_v5_reference(
            torch.ones(1, 8, dtype=torch.long),
            torch.ones(1, 3, dtype=torch.long),
            {"spec": torch.zeros(1, 2, 3), "mel": mel},
        )

        self.assertEqual(encoded["features"].shape[-1], 500)
        self.assertEqual(encoded["mel"].shape[-1], 500)
        torch.testing.assert_close(encoded["features"], features[..., -500:])
        torch.testing.assert_close(encoded["mel"], mel[..., 100:600])
        self.assertIs(encoded["ge"], ge)
        model.decode_encp.assert_called_once()

    def test_cached_synthesis_skips_reference_encoder(self):
        features = torch.ones(1, 512, 500)
        ge = torch.ones(1, 512, 1)
        mel = torch.ones(1, 100, 500)
        target = torch.ones(1, 512, 12)
        model = SimpleNamespace(decode_encp=Mock(return_value=(target, ge)))
        vocoder = Mock(return_value=torch.zeros(1, 1, 100))
        sovits = Sovits(
            model,
            SimpleNamespace(model=SimpleNamespace(version="v5turbo")),
            vocoder=vocoder,
        )
        cached_reference = {"features": features, "ge": ge, "mel": mel}

        with patch(
            "gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching.synthesize_v5_mel",
            return_value=torch.ones(1, 100, 12),
        ) as synthesize_mel, patch(
            "gsv_tts.GPT_SoVITS.SoVITS.module.audio.denorm_spec",
            side_effect=lambda value: value,
        ):
            audio = sovits.synthesize_v5(
                torch.ones(1, 1, 3, dtype=torch.long),
                torch.ones(1, 4, dtype=torch.long),
                torch.ones(1, 1, 3, dtype=torch.long),
                torch.ones(1, 4, dtype=torch.long),
                cached_reference,
            )

        model.decode_encp.assert_called_once()
        self.assertIsNone(model.decode_encp.call_args.kwargs.get("refer"))
        self.assertIs(model.decode_encp.call_args.kwargs["ge"], ge)
        synthesize_mel.assert_called_once()
        self.assertEqual(audio.shape, (100,))


class RefFeatureCacheIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tts = TTS.__new__(TTS)
        self.tts.tts_config = SimpleNamespace(
            device=torch.device("cpu"), dtype=torch.float32
        )
        self.tts.v5_reference_cache = RefFeatureCache(
            max_entries=4, max_bytes=1024 * 1024
        )
        self.tts._prepare_v5_reference = Mock(return_value={
            "spec": torch.zeros(1, 10, 8),
            "mel": torch.zeros(1, 100, 12),
        })
        self.encoded = make_entry()
        self.sovits = SimpleNamespace(
            hps=SimpleNamespace(
                data=SimpleNamespace(
                    sampling_rate=32000, filter_length=1280,
                    hop_length=320, win_length=1280,
                ),
                model=SimpleNamespace(version="v5turbo"),
            ),
            vq_model=object(),
            encode_v5_reference=Mock(return_value=self.encoded),
        )
        self.prompt = torch.ones(1, 8, dtype=torch.long)

    def test_repeated_reference_hits_cache_and_skips_preprocessing(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"reference-audio")
            audio_path = handle.name
        try:
            first = self.tts._prepare_v5_reference_encoding(
                self.sovits, "v5", audio_path, "hello", "en", self.prompt, [1, 2]
            )
            second = self.tts._prepare_v5_reference_encoding(
                self.sovits, "v5", audio_path, "hello", "en", self.prompt, [1, 2]
            )
            self.assertIs(first, self.encoded)
            self.assertIsNot(second, first)
            for name in ("features", "ge", "mel"):
                torch.testing.assert_close(second[name], first[name])
            self.tts._prepare_v5_reference.assert_called_once()
            self.sovits.encode_v5_reference.assert_called_once()
            info = self.tts.get_v5_reference_cache_info()
            self.assertEqual(info["hits"], 1)
            self.assertEqual(info["misses"], 1)
        finally:
            os.unlink(audio_path)

    def test_text_language_and_file_identity_partition_cache(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"reference-audio")
            audio_path = handle.name
        try:
            for text, language in [
                ("hello", "en"),
                ("hello", "ja"),
                ("different text", "en"),
            ]:
                self.tts._prepare_v5_reference_encoding(
                    self.sovits, "v5", audio_path, text, language, self.prompt, [1, 2]
                )
            with open(audio_path, "ab") as handle:
                handle.write(b"-changed")
            self.tts._prepare_v5_reference_encoding(
                self.sovits, "v5", audio_path, "hello", "en", self.prompt, [1, 2]
            )
            self.assertEqual(self.tts._prepare_v5_reference.call_count, 4)
            self.assertEqual(self.sovits.encode_v5_reference.call_count, 4)
        finally:
            os.unlink(audio_path)

    def test_model_invalidation_also_drops_model_specific_prompt_cache(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"reference-audio")
            audio_path = handle.name
        try:
            self.tts.prompt_audio_cache = {
                "a.wav": {"cache_key": ("v5", "text", "en")},
                "b.wav": {"cache_key": ("v2", "text", "en")},
            }
            self.tts._prepare_v5_reference_encoding(
                self.sovits, "v5", audio_path, "hello", "en", self.prompt, [1, 2]
            )
            self.tts._invalidate_sovits_model_caches("v5")
            self.assertEqual(self.tts.get_v5_reference_cache_info()["entries"], 0)
            self.assertNotIn("a.wav", self.tts.prompt_audio_cache)
            self.assertIn("b.wav", self.tts.prompt_audio_cache)
        finally:
            os.unlink(audio_path)

    def test_weight_generation_partitions_semantic_and_acoustic_cache(self):
        estimator = SimpleNamespace(runtime_generation=0)
        self.sovits.vq_model = SimpleNamespace(cfm=SimpleNamespace(estimator=estimator))
        self.tts.sovits_models = {"v5": self.sovits}
        with tempfile.NamedTemporaryFile() as audio:
            first = self.tts._prompt_audio_cache_key("v5", audio.name, "hello", "en")
            self.tts._prepare_v5_reference_encoding(self.sovits, "v5", audio.name, "hello", "en", self.prompt, [1, 2])
            estimator.runtime_generation += 1
            second = self.tts._prompt_audio_cache_key("v5", audio.name, "hello", "en")
            self.tts._prepare_v5_reference_encoding(self.sovits, "v5", audio.name, "hello", "en", self.prompt, [1, 2])
        self.assertNotEqual(first, second)
        self.assertEqual(self.sovits.encode_v5_reference.call_count, 2)

    def test_free_memory_clears_reference_cache_before_device_cleanup(self):
        self.tts._infer_lock = threading.RLock()
        cache = self.tts.v5_reference_cache
        key = make_key("reference.wav")
        cache.put(key, make_entry())
        cache.get(key)

        def assert_cache_released(collect):
            self.assertTrue(collect)
            self.assertEqual(cache.info()["entries"], 0)
            self.assertEqual(cache.info()["bytes"], 0)

        self.tts._empty_cache = Mock(side_effect=assert_cache_released)
        self.tts.free_memory()

        self.tts._empty_cache.assert_called_once_with(collect=True)
        self.assertEqual(cache.info()["hits"], 1)


if __name__ == "__main__":
    unittest.main()
