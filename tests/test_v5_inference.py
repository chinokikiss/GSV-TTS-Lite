import inspect
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from gsv_tts import TTS


class V5InferenceTests(unittest.TestCase):
    def setUp(self):
        self.tts = TTS.__new__(TTS)
        self.tts._infer_lock = threading.RLock()
        self.tts._empty_cache = Mock()

    def test_entry_parameters_are_separate(self):
        v2 = inspect.signature(TTS.infer).parameters
        v5 = inspect.signature(TTS.infer_v5).parameters
        self.assertNotIn("sample_steps", v2)
        self.assertNotIn("cfg_rate", v2)
        self.assertNotIn("noise_scale", v5)
        self.assertNotIn("spk_audio_path", v5)
        self.assertNotIn("return_subtitles", v5)

    def test_v5_rejects_invalid_inputs_before_loading(self):
        for prompt_text, text, speed, steps in [
            ("", "hello", 1.0, None),
            ("prompt", "  ", 1.0, None),
            ("prompt", "hello", 0.0, None),
            ("prompt", "hello", 1.0, 0),
        ]:
            with self.subTest(prompt_text=prompt_text, text=text, speed=speed, steps=steps), self.assertRaises(ValueError):
                self.tts.infer_v5("ref.wav", prompt_text, text, speed=speed, sample_steps=steps)

    def prepare_inference(self, synthesize=None):
        self.tts.punctuation = (".",)
        self.tts.gpt_models = {}
        self.tts.default_gpt_path = "gpt"
        self.tts.audio_queues = {48000: None}
        self.tts.sovits_models = {"v5": SimpleNamespace(
            is_v5=True, hps=None, samplerate=48000, prepare_v5_runtime=Mock(),
            vq_model=SimpleNamespace(cfm=SimpleNamespace(clear_runtime_cache=Mock(), estimator=SimpleNamespace(clear_modulation_cache=Mock()))),
            synthesize_v5=synthesize or Mock(return_value=torch.zeros(480)),
        )}
        self.tts._prepare_v5_reference_encoding = Mock(return_value={})
        self.tts._prepare_gpt_resources = Mock(return_value=(None, torch.ones(1, 2), [1], None))
        self.tts._infer_semantic = Mock(return_value=(torch.ones(1, 1, 2), torch.ones(1, 1), None, None))

    def infer(self):
        return self.tts.infer_v5("ref.wav", "prompt", "hello.", sovits_model="v5")

    def test_v5_cleanup_does_not_collect_and_releases_lock_on_error(self):
        self.prepare_inference()
        self.infer()
        self.tts._empty_cache.assert_called_with(collect=False)
        self.tts._prepare_v5_reference_encoding.side_effect = RuntimeError("reference failed")
        with self.assertRaisesRegex(RuntimeError, "reference failed"):
            self.infer()
        acquired = []
        def acquire():
            with self.tts._infer_lock:
                acquired.append(True)
        thread = threading.Thread(target=acquire, daemon=True)
        thread.start()
        thread.join(1)
        self.assertEqual(acquired, [True])
        self.tts._empty_cache.assert_called_with(collect=False)

    def test_direct_v5_calls_and_idle_cleanup_share_lock(self):
        entered, release, second_prepared = threading.Event(), threading.Event(), threading.Event()
        def synthesize(*args):
            entered.set()
            self.assertTrue(release.wait(2))
            return torch.zeros(480)
        self.prepare_inference(synthesize)
        def prepare(*args):
            if self.tts._prepare_v5_reference_encoding.call_count > 1:
                second_prepared.set()
            return {}
        self.tts._prepare_v5_reference_encoding.side_effect = prepare
        with ThreadPoolExecutor(3) as pool:
            first = pool.submit(self.infer)
            self.assertTrue(entered.wait(1))
            second = pool.submit(self.infer)
            cleanup = pool.submit(self.tts.free_memory)
            try:
                self.assertFalse(second_prepared.wait(.05))
                self.assertEqual(self.tts._prepare_v5_reference_encoding.call_count, 1)
                self.assertFalse(cleanup.done())
                self.assertFalse(second.done())
            finally:
                release.set()
            first.result(timeout=2)
            second.result(timeout=2)
            cleanup.result(timeout=2)
        self.assertEqual(self.tts._prepare_v5_reference_encoding.call_count, 2)

    def test_external_wrapper_can_reenter_v5_lock(self):
        self.prepare_inference()
        completed = []
        def infer():
            with self.tts._infer_lock:
                completed.append(self.infer())
        thread = threading.Thread(target=infer, daemon=True)
        thread.start()
        thread.join(1)
        self.assertEqual(len(completed), 1)

    def test_first_prompt_cache_avoids_full_gc(self):
        self.tts.tts_config = SimpleNamespace()
        self.tts.sovits_models = {"v5": object()}
        self.tts.cnhubert_model = object()
        self.tts.always_load_cnhubert = True
        self.tts.prompt_audio_cache = {}
        self.tts._get_prompt = Mock(return_value=torch.ones(1, 2))
        with patch("gsv_tts.TTS.get_phones_and_bert", return_value=([1], None, None, None)):
            self.tts.cache_prompt_audio("ref.wav", "prompt", sovits_model="v5")
        self.assertIn("ref.wav", self.tts.prompt_audio_cache)
        self.tts._empty_cache.assert_called_once_with(collect=False)

    def test_v2_rejects_v5_before_caching_speaker(self):
        self.tts.sovits_models = {"v5": SimpleNamespace(is_v5=True)}
        self.tts.cache_spk_audio = Mock()
        with self.assertRaisesRegex(ValueError, "infer_v5"):
            self.tts._prepare_sovits_resources("v5", "ref.wav")
        self.tts.cache_spk_audio.assert_not_called()

    def test_v5_rejects_v2_before_processing_audio(self):
        self.tts.punctuation = (".",)
        self.tts.gpt_models = {}
        self.tts.default_gpt_path = "gpt"
        self.tts.sovits_models = {"v2": SimpleNamespace(is_v5=False)}
        with self.assertRaisesRegex(ValueError, "v5dev or v5turbo"):
            self.tts.infer_v5("ref.wav", "prompt", "hello", sovits_model="v2")

    def test_prompt_cache_tracks_model_text_and_language(self):
        self.tts._audio_file_signature = Mock(return_value=("ref.wav", 1, 2, 3, 4, 5))
        self.tts.gpt_models = {"gpt": object()}
        self.tts.sovits_models = {"v2": object(), "v5": object()}
        self.tts.prompt_audio_cache = {}

        def cache(prompt_audio_paths, prompt_audio_texts, prompt_language, sovits_model):
            self.tts.prompt_audio_cache[prompt_audio_paths] = {
                "prompt": torch.tensor([[1]]), "phones1": [1], "bert1": torch.zeros(1, 1024),
                "cache_key": self.tts._prompt_audio_cache_key(
                    sovits_model, prompt_audio_paths, prompt_audio_texts, prompt_language,
                ),
            }

        self.tts.cache_prompt_audio = Mock(side_effect=cache)
        for model, text, language in [
            ("v2", "hello", "en"), ("v2", "hello", "en"),
            ("v5", "hello", "en"), ("v5", "next", "en"), ("v5", "next", "auto"),
        ]:
            self.tts._prepare_gpt_resources("gpt", "ref.wav", text, language, sovits_model=model)
        self.assertEqual(self.tts.cache_prompt_audio.call_count, 4)

    def test_v5_prompt_preserves_reference_padding_and_dtype(self):
        self.tts.tts_config = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float16)
        self.tts._load_audio = Mock(return_value=(torch.zeros(1, 48000), 16000))
        hubert = SimpleNamespace(model=Mock(return_value={"last_hidden_state": torch.zeros(1, 10, 768)}))
        model = SimpleNamespace(
            is_v5=True, hps=SimpleNamespace(data=SimpleNamespace(sampling_rate=32000)),
            vq_model=SimpleNamespace(extract_latent=Mock(return_value=torch.ones(1, 1, 5, dtype=torch.long))),
        )
        prompt = self.tts._get_prompt(hubert, model, "ref.wav")
        hubert_input = hubert.model.call_args.args[0]
        self.assertEqual(hubert_input.shape, (1, 57600))
        self.assertEqual(hubert_input.dtype, torch.float16)
        self.assertEqual(prompt.shape, (1, 5))


if __name__ == "__main__":
    unittest.main()
