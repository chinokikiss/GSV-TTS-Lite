import asyncio
import tempfile
import threading
import unittest
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from gsv_tts import TTS
from gsv_tts.runtime import ModelMap, TensorCache, model_path, serialized
from gsv_tts.GPT_SoVITS.SoVITS.module.dit import DiT
from gsv_tts.GPT_SoVITS.SoVITS.module.dit_modules import Int8Linear
from gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching import CFM
from gsv_tts.GPT_SoVITS.SoVITS.module.flow_matching import synthesize_v5_mel
try:
    from gsv_tts.GPT_SoVITS.SoVITS.module.int8_ops import int8_linear
except ImportError:
    int8_linear = None
from gsv_tts.GPT_SoVITS.SoVITS.models_v5 import SynthesizerTrnV5
from gsv_tts.Loader import load_sovits


class RuntimeTests(unittest.TestCase):
    def engine(self):
        engine = TTS.__new__(TTS)
        engine._infer_lock = threading.RLock()
        engine._empty_cache = Mock()
        engine.sovits_models = ModelMap()
        engine.gpt_models = ModelMap()
        engine.prompt_audio_cache = OrderedDict()
        engine.spk_audio_cache = {}
        engine.tts_config = SimpleNamespace(device=torch.device('cpu'))
        return engine

    def test_model_aliases_share_load_and_unload(self):
        engine = self.engine()
        path = Path('models/example.pth').absolute()
        with patch('gsv_tts.TTS.get_sovits_weights', return_value=object()) as load:
            engine.load_sovits_model(str(path), path, str(path).upper())
        self.assertEqual(load.call_count, 1)
        self.assertEqual(len(engine.sovits_models), 1)
        self.assertIs(engine.sovits_models[path], engine.sovits_models[str(path).upper()])
        engine.unload_sovits_model(path)
        self.assertFalse(engine.sovits_models)

    def test_model_mutations_wait_for_inference_lock(self):
        engine = self.engine()
        engine.sovits_models['model'] = object()
        started = threading.Event()
        def unload():
            started.set()
            engine.unload_sovits_model('model')
        with ThreadPoolExecutor(1) as pool:
            with engine._infer_lock:
                future = pool.submit(unload)
                self.assertTrue(started.wait(1))
                self.assertFalse(future.done())
                self.assertIn('model', engine.sovits_models)
            future.result(timeout=2)
        self.assertFalse(engine.sovits_models)

    def test_generator_lock_lasts_until_close(self):
        class Engine:
            @serialized
            def stream(self):
                yield 1
                yield 2
            @serialized
            def mutation(self):
                return True
        engine = Engine()
        stream = engine.stream()
        self.assertEqual(next(stream), 1)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(engine.mutation)
            self.assertFalse(future.done())
            stream.close()
            self.assertTrue(future.result(timeout=2))

    def test_cache_get_and_clear_are_atomic(self):
        cache = TensorCache()
        cache.put('key', {'tensor': torch.ones(1)})
        entered, resume, clearing = threading.Event(), threading.Event(), threading.Event()
        class GatedDict(OrderedDict):
            def get(self, key, default=None):
                result = super().get(key, default)
                entered.set()
                if not resume.wait(2):
                    raise RuntimeError('test release missing')
                return result
        cache._entries = GatedDict(cache._entries)
        def clear():
            clearing.set()
            cache.clear()
        with ThreadPoolExecutor(2) as pool:
            read = pool.submit(cache.get, 'key')
            self.assertTrue(entered.wait(1))
            removal = pool.submit(clear)
            self.assertTrue(clearing.wait(1))
            self.assertFalse(removal.done())
            resume.set()
            self.assertEqual(read.result(timeout=2)['tensor'].item(), 1)
            removal.result(timeout=2)
        self.assertEqual(cache.info()['entries'], 0)

    def test_unknown_source_never_reuses_semantic_cache(self):
        engine = self.engine()
        engine.sovits_models['v5'] = object()
        engine.gpt_models['gpt'] = object()
        def cache(**kwargs):
            engine.prompt_audio_cache['missing.wav'] = {
                'prompt': torch.ones(1), 'phones1': [1], 'bert1': torch.ones(1),
                'cache_key': engine._prompt_audio_cache_key('v5', 'missing.wav', 'text', 'en'),
            }
        engine.cache_prompt_audio = Mock(side_effect=cache)
        for _ in range(2):
            engine._prepare_gpt_resources('gpt', 'missing.wav', 'text', 'en', 'v5')
        self.assertEqual(engine.cache_prompt_audio.call_count, 2)

    def test_semantic_variants_survive_model_and_text_switches(self):
        engine = self.engine()
        engine.sovits_models.update({'v5': object(), 'v2': object()})
        engine.gpt_models['gpt'] = object()
        with tempfile.NamedTemporaryFile() as audio:
            def cache(**kwargs):
                key = engine._prompt_audio_cache_key(kwargs['sovits_model'], audio.name, kwargs['prompt_audio_texts'], 'en')
                entry = {'prompt': torch.ones(1), 'phones1': [1], 'bert1': torch.ones(1), 'cache_key': key}
                engine.prompt_audio_cache[audio.name] = entry
                engine._get_prompt_variants().put(key, entry)
            engine.cache_prompt_audio = Mock(side_effect=cache)
            for model, text in [('v5', 'one'), ('v2', 'one'), ('v5', 'two'), ('v5', 'one')]:
                engine._prepare_gpt_resources('gpt', audio.name, text, 'en', model)
            self.assertEqual(engine.cache_prompt_audio.call_count, 3)
            engine._invalidate_sovits_model_caches('v5')
            self.assertEqual(engine._get_prompt_variants().info()['entries'], 1)

    def test_batched_inference_refreshes_foreign_prompt(self):
        engine = self.engine()
        engine.punctuation = ('.',)
        engine.sovits_models['v2'] = SimpleNamespace(is_v5=False, vq_model=object())
        engine.spk_audio_cache['speaker'] = {'ge': {'v2': torch.zeros(1, 512, 1)}}
        engine.prompt_audio_cache['ref'] = {'prompt': torch.tensor([[777]]), 'cache_key': ('v5', 'old', 'ja')}
        class Captured(Exception):
            pass
        def capture(*args, **kwargs):
            self.assertEqual(args[1][0].item(), 123)
            raise Captured
        engine.gpt_models['gpt'] = SimpleNamespace(t2s_model=SimpleNamespace(infer_batched=capture))
        def cache(**kwargs):
            engine.prompt_audio_cache['ref'] = {'prompt': torch.tensor([[123]]), 'phones1': [1], 'bert1': torch.zeros(1, 1024)}
        engine.cache_prompt_audio = Mock(side_effect=cache)
        with patch('gsv_tts.TTS.cut_text', return_value=['hello.']), patch('gsv_tts.TTS.get_phones_and_bert', return_value=([[2]], [None], [torch.zeros(1, 1024)], ['hello.'])):
            with self.assertRaises(Captured):
                engine.infer_batched('speaker', 'ref', 'new', 'hello.', gpt_model='gpt', sovits_model='v2')
        engine.cache_prompt_audio.assert_called_once()

    def test_original_weights_reload_after_optimization(self):
        dit = DiT(dim=16, depth=2, heads=1).eval()
        state = {name: value.clone() for name, value in dit.state_dict().items()}
        dit.optimize_for_inference(use_int8=False)
        cfm = CFM(dit)
        cfm._graph_cache['sentinel'] = object()
        dit.load_state_dict(state)
        self.assertFalse(cfm._graph_cache)
        self.assertFalse(dit._inference_optimized)
        for name, value in dit.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        dit.optimize_for_inference(use_int8=False)
        self.assertTrue(dit._inference_optimized)

    def test_int8_scale_survives_dtype_and_cpu_moves(self):
        layer = Int8Linear(torch.nn.Linear(128, 32))
        scale = layer.scale.clone()
        layer.half().float().cpu()
        self.assertEqual(layer.scale.dtype, torch.float32)
        self.assertTrue(torch.equal(layer.scale, scale))
        self.assertTrue(torch.isfinite(layer(torch.randn(3, 128))).all())

    def test_convrot_rejects_invalid_group_before_native_call(self):
        if int8_linear is None:
            self.skipTest("optional native int8_ops extension is not installed")
        for channels, group in [(130, 256), (256, 0), (256, 3), (256, -1)]:
            with self.subTest(channels=channels, group=group), self.assertRaises(ValueError):
                int8_linear(torch.ones(2, channels), torch.ones(8, channels, dtype=torch.int8), torch.ones(8), convrot=True, convrot_groupsize=group)

    def test_extracted_async_wrapper_keeps_arguments(self):
        engine = self.engine()
        engine.infer = Mock(return_value='audio')
        result = asyncio.run(engine.infer_async('speaker', 'ref', 'prompt', 'hello', gpt_model='gpt', sovits_model='v2'))
        self.assertEqual(result, 'audio')
        self.assertEqual(engine.infer.call_args.kwargs['sovits_model'], 'v2')

    def test_empty_semantic_output_has_explicit_error(self):
        with self.assertRaisesRegex(ValueError, 'semantic output is empty'):
            synthesize_v5_mel(SimpleNamespace(version='v5turbo'), torch.zeros(1, 512, 4), torch.zeros(1, 512, 0), torch.zeros(1, 100, 4))

    def test_checkpoint_handles_close_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pth'
            path.write_bytes(b'07broken-checkpoint')
            opened = []
            def track(*args, **kwargs):
                handle = open(*args, **kwargs)
                opened.append(handle)
                return handle
            with patch('gsv_tts.Loader.open', side_effect=track, create=True), patch('gsv_tts.Loader.load_torch_checkpoint', side_effect=RuntimeError('bad checkpoint')):
                with self.assertRaisesRegex(RuntimeError, 'bad checkpoint'):
                    load_sovits(path)
            self.assertTrue(opened)
            self.assertTrue(all(handle.closed for handle in opened))

    def test_direct_runtime_initialization_supports_cpu_and_cuda(self):
        cpu = SimpleNamespace(cfm=CFM(DiT(dim=16, depth=2, heads=1)))
        SynthesizerTrnV5.initialize_runtime(cpu, torch.float32, 'cpu')
        self.assertFalse(cpu.cfm.use_nomask or cpu.cfm.use_cuda_graph)
        gpu = SimpleNamespace(cfm=Mock())
        SynthesizerTrnV5.initialize_runtime(gpu, torch.float16, 'cuda')
        gpu.cfm.enable_v5_optimizations.assert_called_once_with(use_int8=True, use_cuda_graph=True)


if __name__ == '__main__':
    unittest.main()
