import os
import json
import torch
import pickle
import hashlib
from io import BytesIO
from pathlib import Path
from safetensors.torch import load_model

from .Config import Config
from .GPT_SoVITS.SoVITS.models import SynthesizerTrn
from .GPT_SoVITS.GPT.t2s_model import Text2SemanticDecoder
from .GPT_SoVITS import utils
from .GPT_SoVITS.SoVITS.module.flow_matching import V5_VERSIONS

import sys
sys.modules['utils'] = utils

# CWE-502 mitigation: loading a crafted .ckpt/.pth with the pickle loader could run
# arbitrary code. `weights_only=True` restricts deserialization to plain containers,
# tensors and the allowlisted classes below.
# GPT-SoVITS training scripts pickle the SoVITS config as an HParams instance under
# the legacy module path "utils.HParams" (resolved here through the sys.modules shim).
# The class is registered as a plain object after pinning its pickle path, so the
# allowlist key is "utils.HParams" on every torch version that ships
# add_safe_globals (>=2.4). The (class, "alias") tuple form is NOT used: it was only
# added in torch 2.6, and older unpicklers read "__module__" on each entry and crash
# with AttributeError when they hit a tuple.
utils.HParams.__module__ = "utils"
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([utils.HParams])


def load_torch_checkpoint(src, path: str):
    try:
        return torch.load(src, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        raise RuntimeError(
            f"Refused to unpickle checkpoint '{path}': it contains object types outside the safe allowlist ({e}). "
            "Official GPT-SoVITS checkpoints (weights, config, info) are supported; "
            "loading SoVITS .pth files requires torch>=2.4. "
            "Checkpoints from untrusted sources must not be loaded, or convert trusted ones to the safetensors directory format."
        ) from e


head2version = {
    b"01": "v2",
    b"05": "v2Pro",
    b"06": "v2ProPlus",
    b"07": "v5dev",
    b"08": "v5turbo",
}
hash_pretrained_dict = {
    "c4ce1f839a0d271e41963f9fb16ade76": "v5dev",
    "6bc5cb2a195cc8ec22b2e723cd4d6f47": "v5turbo",
    "dc3c97e17592963677a4a1681f30c653": "v2",  # s2G488k.pth#sovits_v1_pretrained
    "6642b37f3dbb1f76882b69937c95a5f3": "v2",  # s2G2333K.pth#sovits_v2_pretrained
    "c7e9fce2223f3db685cdfa1e6368728a": "v2Pro",  # s2Gv2Pro.pth#sovits_v2Pro_pretrained
    "66b313e39455b57ab1b0bc0b239c9d0a": "v2ProPlus",  # s2Gv2ProPlus.pth#sovits_v2ProPlus_pretrained
}


class Sovits:
    def __init__(self, vq_model, hps, vocoder=None, optimizations=None, kitchen_backend=None):
        self.vq_model = vq_model
        self.hps = hps
        self.vocoder = vocoder
        self.optimizations = optimizations
        self.kitchen_backend = kitchen_backend
        self.is_v5 = hps.model.version in V5_VERSIONS
        self.samplerate = 48000 if self.is_v5 else hps.data.sampling_rate
        self._v5_runtime_ready = False
        self._v5_runtime_signature = None
        if self.is_v5 and isinstance(vocoder, torch.nn.Module):
            self.vq_model.cfm.graph_runtime.watch(vocoder)

    def prepare_v5_runtime(self):
        if not self.is_v5:
            return
        parameter = next(self.vq_model.parameters())
        signature = (
            parameter.device, parameter.dtype,
            self.vq_model.cfm.estimator.runtime_generation,
            id(self.optimizations), id(self.kitchen_backend),
        )
        if signature != self._v5_runtime_signature:
            self.vq_model.initialize_runtime(
                parameter.dtype, parameter.device,
                optimizations=self.optimizations,
                kitchen_backend=self.kitchen_backend,
            )
            self._v5_runtime_ready = True
            self._v5_runtime_signature = signature

    @torch.inference_mode()
    def encode_v5_reference(self, prompt, prompt_phones, reference):
        """Encode and compact the reference-only V5 acoustic conditioning."""
        from .GPT_SoVITS.SoVITS.module.v5 import reference_tail

        features, ge = self.vq_model.decode_encp(
            prompt, prompt_phones, reference["spec"]
        )
        features, reference_mel = reference_tail(features, reference["mel"])
        return {
            "features": features.contiguous(),
            "ge": ge.contiguous(),
            "mel": reference_mel.contiguous(),
        }

    @torch.inference_mode()
    def synthesize_v5(self, codes, phones, prompt, prompt_phones, reference, speed=1, sample_steps=None, cfg_rate=None):
        """Accept raw spec/mel with prompt tokens, or encoded features/ge/mel without them."""
        from .GPT_SoVITS.SoVITS.module.audio import denorm_spec
        from .GPT_SoVITS.SoVITS.module.flow_matching import synthesize_v5_mel

        if "features" in reference and "ge" in reference:
            features, ge = reference["features"], reference["ge"]
        else:
            if "spec" not in reference:
                raise ValueError("V5 reference requires cached features/ge or a reference spec")
            encoded_reference = self.encode_v5_reference(
                prompt, prompt_phones, reference
            )
            features, ge = encoded_reference["features"], encoded_reference["ge"]
            reference = {**reference, "mel": encoded_reference["mel"]}
        target, _ = self.vq_model.decode_encp(
            codes, phones, ge=ge, speed=speed
        )
        mel = synthesize_v5_mel(
            self.vq_model, features, target, reference["mel"], sample_steps, cfg_rate,
        )
        mel = denorm_spec(mel).to(features.dtype)
        if mel.is_cuda and self.vq_model.cfm.use_cuda_graph:
            weight = next(self.vocoder.parameters())
            key = ("vocoder", tuple(mel.shape), weight.data_ptr(), weight.device, weight.dtype)
            with self.vq_model.cfm.graph_context(mel.device, mel.dtype) as runtime:
                return runtime.call(key, lambda value: (self.vocoder(value),), (mel,))[0][0, 0]
        return self.vocoder(mel)[0, 0]

def get_hash_from_file(sovits_path):
    with open(sovits_path, "rb") as f:
        data = f.read(8192)
    hash_md5 = hashlib.md5()
    hash_md5.update(data)
    return hash_md5.hexdigest()

def load_sovits(sovits_path):
    hash = get_hash_from_file(sovits_path)

    with open(sovits_path, "rb") as f:
        meta = f.read(2)
        version = head2version.get(meta)
        if version is None: version = hash_pretrained_dict.get(hash)
        if meta != b"PK":
            bio = BytesIO(b"PK" + f.read())
            return load_torch_checkpoint(bio, sovits_path), version
    return load_torch_checkpoint(sovits_path, sovits_path), version

def get_sovits_weights(sovits_path, tts_config: Config):
    if os.path.isdir(sovits_path):
        with open(os.path.join(sovits_path, "hps.json"), "r") as f:
            hps = json.load(f)
        hps = utils.DictToAttrRecursive(hps)

        model_class = get_sovits_class(hps.model.version)
        context = torch.device("cpu") if hps.model.version in V5_VERSIONS else torch.device("meta")
        with context:
            vq_model = model_class(
                hps.data.filter_length // 2 + 1,
                hps.train.segment_size // hps.data.hop_length,
                n_speakers=hps.data.n_speakers,
                **vars(hps.model),
            )

        if hps.model.version not in V5_VERSIONS:
            vq_model.dec.remove_weight_norm()
            vq_model = vq_model.to_empty(device=tts_config.device)
        else:
            vq_model = vq_model.to(tts_config.device)
        vq_model = vq_model.to(tts_config.dtype)
        load_model(vq_model, os.path.join(sovits_path, "model.safetensors"))
    else:
        dict_s2, version = load_sovits(sovits_path)

        hps = utils.DictToAttrRecursive(dict_s2["config"])
        hps.model.semantic_frame_rate = "25hz"
        if version is None:
            assert getattr(hps.model, 'version', None) in {"v2", "v2Pro", "v2ProPlus"} | V5_VERSIONS, "Unsupported SoVITS model version."
        else:
            hps.model.version = version

        model_class = get_sovits_class(hps.model.version)
        vq_model = model_class(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **vars(hps.model),
        )

        vq_model.load_state_dict(dict_s2["weight"], strict=hps.model.version in V5_VERSIONS)
        if hps.model.version not in V5_VERSIONS:
            vq_model.dec.remove_weight_norm()
        vq_model.to(tts_config.device, tts_config.dtype)

    vq_model.eval()
    vocoder = None
    if hps.model.version in V5_VERSIONS:
        if hps.data.sampling_rate != 32000:
            raise ValueError("V5 requires 32 kHz acoustic reference features")
        vocoder = get_v5_vocoder(sovits_path, tts_config)
    else:
        vq_model.initialize_runtime(tts_config.dtype, tts_config.device, tts_config.sovits_cache)

    sovits = Sovits(
        vq_model, hps, vocoder,
        optimizations=getattr(tts_config, "optimizations", None),
        kitchen_backend=getattr(tts_config, "kitchen_backend", None),
    )

    return sovits


def get_sovits_class(version):
    if version in V5_VERSIONS:
        from .GPT_SoVITS.SoVITS.models_v5 import SynthesizerTrnV5
        return SynthesizerTrnV5
    return SynthesizerTrn


def get_v5_vocoder(sovits_path, tts_config):
    from .GPT_SoVITS.SoVITS.models import Generator

    path = get_v5_vocoder_path(sovits_path)
    if not path.is_file():
        raise FileNotFoundError(f"V5 vocoder not found: {path}")
    vocoder = Generator(
        initial_channel=100, resblock="1", resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 6, 2, 2, 2], upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4], gin_channels=0, is_bias=True,
    )
    vocoder.remove_weight_norm()
    vocoder.load_state_dict(load_torch_checkpoint(path, str(path)))
    return vocoder.eval().to(device=tts_config.device, dtype=tts_config.dtype)


def get_v5_vocoder_path(sovits_path):
    path = Path(sovits_path)
    return (path if path.is_dir() else path.parent) / "vocoder.pth"


class Gpt:
    def __init__(self, t2s_model, config):
        self.t2s_model: Text2SemanticDecoder = t2s_model
        self.config = config

def get_gpt_weights(gpt_path, tts_config: Config):
    if tts_config.use_flash_attn:
        from .GPT_SoVITS.GPT.t2s_model_flash_attn import Text2SemanticDecoder as decoder_class
    else:
        decoder_class = Text2SemanticDecoder

    if os.path.isdir(gpt_path):
        with open(os.path.join(gpt_path, "config.json"), "r") as f:
            config = json.load(f)

        with torch.device("meta"):
            t2s_model = decoder_class(config, use_torch_compile=tts_config.use_torch_compile)

        t2s_model = t2s_model.to_empty(device=tts_config.device)
        t2s_model = t2s_model.to(tts_config.dtype)
        load_model(t2s_model, os.path.join(gpt_path, "model.safetensors"))
    else:
        dict_s1 = load_torch_checkpoint(gpt_path, gpt_path)
        config = dict_s1["config"]

        w_key_map = [
            ['self_attn.in_proj_weight', 'qkv.weight'],
            ['self_attn.in_proj_bias', 'qkv.bias'],
            ['self_attn.out_proj.weight', 'out_proj.weight'],
            ['self_attn.out_proj.bias', 'out_proj.bias'],
            ['linear1.weight', 'mlp.0.weight'],
            ['linear1.bias', 'mlp.0.bias'],
            ['linear2.weight', 'mlp.2.weight'],
            ['linear2.bias', 'mlp.2.bias'],
            ['norm1.weight', 'norm1.weight'],
            ['norm1.bias', 'norm1.bias'],
            ['norm2.weight', 'norm2.weight'],
            ['norm2.bias', 'norm2.bias']
        ]

        for i in range(config["model"]["n_layer"]):
            original_l_key = f'model.h.layers.{i}.'
            new_l_key = f't2s_transformer.blocks.{i}.'
            for original_w_key, new_w_key in w_key_map:
                dict_s1["weight"][new_l_key+new_w_key] = dict_s1["weight"].pop(original_l_key+original_w_key)

        dict_s1["weight"] = {
            k.replace("model.", "", 1) if k.startswith("model.") else k: v
            for k, v in dict_s1["weight"].items()
        }

        t2s_model = decoder_class(config, use_torch_compile=tts_config.use_torch_compile)

        t2s_model.load_state_dict(dict_s1["weight"])
        t2s_model = t2s_model.to(tts_config.device, tts_config.dtype)

    t2s_model.eval()
    t2s_model.initialize_runtime(tts_config.dtype, tts_config.device, tts_config.gpt_cache)

    gpt = Gpt(t2s_model, config)

    return gpt
