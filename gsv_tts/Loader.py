import os
import json
import torch
import pickle
import hashlib
from io import BytesIO
from safetensors.torch import load_model

from .Config import Config
from ._paths import contained_file
from .GPT_SoVITS.SoVITS.models import SynthesizerTrn
from .GPT_SoVITS.GPT.t2s_model import Text2SemanticDecoder
from .GPT_SoVITS import utils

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
}
hash_pretrained_dict = {
    "dc3c97e17592963677a4a1681f30c653": "v2",  # s2G488k.pth#sovits_v1_pretrained
    "6642b37f3dbb1f76882b69937c95a5f3": "v2",  # s2G2333K.pth#sovits_v2_pretrained
    "c7e9fce2223f3db685cdfa1e6368728a": "v2Pro",  # s2Gv2Pro.pth#sovits_v2Pro_pretrained
    "66b313e39455b57ab1b0bc0b239c9d0a": "v2ProPlus",  # s2Gv2ProPlus.pth#sovits_v2ProPlus_pretrained
}


class Sovits:
    def __init__(self, vq_model, hps):
        self.vq_model: SynthesizerTrn = vq_model
        self.hps = hps

def get_hash_from_file(sovits_path):
    with open(sovits_path, "rb") as f:
        data = f.read(8192)
    hash_md5 = hashlib.md5()
    hash_md5.update(data)
    return hash_md5.hexdigest()

def load_sovits(sovits_path):
    hash = get_hash_from_file(sovits_path)

    f = open(sovits_path, "rb")
    meta = f.read(2)

    version = head2version.get(meta)
    if version is None: version = hash_pretrained_dict.get(hash)
    
    if meta != b"PK":
        data = b"PK" + f.read()
        bio = BytesIO()
        bio.write(data)
        bio.seek(0)
        return load_torch_checkpoint(bio, sovits_path), version
    return load_torch_checkpoint(sovits_path, sovits_path), version

def get_sovits_weights(sovits_path, tts_config: Config):
    if os.path.isdir(sovits_path):
        hps_path = contained_file(sovits_path, "hps.json")
        weights_path = contained_file(sovits_path, "model.safetensors")
        with open(hps_path, "r") as f:
            hps = json.load(f)
        hps = utils.DictToAttrRecursive(hps)

        with torch.device("meta"):
            vq_model = SynthesizerTrn(
                hps.data.filter_length // 2 + 1,
                hps.train.segment_size // hps.data.hop_length,
                n_speakers=hps.data.n_speakers,
                **vars(hps.model),
            )
        
        vq_model.dec.remove_weight_norm()
        vq_model = vq_model.to_empty(device=tts_config.device)
        vq_model = vq_model.to(tts_config.dtype)
        load_model(vq_model, weights_path)
    else:
        dict_s2, version = load_sovits(sovits_path)
        
        hps = utils.DictToAttrRecursive(dict_s2["config"])
        hps.model.semantic_frame_rate = "25hz"
        if version is None:
            assert getattr(hps.model, 'version', None) in ["v2", "v2Pro", "v2ProPlus"], "The Sovits model is not the v2/v2pro/v2proplus version. Please check the model file."
        else:
            hps.model.version = version
        
        vq_model = SynthesizerTrn(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **vars(hps.model),
        )

        vq_model.load_state_dict(dict_s2["weight"], strict=False)
        vq_model.dec.remove_weight_norm()
        vq_model.to(tts_config.device, tts_config.dtype)

    vq_model.eval()
    vq_model.initialize_runtime(tts_config.dtype, tts_config.device, tts_config.sovits_cache)

    sovits = Sovits(vq_model, hps)

    return sovits


class Gpt:
    def __init__(self, t2s_model, config):
        self.t2s_model: Text2SemanticDecoder = t2s_model
        self.config = config

def get_gpt_weights(gpt_path, tts_config: Config):
    if os.path.isdir(gpt_path):
        config_path = contained_file(gpt_path, "config.json")
        weights_path = contained_file(gpt_path, "model.safetensors")
        with open(config_path, "r") as f:
            config = json.load(f)

        with torch.device("meta"):
            if tts_config.use_flash_attn:
                from .GPT_SoVITS.GPT.t2s_model_flash_attn import Text2SemanticDecoder as Text2SemanticDecoder_flash_attn
                t2s_model = Text2SemanticDecoder_flash_attn(config)
            else:
                t2s_model = Text2SemanticDecoder(config)
        
        t2s_model = t2s_model.to_empty(device=tts_config.device)
        t2s_model = t2s_model.to(tts_config.dtype)
        load_model(t2s_model, weights_path)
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

        if tts_config.use_flash_attn:
            from .GPT_SoVITS.GPT.t2s_model_flash_attn import Text2SemanticDecoder as Text2SemanticDecoder_flash_attn
            t2s_model = Text2SemanticDecoder_flash_attn(config)
        else:
            t2s_model = Text2SemanticDecoder(config)
        
        t2s_model.load_state_dict(dict_s1["weight"])
        t2s_model = t2s_model.to(tts_config.device, tts_config.dtype)

    t2s_model.eval()
    t2s_model.initialize_runtime(tts_config.dtype, tts_config.device, tts_config.gpt_cache)

    gpt = Gpt(t2s_model, config)

    return gpt
