"""Benchmark shifted-grid deconvolution on actual V5 vocoder weights and activations."""

import argparse
import gc
import html
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gsv_tts import TTS
from gsv_tts.Config import Config
from gsv_tts.Loader import get_v5_vocoder
from gsv_tts.GPT_SoVITS.SoVITS.module.audio import denorm_spec, reference_mel
from gsv_tts.GPT_SoVITS.SoVITS.module.conv_transpose import TritonConvTranspose1d


OPTIONS = {
    'unfused': {},
    'interleaved': {'fuse_pre_lrelu': True},
    'combined': {'fuse_pre_lrelu': True, 'variant': 'combined'},
    'split2': {'fuse_pre_lrelu': True, 'split_k': 2},
    'split4': {'fuse_pre_lrelu': True, 'split_k': 4},
    'nlc': {'fuse_pre_lrelu': True, 'layout': 'nlc'},
}


def load_mel(fixture, reference_audio):
    if fixture is not None:
        return torch.load(fixture, weights_only=True)['refer']['mel'].cuda().half()
    audio, sample_rate = TTS.__new__(TTS)._load_audio(str(reference_audio), mono=False)
    audio = audio.cuda().float().mean(0, keepdim=True)
    if sample_rate != 32000:
        audio = torchaudio.transforms.Resample(sample_rate, 32000).cuda()(audio)
    return reference_mel(audio).half()


def metrics(reference, value):
    a, b = reference.detach().float(), value.detach().float()
    error = a - b
    rmse = error.square().mean().sqrt().item()
    rms = a.square().mean().sqrt().item()
    return {'bitwise_equal': torch.equal(reference.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8)), 'max_abs': error.abs().max().item(), 'rmse': rmse, 'snr_db': 20 * math.log10(rms / rmse) if rms and rmse else None}


def stats(values):
    return {'p50_ms': float(np.median(values)), 'p95_ms': float(np.percentile(values, 95)), 'mean_ms': float(np.mean(values)), 'samples_ms': values}


class GraphCall:
    def __init__(self, call):
        self.call = call
        for _ in range(3):
            self.output = call()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = call()

    def __call__(self):
        self.graph.replay()
        return self.output


def benchmark(calls, repeats, inner=32, wall=False):
    names = list(calls)
    samples = {name: [] for name in names}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for index in range(repeats):
        order = names[index % len(names):] + names[:index % len(names)]
        for name in order:
            torch.cuda.synchronize()
            if wall:
                begin = time.perf_counter()
                calls[name]()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - begin) * 1000
            else:
                start.record()
                for _ in range(inner):
                    calls[name]()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end) / inner
            samples[name].append(elapsed)
    return {name: stats(values) for name, values in samples.items()}


def layer_calls(layer, x):
    modules = {name: TritonConvTranspose1d.from_torch(layer, **options) for name, options in OPTIONS.items()}
    nlc = x.transpose(1, 2).contiguous()
    calls = {'torch': lambda: layer(F.leaky_relu(x, .1))}
    for name in ['unfused', 'interleaved', 'combined', 'split2', 'split4']:
        module = modules[name]
        calls[name] = (lambda module=module: module(F.leaky_relu(x, .1))) if name == 'unfused' else (lambda module=module: module(x))
    calls['nlc_resident'] = lambda: modules['nlc'](nlc)
    calls['nlc_copy'] = lambda: modules['nlc'](x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
    return modules, calls


def microbench(layer, x, repeats):
    modules, calls = layer_calls(layer, x)
    reference = calls['torch']()
    accuracy = {}
    for name, call in calls.items():
        value = call()
        if name == 'nlc_resident':
            value = value.transpose(1, 2).contiguous()
        accuracy[name] = metrics(reference, value)
        assert torch.isfinite(value).all(), name
        torch.testing.assert_close(value, reference, rtol=3e-3, atol=3e-3)
    graphs = {name: GraphCall(call) for name, call in calls.items()}
    latency = benchmark(graphs, repeats)
    for name in latency:
        latency[name]['speedup'] = latency['torch']['p50_ms'] / latency[name]['p50_ms']
    eligible = [name for name in calls if name != 'nlc_resident']
    winner = min(eligible, key=lambda name: latency[name]['p50_ms'])
    return {'shape': list(x.shape), 'stride': layer.stride[0], 'padding': layer.padding[0], 'output_channels': layer.out_channels, 'latency': latency, 'accuracy': accuracy, 'winner': winner}


def vocoder_forward(model, mel, modules=None, choices=None, collect=None):
    x = model.conv_pre(mel)
    for index, layer in enumerate(model.ups):
        if collect is not None:
            collect.append(x.detach().clone())
        name = 'torch' if choices is None else choices[index]
        if name == 'torch':
            x = layer(F.leaky_relu(x, .1))
        elif name == 'nlc_copy':
            x = modules[index]['nlc'](x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        elif name == 'unfused':
            x = modules[index][name](F.leaky_relu(x, .1))
        else:
            x = modules[index][name](x)
        total = None
        for sub in range(model.num_kernels):
            value = model.resblocks[index * model.num_kernels + sub](x)
            total = value if total is None else total + value
        x = total / model.num_kernels
    return torch.tanh(model.conv_post(F.leaky_relu(x)))


def spectral(reference, actual):
    a, b = reference.float().flatten(), actual.float().flatten()
    result = []
    for fft in [256, 1024, 2048]:
        window = torch.hann_window(fft, device=a.device)
        sa, sb = [torch.stft(value, fft, hop_length=fft // 4, window=window, return_complex=True).abs().clamp_min(1e-7) for value in [a, b]]
        result.append({'fft': fft, 'spectral_convergence': ((sa - sb).norm() / sa.norm()).item(), 'log_magnitude_l1': (sa.log() - sb.log()).abs().mean().item()})
    return result


def fullbench(model, mel, choices, repeats):
    modules = [{name: TritonConvTranspose1d.from_torch(layer, **options) for name, options in OPTIONS.items()} for layer in model.ups]
    calls = {'torch': lambda: model(mel), 'interleaved': lambda: vocoder_forward(model, mel, modules, ['interleaved'] * 5), 'combined': lambda: vocoder_forward(model, mel, modules, ['combined'] * 5), 'selected': lambda: vocoder_forward(model, mel, modules, choices)}
    reference = calls['torch']()
    assert torch.equal(reference, vocoder_forward(model, mel)), 'Experimental wrapper changed the torch baseline'
    accuracy = {name: {**metrics(reference, call()), 'spectral': spectral(reference, call())} for name, call in calls.items()}
    eager = benchmark(calls, repeats, wall=True)
    graphs = {name: GraphCall(call) for name, call in calls.items()}
    graph = benchmark(graphs, repeats, inner=4)
    for name in calls:
        eager[name]['speedup'] = eager['torch']['p50_ms'] / eager[name]['p50_ms']
        graph[name]['speedup'] = graph['torch']['p50_ms'] / graph[name]['p50_ms']
    return {'choices': choices, 'accuracy': accuracy, 'eager_wall': eager, 'graph_cuda': graph}


def save(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'benchmark.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    for case in report['cases']:
        for index, layer in enumerate(case['layers']):
            for name, latency in layer['latency'].items():
                rows.append({'seconds': case['seconds'], 'layer': index, 'shape': str(layer['shape']), 'stride': layer['stride'], 'mode': name, 'us': latency['p50_ms'] * 1000, 'speedup': latency['speedup'], **layer['accuracy'][name]})
    cells = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in row.values()) + '</tr>' for row in rows)
    head = ''.join(f'<th>{key}</th>' for key in rows[0]) if rows else ''
    full = ''.join(f'<h2>{case["seconds"]} 秒 vocoder</h2><pre>{html.escape(json.dumps(case.get("vocoder", {}), ensure_ascii=False, indent=2))}</pre>' for case in report['cases'])
    content = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Triton 双tap转置卷积</title><style>body{{font:14px/1.65 system-ui;background:#f8fafc;color:#172033;margin:28px}}table{{border-collapse:collapse;background:white}}th,td{{border:1px solid #dce3ed;padding:7px;text-align:left}}th{{background:#e8eef8}}pre{{white-space:pre-wrap}}</style>
<h1>Triton K=2S 转置卷积 · 2026-12-11</h1><p>实际 V5 vocoder 权重和逐层输入；包含前置 LeakyReLU 和 bias。NCL=现有布局；nlc_resident 不含布局转换，nlc_copy 包含两个方向的 contiguous 拷贝。Split-K 使用 FP32 临时结果和确定性 reduction；FP16 dot 采用 FP32 累加，FP32 使用 IEEE dot。没有精度校准或训练。</p>
<p>算子表为预热后的 CUDA Graph event P50，每样本32次重放取均值，再统计重复样本；无 Python forward/启动开销。完整 vocoder 另测 eager wall 和 graph CUDA；不含 GPT、HuBERT、encoder、CFM、I/O 或 CPU 拷贝。先按算子测量选层，再独立复测完整 vocoder。1/3/10 秒通过截取/重复实际参考 Mel 控制形状，不是多语言或主观音质测试。</p>
<p>误差基准为相同 FP16 cuDNN。矩阵归约顺序不同，不保证逐位一致；bitwise/max/RMSE/SNR 及完整波形 STFT 误差均记录在 <a href="benchmark.json">原始结果</a>，生产默认 vocoder 未替换。</p><table><tr>{head}</tr>{cells}</table>{full}</html>'''
    (output / 'report.html').write_text(content, encoding='utf-8')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'tests/artifacts/conv_transpose')
    parser.add_argument('--seconds', type=int, nargs='+', default=[1, 3, 10])
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--short-only', action='store_true')
    parser.add_argument('--models-dir', type=Path, default=ROOT / 'models')
    parser.add_argument('--reference-audio', type=Path, default=ROOT / 'examples/AnAn.ogg')
    parser.add_argument('--fixture', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    config = Config()
    config.device, config.dtype = torch.device('cuda'), torch.float16
    model = get_v5_vocoder(args.models_dir / 'v5/s2Gv5dev.pth', config)
    report = {'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda, 'dtype': str(config.dtype), 'cudnn_benchmark': True}, 'repeats': args.repeats, 'cases': [], 'short': []}
    if not args.short_only:
        source = load_mel(args.fixture, args.reference_audio)
        for seconds in args.seconds:
            mel = denorm_spec(source.repeat(1, 1, math.ceil(seconds * 100 / source.shape[-1]))[..., :seconds * 100])
            inputs = []
            vocoder_forward(model, mel, collect=inputs)
            case = {'seconds': seconds, 'layers': []}
            report['cases'].append(case)
            for index, (layer, data) in enumerate(zip(model.ups, inputs)):
                result = microbench(layer, data, args.repeats)
                case['layers'].append(result)
                save(report, args.output)
                print('LAYER', seconds, index, result['winner'], {name: round(row['speedup'], 3) for name, row in result['latency'].items()}, flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            choices = [row['winner'] for row in case['layers']]
            case['vocoder'] = fullbench(model, mel, choices, args.repeats)
            save(report, args.output)
            print('VOCODER', seconds, {group: {name: round(row['speedup'], 3) for name, row in case['vocoder'][group].items()} for group in ['eager_wall', 'graph_cuda']}, flush=True)
            del inputs
            gc.collect()
            torch.cuda.empty_cache()
    for frames in [20, 50]:
        data = torch.randn(1, 512, frames, device='cuda', dtype=torch.float16)
        result = microbench(model.ups[0], data, args.repeats)
        report['short'].append(result)
        save(report, args.output)
        print('SHORT', frames, result['winner'], {name: round(row['speedup'], 3) for name, row in result['latency'].items()}, flush=True)
    report['passed'] = True
    save(report, args.output)


if __name__ == '__main__':
    main()
