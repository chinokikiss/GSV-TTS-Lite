"""Summarize operator and complete-vocoder results without hiding layout-copy costs."""

import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'tests/artifacts/conv_transpose'


def paired(reference, candidate):
    delta = np.asarray(candidate) - np.asarray(reference)
    rng = np.random.default_rng(42)
    sample = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(1)
    return {'mean_delta_ms': float(delta.mean()), 'bootstrap_mean_ci95_ms': np.percentile(sample, [2.5, 97.5]).tolist()}


def table(rows):
    headers = ''.join(f'<th>{html.escape(key)}</th>' for key in rows[0])
    body = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in row.values()) + '</tr>' for row in rows)
    return f'<table><tr>{headers}</tr>{body}</table>'


def main():
    report = json.loads((OUT / 'benchmark.json').read_text(encoding='utf-8'))
    assert report['passed'] and len(report['cases']) == 3 and len(report['short']) == 2
    files = ['gsv_tts/GPT_SoVITS/SoVITS/module/conv_transpose.py', 'gsv_tts/GPT_SoVITS/SoVITS/module/_triton_conv_transpose.py', 'tests/bench_conv_transpose.py', 'tests/test_conv_transpose.py', 'tests/report_conv_transpose.py']
    report['source_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    report['environment'].update(triton=triton.__version__, cudnn=torch.backends.cudnn.version())
    report['method'] = {'date': '2026-12-11', 'weights': 'models/v5/vocoder.pth', 'mel': 'Real reference Mel from v5_profile fixture, repeated/truncated for controlled shapes', 'micro': 'Warm CUDA graph; 24 rotated paired samples, 32 replays/sample', 'vocoder': 'Separate warm eager-wall and CUDA-graph measurements, 24 rotated paired samples; no CPU output copy', 'selection': 'Fastest measured NCL-compatible layer mode including torch; NLC resident excluded, copy-inclusive NLC eligible', 'precision': 'FP16 inputs/weights/output, FP32 dot accumulators; bias follows output rounding. FP32 kernel uses IEEE dot. No claim of bitwise equivalence to cuDNN.', 'scope': 'Only vocoder and upsampling operators. Excludes CFM, encoders, GPT, HuBERT, I/O and cold tuning/packing.', 'default_model_changed': False}
    micro = []
    complete = []
    for case in report['cases']:
        for index, layer in enumerate(case['layers']):
            for mode, latency in layer['latency'].items():
                micro.append({'seconds': case['seconds'], 'layer': index, 'shape': str(layer['shape']), 'stride': layer['stride'], 'mode': mode, 'p50_us': latency['p50_ms'] * 1000, 'p95_us': latency['p95_ms'] * 1000, 'speedup': latency['speedup'], **layer['accuracy'][mode]})
        vocoder = case['vocoder']
        vocoder['paired'] = {}
        for kind in ['eager_wall', 'graph_cuda']:
            baseline = vocoder[kind]['torch']
            vocoder['paired'][kind] = {mode: paired(baseline['samples_ms'], row['samples_ms']) for mode, row in vocoder[kind].items() if mode != 'torch'}
        selected = vocoder['accuracy']['selected']
        complete.append({'目标秒数': case['seconds'], 'Eager cuDNN ms': f"{vocoder['eager_wall']['torch']['p50_ms']:.3f}", 'Eager选择 ms': f"{vocoder['eager_wall']['selected']['p50_ms']:.3f}", 'Eager倍速': f"{vocoder['eager_wall']['selected']['speedup']:.3f}", 'Graph cuDNN ms': f"{vocoder['graph_cuda']['torch']['p50_ms']:.3f}", 'Graph选择 ms': f"{vocoder['graph_cuda']['selected']['p50_ms']:.3f}", 'Graph倍速': f"{vocoder['graph_cuda']['selected']['speedup']:.3f}", '波形max误差': f"{selected['max_abs']:.7g}", '波形RMSE': f"{selected['rmse']:.7g}", '波形SNR dB': '逐位一致' if selected['bitwise_equal'] else f"{selected['snr_db']:.2f}"})
    with (OUT / 'operators.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(micro[0]))
        writer.writeheader()
        writer.writerows(micro)
    short = []
    for row in report['short']:
        short.append({'输入帧': row['shape'][-1], 'cuDNN us': f"{row['latency']['torch']['p50_ms'] * 1000:.3f}", '原双tap us': f"{row['latency']['interleaved']['p50_ms'] * 1000:.3f}", 'Split2 us': f"{row['latency']['split2']['p50_ms'] * 1000:.3f}", 'Split4 us': f"{row['latency']['split4']['p50_ms'] * 1000:.3f}", 'Split4倍速': f"{row['latency']['split4']['speedup']:.3f}"})
    three = next(case for case in report['cases'] if case['seconds'] == 3)
    layers = three['layers']
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), layout='constrained')
    x = np.arange(5)
    for mode, offset, color in [('torch', -.25, '#64748b'), ('interleaved', 0, '#2563eb'), ('nlc_copy', .25, '#ea580c')]:
        values = [row['latency'][mode]['p50_ms'] * 1000 for row in layers]
        axes[0].bar(x + offset, values, width=.24, label=mode, color=color)
    axes[0].set_xticks(x, [f"up{i}\ns={layer['stride']}" for i, layer in enumerate(layers)])
    axes[0].set_ylabel('Microseconds, warm CUDA graph P50')
    axes[0].set_title('3s upsampling layers (NLC includes copies)')
    axes[0].legend(frameon=False)
    x = np.arange(3)
    for kind, offset, color in [('eager_wall', -.18, '#2563eb'), ('graph_cuda', .18, '#ea580c')]:
        axes[1].bar(x + offset, [case['vocoder'][kind]['selected']['speedup'] for case in report['cases']], width=.34, label=kind, color=color)
    axes[1].axhline(1, color='#475569', linewidth=1)
    axes[1].set_xticks(x, [f"{case['seconds']}s" for case in report['cases']])
    axes[1].set_ylim(.9, 1.13)
    axes[1].set_ylabel('Whole-vocoder speedup over cuDNN')
    axes[1].set_title('Independent confirmation after layer selection')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(OUT / 'comparison.png', dpi=170)
    fig.savefig(OUT / 'comparison.svg')
    plt.close(fig)
    report['summary'] = {'vocoder': complete, 'short': short, 'max_ncl_compatible_layer_speedup': max(layer['latency'][layer['winner']]['speedup'] for case in report['cases'] for layer in case['layers'])}
    (OUT / 'benchmark.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Triton 转置卷积实验</title><style>body{{font:14px/1.7 system-ui;background:#f8fafc;color:#172033;margin:30px auto;max-width:1550px;padding:0 24px}}table{{border-collapse:collapse;background:white;margin:18px 0 30px;width:100%}}th,td{{border:1px solid #dce3ed;padding:8px;text-align:left}}th{{background:#e8eef8}}pre{{white-space:pre-wrap;background:#edf2f7;padding:16px}}img{{width:100%}}</style>
<h1>Triton K=2S 双tap转置卷积 · 2026-12-11</h1><p>基于 n+p=uS+v 的平移网格，离线双tap权重重排，支持 NCL、任意合法padding和非二次幂stride。实现 LeakyReLU/bias 融合、双tap合并GEMM、Split-K＋FP32 reduction、phase-major NLC。内核按实际 CUDA graph 延迟 autotune 并缓存结果；未替换默认模型。</p>
<p>真实 V5 vocoder 权重，RTX 5060 Ti、FP16、24次配对样本。单算子最高 NCL 兼容路径加速 {report['summary']['max_ncl_compatible_layer_speedup']:.2f}×；端到端 eager 在1秒样本没有收益，3/10秒小幅加速；graph 下选择路径加速约 1.02–1.07×。原始输入为真实参考Mel的截取/重复，只用于控制shape，不能视为主观音质测评。</p>
<img src="comparison.png" alt="Layer and vocoder performance comparison"><h2>完整 vocoder</h2>{table(complete)}
<p>部分场景的波形与 cuDNN 不逐位一致，因此本轮提供显式调用模块，保持默认推理路径。图中/表中微小增益是否显著，应结合 benchmark.json 中 paired 的均值差95%区间；区间描述本次配对样本，不保证跨设备稳定提升。</p>
<h2>短序列 Split-K</h2>{table(short)}<p>Split-K 主要帮助短chunk；长序列会增加 FP32 临时读写和 reduction 开销。NLC resident 在部分层有优势，但 NLC copy 纳入转换后多数场景收益消失。前层有时独立激活更快，逐层选择也保留 unfused。</p>
<h2>3秒逐层主要路径</h2>{table([{'层': i, '输入shape': str(layer['shape']), 'stride': layer['stride'], '选择': layer['winner'], '选择倍速': f"{layer['latency'][layer['winner']]['speedup']:.3f}", 'NLC resident倍速': f"{layer['latency']['nlc_resident']['speedup']:.3f}", 'NLC含转换倍速': f"{layer['latency']['nlc_copy']['speedup']:.3f}"} for i,layer in enumerate(layers)])}
<h2>精度与边界</h2><p>测试覆盖 stride=1/2/3/6/8/10、padding=0/常用/大于stride、奇数通道和长度、batch=2、非连续输入、无bias、有bias、融合/不融合、所有进阶路径、FP32 IEEE。FP16 对拍阈值 rtol/atol=2e-3，真实大shape阈值3e-3；FP32 IEEE为1e-5。均使用FP32 dot累加，但不同归约顺序不等于逐位相同。</p>
<p>每种模式的逐层 bitwise/max/RMSE/SNR、完整波形多分辨率STFT误差、P95及全部原始样本见 <a href="benchmark.json">benchmark.json</a>；<a href="operators.csv">算子CSV</a>；<a href="../conv_transpose_tests.log">边界测试日志</a>。算子计时为每样本32次graph重放的均值；完整vocoder分别测eager wall和每样本4次graph重放。都排除冷编译、权重打包、GPT/HuBERT、encoder、CFM和CPU音频拷贝。</p>
<h2>调用与复现</h2><pre>from gsv_tts.GPT_SoVITS.SoVITS.module.conv_transpose import TritonConvTranspose1d
up = TritonConvTranspose1d.from_torch(conv, fuse_pre_lrelu=True)
y = up(x)

python -m unittest discover -s tests -p "test_conv_transpose.py"
python tests/bench_conv_transpose.py --seconds 1 3 10 --repeats 24
python tests/report_conv_transpose.py</pre><p>融合输入为未激活x；直接替换原Generator.ups并保留原forward时应使用默认fuse_pre_lrelu=False。权重必须先remove_weight_norm，K=2S/groups=1/dilation=1/output_padding=0。新shape需先预热再捕获CUDA graph。Triton延迟导入，未启用算子时不影响原引擎的可选依赖。</p></html>'''
    (OUT / 'report.html').write_text(body, encoding='utf-8')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
