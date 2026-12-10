import torch
import triton
import triton.language as tl
import triton.testing


def _configs():
    return [
        triton.Config({"BN": 64, "BU": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BN": 64, "BU": 128, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BN": 32, "BU": 64, "BK": 64}, num_warps=4, num_stages=2),
        triton.Config({"BN": 128, "BU": 64, "BK": 32}, num_warps=4, num_stages=3),
    ]


def _benchmark(call, quantiles):
    return triton.testing.do_bench_cudagraph(call, rep=25, quantiles=quantiles)


@triton.jit
def _activate(x, FUSED: tl.constexpr, SLOPE: tl.constexpr):
    if FUSED:
        x = tl.where(x >= 0, x, (x.to(tl.float32) * SLOPE).to(x.dtype))
    return x


@triton.autotune(configs=_configs(), key=["CI", "CO", "LI", "S", "P", "COMBINED", "SPLIT", "FUSED", "HAS_BIAS"], do_bench=_benchmark, cache_results=True)
@triton.jit
def _ncl(X, W, B, Y, CI: tl.constexpr, CO: tl.constexpr, LI, LO,
         XB: tl.constexpr, XC: tl.constexpr, XL: tl.constexpr,
         S: tl.constexpr, P: tl.constexpr, HAS_BIAS: tl.constexpr,
         FUSED: tl.constexpr, SLOPE: tl.constexpr, COMBINED: tl.constexpr,
         SPLIT: tl.constexpr, BN: tl.constexpr, BU: tl.constexpr, BK: tl.constexpr):
    pid, batch, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    tiles_n, tiles_u = tl.cdiv(CO * S, BN), tl.cdiv(LI + 1, BU)
    group = pid // (4 * tiles_u)
    first = group * 4
    group_size = tl.minimum(tiles_n - first, 4)
    tile_n = first + pid % (4 * tiles_u) % group_size
    tile_u = pid % (4 * tiles_u) // group_size
    n = tile_n * BN + tl.arange(0, BN)
    u = tile_u * BU + tl.arange(0, BU)
    acc = tl.zeros((BN, BU), tl.float32)
    iterations = tl.cdiv(CI, BK * SPLIT)
    for block in range(iterations):
        if COMBINED:
            lane = tl.arange(0, 2 * BK)
            tap = lane // BK
            k = (split * iterations + block) * BK + lane % BK
            w = tl.load(W + tap[None, :] * (CO * S * CI) + n[:, None] * CI + k[None, :], (n[:, None] < CO * S) & (k[None, :] < CI), 0)
            positions = u[None, :] - tap[:, None]
            x = tl.load(X + batch * XB + k[:, None] * XC + positions * XL, (k[:, None] < CI) & (positions >= 0) & (positions < LI), 0)
            x = _activate(x, FUSED, SLOPE)
            acc = tl.dot(w, x, acc, input_precision="ieee")
        else:
            k = (split * iterations + block) * BK + tl.arange(0, BK)
            w0 = tl.load(W + n[:, None] * CI + k[None, :], (n[:, None] < CO * S) & (k[None, :] < CI), 0)
            x0 = tl.load(X + batch * XB + k[:, None] * XC + u[None, :] * XL, (k[:, None] < CI) & (u[None, :] < LI), 0)
            x0 = _activate(x0, FUSED, SLOPE)
            acc = tl.dot(w0, x0, acc, input_precision="ieee")
            w1 = tl.load(W + CO * S * CI + n[:, None] * CI + k[None, :], (n[:, None] < CO * S) & (k[None, :] < CI), 0)
            x1 = tl.load(X + batch * XB + k[:, None] * XC + (u[None, :] - 1) * XL, (k[:, None] < CI) & (u[None, :] > 0) & (u[None, :] <= LI), 0)
            x1 = _activate(x1, FUSED, SLOPE)
            acc = tl.dot(w1, x1, acc, input_precision="ieee")
    if SPLIT == 1:
        acc = acc.to(X.dtype.element_ty).to(tl.float32)
    base = Y + (split * tl.num_programs(1) + batch) * CO * LO
    if (S & (S - 1)) == 0 and S <= BN:
        bc: tl.constexpr = BN // S
        values = tl.reshape(tl.permute(tl.reshape(acc, (bc, S, BU)), (0, 2, 1)), (bc, BU * S))
        c = tile_n * bc + tl.arange(0, bc)
        t = tile_u * BU * S + tl.arange(0, BU * S) - P
        if HAS_BIAS and SPLIT == 1:
            values += tl.load(B + c, c < CO, 0)[:, None].to(tl.float32)
        tl.store(base + c[:, None] * LO + t[None, :], values, (c[:, None] < CO) & (t[None, :] >= 0) & (t[None, :] < LO))
    else:
        values = tl.trans(acc)
        c, v = n // S, n % S
        t = u[:, None] * S + v[None, :] - P
        if HAS_BIAS and SPLIT == 1:
            values += tl.load(B + c, n < CO * S, 0)[None, :].to(tl.float32)
        tl.store(base + c[None, :] * LO + t, values, (n[None, :] < CO * S) & (t >= 0) & (t < LO))


@triton.jit
def _reduce(Partial, Bias, Y, SIZE: tl.constexpr, LENGTH: tl.constexpr, CHANNELS: tl.constexpr,
            HAS_BIAS: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for split in tl.static_range(SPLIT):
        acc += tl.load(Partial + split * SIZE + index, index < SIZE, 0)
    acc = acc.to(Y.dtype.element_ty).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(Bias + index // LENGTH % CHANNELS, index < SIZE, 0).to(tl.float32)
    tl.store(Y + index, acc, index < SIZE)


@triton.autotune(configs=_configs(), key=["CI", "CO", "LI", "S", "P", "FUSED", "HAS_BIAS"], do_bench=_benchmark, cache_results=True)
@triton.jit
def _nlc(X, W, B, Y, CI: tl.constexpr, CO: tl.constexpr, LI, LO,
         XB: tl.constexpr, XT: tl.constexpr, XC: tl.constexpr,
         S: tl.constexpr, P: tl.constexpr, HAS_BIAS: tl.constexpr,
         FUSED: tl.constexpr, SLOPE: tl.constexpr, BN: tl.constexpr, BU: tl.constexpr, BK: tl.constexpr):
    c = tl.program_id(0) * BN + tl.arange(0, BN)
    u = tl.program_id(1) * BU + tl.arange(0, BU)
    batch, phase = tl.program_id(2) // S, tl.program_id(2) % S
    acc = tl.zeros((BU, BN), tl.float32)
    for block in range(tl.cdiv(CI, BK)):
        k = block * BK + tl.arange(0, BK)
        x0 = tl.load(X + batch * XB + u[:, None] * XT + k[None, :] * XC, (u[:, None] < LI) & (k[None, :] < CI), 0)
        w0 = tl.load(W + phase * CI * CO + k[:, None] * CO + c[None, :], (k[:, None] < CI) & (c[None, :] < CO), 0)
        acc = tl.dot(_activate(x0, FUSED, SLOPE), w0, acc, input_precision="ieee")
        x1 = tl.load(X + batch * XB + (u[:, None] - 1) * XT + k[None, :] * XC, (u[:, None] > 0) & (u[:, None] <= LI) & (k[None, :] < CI), 0)
        w1 = tl.load(W + (S + phase) * CI * CO + k[:, None] * CO + c[None, :], (k[:, None] < CI) & (c[None, :] < CO), 0)
        acc = tl.dot(_activate(x1, FUSED, SLOPE), w1, acc, input_precision="ieee")
    acc = acc.to(X.dtype.element_ty).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(B + c, c < CO, 0)[None, :].to(tl.float32)
    t = u * S + phase - P
    tl.store(Y + batch * LO * CO + t[:, None] * CO + c[None, :], acc, (t[:, None] >= 0) & (t[:, None] < LO) & (c[None, :] < CO))


def launch(x, weight, bias, stride, padding, channels, length, fused, slope, variant, split_k, layout):
    batch = x.shape[0]
    inputs = x.shape[1] if layout == "ncl" else x.shape[2]
    source_length = x.shape[2] if layout == "ncl" else x.shape[1]
    shape = (batch, channels, length) if layout == "ncl" else (batch, length, channels)
    output = torch.empty(shape, device=x.device, dtype=x.dtype)
    bias_ptr = output if bias is None else bias
    if layout == "nlc":
        grid = lambda meta: (triton.cdiv(channels, meta["BN"]), triton.cdiv(source_length + 1, meta["BU"]), batch * stride)
        _nlc[grid](x, weight, bias_ptr, output, inputs, channels, source_length, length, *x.stride(), S=stride, P=padding, HAS_BIAS=bias is not None, FUSED=fused, SLOPE=slope)
    else:
        partial = output if split_k == 1 else torch.empty((split_k, *shape), device=x.device, dtype=torch.float32)
        grid = lambda meta: (triton.cdiv(channels * stride, meta["BN"]) * triton.cdiv(source_length + 1, meta["BU"]), batch, split_k)
        _ncl[grid](x, weight, bias_ptr, partial, inputs, channels, source_length, length, *x.stride(), S=stride, P=padding, HAS_BIAS=bias is not None, FUSED=fused, SLOPE=slope, COMBINED=variant == "combined", SPLIT=split_k)
        if split_k != 1:
            _reduce[(triton.cdiv(output.numel(), 512),)](partial, bias_ptr, output, output.numel(), length, channels, bias is not None, split_k, 512)
    return output
