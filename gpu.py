"""Batched PyTorch companion. Try python gpu.py --device auto --check."""
import argparse
import json
import math
import time

import numpy as np
import torch

import solution as ref

DTYPE = torch.float64


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        name = "cuda:0"
    if not (name.startswith("cuda:") and name[5:].isdigit()):
        raise ValueError("choose auto, cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Check the driver and PyTorch wheel or select --device cpu.")
    i = int(name[5:])
    if i >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {i} is outside the visible device list")
    return torch.device("cuda", i)


def check_result(result, expected, path="result"):
    """Recurse over the entire NumPy output. Reject missing fields and nonfinite values."""
    if isinstance(expected, dict):
        if not isinstance(result, dict) or result.keys() != expected.keys():
            raise AssertionError(f"field mismatch at {path}")
        return max((check_result(result[k], v, f"{path}.{k}") for k, v in expected.items()), default=0.)
    if isinstance(expected, (list, tuple)):
        if not isinstance(result, (list, tuple)) or len(result) != len(expected):
            raise AssertionError(f"length mismatch at {path}")
        return max((check_result(a, b, f"{path}[{i}]")
                    for i, (a, b) in enumerate(zip(result, expected))), default=0.)
    if isinstance(expected, (float, np.floating)):
        if not math.isfinite(result) or not math.isclose(result, expected, rel_tol=RTOL, abs_tol=ATOL):
            raise AssertionError(f"{path}: torch={result} numpy={expected}")
        return abs(result-expected)
    if result != expected:
        raise AssertionError(f"{path}: torch={result} numpy={expected}")
    return 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=256, help=BATCH_HELP)
    parser.add_argument("--check", action="store_true", help="also run the independent NumPy experiment")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        device = device_for(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    rows = ref.load()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        result = run(rows, device, args.batch_size)
    if cuda:
        torch.cuda.synchronize(device)
    report = dict(device=str(device), gpu=torch.cuda.get_device_name(device) if cuda else None,
                  torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
                  batch_size=args.batch_size, batch_unit=BATCH_HELP, dtype=str(DTYPE),
                  rows=len(rows), elapsed_seconds=time.perf_counter()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)
    if args.check:
        error = check_result(result, ref.run(rows.copy()))
        report["check"] = dict(reference="solution.run", passed=True,
                               max_abs_error=error, rtol=RTOL, atol=ATOL)
    print(json.dumps(dict(runtime=report, result=result), ensure_ascii=False, allow_nan=False, indent=2))



RTOL, ATOL = 1e-8, 1e-10
BATCH_HELP = "examples per gradient chunk (one full-data update per step)"


def forward(x, params):
    W, b, v, c = params
    h = torch.tanh(x @ W + b)
    return h, torch.bmm(h, v)+c


def step(params, parts, n, learn_features):
    grads = [torch.zeros_like(p) for p in params]
    for x, y in parts:
        h, out = forward(x, params)
        delta = (out-y)/n
        dh = torch.bmm(delta, params[2].transpose(1, 2))*(1.-h*h)
        grads[0].add_(x.T @ dh)
        grads[1].add_(dh.sum(1, keepdim=True))
        grads[2].add_(torch.bmm(h.transpose(1, 2), delta))
        grads[3].add_(delta.sum(1, keepdim=True))
    # Last half of the networks only train the final readout.
    grads[0].mul_(learn_features)
    grads[1].mul_(learn_features)
    for p, g in zip(params, grads):
        p.add_(g, alpha=-.15)


def ridge(train, y, test):
    center = train.mean(1, keepdim=True)
    hc = train-center
    ht = hc.transpose(1, 2)
    eye = torch.eye(train.shape[-1], device=train.device, dtype=train.dtype)
    rhs = ht @ (y-y.mean())
    w = torch.linalg.solve(torch.bmm(ht, hc)+eye, rhs)
    return torch.bmm(test-center, w)+y.mean()


def run(rows, device, batch):
    data = torch.as_tensor(rows, device=device, dtype=DTYPE)
    fit, test = data[data[:, 0] == 0], data[data[:, 0] == 1]
    x, y = fit[:, 1:-1], fit[:, -1:]
    u, v = test[:, 1:-1], test[:, -1:]
    nseeds = len(ref.SEEDS)
    # Stack matching pairs of trainable and frozen networks with identical seeds.
    starts = [ref.init(seed) for seed in ref.SEEDS]
    W, b, w, c = [torch.as_tensor(np.stack(values), dtype=DTYPE, device=device)
                  for values in zip(*(starts+starts))]
    params = [W, b[:, None, :], w[:, :, None], c[:, None, :]]
    learn = (torch.arange(2*nseeds, device=device) < nseeds)[:, None, None]
    parts = list(zip(x.split(batch), y.split(batch)))
    history = []
    for t in range(max(ref.STEPS)+1):
        if t in ref.STEPS:
            h, _ = forward(x, params)
            q, out = forward(u, params)
            probe = ridge(h[:nseeds], y, q[:nseeds])
            predictions = torch.stack([probe, out[:nseeds], out[nseeds:]])
            history.append((predictions-v).square().mean((2, 3)))
        if t < max(ref.STEPS):
            step(params, parts, len(x), learn)
    records = torch.stack(history).permute(2, 0, 1).tolist()
    return {str(seed): [dict(step=t, probe=p, net=n, frozen=f)
                        for t, (p, n, f) in zip(ref.STEPS, hist)]
            for seed, hist in zip(ref.SEEDS, records)}


if __name__ == "__main__":
    main()
