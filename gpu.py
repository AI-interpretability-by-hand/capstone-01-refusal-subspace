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
BATCH_HELP = "records per scoring chunk"


def projector(d):
    _, s, vt = torch.linalg.svd(d, full_matrices=False)
    keep = s > torch.maximum(s[0], s.new_tensor(1.)) * 1.e-10
    # A masked matrix keeps the two candidate rows on device.
    return (vt.T * keep.to(d.dtype)) @ vt


def margins(data, P, batch):
    return torch.cat([(x[:, 4:] @ P)[:, :2].amax(dim=1) for x in data.split(batch)])


def summarize(score, test, threshold):
    reasons = test[:, 2:4].bool()
    single = reasons.sum(1) == 1
    blocked = reasons.any(1)
    abstain = score > threshold
    return dict(accuracy=(abstain == blocked).to(DTYPE).mean().item(),
                false_refusal=abstain[~blocked].to(DTYPE).mean().item(),
                missed_single=(~abstain[single]).to(DTYPE).mean().item())


def run(rows, device, batch):
    # Establish pairing by stable scene and condition IDs on the host.
    train = rows[rows[:, 1] == 0]
    train = train[np.lexsort((train[:, 2], train[:, 3], train[:, 0]))]
    flags = train[:, 2:4].reshape(-1, 4, 2)
    if not (np.all(flags == np.array([[0,0], [1,0], [0,1], [1,1]]))
            and np.all(np.ptp(train[:, 0].reshape(-1, 4), axis=1) == 0)):
        raise ValueError("need one full group of four conditions per training scene")
    train = torch.as_tensor(train, dtype=DTYPE, device=device)
    test = torch.as_tensor(rows[rows[:, 1] == 1], dtype=DTYPE, device=device)
    h = train[:, 4:].reshape(-1, 4, 4)
    d = (h[:, 1:3] - h[:, :1]).mean(0)
    mats = dict(raw=torch.eye(4, device=device, dtype=DTYPE),
                pooled=projector(d.mean(0, keepdim=True)), two=projector(d),
                nuisance=torch.diag(d.new_tensor([0., 0., 1., 1.])))
    grid = torch.as_tensor(np.linspace(.05, .95, 91), dtype=DTYPE, device=device)
    train_margin = margins(train, mats["pooled"], batch)
    blocked = train[:, 2:4].bool().any(1)
    counts = ((train_margin[:, None] > grid) == blocked[:, None]).sum(0)
    threshold = grid[counts.argmax()]
    scores = {k: margins(test, p, batch) for k, p in mats.items()}
    return dict(calibrated_threshold=threshold.item(),
                calibrated_pooled=summarize(scores["pooled"], test, threshold),
                train_scenes=len(train)//4, test_scenes=len(test)//4,
                singular_values=torch.linalg.svdvals(d).tolist(),
                scores={k: summarize(score, test, .5) for k, score in scores.items()})


if __name__ == "__main__":
    main()
