#!/usr/bin/env python3
"""Cached-source, train-only adapter-family and FiLM diagnosis.

This release version implements the formal rule reported in the RIDE paper.
It intentionally does not select adapter sites or rank:

* site allocation is implemented by ``formalize_adapter_site_mask.py``;
* rank is fixed independently by the registered rank-sensitivity study.

Source moments and source-only calibration are computed once, when the source
model is prepared, and serialized as a compact JSON record.  Later target
diagnoses read that record and target-domain training inputs only; they never
reopen the source dataset.

The script must be run from a CL4PL training checkout that provides
``dataloader.get_loader`` and ``utils.utils.{create_model,load_pretrained_model}``.
No target labels, validation predictions, or test predictions enter the
diagnosis.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


LAYERS = ["layer1", "layer2", "reduce", "layer3", "layer4", "layer5", "aspp", "fc1"]
HIGH_LEVEL = {"layer5", "aspp", "fc1"}
FILM_MEAN_GATE = 0.35
CHANNEL_MEAN_GATE = 0.25
RAW_CHANNEL_GATE = 0.75


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=("prepare-source-stats", "diagnose-target"),
        help="Cache source summaries once or diagnose one target from that cache.",
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--old_domain", default="USC")
    parser.add_argument("--new_domain")
    parser.add_argument("--old_dataset", default="./USC/")
    parser.add_argument("--new_dataset")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/pretrained/USC_best_model_dataloader.pth",
    )
    parser.add_argument(
        "--source_stats",
        required=True,
        help="JSON cache written in source preparation and read for target diagnosis.",
    )
    parser.add_argument("--output")
    parser.add_argument("--sample_limit", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--tasks", default="USC,UCLA,Boston")
    return parser.parse_args()


class RunningStats:
    def __init__(self):
        self.n = 0
        self.sum_z = None
        self.sum_z2 = None
        self.sum_channel_mean = None
        self.sum_channel_std = None

    def update(self, feat):
        feat = feat.detach().float()
        if feat.ndim != 4:
            return
        z = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        c_mean = feat.mean((2, 3))
        c_std = feat.std((2, 3), unbiased=False)
        if self.sum_z is None:
            self.sum_z = z.sum(0).cpu()
            self.sum_z2 = (z * z).sum(0).cpu()
            self.sum_channel_mean = c_mean.sum(0).cpu()
            self.sum_channel_std = c_std.sum(0).cpu()
        else:
            self.sum_z += z.sum(0).cpu()
            self.sum_z2 += (z * z).sum(0).cpu()
            self.sum_channel_mean += c_mean.sum(0).cpu()
            self.sum_channel_std += c_std.sum(0).cpu()
        self.n += feat.shape[0]

    def finalize(self):
        mean = self.sum_z / self.n
        var = (self.sum_z2 / self.n - mean * mean).clamp_min(0)
        return {
            "mean": mean,
            "std": var.sqrt(),
            "channel_mean": self.sum_channel_mean / self.n,
            "channel_std": self.sum_channel_std / self.n,
        }


def register_hooks(model, bucket):
    modules = dict(model.named_modules())
    handles = []
    for name in LAYERS:
        if name not in modules:
            raise KeyError(f"Missing diagnostic layer: {name}")

        def hook(_module, _inputs, output, layer=name):
            bucket[layer] = output[0] if isinstance(output, tuple) else output

        handles.append(modules[name].register_forward_hook(hook))
    return handles


@torch.no_grad()
def collect_stats(model, loader, task, device, limit):
    stats = {name: RunningStats() for name in LAYERS}
    bucket = {}
    handles = register_hooks(model, bucket)
    seen = 0
    model.eval()
    try:
        for inputs, _targets in loader:
            bucket.clear()
            model((inputs.to(device), task))
            for name, feat in bucket.items():
                stats[name].update(feat)
            seen += inputs.shape[0]
            if seen >= limit:
                break
    finally:
        for handle in handles:
            handle.remove()
    return {name: value.finalize() for name, value in stats.items()}


def compare(source, target):
    rows = []
    for name in LAYERS:
        old, new = source[name], target[name]
        mean_shift = float(
            torch.linalg.vector_norm(old["mean"] - new["mean"])
            / math.sqrt(old["mean"].numel())
        )
        std_shift = float(
            torch.linalg.vector_norm(old["std"] - new["std"])
            / math.sqrt(old["std"].numel())
        )
        channel_shift = float(
            1
            - F.cosine_similarity(
                old["channel_mean"].flatten(), new["channel_mean"].flatten(), dim=0
            ).clamp(-1, 1)
            + 1
            - F.cosine_similarity(
                old["channel_std"].flatten(), new["channel_std"].flatten(), dim=0
            ).clamp(-1, 1)
        )
        rows.append(
            {
                "layer": name,
                "activation_shift": mean_shift + std_shift,
                "channel_shift": channel_shift,
            }
        )
    return rows


def minmax(rows, source_key, output_key):
    values = [row[source_key] for row in rows]
    lo, hi = min(values), max(values)
    for row in rows:
        row[output_key] = (
            0.0 if hi <= lo else (row[source_key] - lo) / (hi - lo)
        )


def calibrate(rows, baseline):
    baseline_by_layer = {row["layer"]: row for row in baseline}
    for row in rows:
        for key in ("activation_shift", "channel_shift"):
            raw = row[key]
            null = baseline_by_layer[row["layer"]][key]
            row[f"{key}_baseline"] = null
            row[f"{key}_excess"] = max(0.0, raw - null) / (raw + null + 1e-8)
    for key in ("activation_shift", "channel_shift"):
        minmax(rows, f"{key}_excess", f"{key}_norm")


def diagnose(rows):
    raw_top = sorted(
        rows, key=lambda row: row["activation_shift_raw_norm"], reverse=True
    )[:3]
    raw_high_channel = {
        row["layer"]
        for row in rows
        if row["channel_shift_raw_norm"] >= RAW_CHANNEL_GATE
    }
    overlap = sorted({row["layer"] for row in raw_top} & raw_high_channel & HIGH_LEVEL)
    activation_mean = float(np.mean([row["activation_shift_norm"] for row in rows]))
    channel_mean = float(np.mean([row["channel_shift_norm"] for row in rows]))
    use_film = activation_mean >= FILM_MEAN_GATE
    use_channel = channel_mean >= CHANNEL_MEAN_GATE and bool(overlap)
    return {
        "scores": {
            "activation_mean": activation_mean,
            "channel_mean": channel_mean,
        },
        "evidence": {
            "raw_top3_activation_layers": [row["layer"] for row in raw_top],
            "raw_high_channel_layers": sorted(raw_high_channel),
            "high_level_overlap": overlap,
        },
        "decision": {
            "adapter_family": "channel" if use_channel else "lrra",
            "use_film": use_film,
        },
        "thresholds": {
            "film_mean": FILM_MEAN_GATE,
            "channel_mean": CHANNEL_MEAN_GATE,
            "raw_channel": RAW_CHANNEL_GATE,
        },
    }


def split_source_loader(loader):
    half = len(loader.dataset) // 2
    kwargs = {
        "batch_size": loader.batch_size,
        "shuffle": False,
        "num_workers": 0,
        "pin_memory": getattr(loader, "pin_memory", False),
    }
    return (
        DataLoader(Subset(loader.dataset, range(half)), **kwargs),
        DataLoader(Subset(loader.dataset, range(half, len(loader.dataset))), **kwargs),
    )


def tensor_stats_to_json(stats):
    return {
        layer: {
            key: value.tolist()
            for key, value in layer_stats.items()
        }
        for layer, layer_stats in stats.items()
    }


def tensor_stats_from_json(payload):
    return {
        layer: {
            key: torch.tensor(value, dtype=torch.float32)
            for key, value in layer_stats.items()
        }
        for layer, layer_stats in payload.items()
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)


def main():
    args = parse_args()
    if args.mode == "diagnose-target":
        if not args.new_domain or not args.new_dataset or not args.output:
            raise ValueError(
                "diagnose-target requires --new_domain, --new_dataset, and --output"
            )
    random.seed(args.split_seed)
    np.random.seed(args.split_seed)
    torch.manual_seed(args.split_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.split_seed)

    root = os.path.abspath(args.project_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from dataloader import get_loader
    from utils.utils import create_model, load_pretrained_model

    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )
    model = create_model(
        "LRRA",
        tasks=tasks,
        dataset_name=args.old_domain,
        use_lrra=False,
        use_bnra=False,
        use_stam=False,
        use_multi_dec=True,
    )
    model = load_pretrained_model(model, args.checkpoint, mapping="vanilla2new")
    model.to(device)

    common_loader_kwargs = {
        "train_ratio": 0.7,
        "test_ratio": 0.2,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "limit_samples": args.sample_limit,
    }

    if args.mode == "prepare-source-stats":
        old_train, _, _ = get_loader(args.old_dataset, **common_loader_kwargs)
        old_a, old_b = split_source_loader(old_train)
        source_stats = collect_stats(
            model, old_train, args.old_domain, device, args.sample_limit
        )
        baseline = compare(
            collect_stats(model, old_a, args.old_domain, device, args.sample_limit),
            collect_stats(model, old_b, args.old_domain, device, args.sample_limit),
        )
        payload = {
            "schema_version": 1,
            "source_domain": args.old_domain,
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "protocol": {
                "sample_limit": args.sample_limit,
                "batch_size": args.batch_size,
                "split_seed": args.split_seed,
                "source_split_calibration": True,
                "layers": LAYERS,
            },
            "source_stats": tensor_stats_to_json(source_stats),
            "source_null_discrepancies": baseline,
        }
        write_json(args.source_stats, payload)
        print(json.dumps({
            "source_stats": os.path.abspath(args.source_stats),
            "source_domain": args.old_domain,
            "checkpoint_sha256": payload["checkpoint_sha256"],
        }, indent=2))
        return

    if not os.path.isfile(args.source_stats):
        raise FileNotFoundError(
            "Source-statistics cache not found. Run prepare-source-stats first: "
            f"{args.source_stats}"
        )
    with open(args.source_stats, encoding="utf-8") as stream:
        source_cache = json.load(stream)
    if source_cache.get("source_domain") != args.old_domain:
        raise ValueError("source-domain mismatch between CLI and statistics cache")
    checkpoint_sha256 = sha256_file(args.checkpoint)
    if source_cache.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("checkpoint fingerprint does not match statistics cache")
    cached_protocol = source_cache.get("protocol", {})
    if cached_protocol.get("split_seed") != args.split_seed:
        raise ValueError("split seed does not match statistics cache")
    if cached_protocol.get("sample_limit") != args.sample_limit:
        raise ValueError("sample limit does not match statistics cache")

    new_train, _, _ = get_loader(args.new_dataset, **common_loader_kwargs)
    source_stats = tensor_stats_from_json(source_cache["source_stats"])
    baseline = source_cache["source_null_discrepancies"]
    rows = compare(
        source_stats,
        collect_stats(model, new_train, args.old_domain, device, args.sample_limit),
    )
    for key in ("activation_shift", "channel_shift"):
        minmax(rows, key, f"{key}_raw_norm")
    calibrate(rows, baseline)
    payload = {
        "protocol": {
            "old_domain": args.old_domain,
            "new_domain": args.new_domain,
            "sample_limit": args.sample_limit,
            "batch_size": args.batch_size,
            "split_seed": args.split_seed,
            "source_split_calibration": True,
            "source_stats_file": os.path.abspath(args.source_stats),
            "source_checkpoint_sha256": checkpoint_sha256,
            "reopens_source_dataset": False,
            "uses_target_labels": False,
            "uses_validation_or_test_predictions": False,
        },
        "layers": rows,
        "diagnosis": diagnose(rows),
    }
    write_json(args.output, payload)
    print(json.dumps(payload["diagnosis"], indent=2))


if __name__ == "__main__":
    main()
