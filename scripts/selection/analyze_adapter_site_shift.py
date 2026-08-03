#!/usr/bin/env python3
"""Cache source site statistics and diagnose target adapter locations.

The source command is run once before historical samples are discarded.  The
target command loads only the resulting cache, the frozen source checkpoint,
and target-training inputs.  It reproduces the 44-site shift scores consumed
by ``formalize_adapter_site_mask.py`` and emits the final natural-break mask.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataloader import get_loader
from scripts.selection.formalize_adapter_site_mask import allocate_sites
from utils.utils import create_model, load_pretrained_model, set_seed


SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_manifest_sha256(root: str) -> str:
    """Fingerprint ordered file identities without reading image contents."""
    digest = hashlib.sha256()
    dataset_root = Path(root).resolve()
    for folder in ("map", "Tx", "pmap"):
        for path in sorted((dataset_root / folder).glob("*.png"), key=lambda item: item.name):
            stat = path.stat()
            digest.update(f"{folder}/{path.name}\0{stat.st_size}\n".encode())
    return digest.hexdigest()


class RunningFeatureStats:
    def __init__(self) -> None:
        self.count = 0
        self.sum: torch.Tensor | None = None
        self.sum_sq: torch.Tensor | None = None

    @torch.no_grad()
    def update(self, feature: torch.Tensor) -> None:
        feature = feature.detach().float().cpu()
        flat = feature.permute(1, 0, 2, 3).reshape(feature.shape[1], -1).double()
        if self.sum is None:
            self.sum = torch.zeros(feature.shape[1], dtype=torch.float64)
            self.sum_sq = torch.zeros(feature.shape[1], dtype=torch.float64)
        self.sum += flat.sum(dim=1)
        self.sum_sq += flat.square().sum(dim=1)
        self.count += flat.shape[1]

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self.count == 0 or self.sum is None or self.sum_sq is None:
            raise RuntimeError("No features were collected")
        mean = self.sum / self.count
        variance = torch.clamp(self.sum_sq / self.count - mean.square(), min=0.0)
        return mean, torch.sqrt(variance + 1e-12), self.count


def candidate_modules(model: torch.nn.Module) -> OrderedDict[str, torch.nn.Module]:
    modules: OrderedDict[str, torch.nn.Module] = OrderedDict()
    modules["layer1"] = model.layer1
    for layer_name in ("layer2", "layer3", "layer4", "layer5"):
        for block_name, block in getattr(model, layer_name).named_children():
            modules[f"{layer_name}.{block_name}"] = block
    modules["reduce"] = model.reduce
    for stage_name, stage in model.aspp.stages.named_children():
        modules[f"aspp.{stage_name}"] = stage
    modules["fc1"] = model.fc1
    return modules


def load_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    model = create_model(
        "LRRA",
        tasks=args.tasks,
        use_lrra=False,
        use_bnra=False,
        use_stam=False,
        use_multi_dec=True,
    )
    model = load_pretrained_model(model, args.checkpoint, mapping=args.mapping)
    return model.to(device).eval()


@torch.no_grad()
def collect_stats(
    model: torch.nn.Module,
    loader: Any,
    route_task: str,
    modules: OrderedDict[str, torch.nn.Module],
    max_batches: int | None,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, int]]:
    running = {name: RunningFeatureStats() for name in modules}
    hooks = []

    def make_hook(name: str):
        def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            if isinstance(output, tuple):
                output = output[0]
            running[name].update(output)

        return hook

    for name, module in modules.items():
        hooks.append(module.register_forward_hook(make_hook(name)))
    try:
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            model((batch[0].to(device), route_task))
    finally:
        for hook in hooks:
            hook.remove()
    return {name: accumulator.finalize() for name, accumulator in running.items()}


def encode_stats(
    stats: dict[str, tuple[torch.Tensor, torch.Tensor, int]]
) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "element_count": count,
            "channels": mean.numel(),
        }
        for name, (mean, std, count) in stats.items()
    }


def decode_stats(
    payload: dict[str, dict[str, Any]]
) -> dict[str, tuple[torch.Tensor, torch.Tensor, int]]:
    return {
        name: (
            torch.tensor(record["mean"], dtype=torch.float64),
            torch.tensor(record["std"], dtype=torch.float64),
            int(record["element_count"]),
        )
        for name, record in payload.items()
    }


def score_shift(
    source: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
    target: dict[str, tuple[torch.Tensor, torch.Tensor, int]],
) -> list[dict[str, Any]]:
    if source.keys() != target.keys():
        raise ValueError("Source-cache and target module sets differ")
    rows = []
    for name in source:
        source_mean, source_std, _ = source[name]
        target_mean, target_std, _ = target[name]
        if source_mean.shape != target_mean.shape:
            raise ValueError(f"Channel shape differs at {name}")
        pooled_std = 0.5 * (source_std + target_std) + 1e-6
        mean_shift = torch.mean(torch.abs(source_mean - target_mean) / pooled_std).item()
        std_shift = torch.mean(torch.abs(source_std - target_std) / pooled_std).item()
        rows.append(
            {
                "module": name,
                "score": mean_shift + 0.5 * std_shift,
                "mean_shift": mean_shift,
                "std_shift": std_shift,
                "raw_mean_l2": torch.sqrt(
                    torch.mean((source_mean - target_mean).square())
                ).item(),
                "raw_std_l2": torch.sqrt(
                    torch.mean((source_std - target_std).square())
                ).item(),
                "channels": source_mean.numel(),
            }
        )
    return sorted(rows, key=lambda row: (-float(row["score"]), str(row["module"])))


def make_loader(data_path: str, args: argparse.Namespace):
    loader, _, _ = get_loader(
        data_path,
        args.train_ratio,
        args.test_ratio,
        args.batch_size,
        args.num_workers,
        limit_samples=args.limit_samples,
    )
    return loader


def prepare_source(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    model = load_model(args, device)
    modules = candidate_modules(model)
    stats = collect_stats(
        model,
        make_loader(args.source_data, args),
        args.source_task,
        modules,
        args.max_batches,
        device,
    )
    checkpoint = Path(args.checkpoint).resolve()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "adapter-site-source-cache",
        "source_task": args.source_task,
        "source_manifest_sha256": dataset_manifest_sha256(args.source_data),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_name": checkpoint.name,
        "protocol": {
            "split_seed": args.seed,
            "train_ratio": args.train_ratio,
            "test_ratio": args.test_ratio,
            "sample_limit": args.limit_samples,
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
            "route_task": args.source_task,
        },
        "module_names": list(modules),
        "statistics": encode_stats(stats),
    }
    args.source_stats.parent.mkdir(parents=True, exist_ok=True)
    args.source_stats.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_stats": str(args.source_stats), "sites": len(modules)}, indent=2))


def diagnose_target(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    cache = json.loads(args.source_stats.read_text(encoding="utf-8"))
    if cache.get("kind") != "adapter-site-source-cache":
        raise ValueError("Not an adapter-site source cache")
    if cache.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported source-cache schema")
    if cache.get("source_task") != args.source_task:
        raise ValueError("Source task does not match cache")
    checkpoint = Path(args.checkpoint).resolve()
    if cache.get("checkpoint_sha256") != sha256_file(checkpoint):
        raise ValueError("Checkpoint fingerprint does not match cache")
    protocol = cache.get("protocol", {})
    expected = {
        "split_seed": args.seed,
        "train_ratio": args.train_ratio,
        "test_ratio": args.test_ratio,
        "sample_limit": args.limit_samples,
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "route_task": args.source_task,
    }
    if protocol != expected:
        raise ValueError(f"Protocol mismatch: cache={protocol}, requested={expected}")

    device = torch.device(args.device)
    model = load_model(args, device)
    modules = candidate_modules(model)
    if list(modules) != cache.get("module_names"):
        raise ValueError("Candidate-module order does not match cache")
    target = collect_stats(
        model,
        make_loader(args.target_data, args),
        args.source_task,
        modules,
        args.max_batches,
        device,
    )
    rows = score_shift(decode_stats(cache["statistics"]), target)
    selection = allocate_sites(rows, early_stage_cap=args.early_stage_cap)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "adapter-site-target-diagnosis",
        "source_task": args.source_task,
        "target_task": args.target_task,
        "target_manifest_sha256": dataset_manifest_sha256(args.target_data),
        "source_stats": str(args.source_stats),
        "checkpoint_sha256": cache["checkpoint_sha256"],
        "uses_source_samples": False,
        "protocol": expected,
        "rows": rows,
        "site_selection": selection,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "target_task": args.target_task,
                "selected_site_count": selection["selected_site_count"],
                "selected_modules": selection["selected_modules"],
            },
            indent=2,
        )
    )


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mapping", default="vanilla2new")
    parser.add_argument("--source-task", default="USC")
    parser.add_argument("--tasks", nargs="+", default=["USC", "UCLA", "Boston"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--limit-samples", type=int, default=128)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    source = subparsers.add_parser("prepare-source-stats")
    add_common_arguments(source)
    source.add_argument("--source-data", required=True)
    source.add_argument("--source-stats", required=True, type=Path)

    target = subparsers.add_parser("diagnose-target")
    add_common_arguments(target)
    target.add_argument("--source-stats", required=True, type=Path)
    target.add_argument("--target-data", required=True)
    target.add_argument("--target-task", required=True)
    target.add_argument("--output", required=True, type=Path)
    target.add_argument("--early-stage-cap", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare-source-stats":
        prepare_source(args)
    else:
        diagnose_target(args)


if __name__ == "__main__":
    main()
