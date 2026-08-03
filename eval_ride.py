#!/usr/bin/env python3
"""Evaluate the multi-decoder model with the dataloader.py split."""

import argparse
import csv
import json
import math
import os

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from dataloader import get_loader
from utils.utils import create_model, get_config, model_out


def load_state_dict(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")


def evaluate(model, loader, task, device):
    stats = {
        "pixels": 0,
        "sum_se": 0.0,
        "sum_ae": 0.0,
        "sum_y": 0.0,
        "sum_y2": 0.0,
        "ssim_sum": 0.0,
        "ssim_count": 0,
    }

    model.eval()
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc=f"Evaluating {task}"):
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model_out(inputs, "LRRA", model, task)

            diff = targets - outputs
            stats["pixels"] += targets.numel()
            stats["sum_se"] += torch.sum(diff.square()).item()
            stats["sum_ae"] += torch.sum(diff.abs()).item()
            stats["sum_y"] += torch.sum(targets).item()
            stats["sum_y2"] += torch.sum(targets.square()).item()

            targets_np = targets.cpu().numpy()
            outputs_np = outputs.cpu().numpy()
            for target, output in zip(targets_np, outputs_np):
                value = ssim(
                    np.squeeze(target),
                    np.squeeze(output),
                    data_range=1.0,
                    win_size=7,
                )
                if not np.isnan(value):
                    stats["ssim_sum"] += float(value)
                    stats["ssim_count"] += 1

    mse = stats["sum_se"] / stats["pixels"]
    mae = stats["sum_ae"] / stats["pixels"]
    mean_y = stats["sum_y"] / stats["pixels"]
    ss_tot = stats["sum_y2"] - stats["pixels"] * mean_y**2
    r2 = 1.0 - stats["sum_se"] / ss_tot if ss_tot > 0 else 0.0

    return {
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mae,
        "R2": r2,
        "SSIM": stats["ssim_sum"] / stats["ssim_count"],
        "PSNR": -10.0 * math.log10(mse) if mse > 0 else float("inf"),
        "test_samples": len(loader.dataset),
    }


def append_csv(path, checkpoint_path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "checkpoint",
                "task",
                "test_samples",
                "MSE",
                "RMSE",
                "MAE",
                "R2",
                "SSIM",
                "PSNR",
            ],
        )
        if not exists:
            writer.writeheader()
        for task, metrics in results.items():
            writer.writerow({"checkpoint": checkpoint_path, "task": task, **metrics})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", help="RIDE YAML used to construct domain routes")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", nargs="+", required=True, choices=["USC", "UCLA", "Boston"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--use_lrra", action="store_true")
    parser.add_argument("--use_bnra", action="store_true")
    parser.add_argument("--use_stam", action="store_true")
    parser.add_argument("--use_dec_lrra", action="store_true")
    parser.add_argument("--lrra_rank", type=int, default=16)
    parser.add_argument("--lrra_alpha", type=int, default=None)
    parser.add_argument("--lrra_active_modules", nargs="*", default=None)
    parser.add_argument("--adapter_type", choices=["lrra", "nlrra", "spatial", "channel"], default="lrra")
    parser.add_argument("--adapter_type_by_task", default="")
    parser.add_argument("--use_film", action="store_true")
    parser.add_argument("--film_active_modules", nargs="*", default=None)
    args = parser.parse_args()
    route_config = get_config(args.config).get("model", {}) if args.config else {}
    if args.lrra_alpha is None:
        args.lrra_alpha = args.lrra_rank
    adapter_type_by_task = None
    if args.adapter_type_by_task:
        adapter_type_by_task = {}
        for item in args.adapter_type_by_task.split(","):
            if not item.strip():
                continue
            task, adapter = item.split(":", 1)
            adapter_type_by_task[task.strip()] = adapter.strip()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    model = create_model(
        "LRRA",
        ["USC", "UCLA", "Boston"],
        use_lrra=route_config.get("use_lrra", args.use_lrra),
        use_bnra=route_config.get("use_bnra", args.use_bnra),
        use_stam=route_config.get("use_stam", args.use_stam),
        use_multi_dec=route_config.get("use_multi_dec", True),
        use_dec_lrra=route_config.get("use_dec_lrra", args.use_dec_lrra),
        lrra_active_modules=route_config.get("lrra_active_modules", args.lrra_active_modules),
        lrra_rank=int(route_config.get("lrra_rank", args.lrra_rank)),
        lrra_alpha=int(route_config.get("lrra_alpha", args.lrra_alpha)),
        adapter_type=route_config.get("adapter_type", args.adapter_type),
        adapter_type_by_task=route_config.get("adapter_type_by_task", adapter_type_by_task),
        use_film=route_config.get("use_film", args.use_film),
        film_active_modules=route_config.get("film_active_modules", args.film_active_modules),
    )
    model.load_state_dict(load_state_dict(args.checkpoint), strict=True)
    model.to(device)

    results = {}
    for task in args.tasks:
        _, test_loader, _ = get_loader(
            dir_dataset=f"./{task}/",
            train_ratio=args.train_ratio,
            test_ratio=args.test_ratio,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        results[task] = evaluate(model, test_loader, task, device)
        print(f"[{task}] {json.dumps(results[task], ensure_ascii=False)}")

    if args.output_csv:
        append_csv(args.output_csv, args.checkpoint, results)
        print(f"Metrics appended to: {args.output_csv}")


if __name__ == "__main__":
    main()
