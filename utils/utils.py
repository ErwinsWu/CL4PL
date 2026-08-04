"""Shared configuration, checkpoint, and routing utilities for RIDE."""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml


def get_config(path):
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def set_seed(seed):
    seed = int(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=path,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def create_folder(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def create_model(
    model_name,
    tasks=None,
    dataset_name=None,
    use_lrra=True,
    use_bnra=False,
    use_multi_dec=True,
    lrra_stages=None,
    lrra_ranks=None,
    lrra_active_modules=None,
    lrra_rank=16,
    lrra_alpha=16,
    adapter_type="lrra",
    adapter_type_by_task=None,
    use_film=False,
    film_active_modules=None,
):
    del dataset_name, lrra_stages, lrra_ranks
    architecture = dict(
        n_blocks=[3, 3, 27, 3],
        atrous_rates=[6, 12, 18],
        multi_grids=[1, 2, 4],
        output_stride=8,
    )
    if model_name == "VANILLA":
        from model.pmnet import PMNet

        return PMNet(**architecture)
    if model_name != "LRRA":
        raise ValueError(f"RIDE release supports VANILLA or LRRA, got {model_name!r}")

    from model.pmnet_lrra import PMNet

    return PMNet(
        **architecture,
        tasks=tasks,
        use_lrra=use_lrra,
        use_bnra=use_bnra,
        use_multi_dec=use_multi_dec,
        lrra_active_modules=lrra_active_modules,
        lrra_rank=lrra_rank,
        lrra_alpha=lrra_alpha,
        adapter_type=adapter_type,
        adapter_type_by_task=adapter_type_by_task,
        use_film=use_film,
        film_active_modules=film_active_modules,
    )


def _checkpoint_state(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")


def load_pretrained_model(model, model_path, mapping="vanilla2new", device=None, logger=None):
    """Load either a source PMNet or an earlier RIDE deployment."""

    def report(message):
        print(message)
        if logger is not None:
            logger.info(message)

    source = _checkpoint_state(model_path, device or "cpu")
    if mapping in {"load", "direct"}:
        model.load_state_dict(source, strict=True)
        return model
    if mapping != "vanilla2new":
        raise ValueError(f"Unsupported RIDE checkpoint mapping: {mapping!r}")

    target = model.state_dict()
    mapped = {}
    for key, value in source.items():
        if key in target and value.shape == target[key].shape:
            mapped[key] = value

    # Source PMNet checkpoints use bare decoder keys. Map those weights to
    # every route so that a target decoder can be initialized from USC.
    bare_decoder = {key: value for key, value in source.items() if key.startswith("conv_up")}
    if bare_decoder:
        for target_key, target_value in target.items():
            if not target_key.startswith("decoder."):
                continue
            bare_key = target_key.split(".", 2)[-1]
            value = bare_decoder.get(bare_key)
            if value is not None and value.shape == target_value.shape:
                mapped[target_key] = value

    target.update(mapped)
    model.load_state_dict(target, strict=True)
    report(f"Loaded {len(mapped)}/{len(target)} tensors from {model_path}")
    return model


def freeze_model(model, task, freeze_mode="task"):
    """Freeze the shared state and every route other than ``task``."""
    if freeze_mode != "task":
        raise ValueError("The public RIDE release supports freeze_mode='task' only")
    for name, parameter in model.named_parameters():
        parameter.requires_grad = task in name
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.track_running_stats = task in name
            module.train(task in name)


def model_out(inputs, model_name, model, task=None):
    if model_name == "LRRA":
        return model((inputs, task))
    if model_name == "VANILLA":
        return model(inputs)
    raise ValueError(f"Unsupported RIDE model: {model_name!r}")
