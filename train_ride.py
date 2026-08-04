"""Train the source PMNet or one configured RIDE target route."""

import argparse
import time
from pathlib import Path

import torch
from tqdm import tqdm

from dataloader import get_loader
from utils.utils import (
    create_folder,
    create_model,
    freeze_model,
    get_config,
    load_pretrained_model,
    model_out,
    set_seed,
    setup_logging,
)


def _device(gpu_id):
    if torch.cuda.is_available():
        torch.cuda.set_device(int(gpu_id))
        return torch.device(f"cuda:{int(gpu_id)}")
    return torch.device("cpu")


def _restore_frozen_state(model, task):
    if task is not None:
        freeze_model(model, task=task, freeze_mode="task")


def _checkpoint_payload(model, optimizer, scheduler, epoch, best_val_loss, counter):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
        "early_stopping_counter": counter,
    }


def train_model(model, loaders, dataset_name, model_name, task, config, logger):
    device = _device(config.get("gpu_id", 0))
    model.to(device)
    criterion = torch.nn.MSELoss()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(
        trainable,
        lr=float(config["lr"]),
        weight_decay=float(config.get("weight_decay", 0)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    checkpoint_dir = Path(create_folder(config["checkpoint_path"]))
    start_epoch = 0
    best_val_loss = float("inf")
    counter = 0

    resume = config.get("resume_checkpoint")
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_val_loss = float(checkpoint["best_val_loss"])
        counter = int(checkpoint["early_stopping_counter"])

    patience = int(config.get("early_stopping_patience", 30))
    min_delta = float(config.get("early_stopping_min_delta", 1e-4))
    final_epoch = start_epoch

    for epoch in range(start_epoch, int(config["num_epochs"])):
        model.train()
        _restore_frozen_state(model, task)
        train_loss = 0.0
        for inputs, targets in tqdm(loaders["train"], desc=f"Epoch {epoch + 1}"):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model_out(inputs, model_name, model, task)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loaders["train"])

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in loaders["val"]:
                inputs, targets = inputs.to(device), targets.to(device)
                val_loss += criterion(
                    model_out(inputs, model_name, model, task), targets
                ).item()
        val_loss /= len(loaders["val"])
        scheduler.step(val_loss)
        final_epoch = epoch + 1
        logger.info(
            "epoch=%d train_mse=%.8f val_mse=%.8f lr=%.8g",
            final_epoch,
            train_loss,
            val_loss,
            optimizer.param_groups[0]["lr"],
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            counter = 0
            payload = _checkpoint_payload(
                model, optimizer, scheduler, final_epoch, best_val_loss, counter
            )
            torch.save(payload, checkpoint_dir / f"{dataset_name}_best_model.pth")
        else:
            counter += 1
            if counter >= patience:
                break

        payload = _checkpoint_payload(
            model, optimizer, scheduler, final_epoch, best_val_loss, counter
        )
        torch.save(payload, checkpoint_dir / f"{dataset_name}_latest.pth")

    torch.save(
        _checkpoint_payload(
            model, optimizer, scheduler, final_epoch, best_val_loss, counter
        ),
        checkpoint_dir / f"{dataset_name}_final.pth",
    )


def build_model(config, logger):
    model_config = config["model"]
    dataset_config = config["dataset"]
    model = create_model(
        model_config["model_name"],
        tasks=model_config.get("tasks"),
        dataset_name=dataset_config["dataset_name"],
        use_lrra=model_config.get("use_lrra", True),
        use_bnra=model_config.get("use_bnra", False),
        use_multi_dec=model_config.get("use_multi_dec", True),
        lrra_active_modules=model_config.get("lrra_active_modules"),
        lrra_rank=int(model_config.get("lrra_rank", 16)),
        lrra_alpha=int(model_config.get("lrra_alpha", 16)),
        adapter_type=model_config.get("adapter_type", "lrra"),
        adapter_type_by_task=model_config.get("adapter_type_by_task"),
        use_film=model_config.get("use_film", False),
        film_active_modules=model_config.get("film_active_modules"),
        input_channels=int(dataset_config.get("num_channels", 2)),
    )

    task = model_config.get("task")
    pretrained = model_config.get("pretrained_model")
    if model_config["model_name"] == "LRRA":
        if not pretrained or not Path(pretrained).is_file():
            raise FileNotFoundError(f"Target route requires pretrained_model: {pretrained}")
        load_pretrained_model(model, pretrained, mapping="vanilla2new", logger=logger)
        source = model_config.get("decoder_init_source", "USC")
        if task != source:
            model.decoder[task].load_state_dict(model.decoder[source].state_dict())
        freeze_model(model, task=task, freeze_mode=model_config.get("freeze_mode", "task"))
    return model, task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = get_config(args.config)
    dataset_config = config["dataset"]
    training_config = config["training"]
    set_seed(training_config.get("seed", 42))
    logger = setup_logging(
        Path(config["logs"]["train_logger_path"])
        / f"{dataset_config['dataset_name']}_train.log"
    )
    model, task = build_model(config, logger)
    train_loader, test_loader, val_loader = get_loader(
        dataset_config["dataset"],
        dataset_config["train_ratio"],
        dataset_config["test_ratio"],
        dataset_config["batch_size"],
        dataset_config["num_workers"],
        limit_samples=dataset_config.get("limit_samples"),
        limit_sample_seed=dataset_config.get("limit_sample_seed"),
    )
    start = time.time()
    train_model(
        model,
        {"train": train_loader, "test": test_loader, "val": val_loader},
        dataset_config["dataset_name"],
        config["model"]["model_name"],
        task,
        training_config,
        logger,
    )
    logger.info("training_minutes=%.2f", (time.time() - start) / 60.0)


if __name__ == "__main__":
    main()
