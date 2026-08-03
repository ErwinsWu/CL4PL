import argparse
from utils.utils import get_config, setup_logging, create_model, create_folder, load_pretrained_model, freeze_model, set_seed
from dataloader import (
    get_loader,
    get_loader_from_multiple_datasets,
    get_spectrumnet_loader,
    get_spectrumnet_loader_from_multiple_scenes,
)
from torch.utils.data import DataLoader, ConcatDataset, Subset
from utils.utils import kd_criterion, encoder_criterion, model_out
import torch
import torch.nn as nn
from tqdm import tqdm
import os
import time


def _final_output(inputs, raw_outputs, training_config):
    base_channel = training_config.get('residual_base_channel', None)
    if base_channel is None:
        return raw_outputs
    base_channel = int(base_channel)
    residual_scale = float(training_config.get('residual_scale', 1.0))
    return inputs[:, base_channel:base_channel + 1] + residual_scale * raw_outputs


def _residual_tv_loss(raw_outputs, training_config):
    weight = float(training_config.get('residual_tv_weight', 0.0))
    if weight <= 0:
        return raw_outputs.new_tensor(0.0)
    residual_scale = float(training_config.get('residual_scale', 1.0))
    residual = residual_scale * raw_outputs
    tv_h = torch.mean(torch.abs(residual[:, :, 1:, :] - residual[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(residual[:, :, :, 1:] - residual[:, :, :, :-1]))
    return weight * (tv_h + tv_w)


def _refreeze_after_train_mode(model, task, training_config):
    refreeze_policy = training_config.get('refreeze_after_train_mode')
    if refreeze_policy is False:
        return
    # Safe default: whenever a preceding protocol step froze any parameters,
    # model.train() must not silently reactivate frozen BatchNorm statistics.
    # Fully trainable Stage-1/FT runs remain untouched. The explicit False
    # override is reserved for controlled ablations of the old behavior.
    if refreeze_policy is None and all(param.requires_grad for param in model.parameters()):
        return
    freeze_mode = training_config.get('freeze_mode', 'task')
    freeze_model(model, task, freeze_mode=freeze_mode)


def train_model(model, dataset, dataset_name, training_config, logger, model_name, last_epoch=None, task=None, cl=None, lambda_cl=1000, tea_model=None, lambda_kd=0.5):
    num_epochs = training_config['num_epochs']
    checkpoint_path = training_config['checkpoint_path']

    # define device - 支持 GPU 选择
    gpu_id = training_config.get('gpu_id', 0)  # 默认使用 GPU 0
    if torch.cuda.is_available():
        device = f'cuda:{gpu_id}'
        torch.cuda.set_device(gpu_id)
        logger.info(f"Using GPU: {device}")
        print(f"Using GPU: {device}")
    else:
        device = 'cpu'
        logger.info("CUDA not available, using CPU")
        print("CUDA not available, using CPU")
    model.to(device)

    train_loader = dataset['train']
    val_loader = dataset['val']

    # define optimizer and loss function
    weight_decay = float(training_config.get('weight_decay', 0))
    optimizer = torch.optim.Adam(model.parameters(), lr=training_config['lr'], weight_decay=weight_decay)
    if training_config['loss'] == 'MSE':
        ceriterion = torch.nn.MSELoss()

    # define scheduler
    # factor=0.5: 每次减少一半，更温和的学习率衰减
    # patience=10: 等待更长时间再衰减
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    # 初始化训练状态
    best_val_loss = float('inf')
    early_stopping_patience = training_config.get('early_stopping_patience', 10)
    early_stopping_min_delta = training_config.get('early_stopping_min_delta', 0.001)
    early_stopping_counter = 0
    start_epoch = 0

    # ============================================================
    # 恢复训练：加载完整 checkpoint
    # ============================================================
    resume_checkpoint = training_config.get('resume_checkpoint', None)
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        logger.info(f"Resuming training from checkpoint: {resume_checkpoint}")
        print(f"Resuming training from checkpoint: {resume_checkpoint}")

        checkpoint = torch.load(resume_checkpoint, map_location=device)

        # 加载模型权重
        model.load_state_dict(checkpoint['model_state_dict'])

        # 加载优化器状态
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # 加载调度器状态
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 恢复训练状态
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint['best_val_loss']
        early_stopping_counter = checkpoint['early_stopping_counter']

        logger.info(f"Resumed from epoch {start_epoch}, best_val_loss: {best_val_loss:.6f}, early_stopping_counter: {early_stopping_counter}")
        print(f"Resumed from epoch {start_epoch}, best_val_loss: {best_val_loss:.6f}, early_stopping_counter: {early_stopping_counter}")

    # 兼容旧的 continue_train 模式（仅恢复 epoch 和 best_val_loss，不恢复优化器状态）
    elif training_config.get('continue_train', False):
        last_epoch = training_config.get('last_epoch', None)
        if last_epoch is not None and last_epoch > 0:
            start_epoch = last_epoch
            model_path = training_config.get('model_path', None)
            if model_path and os.path.exists(model_path):
                model = load_pretrained_model(model, model_path, logger=logger)
            best_val_loss = float(training_config.get('best_val_loss', 'inf'))
            logger.info(f"Continuing from epoch {start_epoch} (legacy mode, optimizer state not restored)")

    # 训练循环
    for epoch in range(start_epoch, num_epochs):
        model.train()
        _refreeze_after_train_mode(model, task, training_config)
        train_loss = 0.0

        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            if cl is not None:
                loss = lambda_cl * cl.penalty()
            if tea_model is not None:
                tea_encoder_o, x1, x2, x3, x4, x5 = tea_model.encoder(inputs)
                tea_o = tea_model.decoder(tea_encoder_o, (inputs, x1, x2, x3, x4, x5))
                stu_encoder_o, x1, x2, x3, x4, x5 = model.encoder(inputs)
                stu_o = model.decoder(stu_encoder_o, (inputs, x1, x2, x3, x4, x5))
                loss = (1-lambda_kd) * ceriterion(stu_o, targets) + lambda_kd * encoder_criterion(stu_encoder_o, tea_encoder_o) + lambda_kd * kd_criterion(stu_o, tea_o)
                loss = loss.mean()
            else:
                raw_outputs = model_out(inputs, model_name, model, task)
                outputs = _final_output(inputs, raw_outputs, training_config)
                loss = ceriterion(outputs, targets) + _residual_tv_loss(raw_outputs, training_config)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # eval
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc=f"Validation Epoch {epoch+1}"):
                inputs = inputs.to(device)
                targets = targets.to(device)
                outputs = model_out(inputs, model_name, model, task)
                outputs = _final_output(inputs, outputs, training_config)
                loss = ceriterion(outputs, targets)
                val_loss += loss.item()
            val_loss /= len(val_loader)
        logger.info(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        scheduler.step(val_loss)

        # ============================================================
        # 保存完整 checkpoint（方案 A）
        # ============================================================
        if val_loss < best_val_loss - early_stopping_min_delta:
            # 验证损失有显著改善
            logger.info(f"Model saved at epoch {epoch+1} with validation loss: {best_val_loss:.6f} -> {val_loss:.6f}")
            print(f"Model saved at epoch {epoch+1} with validation loss: {best_val_loss:.6f} -> {val_loss:.6f}")
            best_val_loss = val_loss
            early_stopping_counter = 0  # 重置计数器
            create_folder(checkpoint_path)

            # 保存完整 checkpoint（包含所有训练状态）
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'early_stopping_counter': early_stopping_counter,
            }
            save_path = os.path.join(checkpoint_path, f"{dataset_name}_best_model.pth")
            torch.save(checkpoint, save_path)

            # 同时保存一份 latest checkpoint（用于恢复训练）
            latest_path = os.path.join(checkpoint_path, f"{dataset_name}_latest.pth")
            torch.save(checkpoint, latest_path)

            # 检查 decoder 键格式（仅用于日志警告，不影响保存）
            state_dict = model.state_dict()
            _has_vanilla_decoder = any(k.startswith('conv_up') for k in state_dict)
            if _has_vanilla_decoder:
                logger.warning(f"警告: 模型 decoder 键为 VANILLA 格式（conv_up*），应为 decoder.{{task}}.* 格式")
                logger.warning(f"请检查模型创建时是否正确设置了 use_multi_dec 和 tasks 参数")
        else:
            # 验证损失没有显著改善
            early_stopping_counter += 1
            logger.info(f"Early stopping counter: {early_stopping_counter}/{early_stopping_patience}")
            print(f"Early stopping counter: {early_stopping_counter}/{early_stopping_patience}")

            # 检查是否触发早停
            if early_stopping_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    # ============================================================
    # 训练结束时保存 final checkpoint（方便恢复）
    # ============================================================
    # 计算实际训练的最后一个 epoch
    final_epoch = epoch + 1 if 'epoch' in locals() else start_epoch
    final_checkpoint = {
        'epoch': final_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
        'early_stopping_counter': early_stopping_counter,
    }
    final_path = os.path.join(checkpoint_path, f"{dataset_name}_final.pth")
    torch.save(final_checkpoint, final_path)
    logger.info(f"Final checkpoint saved: {final_path}")
    print(f"Final checkpoint saved: {final_path}")


def main():
    start_time = time.time()
    # load config
    parser = argparse.ArgumentParser()
    # vanilla.yaml
    parser.add_argument('--config', type=str, default='configs/vanilla.yaml', help='Path to the config file.')
    opts = parser.parse_args()
    config = get_config(opts.config)

    model_config = config['model']
    dataset_config = config['dataset']
    training_config = config['training']
    if dataset_config.get('dataset_type') == 'spectrumnet_sparse':
        dataset_name = dataset_config.get('dataset_name', model_config.get('task', 'SpectrumNet'))
    elif 'dataset' in dataset_config:
        dataset_name = dataset_config['dataset'].split('/')[-2]
    else:
        dataset_name = dataset_config['dataset_name']

    # set logger
    logger = setup_logging(os.path.join(config['logs']['train_logger_path'], f'{dataset_config["dataset_name"]}_{dataset_name}_train.log'))
    seed = int(training_config.get('seed', 42))
    set_seed(seed)
    logger.info(f"Random seed set to: {seed}")

    # create model
    logger.info(f"Creating model: {model_config['model_name']}")
    use_lrra = model_config.get('use_lrra', True)
    use_bnra = model_config.get('use_bnra', True)
    use_stam = model_config.get('use_stam', True)
    use_multi_dec = model_config.get('use_multi_dec', True)
    use_dec_lrra = model_config.get('use_dec_lrra', False)
    lrra_active_modules = model_config.get('lrra_active_modules', None)
    lrra_rank = int(model_config.get('lrra_rank', 16))
    lrra_alpha = int(model_config.get('lrra_alpha', lrra_rank))
    adapter_type = model_config.get('adapter_type', 'lrra')
    adapter_type_by_task = model_config.get('adapter_type_by_task', None)
    use_film = model_config.get('use_film', False)
    film_active_modules = model_config.get('film_active_modules', None)
    input_channels = int(model_config.get('input_channels', dataset_config.get('num_channels', 2)))
    legacy_input_indices = model_config.get('legacy_input_indices', None)
    new_input_adapter_indices = model_config.get('new_input_adapter_indices', None)
    model = create_model(model_config['model_name'], model_config['tasks'],
                         dataset_config['dataset_name'],
                         use_lrra=use_lrra, use_bnra=use_bnra,
                         use_stam=use_stam, use_multi_dec=use_multi_dec,
                         use_dec_lrra=use_dec_lrra,
                         lrra_active_modules=lrra_active_modules,
                         lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                         adapter_type=adapter_type,
                         adapter_type_by_task=adapter_type_by_task,
                         use_film=use_film,
                         film_active_modules=film_active_modules,
                         input_channels=input_channels,
                         legacy_input_indices=legacy_input_indices,
                         new_input_adapter_indices=new_input_adapter_indices)

    # load dataset
    batch_size = dataset_config['batch_size']
    num_workers = dataset_config['num_workers']
    train_ratio = dataset_config['train_ratio']
    test_ratio = dataset_config['test_ratio']
    limit_sample_seed = dataset_config.get('limit_sample_seed', None)

    # ============================================================
    # 使用 dataloader.py 中的数据加载方式
    # ============================================================
    dataset_type = dataset_config.get('dataset_type', 'pmnet')
    if dataset_type == 'spectrumnet_sparse':
        sparse_rate = float(dataset_config.get('sparse_rate', 0.003))
        sample_count = dataset_config.get('sample_count', None)
        sample_count = None if sample_count is None else int(sample_count)
        target_size = int(dataset_config.get('target_size', 256))
        input_mode = dataset_config.get('input_mode', 'sparse4')
        build_binary = bool(dataset_config.get('build_binary', False))
        group_split = bool(dataset_config.get('group_split', False))
        # Keep the canonical data identities fixed while allowing independent
        # optimization seeds for multi-run robustness experiments.
        split_seed = int(dataset_config.get('split_seed', training_config.get('seed', 42)))
        if 'dataset_list' in dataset_config:
            logger.info(f"Loading SpectrumNet scenes from list: {dataset_config['dataset_list']}")
            all_dir_datasets = []
            for ds_entry in dataset_config['dataset_list']:
                if isinstance(ds_entry, dict):
                    all_dir_datasets.append(ds_entry['path'])
                else:
                    all_dir_datasets.append(ds_entry)
            train_loader, test_loader, val_loader = get_spectrumnet_loader_from_multiple_scenes(
                list_scene_dirs=all_dir_datasets,
                train_ratio=train_ratio,
                test_ratio=test_ratio,
                batch_size=batch_size,
                num_workers=num_workers,
                limit_samples=dataset_config.get('limit_samples', None),
                limit_sample_seed=limit_sample_seed,
                sparse_rate=sparse_rate,
                sample_count=sample_count,
                target_size=target_size,
                seed=split_seed,
                input_mode=input_mode,
                build_binary=build_binary,
                            group_split=group_split,
)
        else:
            logger.info(f"Loading SpectrumNet scene from: {dataset_config['dataset']}")
            train_loader, test_loader, val_loader = get_spectrumnet_loader(
                dir_dataset=dataset_config['dataset'],
                train_ratio=train_ratio,
                test_ratio=test_ratio,
                batch_size=batch_size,
                num_workers=num_workers,
                limit_samples=dataset_config.get('limit_samples', None),
                limit_sample_seed=limit_sample_seed,
                sparse_rate=sparse_rate,
                sample_count=sample_count,
                target_size=target_size,
                seed=split_seed,
                input_mode=input_mode,
                build_binary=build_binary,
                            group_split=group_split,
)
        logger.info(
            f"Dataset sizes - train: {len(train_loader.dataset)}, "
            f"val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}"
        )
    elif 'dataset_list' in dataset_config:
        logger.info(f"Loading datasets from list: {dataset_config['dataset_list']}")
        all_dir_datasets = []
        for ds_entry in dataset_config['dataset_list']:
            if isinstance(ds_entry, dict):
                ds_path = ds_entry['path']
            else:
                ds_path = ds_entry
            all_dir_datasets.append(ds_path)

        train_loader, test_loader, val_loader = get_loader_from_multiple_datasets(
            list_dir_datasets=all_dir_datasets,
            train_ratio=train_ratio,
            test_ratio=test_ratio,
            batch_size=batch_size,
            num_workers=num_workers
        )
    else:
        logger.info(f"Loading dataset from: {dataset_config['dataset']}")
        ds_path = dataset_config['dataset']
        limit_samples = dataset_config.get('limit_samples', None)

        train_loader, test_loader, val_loader = get_loader(
            dir_dataset=ds_path,
            train_ratio=train_ratio,
            test_ratio=test_ratio,
            batch_size=batch_size,
            num_workers=num_workers,
            limit_samples=limit_samples,
            limit_sample_seed=limit_sample_seed
        )
        logger.info(
            f"Dataset sizes - train: {len(train_loader.dataset)}, "
            f"val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}"
        )

    dataset = {
        'train': train_loader,
        'test': test_loader,
        'val': val_loader
    }

    task = None
    if 'task' in model_config:
        task = model_config['task']

    # define device - 支持 GPU 选择（main 函数中）
    gpu_id = training_config.get('gpu_id', 0)  # 默认使用 GPU 0
    if torch.cuda.is_available():
        device = f'cuda:{gpu_id}'
        torch.cuda.set_device(gpu_id)
    else:
        device = 'cpu'

    cl = None
    if 'last_dataset' in dataset_config:
        last_ds_path = dataset_config['last_dataset']
        last_train, last_test, last_val = get_loader(
            dir_dataset=last_ds_path,
            train_ratio=train_ratio,
            test_ratio=test_ratio,
            batch_size=batch_size,
            num_workers=num_workers
        )
        last_dataset = {
            'train': last_train,
            'val': last_val,
            'test': last_test
        }
        model.load_state_dict(torch.load(training_config['model_path']))
        model.to(device)
        if model_config['model_name'] == 'EWC':
            from utils.cl_utils import EWC
            cl = EWC(model, last_dataset['train'], device, nn.MSELoss())
            cl.compute_fisher()
        elif model_config['model_name'] == 'MAS':
            from utils.cl_utils import MAS
            cl = MAS(model, last_dataset['train'], device, nn.MSELoss())
            cl.compute_omega()

    # 支持从配置文件加载预训练模型（用于微调）
    if 'pretrained_model' in model_config and model_config['model_name'] not in ['LRRA', 'PARALLEL', 'SERIES', 'RCM']:
        pretrained_path = model_config['pretrained_model']
        if os.path.exists(pretrained_path):
            logger.info(f"Loading pretrained model from: {pretrained_path}")
            model = load_pretrained_model(model, pretrained_path, mapping='ft', device=device, logger=logger)
        else:
            logger.warning(f"Pretrained model not found: {pretrained_path}")

    if training_config['continue_train']:
        last_epoch = training_config['last_epoch']
        train_model(model, dataset, dataset_name, training_config, logger, model_config['model_name'], last_epoch=last_epoch, task=task)
        return  # Exit after continuing training

    if model_config['model_name'] in ['LRRA', 'PARALLEL', 'SERIES', 'RCM']:
        # 只有配置了 pretrained_model 且文件存在时才加载预训练权重
        model_path = model_config.get('pretrained_model', None)
        freeze_encoder = model_config.get('freeze_encoder', True)
        if model_path and os.path.exists(model_path):
            logger.info(f"Loading pretrained model from: {model_path}")
            model = load_pretrained_model(model, model_path, mapping='vanilla2new', logger=logger)

            # 新增：加载指定来源的 Decoder 和 STAM 权重到当前任务。
            # 默认仍兼容旧逻辑：未配置 init source 时，从任务列表里的前一任务复制。
            current_task = model_config['task']
            tasks_list = model_config['tasks']
            if current_task in tasks_list:
                current_idx = tasks_list.index(current_task)
                if current_idx > 0:
                    default_prev_task = tasks_list[current_idx - 1]
                    decoder_init_source = model_config.get('decoder_init_source', default_prev_task)
                    attention_init_source = model_config.get('attention_init_source', decoder_init_source)

                    # 复制 Decoder 权重（仅当使用多解码器时）
                    if isinstance(model.decoder, nn.ModuleDict):
                        if decoder_init_source in model.decoder and current_task in model.decoder:
                            prev_decoder_state = model.decoder[decoder_init_source].state_dict()
                            model.decoder[current_task].load_state_dict(prev_decoder_state)
                            logger.info(f"Copied Decoder from '{decoder_init_source}' to '{current_task}'")
                            print(f"Copied Decoder from '{decoder_init_source}' to '{current_task}'")
                        else:
                            logger.warning(
                                f"Skip Decoder copy: source='{decoder_init_source}', "
                                f"target='{current_task}', available={list(model.decoder.keys())}"
                            )
                    else:
                        logger.info("共享 Decoder 模式，跳过 Decoder 权重复制")

                    # 复制 STAM (Attention) 权重
                    if hasattr(model, 'attention') and model.attention is not None:
                        if attention_init_source in model.attention and current_task in model.attention:
                            prev_attention_state = model.attention[attention_init_source].state_dict()
                            model.attention[current_task].load_state_dict(prev_attention_state)
                            logger.info(f"Copied STAM from '{attention_init_source}' to '{current_task}'")
                            print(f"Copied STAM from '{attention_init_source}' to '{current_task}'")
                        else:
                            logger.warning(
                                f"Skip STAM copy: source='{attention_init_source}', "
                                f"target='{current_task}', available={list(model.attention.keys())}"
                            )

            # 只有加载了预训练模型（第二阶段及以后）才冻结encoder
            if freeze_encoder:
                freeze_mode = model_config.get('freeze_mode', 'task')
                freeze_model(model, task=model_config['task'], freeze_mode=freeze_mode)
        else:
            # 第一阶段：没有预训练模型，所有参数可训练
            logger.info("第一阶段：所有参数可训练（无预训练模型加载）")

    if model_config['model_name'] == 'FE':
        try:
            model_path = model_config['father_model_path']
            mapping = "vanilla2new"
            model = load_pretrained_model(model, model_path, mapping, logger=logger)
            freeze_model(model, task=model_config['task'])
        except KeyError:
            logger.error("导入father model path出错: 配置中缺少 'father_model_path'")
        except Exception as e:
            logger.error(f"导入father model path出错: {e}")

    if model_config['model_name'] == 'FT':
        try:
            model_path = model_config['father_model_path']
            mapping = 'ft'
            model = load_pretrained_model(model, model_path, mapping, logger=logger)
        except KeyError:
            logger.error("导入father model path出错: 配置中缺少 'father_model_path'")
        except Exception as e:
            logger.error(f"导入father model path出错: {e}")

    if model_config['model_name'] == 'DISTILL':
        last_model_path = model_config['last_model_path']
        mapping = 'distill'
        tea_model = create_model(model_config['model_name'])
        tea_model = load_pretrained_model(tea_model, last_model_path, mapping, logger=logger)
        tea_model.to(device)
        logger.info("Start kd training...")
        train_model(model, dataset, dataset_name, training_config, logger, model_config['model_name'], task=task, cl=cl, tea_model=tea_model, lambda_kd=model_config['lambda_kd'])
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.info(f"Total training time: {elapsed_time/60:.2f} minutes")
        logger.info("Training completed.")
        return

    # train model
    logger.info("Starting training...")
    train_model(model, dataset, dataset_name, training_config, logger, model_config['model_name'], task=task, cl=cl)
    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"Total training time: {elapsed_time/60:.2f} minutes")
    logger.info("Training completed.")


if __name__ == "__main__":
    main()
