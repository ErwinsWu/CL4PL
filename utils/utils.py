import yaml
import torch
import numpy as np
import os
import logging
import torch.nn as nn

# 获取配置文件
def get_config(config):
    with open(config, 'r') as stream:
        return yaml.load(stream, Loader=yaml.SafeLoader)

# 设置随机种子以确保可重复性
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def setup_logging(filename):

    log_dir = os.path.dirname(filename)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)
        print(f"创建日志目录: {log_dir}")

    logging.basicConfig(
        filename=filename,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    logger = logging.getLogger(__name__)

    return logger

# 创建文件路径
def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"创建目录: {folder_path}")

    return folder_path


def create_model(model_name, tasks=None, dataset_name=None,
                 use_lrra=True, use_bnra=True, use_stam=True, use_multi_dec=True,
                 use_dec_lrra=False, lrra_stages=None, lrra_ranks=None,
                 lrra_active_modules=None, lrra_rank=16, lrra_alpha=16,
                 adapter_type="lrra", adapter_type_by_task=None,
                 use_film=False, film_active_modules=None, input_channels=2,
                 legacy_input_indices=None, new_input_adapter_indices=None):
    n_blocks = [3, 3, 27, 3]
    atrous_rates = [6, 12, 18]
    multi_grids = [1, 2, 4]
    output_stride = 8
    if model_name == 'VANILLA' or model_name == 'EWC' or model_name == 'MAS' or model_name == 'FT':
        from model.pmnet import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride)
    elif model_name == 'LRRA':
        from model.pmnet_lrra import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride, tasks,
                      use_lrra=use_lrra, use_bnra=use_bnra, use_stam=use_stam,
                      use_multi_dec=use_multi_dec, use_dec_lrra=use_dec_lrra,
                      lrra_active_modules=lrra_active_modules,
                      lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                      adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                      use_film=use_film,
                      film_active_modules=film_active_modules,
                      input_channels=input_channels,
                      legacy_input_indices=legacy_input_indices,
                      new_input_adapter_indices=new_input_adapter_indices)
    elif model_name == 'STAGE_LRRA':
        from model.pmnet_stage_lrra import PMNetStageLRRA
        model = PMNetStageLRRA(n_blocks, atrous_rates, multi_grids, output_stride,
                               tasks, lrra_stages=lrra_stages, lrra_ranks=lrra_ranks,
                               use_stam=use_stam)
    elif model_name == 'RCM':
        from model.pmnet_rcm import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride,tasks)
    elif model_name == 'PARALLEL':
        from model.pmnet_parallel import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride,tasks)
    elif model_name == 'SERIES':
        from model.pmnet_series import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride,tasks)
    elif model_name == "FE":
        from model.pmnet_fe import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride,tasks)
    elif model_name == 'DISTILL':
        from model.pmnet_distill import PMNet
        model = PMNet(n_blocks, atrous_rates, multi_grids, output_stride)
    else:
        raise ValueError(f"未知的模型名称: {model_name}")

    return model

import torch.nn.functional as F

def kd_criterion(student_outputs, teacher_outputs, reduction='batchmean'):
    """
    计算知识蒸馏损失。
    """
    """
    计算两个形状为 [batch_size, c, w, h] 的张量之间的KL散度
    p_logits: 目标分布的 logits (不需要经过 softmax)
    q_logits: 预测分布的 logits (不需要经过 softmax)
    """
    # 对 channel 维度进行 softmax 得到概率分布
    p = F.softmax(teacher_outputs, dim=1)

    log_q = F.log_softmax(student_outputs, dim=1)  # 直接计算 log softmax，数值稳定

    # 使用 KLDivLoss，注意它的输入是 log_Q，target 是 P
    # 所以形式是 D_KL(P || Q)
    kl = F.kl_div(log_q, p, reduction=reduction)

    return kl




def encoder_criterion(student_features, teacher_features, eps=1e-8):
    """
    计算编码器特征的损失。
    """
    stu = student_features.view(student_features.size(0), -1)
    tea = teacher_features.view(teacher_features.size(0), -1)

    stu_norm = F.normalize(stu, dim=1, eps=eps)
    tea_norm = F.normalize(tea, dim=1, eps=eps)

    sim = (stu_norm * tea_norm).sum(dim=1)  # [B]
    loss = 1 - sim  # [B]
    return loss


def _zero_init_task_modules(model, task_names):
    """
    将指定任务的 attention、LRRA adapter 权重重置为零。
    Decoder 不做零初始化——预训练 decoder 的知识（特征→功率图映射）是通用的，
    应保留并复制给新任务。

    用于跳过阶段训练时：已有任务的 STAM 和 LRRA 从预训练模型加载后，
    通过零初始化使其不保留预训练能力，等效于"从零开始"。

    Args:
        model: STAGE_LRRA 模型
        task_names: 需要零初始化的任务名列表，如 ['USC']
    """
    for task in task_names:
        # 1. 零初始化 STAM (Attention)
        if hasattr(model, 'attention') and model.attention is not None:
            if isinstance(model.attention, nn.ModuleDict) and task in model.attention:
                for name, param in model.attention[task].named_parameters():
                    nn.init.zeros_(param)
                # 对 _ResidualAttention 的 conv2 特殊处理：bias=-10 使其 sigmoid≈0
                attn = model.attention[task]
                if hasattr(attn, 'conv2'):
                    nn.init.zeros_(attn.conv2.weight)
                    nn.init.constant_(attn.conv2.bias, -10.0)
                print(f"  [zero_init] Attention.{task} 已零初始化")

        # 2. 零初始化 LRRA adapter（encoder 中所有 stage 的该任务 adapter）
        if hasattr(model, 'encoder') and hasattr(model.encoder, 'lrra'):
            lrra_dict = model.encoder.lrra
            for stage_key in lrra_dict:
                if task in lrra_dict[stage_key]:
                    adapter = lrra_dict[stage_key][task]
                    # A 权重零初始化
                    nn.init.zeros_(adapter.A.weight)
                    # B 权重保持零（本来就是零初始化）
                    nn.init.zeros_(adapter.B.weight)
                    print(f"  [zero_init] LRRA stage={stage_key} task={task} 已零初始化")


def load_pretrained_model(model, model_path, mapping=None, device=None, logger=None,
                          zero_init_tasks=None):
    """
    加载预训练模型权重。

    Args:
        model: 目标模型
        model_path: 权重文件路径
        mapping: 映射方式 ('vanilla2new', 'ft', 'load', 'distill', 'parallel', 'rcm')
        device: 设备
        logger: 日志记录器（可选，同时输出到终端和文件）
        zero_init_tasks: 需要零初始化的任务列表（如 ['USC']），加载权重后将这些任务的
                        decoder、attention、LRRA adapter 权重重置为零，使其不保留预训练能力
    """
    def _log(msg):
        """同时输出到终端和 logger"""
        print(msg)
        if logger is not None:
            logger.info(msg)

    if mapping == 'vanilla2new':
        _log(f"[load_pretrained_model] 加载路径: {model_path}")
        old_state_dict = torch.load(model_path, map_location='cpu')
        # 兼容完整 checkpoint 格式：提取 model_state_dict
        if isinstance(old_state_dict, dict) and 'model_state_dict' in old_state_dict:
            old_state_dict = old_state_dict['model_state_dict']
        new_state_dict = model.state_dict()

        mapping_dict = {}

        # 1. 直接匹配的参数（encoder 等共享参数）
        for key in old_state_dict:
            if key in new_state_dict:
                mapping_dict[key] = key

        # 2. 处理解码器参数
        # 检测 checkpoint 中的 source task（例如 decoder.USC.* → source_task='USC'）
        source_task = None
        for key in old_state_dict:
            if key.startswith('decoder.') and '.' in key[8:]:
                source_task = key.split('.')[1]
                break

        # 获取目标 task 名称（从模型结构中推断）
        target_task = None
        for key in new_state_dict:
            if key.startswith('decoder.') and '.' in key[8:]:
                target_task = key.split('.')[1]
                break

        _log(f"  源 task: {source_task or '(无, VANILLA 裸键)'} | 目标 task: {target_task or '(无)'}")

        if source_task and target_task and source_task != target_task:
            # 跨任务加载：decoder.{source}.* → decoder.{target}.*
            for key in old_state_dict:
                if key.startswith(f'decoder.{source_task}.'):
                    new_key = key.replace(f'decoder.{source_task}.', f'decoder.{target_task}.', 1)
                    if new_key in new_state_dict:
                        mapping_dict[key] = new_key
        elif source_task and source_task == target_task:
            # 同任务加载：直接映射
            for key in old_state_dict:
                if key.startswith('decoder.') and key in new_state_dict:
                    mapping_dict[key] = key
        else:
            # VANILLA 模型（裸 conv_up* 键）
            # 先尝试带任务前缀的映射（multi-decoder 模式）
            if target_task:
                for key in old_state_dict:
                    if key.startswith('conv_up'):
                        new_key = f'decoder.{target_task}.{key}'
                        if new_key in new_state_dict:
                            mapping_dict[key] = new_key
            # 再尝试不带任务前缀的映射（共享 decoder 模式：conv_up* → decoder.conv_up*）
            for key in old_state_dict:
                if key.startswith('conv_up'):
                    new_key = f'decoder.{key}'
                    if new_key in new_state_dict and new_key not in mapping_dict.values():
                        mapping_dict[key] = new_key

        # 3. 加载匹配的参数
        matched = 0
        mismatched = 0
        shape_errors = []
        for old_key, new_key in mapping_dict.items():
            if old_state_dict[old_key].shape == new_state_dict[new_key].shape:
                new_state_dict[new_key] = old_state_dict[old_key]
                matched += 1
            else:
                mismatched += 1
                shape_errors.append(f"  {old_key} ({list(old_state_dict[old_key].shape)}) -> {new_key} ({list(new_state_dict[new_key].shape)})")

        # 4. 打印加载摘要
        old_only = set(old_state_dict.keys()) - set(mapping_dict.keys())
        new_only = set(new_state_dict.keys()) - set(mapping_dict.values())
        decoder_mapped = [k for k in mapping_dict if k.startswith('conv_up') or k.startswith('decoder.')]

        _log(f"\n[load_pretrained_model] vanilla2new 映射摘要:")
        _log(f"  源权重键数: {len(old_state_dict)} | 目标模型键数: {len(new_state_dict)}")
        _log(f"  成功映射: {matched} | 形状不匹配: {mismatched}")
        _log(f"  Decoder 相关映射 ({len(decoder_mapped)}):")
        for k in decoder_mapped:
            _log(f"    {k} -> {mapping_dict[k]}")
        if shape_errors:
            _log(f"  ⚠️ 形状不匹配详情:")
            for e in shape_errors:
                _log(e)
        if old_only:
            _log(f"  源权重未映射的键 ({len(old_only)}): {sorted(old_only)[:10]}")
        _log(f"  目标模型未加载的键 ({len(new_only)}): {sorted(new_only)[:10]}")
        _log("")

        model.load_state_dict(new_state_dict, strict=False)

    elif mapping == 'ft' or mapping == 'load':
        _log(f"[load_pretrained_model] 直接加载: {model_path}")
        map_loc = device if device else 'cpu'
        ckpt = torch.load(model_path, map_location=map_loc)
        # 兼容完整 checkpoint 格式
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            ckpt = ckpt['model_state_dict']
        model.load_state_dict(ckpt)

    elif mapping == 'distill':
        old_state_dict = torch.load(model_path, map_location='cpu')
        if isinstance(old_state_dict, dict) and 'model_state_dict' in old_state_dict:
            old_state_dict = old_state_dict['model_state_dict']
        new_state_dict = model.state_dict()

        # 创建映射字典：旧参数名 -> 新参数名
        mapping_dict = {}

        for key in old_state_dict:
            if key.startswith('conv_up'):
                new_key = f'decoder.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
            if key.startswith('layer'):
                new_key = f'encoder.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
            if key.startswith('aspp'):
                new_key = f'encoder.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
            if key.startswith('fc1'):
                new_key = f'encoder.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
            if key.startswith('reduce'):
                new_key = f'encoder.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key

        # 3. 加载匹配的参数
        for old_key, new_key in mapping_dict.items():
            if old_state_dict[old_key].shape == new_state_dict[new_key].shape:
                new_state_dict[new_key] = old_state_dict[old_key]
            else:
                print(f"形状不匹配: {old_key} -> {new_key}")

        # 4. 加载新模型（适配器参数将保持随机初始化）
        model.load_state_dict(new_state_dict, strict=False)

    if mapping == 'parallel' or mapping == 'rcm':
        old_state_dict = torch.load(model_path, map_location='cpu')
        if isinstance(old_state_dict, dict) and 'model_state_dict' in old_state_dict:
            old_state_dict = old_state_dict['model_state_dict']
        new_state_dict = model.state_dict()

        # 创建映射字典：旧参数名 -> 新参数名
        mapping_dict = {}

        # 1. 处理主干网络参数（没有适配器的部分）
        for key in old_state_dict:
            if key in new_state_dict:
                mapping_dict[key] = key

        # 2. 处理解码器参数（添加decoder.USC.前缀）
        for key in old_state_dict:
            if key.startswith('conv_up'):
                new_key = f'decoder.USC.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
        for key in old_state_dict:
            if key.endswith('conv.weight'):
                new_key = key.replace('conv.','Ws.')
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key

        # 3. 加载匹配的参数
        for old_key, new_key in mapping_dict.items():
            if old_state_dict[old_key].shape == new_state_dict[new_key].shape:
                new_state_dict[new_key] = old_state_dict[old_key]
            else:
                print(f"形状不匹配: {old_key} -> {new_key}")

        # 4. 加载新模型（适配器参数将保持随机初始化）
        model.load_state_dict(new_state_dict, strict=False)

    if mapping == 'series':
        old_state_dict = torch.load(model_path, map_location='cpu')
        if isinstance(old_state_dict, dict) and 'model_state_dict' in old_state_dict:
            old_state_dict = old_state_dict['model_state_dict']
        new_state_dict = model.state_dict()

        # 创建映射字典：旧参数名 -> 新参数名
        mapping_dict = {}

        # 1. 处理主干网络参数（没有适配器的部分）
        for key in old_state_dict:
            if key in new_state_dict:
                mapping_dict[key] = key

        # 2. 处理解码器参数（添加decoder.USC.前缀）
        for key in old_state_dict:
            if key.startswith('conv_up'):
                new_key = f'decoder.USC.{key}'
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
        for key in old_state_dict:
            if key.endswith('conv.weight'):
                new_key = key.replace('conv.','Ws.')
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key
        for key in old_state_dict:
            if key.endswith('.bn.'):
                new_key = key.replace('.bn.','.ws_bn.')
                if new_key in new_state_dict:
                    mapping_dict[key] = new_key

        # 3. 加载匹配的参数
        for old_key, new_key in mapping_dict.items():
            if old_state_dict[old_key].shape == new_state_dict[new_key].shape:
                new_state_dict[new_key] = old_state_dict[old_key]
            else:
                print(f"形状不匹配: {old_key} -> {new_key}")

        # 4. 加载新模型（适配器参数将保持随机初始化）
        model.load_state_dict(new_state_dict, strict=False)

    elif mapping == 'stage_lrra':
        # STAGE_LRRA 模型：支持两种来源
        # 1. VANILLA 模型（key 没有 encoder. 前缀）
        # 2. STAGE_LRRA 模型（key 已经有 encoder. 前缀）
        _log(f"[load_pretrained_model] stage_lrra 映射: {model_path}")
        old_state_dict = torch.load(model_path, map_location='cpu')
        if isinstance(old_state_dict, dict) and 'model_state_dict' in old_state_dict:
            old_state_dict = old_state_dict['model_state_dict']
        new_state_dict = model.state_dict()

        mapping_dict = {}

        # 检测源模型是否是 VANILLA（检查是否有 layer1 但没有 encoder.layer1）
        is_vanilla = 'layer1.conv1.conv.weight' in old_state_dict and 'encoder.layer1.conv1.conv.weight' not in old_state_dict

        if is_vanilla:
            _log("  检测到 VANILLA 模型，添加 encoder. 前缀")
            # VANILLA → STAGE_LRRA 映射
            for key in old_state_dict:
                if key.startswith('layer') or key.startswith('aspp') or key.startswith('fc1') or key.startswith('reduce'):
                    new_key = f'encoder.{key}'
                    if new_key in new_state_dict:
                        mapping_dict[key] = new_key

            # Decoder 参数：映射到第一个 task
            first_task = None
            for k in new_state_dict:
                if k.startswith('decoder.') and '.conv_up' in k:
                    first_task = k.split('.')[1]
                    break

            if first_task:
                for key in old_state_dict:
                    if key.startswith('conv_up'):
                        new_key = f'decoder.{first_task}.{key}'
                        if new_key in new_state_dict:
                            mapping_dict[key] = new_key
        else:
            _log("  检测到 STAGE_LRRA 模型，直接匹配")
            # STAGE_LRRA → STAGE_LRRA 映射（key 已经有 encoder. 前缀）
            for key in old_state_dict:
                if key in new_state_dict:
                    mapping_dict[key] = key

        # 加载匹配的参数
        loaded = 0
        skipped = 0
        for old_key, new_key in mapping_dict.items():
            if old_state_dict[old_key].shape == new_state_dict[new_key].shape:
                new_state_dict[new_key] = old_state_dict[old_key]
                loaded += 1
            else:
                _log(f"  形状不匹配: {old_key} {old_state_dict[old_key].shape} -> {new_key} {new_state_dict[new_key].shape}")
                skipped += 1

        _log(f"  加载了 {loaded} 个参数，跳过 {skipped} 个")

        # 加载新模型（LRRA、attention 参数将保持随机初始化）
        model.load_state_dict(new_state_dict, strict=False)

    # ============================================================
    # 零初始化指定任务的模块（decoder、attention、LRRA adapter）
    # 用于跳过阶段训练时，让已有任务模块不保留预训练能力
    # ============================================================
    if zero_init_tasks:
        _zero_init_task_modules(model, zero_init_tasks)

    return model

def freeze_model(model, task, freeze_mode='task'):
    """
    冻结模型参数。

    Args:
        model: 模型
        task: 当前任务名称
        freeze_mode: 冻结策略
            - 'task': 冻结所有不包含 task 名称的参数（默认，用于 Exp 2-6, 8）
            - 'encoder_adapter': 冻结 Encoder 基础权重，保留 Adapter 可训练（用于 Exp 7）
              Decoder 基础权重冻结，只保留 Decoder 中的 adapter 可训练
    """
    if freeze_mode == 'encoder_adapter':
        # Exp 7: 冻结基础权重，只保留 adapter/attention 参数可训练
        for name, param in model.named_parameters():
            # 保留 adapter 和 attention 参数可训练
            if 'adapter' in name or 'attention' in name or 'input_shape_adapter' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        for name, module in model.named_modules():
            if isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
                module.track_running_stats = False
                module.eval()
            else:
                module.train()
    else:
        # 默认：冻结所有不包含 task 名称的参数
        for name, param in model.named_parameters():
            if task not in name and 'input_shape_adapter' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

        for name, module in model.named_modules():
            if isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
                if task not in name:
                    module.track_running_stats = False
                    module.eval()
                else:
                    module.track_running_stats = True
                    module.train()
            else:
                module.train()



def get_parameter_count(model):
    # 总参数量
    total_params = sum(p.numel() for p in model.parameters())

    # 可训练参数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total_params/1e6, trainable_params/1e6

def get_model_size_mb(model):
    total_params = sum(p.numel() for p in model.parameters())
    # float32: 每个参数 4 字节
    size_mb = total_params * 4 / (1024 ** 2)  # 转换为 MB
    return size_mb


def model_out(inputs, model_name, model, task=None):
    if model_name == 'DCLSE':
        inputs_dic = {
            'tensor': inputs,
            'task': task
        }
        outputs = model(inputs_dic)
    elif model_name == 'LRRA':
        inputs_dic = (inputs, task)
        outputs = model(inputs_dic)
    elif model_name == 'STAGE_LRRA':
        outputs = model(inputs, task)
    elif model_name == 'FE':
        outputs = model(inputs, task)
    elif model_name == 'DISTILL':
        outputs = model(inputs)
    elif model_name in ('PARALLEL', 'SERIES', 'RCM'):
        outputs = model((inputs, task))
    else:
        outputs = model(inputs)

    return outputs
