import torch
import torch.nn as nn
import torch.nn.functional as F
from model.base import _BATCH_NORM, _BOTTLENECK_EXPANSION, _Decoder, ConRu, ConRuT

class _LRRA(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=16,stride=1):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        # 低秩分解 A: in->rank
        self.A = nn.Conv2d(in_features, rank,kernel_size=1,stride=stride, bias=False)
        # 低秩分解 B: rank->out
        self.B = nn.Conv2d(rank, out_features,kernel_size=1,bias=False)
        # self.bn = nn.BatchNorm2d(out_features)
        # 初始化 B 为 0
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        out = self.B(self.A(x)) * (self.alpha / self.rank)
        # out = self.bn(out)
        return out


class _NLRRA(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=16, stride=1):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.down = nn.Conv2d(in_features, rank, kernel_size=1, stride=stride, bias=False)
        self.act = nn.GELU()
        self.up = nn.Conv2d(rank, out_features, kernel_size=1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        out = self.down(x)
        out = self.act(out)
        out = self.up(out) * (self.alpha / self.rank)
        return out


class _TaskFiLM(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        return x * (1.0 + self.gamma.view(1, -1, 1, 1)) + self.beta.view(1, -1, 1, 1)


def _make_adapter(adapter_type, in_features, out_features, rank=16, alpha=16, stride=1):
    if adapter_type == "lrra":
        return _LRRA(in_features, out_features, rank=rank, alpha=alpha, stride=stride)
    if adapter_type == "nlrra":
        return _NLRRA(in_features, out_features, rank=rank, alpha=alpha, stride=stride)
    raise ValueError(f"Unknown adapter_type: {adapter_type}")


def _adapter_type_for_task(adapter_type, adapter_type_by_task, task):
    if adapter_type_by_task is None:
        return adapter_type
    return adapter_type_by_task.get(task, adapter_type)


def _normalize_active_modules(active_modules):
    if active_modules is None:
        return None
    if isinstance(active_modules, dict):
        return {task: set(modules or []) for task, modules in active_modules.items()}
    return set(active_modules)


def _is_active(active_modules, module_name, task=None):
    if active_modules is None:
        return True
    if isinstance(active_modules, dict):
        if task is not None:
            return module_name in active_modules.get(task, set())
        return any(module_name in modules for modules in active_modules.values())
    return module_name in active_modules


def _is_lrra_active(active_modules, module_name, task=None):
    return _is_active(active_modules, module_name, task)


def _is_film_active(active_modules, module_name, task=None):
    return _is_active(active_modules, module_name, task)

class BNResidualAdapter(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        # 小型残差 affine
        self.gamma_r = nn.Parameter(torch.zeros(num_features))
        self.beta_r  = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        # x: BN 输出 [B, C, H, W]
        return x + self.gamma_r.view(1,-1,1,1) * x + self.beta_r.view(1,-1,1,1)

# Conv, Batchnorm, Relu layers, basic building block.
class _ConvBnReLU(nn.Module):

    def __init__(
        self, in_ch, out_ch, kernel_size, stride, padding, dilation, tasks, relu=True,
        use_bnra=True
    ):
        super(_ConvBnReLU, self).__init__()
        self.conv = nn.Conv2d(
                in_ch, out_ch, kernel_size, stride, padding, dilation, bias=False
            )
        self.bn = _BATCH_NORM(out_ch, eps=1e-5, momentum=1 - 0.999)
        self.use_bnra = use_bnra
        if use_bnra:
            self.bn_adapter = nn.ModuleDict({task: BNResidualAdapter(out_ch) for task in tasks})
        self.relu = nn.ReLU()
        self.relu_flag = relu

    def forward(self, x):
        x,task = x
        h = self.conv(x)
        h = self.bn(h)
        if self.use_bnra:
            h = self.bn_adapter[task](h)
        if self.relu_flag:
            h = self.relu(h)

        return h,task

class _ConvBnReLUwithLRRA(nn.Module):
    def __init__(
        self, in_ch, out_ch, kernel_size, stride, padding, dilation, tasks, relu=True,
        use_lrra=True, use_bnra=True, lrra_name=None, active_modules=None,
        lrra_rank=16, lrra_alpha=16, adapter_type="lrra", adapter_type_by_task=None,
        use_film=False, film_active_modules=None
    ):
        super(_ConvBnReLUwithLRRA, self).__init__()
        self.conv = nn.Conv2d(
                in_ch, out_ch, kernel_size, stride, padding, dilation, bias=False
            )
        self.bn = _BATCH_NORM(out_ch, eps=1e-5, momentum=1 - 0.999)
        self.use_bnra = use_bnra
        if use_bnra:
            self.bn_adapter = nn.ModuleDict({task: BNResidualAdapter(out_ch) for task in tasks})
        self.relu = nn.ReLU()
        self.lrra_name = lrra_name
        self.active_modules = active_modules
        self.use_lrra = use_lrra and _is_lrra_active(active_modules, lrra_name)
        if use_lrra:
            self.adapter = nn.ModuleDict({
                task: _make_adapter(_adapter_type_for_task(adapter_type, adapter_type_by_task, task), in_ch, out_ch, rank=lrra_rank,
                                    alpha=lrra_alpha, stride=stride)
                for task in tasks
            })
        self.film_active_modules = film_active_modules
        self.use_film = use_film and _is_film_active(film_active_modules, lrra_name)
        if use_film:
            self.film = nn.ModuleDict({task: _TaskFiLM(out_ch) for task in tasks})
        self.relu_flag = relu

    def forward(self, x):
        x,task = x
        h = self.conv(x)
        if self.use_lrra and _is_lrra_active(self.active_modules, self.lrra_name, task):
            h = self.adapter[task](x) + h
        h = self.bn(h)
        if self.use_bnra:
            h = self.bn_adapter[task](h)
        if self.relu_flag:
            h = self.relu(h)
        if self.use_film and _is_film_active(self.film_active_modules, self.lrra_name, task):
            h = self.film[task](h)

        return h,task

# Bottleneck layer cinstructed from ConvBnRelu layer block, buiding block for Res layers
class _Bottleneck(nn.Module):

    def __init__(self, in_ch, out_ch, stride, dilation, downsample, tasks,
                 use_lrra=True, use_bnra=True, lrra_name=None, active_modules=None,
                 lrra_rank=16, lrra_alpha=16, adapter_type="lrra", adapter_type_by_task=None,
                 use_film=False, film_active_modules=None):
        super(_Bottleneck, self).__init__()
        mid_ch = out_ch // _BOTTLENECK_EXPANSION
        self.reduce = _ConvBnReLU(in_ch, mid_ch, 1, stride, 0, 1, tasks, True, use_bnra=use_bnra)
        self.conv3x3 = _ConvBnReLU(mid_ch, mid_ch, 3, 1, dilation, dilation, tasks, True, use_bnra=use_bnra)
        self.increase = _ConvBnReLU(mid_ch, out_ch, 1, 1, 0, 1, tasks, False, use_bnra=use_bnra)
        self.shortcut = (
            _ConvBnReLU(in_ch, out_ch, 1, stride, 0, 1, tasks, False, use_bnra=use_bnra)
            if downsample
            else nn.Identity()
        )
        self.lrra_name = lrra_name
        self.active_modules = active_modules
        self.use_lrra = use_lrra and _is_lrra_active(active_modules, lrra_name)
        if use_lrra:
            self.adapter = nn.ModuleDict({
                task: _make_adapter(_adapter_type_for_task(adapter_type, adapter_type_by_task, task), in_ch, out_ch, rank=lrra_rank,
                                    alpha=lrra_alpha, stride=stride)
                for task in tasks
            })
        self.film_active_modules = film_active_modules
        self.use_film = use_film and _is_film_active(film_active_modules, lrra_name)
        if use_film:
            self.film = nn.ModuleDict({task: _TaskFiLM(out_ch) for task in tasks})



    def forward(self, x):
        _,task = x
        h = self.reduce(x)
        h = self.conv3x3(h)
        h = self.increase(h)
        x_shortcut,_ = self.shortcut(x)
        if self.use_lrra and _is_lrra_active(self.active_modules, self.lrra_name, task):
            x_adpater = self.adapter[task](x[0])
            h = h[0] + x_shortcut + x_adpater
        else:
            h = h[0] + x_shortcut

        h = F.relu(h)
        if self.use_film and _is_film_active(self.film_active_modules, self.lrra_name, task):
            h = self.film[task](h)

        return h,task

# Res Layer used to costruct the encoder
class _ResLayer(nn.Sequential):

    def __init__(self, n_layers, in_ch, out_ch, stride, dilation, tasks,
                 multi_grids=None, use_lrra=True, use_bnra=True,
                 layer_name=None, active_modules=None, lrra_rank=16, lrra_alpha=16,
                 adapter_type="lrra", adapter_type_by_task=None, use_film=False, film_active_modules=None):
        super(_ResLayer, self).__init__()

        if multi_grids is None:
            multi_grids = [1 for _ in range(n_layers)]
        else:
            assert n_layers == len(multi_grids)

        # Downsampling is only in the first block
        for i in range(n_layers):
            self.add_module(
                "block{}".format(i + 1),
                _Bottleneck(
                    in_ch=(in_ch if i == 0 else out_ch),
                    out_ch=out_ch,
                    stride=(stride if i == 0 else 1),
                    dilation=dilation * multi_grids[i],
                    downsample=(True if i == 0 else False),
                    tasks=tasks,
                    use_lrra=use_lrra,
                    use_bnra=use_bnra,
                    lrra_name=(f"{layer_name}.block{i + 1}" if layer_name else None),
                    active_modules=active_modules,
                    lrra_rank=lrra_rank,
                    lrra_alpha=lrra_alpha,
                    adapter_type=adapter_type,
                    adapter_type_by_task=adapter_type_by_task,
                    use_film=use_film,
                    film_active_modules=film_active_modules
                ),
            )

# Stem layer is the initial interfacing layer
class _Stem(nn.Module):
    """
    The 1st conv layer.
    Note that the max pooling is different from both MSRA and FAIR ResNet.
    """

    def __init__(self, out_ch, in_ch=2, tasks=['USC','Boston','UCLA','SH'],
                 use_lrra=True, use_bnra=True, active_modules=None,
                 lrra_rank=16, lrra_alpha=16, adapter_type="lrra", adapter_type_by_task=None,
                 use_film=False, film_active_modules=None):
        super(_Stem, self).__init__()
        self.add_module(
            "conv1",
            _ConvBnReLUwithLRRA(
                in_ch, out_ch, 7, 2, 3, 1, tasks,
                use_lrra=use_lrra, use_bnra=use_bnra,
                lrra_name="layer1", active_modules=active_modules,
                lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                adapter_type=adapter_type,
                adapter_type_by_task=adapter_type_by_task,
                use_film=use_film,
                film_active_modules=film_active_modules
            )
        )
        self.add_module("pool", nn.MaxPool2d(2, 2, 1, ceil_mode=True))

    def forward(self, x):
        x,task = x
        h,_ = self.conv1((x,task))
        h = self.pool(h)

        return h,task



class _ImagePool(nn.Module):
    def __init__(self, in_ch, out_ch, tasks, use_lrra=True, use_bnra=True,
                 active_modules=None, lrra_rank=16, lrra_alpha=16,
                 adapter_type="lrra", adapter_type_by_task=None,
                 use_film=False, film_active_modules=None):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = _ConvBnReLUwithLRRA(
            in_ch, out_ch, 1, 1, 0, 1, tasks,
            use_lrra=use_lrra, use_bnra=use_bnra,
            lrra_name="aspp.imagepool", active_modules=active_modules,
            lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
            adapter_type=adapter_type,
            adapter_type_by_task=adapter_type_by_task,
            use_film=use_film,
            film_active_modules=film_active_modules
        )

    def forward(self, x):
        _, _, H, W = x[0].shape
        x,task = x
        h = self.pool(x)
        h = (h,task)
        h,_ = self.conv(h)

        h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)

        return h,task


# Atrous spatial pyramid pooling
class _ASPP(nn.Module):

    def __init__(self, in_ch, out_ch, rates, tasks, use_lrra=True, use_bnra=True,
                 active_modules=None, lrra_rank=16, lrra_alpha=16,
                 adapter_type="lrra", adapter_type_by_task=None,
                 use_film=False, film_active_modules=None):
        super(_ASPP, self).__init__()

        self.stages = nn.Module()
        self.stages.add_module(
            "c0",
            _ConvBnReLUwithLRRA(
                in_ch, out_ch, 1, 1, 0, 1, tasks,
                use_lrra=use_lrra, use_bnra=use_bnra,
                lrra_name="aspp.c0", active_modules=active_modules,
                lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                adapter_type=adapter_type,
                adapter_type_by_task=adapter_type_by_task,
                use_film=use_film,
                film_active_modules=film_active_modules
            )
        )
        for i, rate in enumerate(rates):
            self.stages.add_module(
                "c{}".format(i + 1),
                _ConvBnReLUwithLRRA(
                    in_ch, out_ch, 3, 1, padding=rate, dilation=rate, tasks=tasks,
                    use_lrra=use_lrra, use_bnra=use_bnra,
                    lrra_name=f"aspp.c{i + 1}", active_modules=active_modules,
                    lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                    adapter_type=adapter_type,
                    adapter_type_by_task=adapter_type_by_task,
                    use_film=use_film,
                    film_active_modules=film_active_modules
                ),
            )
        self.stages.add_module(
            "imagepool",
            _ImagePool(in_ch, out_ch, tasks, use_lrra=use_lrra,
                       use_bnra=use_bnra, active_modules=active_modules,
                       lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                       adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                       use_film=use_film,
                       film_active_modules=film_active_modules)
        )
        self.film_active_modules = film_active_modules
        self.use_film = use_film and _is_film_active(film_active_modules, "aspp")
        if use_film:
            self.film = nn.ModuleDict({
                task: _TaskFiLM(out_ch * (len(rates) + 2)) for task in tasks
            })

    def forward(self, x):
        _,task = x
        cat_list = []
        for stage in self.stages.children():
            h,_ = stage(x)
            cat_list.append(h)
        tensor = torch.cat(cat_list, dim=1)
        if self.use_film and _is_film_active(self.film_active_modules, "aspp", task):
            tensor = self.film[task](tensor)

        return tensor,task



class _Decoder(nn.Module):
    def __init__(self, input_channels=2):
        super(_Decoder, self).__init__()
        self.conv_up5 = ConRu(512, 512, 3, 1)
        self.conv_up4 = ConRu(512+512, 512, 3, 1)
        self.conv_up3 = ConRuT(512+512, 256, 3, 1)
        self.conv_up2 = ConRu(256+256, 256, 3, 1)
        self.conv_up1 = ConRu(256+256, 256, 3, 1)

        self.conv_up0 = ConRu(256+64, 128, 3, 1)
        self.conv_up00 = nn.Sequential(
                         nn.Conv2d(128+input_channels, 64, kernel_size=3, padding=1),
                         nn.BatchNorm2d(64),
                         nn.ReLU(),
                         nn.Conv2d(64, 64, kernel_size=3, padding=1),
                         nn.BatchNorm2d(64),
                         nn.ReLU(),
                         nn.Conv2d(64, 1, kernel_size=3, padding=1))
    def forward(self,x8,skip_connections):
        x, x1, x2, x3, x4, x5 = skip_connections
        xup5 = self.conv_up5(x8)
        xup5 = torch.cat([xup5, x5], dim=1)
        xup4 = self.conv_up4(xup5)
        xup4 = torch.cat([xup4, x4], dim=1)
        xup3 = self.conv_up3(xup4)
        xup3 = torch.cat([xup3, x3], dim=1)
        xup2 = self.conv_up2(xup3)
        xup2 = torch.cat([xup2, x2], dim=1)
        xup1 = self.conv_up1(xup2)
        xup1 = torch.cat([xup1, x1], dim=1)
        xup0 = self.conv_up0(xup1)

        xup0 = F.interpolate(xup0, size=x.shape[2:], mode="bilinear", align_corners=False)
        xup00 = self.conv_up00(torch.cat([xup0, x], dim=1))

        return xup00


class PMNet(nn.Module):

    def __init__(self, n_blocks, atrous_rates, multi_grids, output_stride,
                 tasks=['USC','Boston','UCLA','SH'],
                 use_lrra=True, use_bnra=True, use_multi_dec=True,
                 lrra_active_modules=None,
                 lrra_rank=16, lrra_alpha=16, adapter_type="lrra", adapter_type_by_task=None,
                 use_film=False, film_active_modules=None, input_channels=2):
        super(PMNet, self).__init__()

        self.use_multi_dec = use_multi_dec
        self.tasks = tasks
        self.lrra_active_modules = _normalize_active_modules(lrra_active_modules)
        self.lrra_rank = lrra_rank
        self.lrra_alpha = lrra_alpha
        self.adapter_type = adapter_type
        self.adapter_type_by_task = adapter_type_by_task
        self.use_film = use_film
        self.film_active_modules = _normalize_active_modules(film_active_modules)
        self.input_channels = input_channels

        if output_stride == 8:
            s = [1, 2, 1, 1]
            d = [1, 1, 2, 4]
        elif output_stride == 16:
            s = [1, 2, 2, 1]
            d = [1, 1, 1, 2]

        # Encoder
        ch = [64 * 2 ** p for p in range(6)]
        self.layer1 = _Stem(ch[0], in_ch=input_channels, tasks=tasks,
                            use_lrra=use_lrra,
                            use_bnra=use_bnra, active_modules=self.lrra_active_modules,
                            lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                            adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                            use_film=use_film,
                            film_active_modules=self.film_active_modules)
        self.layer2 = _ResLayer(n_blocks[0], ch[0], ch[2], s[0], d[0], tasks,
                                use_lrra=use_lrra, use_bnra=use_bnra,
                                layer_name="layer2", active_modules=self.lrra_active_modules,
                                lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                                adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                                use_film=use_film,
                                film_active_modules=self.film_active_modules)
        self.layer3 = _ResLayer(n_blocks[1], ch[2], ch[3], s[1], d[1], tasks,
                                use_lrra=use_lrra, use_bnra=use_bnra,
                                layer_name="layer3", active_modules=self.lrra_active_modules,
                                lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                                adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                                use_film=use_film,
                                film_active_modules=self.film_active_modules)
        self.layer4 = _ResLayer(n_blocks[2], ch[3], ch[3], s[2], d[2], tasks,
                                use_lrra=use_lrra, use_bnra=use_bnra,
                                layer_name="layer4", active_modules=self.lrra_active_modules,
                                lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                                adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                                use_film=use_film,
                                film_active_modules=self.film_active_modules)
        self.layer5 = _ResLayer(n_blocks[3], ch[3], ch[4], s[3], d[3], tasks, multi_grids,
                                use_lrra=use_lrra, use_bnra=use_bnra,
                                layer_name="layer5", active_modules=self.lrra_active_modules,
                                lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                                adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                                use_film=use_film,
                                film_active_modules=self.film_active_modules)
        self.aspp = _ASPP(ch[4], 256, atrous_rates, tasks,
                          use_lrra=use_lrra, use_bnra=use_bnra,
                          active_modules=self.lrra_active_modules,
                          lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                          adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                          use_film=use_film,
                          film_active_modules=self.film_active_modules)
        concat_ch = 256 * (len(atrous_rates) + 2)
        self.add_module("fc1", _ConvBnReLUwithLRRA(concat_ch, 512, 1, 1, 0, 1, tasks,
                                                    use_lrra=use_lrra, use_bnra=use_bnra,
                                                    lrra_name="fc1", active_modules=self.lrra_active_modules,
                                                    lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
                                                    adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
                                                    use_film=use_film,
                                                    film_active_modules=self.film_active_modules))
        self.reduce = _ConvBnReLUwithLRRA(
            256, 256, 1, 1, 0, 1, tasks,
            use_lrra=use_lrra, use_bnra=use_bnra,
            lrra_name="reduce", active_modules=self.lrra_active_modules,
            lrra_rank=lrra_rank, lrra_alpha=lrra_alpha,
            adapter_type=adapter_type, adapter_type_by_task=adapter_type_by_task,
            use_film=use_film,
            film_active_modules=self.film_active_modules
        )

        # Decoder
        if use_multi_dec:
            self.decoder = nn.ModuleDict({
                task: _Decoder(input_channels=input_channels)
                for task in tasks
            })
        else:
            self.decoder = _Decoder(input_channels=input_channels)

    def forward(self, x):
        # Encoder
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.reduce(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        x6 = self.layer5(x5)
        x7 = self.aspp(x6)
        x8 = self.fc1(x7)

        skip_connections = (x[0], x1[0], x2[0], x3[0], x4[0], x5[0])

        # Decoder
        if self.use_multi_dec:
            xup00 = self.decoder[x[1]](x8[0], skip_connections)
        else:
            xup00 = self.decoder(x8[0], skip_connections)

        return xup00
