# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pywt
# ==========================================
# 0. 基础组件：自适应激活与多尺度卷积
# ==========================================
# ==========================================
# 0.5 基础组件：FDConv1d (频域动态卷积)
# ==========================================
# ==========================================
# 4. 频域方案 D: CNN-SWT (CS-TRANS 论文复现)
# ==========================================
class CNN_SWT_Block(nn.Module):
    """
    [修复版] 论文复现: CNN-SWT 模块
    修复内容：增加了针对偶数卷积核的动态填充逻辑，防止 Shape Mismatch。
    """

    def __init__(self, dim, kernel_size=8, levels=3):
        super().__init__()
        self.dim = dim
        self.levels = levels
        self.kernel_size = kernel_size

        # 1. 基础卷积核
        self.base_weight = nn.Parameter(torch.randn(dim, 1, kernel_size) * 0.02)

        # 偏置项
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(levels * 2)])

        # 2. 融合层
        self.fusion = nn.Sequential(
            nn.Conv1d(dim * 2 * levels, dim, 1),
            nn.BatchNorm1d(dim),
            nn.GELU()
        )

    def get_orthogonal_kernel(self, kernel):
        # 1. 时间维度翻转
        kernel_flip = kernel.flip(-1)
        # 2. 间隔取反
        mask = torch.ones_like(kernel_flip)
        mask[..., 1::2] = -1
        return kernel_flip * mask

    def pad_same(self, x, k, d):
        """
        动态计算 'Same' Padding，支持偶数核
        """
        val = d * (k - 1)
        pad_l = val // 2
        pad_r = val - pad_l
        # F.pad 参数顺序是 (左, 右)
        return F.pad(x, (pad_l, pad_r), mode='constant', value=0)

    def forward(self, x):
        B, C, L = x.shape
        features = []

        # 动态生成正交核
        weight_low = self.base_weight
        weight_high = self.get_orthogonal_kernel(self.base_weight)

        for i in range(self.levels):
            dilation = 2 ** i

            # 🔥 关键修改：手动进行非对称填充，padding设为0
            x_padded = self.pad_same(x, self.kernel_size, dilation)

            # Level i - Low Pass
            out_l = F.conv1d(x_padded, weight_low, bias=self.biases[2 * i],
                             padding=0, dilation=dilation, groups=C)

            # Level i - High Pass
            out_h = F.conv1d(x_padded, weight_high, bias=self.biases[2 * i + 1],
                             padding=0, dilation=dilation, groups=C)

            features.append(F.gelu(out_l))
            features.append(F.gelu(out_h))

        # 拼接
        x_concat = torch.cat(features, dim=1)
        return self.fusion(x_concat)
class StarReLU(nn.Module):
    """
    StarReLU: s * relu(x) ** 2 + b (Meta Former 激活函数)
    """

    def __init__(self, scale_value=1.0, bias_value=0.0):
        super().__init__()
        self.relu = nn.ReLU()
        self.scale = nn.Parameter(torch.ones(1) * scale_value)
        self.bias = nn.Parameter(torch.ones(1) * bias_value)

    def forward(self, x):
        return self.scale * self.relu(x) ** 2 + self.bias


class KernelSpatialModulation_1D(nn.Module):
    """
    1D 版本的内核空间调制：生成通道、滤波器、时间和内核选择的注意力权重
    """

    def __init__(self, in_planes, out_planes, kernel_size, kernel_num=4, reduction=0.0625, temp=1.0, att_multi=2.0):
        super().__init__()
        attention_channel = max(int(in_planes * reduction), 16)
        self.kernel_num = kernel_num
        self.kernel_size = kernel_size
        self.temp = temp
        self.att_multi = att_multi

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Conv1d(in_planes, attention_channel, 1, bias=False)
        self.bn = nn.BatchNorm1d(attention_channel)
        self.act = StarReLU()

        # 生成四种维度的注意力
        self.channel_fc = nn.Conv1d(attention_channel, in_planes, 1)  # 通道注意力
        self.filter_fc = nn.Conv1d(attention_channel, out_planes, 1)  # 滤波器(输出)注意力
        self.spatial_fc = nn.Conv1d(attention_channel, kernel_size, 1)  # 时间尺度(核内部)注意力
        self.kernel_fc = nn.Conv1d(attention_channel, kernel_num, 1)  # 频域基向量选择注意力

    def forward(self, x):
        # x: [B, C, L]
        x_global = self.act(self.bn(self.fc(self.avgpool(x))))  # [B, att_c, 1]

        # 计算各维度权重
        c_att = torch.sigmoid(self.channel_fc(x_global) / self.temp) * self.att_multi
        f_att = torch.sigmoid(self.filter_fc(x_global) / self.temp) * self.att_multi

        # [B, 1, 1, K] -> 适配卷积核的时间维度
        s_att = torch.sigmoid(self.spatial_fc(x_global) / self.temp).view(x.size(0), 1, 1,
                                                                          self.kernel_size) * self.att_multi

        # [B, K_num, 1, 1] -> 适配基向量选择
        k_att = torch.sigmoid(self.kernel_fc(x_global) / self.temp).view(x.size(0), -1, 1, 1)

        return c_att, f_att, s_att, k_att


class FDConv1d(nn.Conv1d):
    """
    ECG 专用频域动态卷积
    核心机制：在频域动态生成卷积核，利用 FFT 的全局感受野捕捉心律失常特征
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, kernel_num=4, param_ratio=1):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

        self.kernel_num = kernel_num
        self.param_ratio = param_ratio

        # 1. 初始化注意力模块
        # kernel_num * param_ratio 允许通过 param_ratio < 1 来压缩参数
        self.ksm = KernelSpatialModulation_1D(in_channels, out_channels, kernel_size,
                                              kernel_num=kernel_num * param_ratio)

        # 2. 初始化频域基权重 (Spectral Basis)
        # 1D FFT 后的长度为 K // 2 + 1
        self.freq_dim = kernel_size // 2 + 1

        # Shape: [Param_Ratio, Kernel_Num, Out*In/Groups, Freq_Dim, 2(Real/Imag)]
        # 使用较小的标准差初始化，防止训练初期不稳定
        weight_shape = (param_ratio, kernel_num, out_channels * int(in_channels / groups), self.freq_dim, 2)
        self.dft_weight = nn.Parameter(torch.randn(*weight_shape) * 0.02)

    def forward(self, x):
        B, C, L = x.shape

        # 1. 获取动态注意力系数
        c_att, f_att, s_att, k_att = self.ksm(x)

        # 2. 频域权重动态聚合
        # k_att: [B, K_num, 1, 1] -> 广播到 [B, 1, K_num, 1, 1, 1]
        k_att_expanded = k_att.view(B, self.kernel_num * self.param_ratio, 1, 1, 1)

        # dft_weight: [Ratio, K_Num, OI, F, 2] -> [1, Ratio * K_Num, OI, F, 2]
        # 这里为了简化实现，我们将 Ratio 和 K_Num 展平处理
        dft_weight_flat = self.dft_weight.view(1, self.param_ratio * self.kernel_num, -1, self.freq_dim, 2)

        # 加权求和: [B, OI, F, 2]
        aggregated_dft = (dft_weight_flat * k_att_expanded).sum(dim=1)

        # 3. iFFT 还原回时域卷积核
        aggregated_dft_complex = torch.view_as_complex(aggregated_dft)

        # [B, OI, K]
        adaptive_kernel = torch.fft.irfft(aggregated_dft_complex, n=self.kernel_size[0], dim=-1)

        # Reshape: [B, Out, In/Groups, K]
        adaptive_kernel = adaptive_kernel.view(B, self.out_channels, self.in_channels // self.groups,
                                               self.kernel_size[0])

        # 4. 应用空间(时间)注意力
        # s_att: [B, 1, 1, K]
        adaptive_kernel = adaptive_kernel * s_att

        # 5. 执行动态卷积
        # 这一步需要 Reshape 输入以利用 groups=B*Groups 的技巧
        x_reshaped = x.view(1, B * self.in_channels, L)

        # 通道注意力应用在输入上 (也可以应用在 Kernel 的 In 维度)
        # c_att: [B, C, 1] -> [1, B*C, 1]
        x_reshaped = x_reshaped * c_att.view(1, B * C, 1)

        # Kernel: [B*Out, In/Groups, K]
        final_kernel = adaptive_kernel.view(B * self.out_channels, self.in_channels // self.groups, self.kernel_size[0])

        output = F.conv1d(x_reshaped, final_kernel, stride=self.stride, padding=self.padding,
                          dilation=self.dilation, groups=self.groups * B)

        # 6. 还原与后处理
        output = output.view(B, self.out_channels, -1)
        output = output * f_att  # 滤波器注意力

        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1)

        return output
class DynamicTanh(nn.Module):
    def __init__(self, normalized_shape, channels_last=False, alpha_init_value=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.channels_last = channels_last

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            return x * self.weight + self.bias
        return x * self.weight[None, :, None] + self.bias[None, :, None]


class MultiScaleFDConvFreqExtractor(nn.Module):
    """
    Inception-FDConv: 多尺度频域特征提取器
    并行运行三个尺度的 FDConv，捕捉 ECG 的微观形态和宏观节律。
    """

    def __init__(self, dim, input_len):
        super().__init__()

        # 降维：为了不增加计算量，先将输入通道降维 (Bottleneck 机制)
        # 假设 dim=128，每个分支分到 42 个通道，或者保持维度但减少 kernel_num
        branch_dim = dim // 4  # 32

        self.branch1 = FDConv1d(dim, branch_dim, kernel_size=51, padding=25,
                                kernel_num=4, groups=1)  # 短尺度: 关注 QRS 形态

        self.branch2 = FDConv1d(dim, branch_dim, kernel_size=101, padding=50,
                                kernel_num=4, groups=1)  # 中尺度: 关注完整心跳

        self.branch3 = FDConv1d(dim, branch_dim, kernel_size=201, padding=100,
                                kernel_num=4, groups=1)  # 长尺度: 关注节律背景

        # 原始分支 (保留原始信号特征，类似 ResNet 的 Identity)
        self.branch_pool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(dim, branch_dim, 1)
        )

        # 融合层：将 4 个分支 (32*4 = 128) 拼接后融合
        self.fusion = nn.Sequential(
            nn.BatchNorm1d(branch_dim * 4),
            nn.GELU(),
            nn.Conv1d(branch_dim * 4, dim, 1)  # 恢复到原始 dim
        )

    def forward(self, x):
        res = x

        # 并行计算
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch_pool(x)

        # 拼接
        x_concat = torch.cat([x1, x2, x3, x4], dim=1)

        # 融合与残差连接
        x_out = self.fusion(x_concat)

        return res + x_out
class FDConvFreqExtractor(nn.Module):
    """
    FDConv 分支封装器：
    使用大核 FDConv (K=51) 替代传统的 Gabor/Wavelet，
    利用频域生成的动态卷积核捕捉 ECG 全局节律。
    """

    def __init__(self, dim, input_len):
        super().__init__()
        # ECG 建议使用较大卷积核 (例如 51 或 101) 配合 FFT
        # Padding = 25 保证 K=51 时输入输出长度一致 (Stride=1)
        self.fdconv = FDConv1d(dim, dim, kernel_size=101, padding=50,
                               kernel_num=8, groups=4)  # Groups=4 减少参数量

        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        res = x
        x_fd = self.fdconv(x)
        x_fd = self.act(self.bn(x_fd))
        return res + self.proj(x_fd)

class DynamicMultiScaleConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv3 = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.conv5 = nn.Conv1d(dim, dim, 5, padding=2, groups=dim)
        self.conv7 = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.conv1x1 = nn.Conv1d(dim, dim, 1)
        self.act = nn.GELU()

    def forward(self, x):
        res = x
        x = self.act(self.conv3(x) + self.conv5(x) + self.conv7(x))
        return self.conv1x1(x) + res

# ==========================================
# 1. 频域方案 A：可学习嘉道尔滤波器 (Gabor)
# ==========================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==========================================
# 1. 论文核心算子：DoubleSharpSigmoid (阈值收缩层)
# ==========================================
class DoubleSharpSigmoid(nn.Module):
    """
    源自论文 Eq (3): η_γ(x) = x * [1/(1+e^10(x+γ)) + 1/(1+e^-10(x-γ))] [cite: 140]
    物理意义：实现可微的硬阈值去噪。γ (gamma) 是可学习的物理阈值 [cite: 142]。
    """

    def __init__(self, channels):
        super().__init__()
        # 初始阈值 γ 设为 0.02 (约 2% 噪声底噪)，通过反向传播自适应调整 [cite: 235]
        self.gamma = nn.Parameter(torch.ones(1, channels, 1) * 0.02)

    def forward(self, x):
        # 刚性系数 10 确保函数在阈值处足够陡峭，模拟物理硬阈值 [cite: 139, 140]
        mask = 1.0 / (1.0 + torch.exp(10 * (x + self.gamma))) + \
               1.0 / (1.0 + torch.exp(-10 * (x - self.gamma)))
        return x * (1.0 - mask)  # 消除低幅度噪声系数 [cite: 138, 172]


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pywt  # 用于获取标准的 db4 系数


class LearnableDb4Filtering(nn.Module):
    """
    创新点：使用 ECG 金标准 db4 小波初始化滤波器。
    适配：360Hz 采样率。
    多尺度：通过分布式空洞卷积（Dilation）覆盖 0.5Hz - 45Hz。
    """

    def __init__(self, dim, input_len, fs=360):
        super().__init__()
        self.dim = dim
        self.fs = fs

        # 1. 获取标准的 db4 系数 (8个系数)
        wavelet = pywt.Wavelet('db4')
        # dec_hi 是高通/细节滤波器 (捕捉 R 峰)，dec_lo 是低通/近似滤波器 (捕捉 P/T 波)
        db4_coeffs = np.array(wavelet.dec_hi).astype(np.float32)
        self.kernel_size = len(db4_coeffs)  # 长度为 8

        # 2. 初始化可学习的卷积核权重
        # 我们将 dim 个通道分为不同的组，分别初始化并分配不同的空洞率
        weights = torch.zeros(dim, 1, self.kernel_size)
        for i in range(dim):
            # 交替使用高通和低通系数初始化，增加特征多样性
            if i % 2 == 0:
                coeff = torch.from_numpy(np.array(wavelet.dec_hi).astype(np.float32))
            else:
                coeff = torch.from_numpy(np.array(wavelet.dec_lo).astype(np.float32))
            weights[i, 0, :] = coeff + torch.randn(self.kernel_size) * 0.01  # 加微小扰动

        self.weight = nn.Parameter(weights)

        # 3. 分配空洞率 (Dilation) 以锁定不同生理频段
        # 针对 360Hz:
        # Dilation 1-2 锁定 QRS 高频 (20-40Hz)
        # Dilation 4-8 锁定 P/T 波中频 (5-15Hz)
        # Dilation 16+ 锁定基线低频 (<2Hz)
        dilations = []
        for i in range(dim):
            d = 2 ** (i % 6)  # 生成 1, 2, 4, 8, 16, 32 的循环
            dilations.append(d)
        self.register_buffer('dilations', torch.tensor(dilations))

        self.act = nn.GELU()
        self.bn = nn.BatchNorm1d(dim)
        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        B, C, L = x.shape
        res = x

        outputs = []
        unique_dilations = torch.unique(self.dilations)

        for d in unique_dilations:
            mask = (self.dilations == d)
            idx = torch.where(mask)[0]
            if len(idx) == 0: continue

            # 确保权重精度与输入一致
            w = self.weight[idx].to(x.dtype)
            padding = int(d * (self.kernel_size - 1) / 2)

            sub_x = x[:, idx, :]
            out = F.conv1d(sub_x, w, padding=padding, dilation=int(d), groups=len(idx))

            if out.shape[-1] != L:
                out = F.interpolate(out, size=L, mode='linear', align_corners=False)
            outputs.append(out)

        # 创建容器
        x_wavelet = torch.zeros_like(x)
        curr = 0
        for d in unique_dilations:
            mask = (self.dilations == d)
            # 🟢 关键修复：添加 .to(x.dtype) 确保精度匹配
            x_wavelet[:, mask, :] = outputs[curr].to(x.dtype)
            curr += 1

        # 特征增强
        x_feat = self.act(self.bn(x_wavelet))
        return res + self.proj(x_feat)

# ==========================================
# 2. 递归节点：小波包分解层 (L-WPT Node)
# ==========================================
class WaveletPacketNode(nn.Module):
    """
    模拟论文中的 WPT 节点结构[cite: 150, 157]:
    1. 滤波 (Filter) -> 2. 下采样 (Stride=2) -> 3. 去噪 (Denoise)
    """

    def __init__(self, dim, kernel_size=101):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size

        # 物理层参数：学习 Morlet 小波的尺度因子 a [cite: 151, 153]
        self.a = nn.Parameter(torch.linspace(0.01, 0.4, dim).view(dim, 1))
        self.omega = 5.15

        # 去噪层参数 [cite: 156]
        self.shrinkage = DoubleSharpSigmoid(dim)

    def forward(self, x):
        device = x.device
        # 动态构建小波滤波器 [cite: 183, 185]
        M = self.kernel_size
        t = (torch.arange(0, M, device=device) - (M - 1.0) / 2)
        s = (2.5 * self.omega) / (torch.clamp(self.a, min=1e-7) * 2 * math.pi)

        t_scaled = t.unsqueeze(0) / s
        wavelet = torch.cos(self.omega * t_scaled) * torch.exp(-0.5 * t_scaled ** 2) * (math.pi ** -0.25)
        filters = (torch.sqrt(1 / s) * wavelet).unsqueeze(1)

        # 执行滤波 + 下采样 (模拟离散变换) [cite: 104, 150]
        x_wavelet = F.conv1d(x, filters, stride=2, padding=(M - 1) // 2, groups=self.dim)

        # 物理去噪 (提纯证据) [cite: 137, 138]
        return self.shrinkage(x_wavelet)


# ==========================================
# 3. 创新频域方案：Learnable Wavelet Shrinkage (LWS)
# ==========================================
class LearnableWaveletShrinkage(nn.Module):
    """
    升级版频域分支：通过两层递归小波包分解实现多分辨率分析 [cite: 102, 144]。
    取代原本并行的 Gabor 门控。
    """

    def __init__(self, dim, input_len):
        super().__init__()
        # 第一层分解：锁定生理主频带 [cite: 112]
        self.layer1 = WaveletPacketNode(dim, kernel_size=101)
        # 第二层分解：锁定高频细节噪声 [cite: 112]
        self.layer2 = WaveletPacketNode(dim, kernel_size=51)

        self.proj = nn.Sequential(
            nn.Conv1d(dim, dim, 1),
            nn.BatchNorm1d(dim),
            nn.GELU()
        )

    def forward(self, x):
        res = x
        # 递归下采样分解 (L=2)
        x_f = self.layer1(x)  # L=1, Stride=2
        x_f = self.layer2(x_f)  # L=2, Stride=4 (针对 ECG 进行深层提纯)

        # 插值恢复到原始尺度以进行 EDL 融合 [cite: 161]
        x_f = F.interpolate(x_f, size=res.shape[-1], mode='linear', align_corners=False)
        return res + self.proj(x_f)

class LearnableGaborGating(nn.Module):
    def __init__(self, dim, input_len, num_bands=4):
        super().__init__()
        self.dim = dim
        self.num_bands = num_bands
        self.mu = nn.Parameter(torch.linspace(-1, 1, num_bands).view(1, 1, num_bands, 1))
        self.sigma = nn.Parameter(torch.ones(1, 1, num_bands, 1) * 0.2)
        self.band_weights = nn.Parameter(torch.randn(dim, num_bands) * 0.02)
        self.atten = nn.Sequential(
            nn.Conv1d(dim, dim // 4, 1), nn.GELU(),
            nn.Conv1d(dim // 4, dim, 1), nn.Sigmoid()
        )
        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        B, C, L = x.shape
        res = x
        t = torch.linspace(-1, 1, L, device=x.device).view(1, 1, 1, L)
        filters = torch.exp(-(t - self.mu) ** 2 / (2 * self.sigma ** 2 + 1e-6))
        responses = x.unsqueeze(2) * filters
        x_freq = torch.einsum('bcnl,cn->bcl', responses, self.band_weights)
        gate = self.atten(x_freq)
        return res + self.proj(x_freq * gate)


class ResidualDoubleSharpSigmoid(nn.Module):
    """
    改进点：引入残差门控 beta，解决训练初期梯度消失问题。
    物理意义：自适应调整去噪强度。
    """

    def __init__(self, channels):
        super().__init__()
        # 初始阈值设为极小值，防止起步即截断信号
        self.gamma = nn.Parameter(torch.ones(1, channels, 1) * 0.001)
        # 残差因子 beta 初始化为接近 0，确保初期 y ≈ x
        self.beta = nn.Parameter(torch.ones(1, channels, 1) * 0.0001)
        self.k = 5

    def forward(self, x):
        mask = 1.0 / (1.0 + torch.exp(self.k * (x + self.gamma))) + \
               1.0 / (1.0 + torch.exp(-self.k * (x - self.gamma)))

        # 核心：计算收缩量增量，通过 beta 控制干预程度
        shrinkage_out = x * (1.0 - mask)
        return x + torch.tanh(self.beta) * (shrinkage_out - x)


# ==========================================
# 2. 核心频域分支：Learnable Complex Morlet (LCMW)
# ==========================================
class LearnableComplexMorlet(nn.Module):
    """
    创新点：物理参数化的时频特征提取器。
    学习参数：fc (中心频率), sigma (时域包络宽度)。
    """

    def __init__(self, dim, kernel_size=101, fs=360):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size

        # 生理频带初始化 (0.5Hz - 45Hz)
        freqs = torch.linspace(0.5, 45, dim) / (fs / 2)
        self.fc = nn.Parameter(freqs.view(dim, 1))
        self.sigma = nn.Parameter(torch.ones(dim, 1) * 0.5)

        # 整合改进后的残差收缩层
        #self.shrinkage = ResidualDoubleSharpSigmoid(dim)

        self.act = nn.GELU()
        self.bn = nn.BatchNorm1d(dim)
        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        B, C, L = x.shape
        device = x.device

        # 动态生成 Morlet 核
        M = self.kernel_size
        t = torch.linspace(-1, 1, M, device=device).view(1, M)

        sigma = torch.clamp(self.sigma, min=1e-3)
        envelope = torch.exp(-(t ** 2) / (sigma ** 2))
        oscillation = torch.cos(2 * math.pi * self.fc * t)

        kernels = (envelope * oscillation).unsqueeze(1)
        kernels = kernels / (torch.norm(kernels, dim=2, keepdim=True) + 1e-8)

        # 1. 物理特征提取 (Depthwise)
        x_wavelet = F.conv1d(x, kernels, padding=M // 2, groups=C)

        # 2. 自适应残差去噪
        # x_denoised = self.shrinkage(x_wavelet)  <-- 注释掉
        x_denoised = x_wavelet  # 直接透传特征

        # 3. 特征增强
        x_feat = self.act(self.bn(x_denoised))
        return x + self.proj(x_feat)


class MultiScaleLCMW(nn.Module):
    """
    创新点：基于生理特征尺度的多分辨率分析 (MRA)。
    Scale 1 (51): 提取 R 峰瞬时频率。
    Scale 2 (101): 提取 QRS 复合波形态。
    Scale 3 (201): 提取 P/T 波低频包络。
    """

    def __init__(self, dim, fs=360):
        super().__init__()
        self.scales = [51, 101, 201]
        self.dim = dim

        # 针对 ECG 生理频带进行分段初始化
        # 高频段 (20-45Hz), 中频段 (5-20Hz), 低频段 (0.5-5Hz)
        self.fcs = nn.ParameterList([
            nn.Parameter(torch.linspace(20, 45, dim).view(dim, 1) / (fs / 2)),
            nn.Parameter(torch.linspace(5, 20, dim).view(dim, 1) / (fs / 2)),
            nn.Parameter(torch.linspace(0.5, 5, dim).view(dim, 1) / (fs / 2))
        ])

        self.sigmas = nn.ParameterList([
            nn.Parameter(torch.ones(dim, 1) * 0.5) for _ in range(3)
        ])

        # 跨尺度特征融合投影
        self.fusion_proj = nn.Sequential(
            nn.Conv1d(dim * 3, dim, kernel_size=1),
            nn.BatchNorm1d(dim),
            nn.GELU()
        )
        self.proj_out = nn.Conv1d(dim, dim, kernel_size=1)

    def _get_analytic_envelope(self, x, fc, sigma, M):
        device = x.device
        t = torch.linspace(-1, 1, M, device=device).view(1, M)

        # 物理约束：防止频率混叠与包络过窄
        sigma = torch.clamp(sigma, min=0.1, max=2.0)
        fc = torch.clamp(fc, min=0.0, max=0.5)

        envelope = torch.exp(-(t ** 2) / (sigma ** 2))
        real_k = envelope * torch.cos(2 * math.pi * fc * t)
        imag_k = envelope * torch.sin(2 * math.pi * fc * t)

        # 零均值约束（Admissibility Condition）
        real_k = real_k - real_k.mean(dim=1, keepdim=True)
        imag_k = imag_k - imag_k.mean(dim=1, keepdim=True)

        # 能量归一化
        real_k = real_k / (torch.norm(real_k, dim=1, keepdim=True) + 1e-8)
        imag_k = imag_k / (torch.norm(imag_k, dim=1, keepdim=True) + 1e-8)

        # 解析信号提取包络（对相位鲁棒）
        x_real = F.conv1d(x, real_k.unsqueeze(1), padding=M // 2, groups=x.shape[1])
        x_imag = F.conv1d(x, imag_k.unsqueeze(1), padding=M // 2, groups=x.shape[1])
        return torch.sqrt(x_real ** 2 + x_imag ** 2 + 1e-8)

    def forward(self, x):
        res = x
        mra_features = []
        for i, M in enumerate(self.scales):
            mra_features.append(self._get_analytic_envelope(x, self.fcs[i], self.sigmas[i], M))

        # 融合三尺度特征
        x_fused = torch.cat(mra_features, dim=1)
        x_fused = self.fusion_proj(x_fused)
        return res + self.proj_out(x_fused)


class AdaptiveMultiScaleLCMW(nn.Module):
    """
    进阶版：具备自适应尺度加权的多分辨率分析模块。
    修复版：采用加权拼接 (Weighted Concatenation) + 降维映射。
    """
    def __init__(self, dim, fs=360):
        super().__init__()
        self.scales = [51, 101, 201]
        self.dim = dim

        # 1. 物理参数初始化
        self.fcs = nn.ParameterList([
            nn.Parameter(torch.linspace(20, 45, dim).view(dim, 1) / (fs / 2)),
            nn.Parameter(torch.linspace(5, 20, dim).view(dim, 1) / (fs / 2)),
            nn.Parameter(torch.linspace(0.5, 5, dim).view(dim, 1) / (fs / 2))
        ])
        self.sigmas = nn.ParameterList([
            nn.Parameter(torch.ones(dim, 1) * 0.5) for _ in range(3)
        ])

        # 2. 尺度独立归一化
        self.scale_bns = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(3)])

        # 3. 独立门控网络 (Sigmoid)
        self.scale_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim * 3, dim // 4, 1),
            nn.GELU(),
            nn.Conv1d(dim // 4, 3, 1),
            nn.Sigmoid()
        )

        # 🟢 修正点：输入通道设为 dim * 3 (即 384)，输出降维回 dim (128)
        self.fusion_proj = nn.Conv1d(dim * 3, dim, 1)
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.GELU()

    def _get_analytic_envelope(self, x, fc, sigma, M):
        device = x.device
        t = torch.linspace(-1, 1, M, device=device).view(1, M)
        sigma = torch.clamp(sigma, min=0.1, max=2.0)
        fc = torch.clamp(fc, min=0.0, max=0.5)

        envelope = torch.exp(-(t ** 2) / (sigma ** 2))
        real_k = envelope * torch.cos(2 * math.pi * fc * t)
        imag_k = envelope * torch.sin(2 * math.pi * fc * t)

        real_k = (real_k - real_k.mean(dim=1, keepdim=True))
        real_k = real_k / (torch.norm(real_k, dim=1, keepdim=True) + 1e-8)
        imag_k = (imag_k - imag_k.mean(dim=1, keepdim=True))
        imag_k = imag_k / (torch.norm(imag_k, dim=1, keepdim=True) + 1e-8)

        x_real = F.conv1d(x, real_k.unsqueeze(1), padding=M // 2, groups=x.shape[1])
        x_imag = F.conv1d(x, imag_k.unsqueeze(1), padding=M // 2, groups=x.shape[1])
        return torch.sqrt(x_real ** 2 + x_imag ** 2 + 1e-8)

    def forward(self, x):
        B, C, L = x.shape
        mra_list = []
        for i, M in enumerate(self.scales):
            feat = self._get_analytic_envelope(x, self.fcs[i], self.sigmas[i], M)
            mra_list.append(self.scale_bns[i](feat))

        # 1. 计算尺度权重 [B, 3, 1]
        combined_feat = torch.cat(mra_list, dim=1) # [B, 384, L]
        scale_weights = self.scale_gate(combined_feat).unsqueeze(-1) # [B, 3, 1, 1]

        # 2. 尺度加权拼接
        weighted_list = []
        for i in range(3):
            # 将每个尺度的特征与其对应的权重相乘
            weighted_list.append(mra_list[i] * scale_weights[:, i, :, :])

        x_weighted_cat = torch.cat(weighted_list, dim=1) # [B, 384, L]

        # 3. 降维映射与残差连接
        # fusion_proj 负责将 384 维降到 128 维，实现多尺度信息的特征交互
        return x + self.act(self.bn(self.fusion_proj(x_weighted_cat)))


class Sigmoid_AdaptiveMultiScaleLCMW(nn.Module):
    """
    进阶版：具备自适应尺度加权的多分辨率分析模块。
    逻辑：使用 Sigmoid 独立门控 + 尺度归一化 (BN)，解决 Softmax 竞争导致的特征丢失。
    """

    def __init__(self, dim, fs=360):
        super().__init__()
        self.scales = [51, 101, 201]
        self.dim = dim

        # 1. 物理参数初始化
        self.fcs = nn.ParameterList([
            nn.Parameter(torch.linspace(20, 45, dim).view(dim, 1) / (fs / 2)),
            nn.Parameter(torch.linspace(5, 20, dim).view(dim, 1) / (fs / 2)),
            nn.Parameter(torch.linspace(0.5, 5, dim).view(dim, 1) / (fs / 2))
        ])
        self.sigmas = nn.ParameterList([
            nn.Parameter(torch.ones(dim, 1) * 0.5) for _ in range(3)
        ])

        # 2. 尺度独立归一化：确保不同尺度的包络幅值在同一量级
        self.scale_bns = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(3)])

        # 3. 独立门控网络 (Sigmoid)
        self.scale_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim * 3, dim // 4, 1),
            nn.GELU(),
            nn.Conv1d(dim // 4, 3, 1),
            nn.Sigmoid()
        )

        self.fusion_proj = nn.Conv1d(dim, dim, 1)
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.GELU()

    def _get_analytic_envelope(self, x, fc, sigma, M):
        device = x.device
        t = torch.linspace(-1, 1, M, device=device).view(1, M)
        sigma = torch.clamp(sigma, min=0.1, max=2.0)
        fc = torch.clamp(fc, min=0.0, max=0.5)

        envelope = torch.exp(-(t ** 2) / (sigma ** 2))
        real_k = envelope * torch.cos(2 * math.pi * fc * t)
        imag_k = envelope * torch.sin(2 * math.pi * fc * t)

        real_k = (real_k - real_k.mean(dim=1, keepdim=True))
        real_k = real_k / (torch.norm(real_k, dim=1, keepdim=True) + 1e-8)
        imag_k = (imag_k - imag_k.mean(dim=1, keepdim=True))
        imag_k = imag_k / (torch.norm(imag_k, dim=1, keepdim=True) + 1e-8)

        # 深度卷积提取
        x_real = F.conv1d(x, real_k.unsqueeze(1), padding=M // 2, groups=x.shape[1])
        x_imag = F.conv1d(x, imag_k.unsqueeze(1), padding=M // 2, groups=x.shape[1])
        return torch.sqrt(x_real ** 2 + x_imag ** 2 + 1e-8)

    def forward(self, x):
        B, C, L = x.shape
        mra_list = []
        for i, M in enumerate(self.scales):
            # 提取包络并立即进行独立 BN 归一化
            feat = self._get_analytic_envelope(x, self.fcs[i], self.sigmas[i], M)
            mra_list.append(self.scale_bns[i](feat))

        # 拼接用于计算门控
        combined_feat = torch.cat(mra_list, dim=1)

        # 计算 3 个尺度的独立保留系数 (0-1)
        scale_weights = self.scale_gate(combined_feat)  # [B, 3, 1]

        # 重塑并加权融合
        x_reshaped = combined_feat.view(B, 3, C, L)
        x_weighted = torch.sum(x_reshaped * scale_weights.unsqueeze(-1), dim=1)

        return x + self.act(self.bn(self.fusion_proj(x_weighted)))
# ==========================================
# 2. 频域方案 B：Spectral-Mamba (2026 前沿)
# ==========================================

class SpectralMambaGating(nn.Module):
    def __init__(self, dim, input_len):
        super().__init__()
        self.dim = dim
        self.to_spectral = nn.Sequential(
            nn.Linear(input_len, input_len),
            nn.LayerNorm(input_len),
            nn.GELU()
        )
        self.x_proj = nn.Linear(dim, dim * 2)
        self.A_log = nn.Parameter(torch.log(torch.ones(dim)))
        self.gate = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1, groups=dim),
            nn.Sigmoid()
        )
        self.proj_out = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        B, C, L = x.shape
        res = x
        s = self.to_spectral(x)
        s_seq = s.transpose(1, 2)
        proj_val = self.x_proj(s_seq)
        delta, b_val = proj_val.chunk(2, dim=-1)
        delta = F.softplus(delta)
        ssm_in = (delta * b_val) * s_seq
        h_seq = torch.cumsum(ssm_in, dim=1)
        h = torch.tanh(h_seq).transpose(1, 2)
        out = h * self.gate(h)
        return res + self.proj_out(out)

# ==========================================
# 3. 频域方案 C：STFT 时频双重门控 (经典增强)
# ==========================================

class STFTGating(nn.Module):
    def __init__(self, dim, input_len, n_fft=64, hop_length=16, without_mask=False, without_residual=False):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.num_freqs = n_fft // 2 + 1

        self.without_mask = without_mask
        self.without_residual = without_residual

        # 频率注意力分支
        self.freq_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid()
        )

        # 时间注意力分支
        self.time_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        res = x
        B, C, L = x.shape
        x_reshaped = x.view(-1, L)

        # 1. STFT 变换
        # 注意: hann_window 需要在 forward 中移动到正确的 device
        window = torch.hann_window(self.n_fft).to(x.device)
        x_stft = torch.stft(x_reshaped, n_fft=self.n_fft, hop_length=self.hop_length,
                            window=window, return_complex=True, center=True, pad_mode='reflect')

        # 恢复维度: [Batch, Channel, Freq, Time]
        freq_bins = x_stft.size(1)
        time_steps = x_stft.size(2)
        x_stft = x_stft.view(B, C, freq_bins, time_steps)

        # 2. 计算幅度谱
        mag = x_stft.abs() + 1e-8

        # 3. 动态生成 Mask
        mask_freq = self.freq_gate(mag)
        mask_time = self.time_gate(mag)
        dynamic_mask = torch.ones_like(mag) if self.without_mask else mask_freq * mask_time

        # 4. 应用门控
        x_weighted = x_stft * dynamic_mask.to(x_stft.dtype)

        # 5. ISTFT 逆变换
        x_weighted = x_weighted.view(-1, freq_bins, time_steps)
        x_out = torch.istft(x_weighted, n_fft=self.n_fft, hop_length=self.hop_length,
                            window=window, length=L, return_complex=False, center=True)

        # 尺寸对齐修复
        x_out = x_out.view(B, C, -1)
        if x_out.shape[-1] > L:
            x_out = x_out[..., :L]
        elif x_out.shape[-1] < L:
            x_out = F.pad(x_out, (0, L - x_out.shape[-1]))

        return x_out if self.without_residual else res + x_out


class LearnableWaveletFiltering(nn.Module):
    """
    创新点：使用物理约束的 Morlet 小波锁定生理频带。
    适配：360Hz 采样率。
    特点：不含收缩层，保持信号形态完整性。
    """

    def __init__(self, dim, input_len, fs=360):
        super().__init__()
        self.dim = dim
        self.fs = fs
        # 360Hz 下 R 峰约 30-50 点，101 核大小可覆盖完整复合波
        self.kernel_size = 101

        # --- 物理参数化 (锁定生理有效频段 0.5Hz - 45Hz) ---
        freqs = torch.linspace(0.5, 45, dim)
        self.a_ = nn.Parameter(freqs.view(dim, 1) / (fs / 2))
        self.omega = 5.15  # Morlet 标准常数

        self.act = nn.GELU()
        self.bn = nn.BatchNorm1d(dim)
        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        B, C, L = x.shape
        device = x.device
        res = x

        # 1. 动态生成可学习 Morlet 小波核
        M = self.kernel_size
        t = (torch.arange(0, M, device=device) - (M - 1.0) / 2)
        s = (2.5 * self.omega) / (torch.clamp(self.a_, min=1e-7) * 2 * math.pi)

        t_scaled = t.unsqueeze(0) / s  # [dim, kernel_size]
        wavelet = torch.cos(self.omega * t_scaled) * torch.exp(-0.5 * t_scaled ** 2) * (math.pi ** -0.25)
        filters = (torch.sqrt(1 / s) * wavelet).unsqueeze(1)  # [dim, 1, kernel_size]

        # 2. 物理特征提取 (Depthwise 模式)
        x_wavelet = F.conv1d(x, filters, padding=(M - 1) // 2, groups=C)

        # 3. 特征增强与残差连接
        x_feat = self.act(self.bn(x_wavelet))
        return res + self.proj(x_feat)

# ==========================================
# 4. 核心架构：EDL 特征融合 (Evidential Fusion)
# ==========================================

class EvidentialGatedFusion(nn.Module):
    def __init__(self, dim, num_classes=5, eps=1e-6, tau=2.0, init_equal=True):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps
        self.tau = tau

        # evidence head (你原来的不变)
        self.evidence_evaluator = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(dim, dim // 4), nn.GELU(),
            nn.Linear(dim // 4, num_classes)
        )

        # ✅ learnable scalar gate parameters: w in R^2, b in R
        self.gate_w = nn.Parameter(torch.zeros(2))
        self.gate_b = nn.Parameter(torch.zeros(1))

        if init_equal:
            nn.init.zeros_(self.gate_w)
            nn.init.zeros_(self.gate_b)

        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x_time, x_freq):
        """
        x_time/x_freq: [B, dim, L]
        return:
          x_fused: [B, dim, L]
          e_t/e_f: [B, C]
          (可选: w_t/w_f/s_t/s_f 供你做可视化或正则)
        """
        # 1) evidence: [B, C] non-negative
        e_t = F.softplus(self.evidence_evaluator(x_time))
        e_f = F.softplus(self.evidence_evaluator(x_freq))

        # 2) strengths (Dirichlet concentration sums)
        # alpha = e + 1 => S = sum(alpha) = sum(e)+C
        C = e_t.size(1)
        s_t = torch.sum(e_t, dim=1, keepdim=True) + float(C)   # [B,1]
        s_f = torch.sum(e_f, dim=1, keepdim=True) + float(C)   # [B,1]

        # 3) ✅ learnable scalar gating (log-strength -> sigmoid)
        s = torch.cat([torch.log(s_t + self.eps), torch.log(s_f + self.eps)], dim=1)  # [B,2]
        logits = (s * self.gate_w.view(1, 2)).sum(dim=1, keepdim=True) + self.gate_b.view(1, 1)  # [B,1]
        w_t = torch.sigmoid(logits / self.tau)  # [B,1]
        w_f = 1.0 - w_t

        # 4) feature fusion (你原来逻辑不变，只是 w 的来源变了)
        out = x_time * w_t.unsqueeze(-1) + x_freq * w_f.unsqueeze(-1)
        x_fused = self.proj(out)

        # ✅ 保持你 stem 的返回接口不变（只返回 fused, e_t, e_f）
        return x_fused, e_t, e_f


# ==========================================
# 5. 主干组件：Linear Attention
# ==========================================
class StandardSelfAttention(nn.Module):
    """
    Standard multi-head self-attention for 1D feature sequences.
    Input and output shape: [B, C, L]
    """
    def __init__(self, dim, heads=4, dropout=0.1):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.to_qkv = nn.Conv1d(dim, dim * 3, 1)
        self.attn_drop = nn.Dropout(dropout)
        self.to_out = nn.Sequential(
            nn.Conv1d(dim, dim, 1),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, C, L = x.shape

        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q = q.view(B, self.heads, self.head_dim, L)
        k = k.view(B, self.heads, self.head_dim, L)
        v = v.view(B, self.heads, self.head_dim, L)

        # Standard quadratic self-attention: [B, H, L, L]
        attn = torch.einsum("bhdl,bhdm->bhlm", q, k) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.einsum("bhlm,bhdm->bhdl", attn, v)
        out = out.reshape(B, C, L)

        return self.to_out(out)
class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.to_qkv = nn.Conv1d(dim, dim * 3, 1)
        self.to_out = nn.Sequential(nn.Conv1d(dim, dim, 1), nn.Dropout(dropout))

    def forward(self, x):
        B, C, L = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: t.view(B, self.heads, self.head_dim, L), qkv)
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        context = torch.einsum('bhdn,bhvn->bhdv', k, v)
        out = torch.einsum('bhdn,bhdv->bhvn', q, context)
        return self.to_out(out.reshape(B, C, L))

class DyTransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout=0.1, norm_type='dynamic', attn_type='linear'):
        super().__init__()

        self.norm1 = DynamicTanh(dim) if norm_type == 'dynamic' else nn.LayerNorm(dim)

        if attn_type == 'linear':
            self.attn = LinearAttention(dim, heads, dropout)
        elif attn_type == 'standard':
            self.attn = StandardSelfAttention(dim, heads, dropout)
        else:
            raise ValueError(f"Unknown attn_type: {attn_type}")

        self.norm2 = DynamicTanh(dim) if norm_type == 'dynamic' else nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Conv1d(dim, dim * 2, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(dim * 2, dim, 1),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

# ==========================================
# 6. 骨干架构封装 (Stem)
# ==========================================


class HiLoAttention1D(nn.Module):
    """1D HiLo adaptation: local window attention + pooled global attention.
    Splits attention heads equally between high/low frequency paths.
    Uses original sequence length as query and window-pooled tokens as global KV.
    """
    def __init__(self, dim, heads=4, window_size=4):
        super().__init__()
        if dim % heads != 0 or heads < 2:
            raise ValueError("HiLo requires dim divisible by heads and heads >= 2")
        self.heads = heads
        self.head_dim = dim // heads
        self.hi_heads = heads // 2
        self.lo_heads = heads - self.hi_heads
        self.window_size = window_size
        self.qkv = nn.Conv1d(dim, dim * 3, 1)
        self.out = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        B, C, L = x.shape
        W = self.window_size
        q, k, v = [z.reshape(B, self.heads, self.head_dim, L).transpose(2, 3)
                   for z in self.qkv(x).chunk(3, dim=1)]  # [B,H,L,D]
        pad = (-L) % W
        def pad_seq(z):
            return F.pad(z, (0, 0, 0, pad)) if pad else z
        # High frequency: independent window attention
        qh, kh, vh = [pad_seq(z[:, :self.hi_heads]) for z in (q, k, v)]
        nw = (L + pad) // W
        def windows(z):
            return z.reshape(B, self.hi_heads, nw, W, self.head_dim)
        qh, kh, vh = map(windows, (qh, kh, vh))
        attn_hi = (qh @ kh.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if pad:
            valid = torch.arange(nw * W, device=x.device).reshape(nw, W) < L
            attn_hi = attn_hi.masked_fill(~valid.reshape(1, 1, nw, 1, W), -1e4)
        out_hi = (attn_hi.softmax(-1) @ vh).reshape(B, self.hi_heads, nw * W, self.head_dim)
        out_hi = out_hi[:, :, :L, :]
        # Low frequency: attention to window-averaged keys and values
        ql = q[:, self.hi_heads:]
        kl = pad_seq(k[:, self.hi_heads:]).reshape(B, self.lo_heads, nw, W, self.head_dim)
        vl = pad_seq(v[:, self.hi_heads:]).reshape(B, self.lo_heads, nw, W, self.head_dim)
        if pad:
            weight = torch.ones(nw * W, device=x.device, dtype=x.dtype)
            weight[L:] = 0
            weight = weight.reshape(1, 1, nw, W, 1)
            denom = weight.sum(dim=3).clamp_min(1)
            kl, vl = (kl * weight).sum(3) / denom, (vl * weight).sum(3) / denom
        else:
            kl, vl = kl.mean(3), vl.mean(3)
        attn_lo = (ql @ kl.transpose(-2, -1)) * (self.head_dim ** -0.5)
        out_lo = attn_lo.softmax(-1) @ vl
        out = torch.cat([out_hi, out_lo], dim=1).transpose(2, 3).reshape(B, C, L)
        return self.out(out)


class TimeFreqStem(nn.Module):
    def __init__(self, in_chans=1, embed_dim=64, input_len=512, use_freq=True,
                 fusion_type='edl', freq_type='cmw', branch='both', without_mask=False, without_residual=False):
        super().__init__()
        self.branch = branch
        self.use_freq = use_freq and branch != 'time'
        self.fusion_type = fusion_type
        self.without_mask = without_mask
        self.without_residual = without_residual

        # 时域分支：保持自适应多尺度卷积
        self.time_branch = nn.Sequential(
            nn.Conv1d(in_chans, embed_dim, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(embed_dim), nn.GELU(),
            DynamicMultiScaleConv(embed_dim),
            nn.BatchNorm1d(embed_dim)
        )
        if self.use_freq:
            # --- 修改开始：加入 fdconv 选项 ---
            if freq_type == 'MultiScaleLCMW':
                freq_module = MultiScaleLCMW(embed_dim)
            elif freq_type == 'MSCfdconv':
                # 🔥 替换为新的多尺度模块
                freq_module = MultiScaleFDConvFreqExtractor(embed_dim, input_len)
            elif freq_type == 'fdconv':  # <=== 新增这行
                freq_module = FDConvFreqExtractor(embed_dim, input_len)
            elif freq_type == 'cnn_swt':  # <=== 新增集成代码
                # kernel_size=8 是论文中的推荐值，levels=3 覆盖常见 ECG 频段
                freq_module = CNN_SWT_Block(embed_dim, kernel_size=8, levels=3)
            elif freq_type == 'Sigmoid_AdaptiveMultiScaleLCMW':
                freq_module = Sigmoid_AdaptiveMultiScaleLCMW(embed_dim)
            elif freq_type == 'AdaptiveMultiScaleLCMW':
                freq_module = AdaptiveMultiScaleLCMW(embed_dim)
            elif freq_type == 'cmw':
                freq_module = LearnableComplexMorlet(embed_dim, kernel_size=101, fs=360)
            elif freq_type == 'STFTGating':
                freq_module = STFTGating(embed_dim, input_len, without_mask=without_mask, without_residual=without_residual)
            elif freq_type == 'gabor':
                freq_module = LearnableGaborGating(embed_dim, input_len)
            elif freq_type == 'mamba':  # 👈 显式匹配 mamba
                freq_module = SpectralMambaGating(embed_dim, input_len)
            else:
                raise ValueError(f"❌ 未知的 freq_type: {freq_type}。请检查 TimeFreqStem 类的初始化逻辑。")
            # --- 修改结束 ---

            self.freq_branch = nn.Sequential(
                nn.Conv1d(in_chans, embed_dim, kernel_size=1), # 升维到 embed_dim
                freq_module,
                nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm1d(embed_dim), nn.GELU()
            )

            if fusion_type == 'edl':
                self.fusion = EvidentialGatedFusion(embed_dim)
            elif fusion_type == 'concat':
                self.fusion = nn.Conv1d(embed_dim * 2, embed_dim, 1)
            elif fusion_type == 'sum':
                self.fusion = nn.Identity()
            else:
                raise ValueError(f'Unknown fusion: {fusion_type}')

    def forward(self, x):
        if self.branch == 'time':
            return self.time_branch(x), None, None
        if self.branch == 'freq':
            return self.freq_branch(x), None, None
        xt = self.time_branch(x)
        if not self.use_freq:
            return xt, None, None
        xf = self.freq_branch(x)
        if self.fusion_type == 'sum':
            return xt + xf, None, None
        if self.fusion_type == 'edl':
            x_fused, e_t, e_f = self.fusion(xt, xf)
            return x_fused, e_t, e_f
        else:
            return self.fusion(torch.cat([xt, xf], dim=1)), None, None

# ==========================================
# 7. 主模型：DyT_MILA_Net (2026 最终版)
# ==========================================

class DyT_MILA_Net(nn.Module):
    def __init__(self, num_classes=5, d_model=128, num_layers=2, nhead=8, input_len=512,
                 use_rr=True, use_freq=True, fusion_type='edl', norm_type='dynamic',
                 freq_type='mamba', use_aux_loss=True, attn_type='linear', branch='both', use_hilo=False,
                 without_mask=False, without_residual=False):
        super().__init__()
        self.use_rr = use_rr
        self.use_aux_loss = use_aux_loss

        # freq_type 可选: 'mamba', 'gabor', 'stft'
        self.stem = TimeFreqStem(in_chans=1, embed_dim=d_model, input_len=input_len,
                                 use_freq=use_freq, fusion_type=fusion_type, freq_type=freq_type,
                                 branch=branch, without_mask=without_mask, without_residual=without_residual)

        # 位置编码 (适配 Stem 后的长度 512 -> 256)
        # self.pos_embedding = nn.Parameter(torch.randn(1, d_model, input_len // 2))
        #
        # self.layers = nn.ModuleList([
        #     DyTransformerBlock(d_model, nhead, norm_type=norm_type, attn_type=attn_type)
        #     for _ in range(num_layers)
        # ])
        self.hilo = HiLoAttention1D(d_model, nhead) if use_hilo else None
        self.pool = nn.AdaptiveAvgPool1d(1)

        if self.use_rr:
            self.rr_encoder = nn.Sequential(
                nn.Linear(4, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.1)
            )
            total_dim = d_model + 32
        else:
            total_dim = d_model

        self.head = nn.Linear(total_dim, num_classes)

    def forward(self, x_signal, x_rr):
        if x_signal.dim() == 2: x_signal = x_signal.unsqueeze(1)

        # 1. 特征提取与证据计算
        x, e_t, e_f = self.stem(x_signal)

        # 2. 时序建模 (Linear Attention)
        # x = x + self.pos_embedding
        # for layer in self.layers:
        #     x = layer(x)
        if self.hilo is not None:
            x = x + self.hilo(x)
        x_feat = self.pool(x).flatten(1)

        # 3. RR 融合与分类
        if self.use_rr:
            rr_feat = self.rr_encoder(x_rr)
            x_feat = torch.cat([x_feat, rr_feat], dim=1)

        main_out = self.head(x_feat)

        if self.use_aux_loss and (e_t is not None) and (e_f is not None):
            # s_t/s_f: [B]
            s_t = torch.sum(e_t + 1, dim=1)
            s_f = torch.sum(e_f + 1, dim=1)
            return main_out, e_t, e_f, s_t, s_f

            # 非 EDL（或没开频域/没产生证据）保持原样：只返回 logits
        return main_out
if __name__ == '__main__':
    def count_params(obj):
        if obj is None:
            return 0

        if isinstance(obj, torch.nn.Parameter):
            return obj.numel() if obj.requires_grad else 0

        if torch.is_tensor(obj):
            return obj.numel() if getattr(obj, "requires_grad", False) else 0

        return sum(p.numel() for p in obj.parameters() if p.requires_grad)

    def fmt(n):
        return f"{n:,}", f"{n / 1e6:.3f}M"


    model = DyT_MILA_Net(
        num_classes=5,
        d_model=128,
        num_layers=2,
        nhead=8,
        input_len=512,
        use_rr=True,
        use_freq=True,
        fusion_type='edl',
        norm_type='dynamic',
        freq_type='STFTGating',
        use_aux_loss=True,
        attn_type='linear'  # 这里切换成标准 Transformer
    )

    rows = [
        ("Time-frequency stem", count_params(model.stem)),
        ("Time-domain branch", count_params(model.stem.time_branch)),
        ("Frequency-domain branch", count_params(model.stem.freq_branch) if hasattr(model.stem, "freq_branch") else 0),
        ("Evidential fusion", count_params(model.stem.fusion) if hasattr(model.stem, "fusion") else 0),
        # ("Positional embedding", count_params(model.pos_embedding)),
        # ("Linear-attention Transformer layers", count_params(model.layers)),
        ("RR encoder", count_params(model.rr_encoder) if hasattr(model, "rr_encoder") else 0),
        ("Classification head", count_params(model.head)),
        ("Total", count_params(model)),
    ]

    print("\nParameter count")
    print("-" * 80)
    print(f"{'Module':45s} {'Params':>15s} {'Params (M)':>12s}")
    print("-" * 80)

    for name, n in rows:
        n_str, m_str = fmt(n)
        print(f"{name:45s} {n_str:>15s} {m_str:>12s}")

    print("-" * 80)

    # Optional forward test
    x = torch.randn(8, 1, 512)
    rr = torch.randn(8, 4)
    y = model(x, rr)

    if isinstance(y, tuple):
        print("Output shapes:", [t.shape if t is not None else None for t in y])
    else:
        print("Output shape:", y.shape)
    # =====================================================
    # Inference time test
    # =====================================================
    import time

    def measure_inference_time(model, device, batch_size=1, input_len=512,
                               warmup=100, repeats=1000):
        model = model.to(device)
        model.eval()

        x = torch.randn(batch_size, 1, input_len).to(device)
        rr = torch.randn(batch_size, 4).to(device)

        # Warm-up
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(x, rr)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Timing
        start = time.perf_counter()

        with torch.inference_mode():
            for _ in range(repeats):
                _ = model(x, rr)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

        total_time = end - start
        avg_time_per_batch = total_time / repeats
        avg_time_per_beat = avg_time_per_batch / batch_size

        return avg_time_per_batch * 1000, avg_time_per_beat * 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_ms, beat_ms = measure_inference_time(
        model=model,
        device=device,
        batch_size=1,
        input_len=512,
        warmup=100,
        repeats=1000
    )

    print("\nInference time")
    print("-" * 80)
    print(f"Device: {device}")
    print(f"Batch size: 1")
    print(f"Input length: 512")
    print(f"Average inference time per batch: {batch_ms:.4f} ms")
    print(f"Average inference time per beat:  {beat_ms:.4f} ms/beat")
    print("-" * 80)
    try:
        from fvcore.nn import FlopCountAnalysis, flop_count_table

        model.eval()

        # FLOPs are measured with batch size 1 and input length 512
        x = torch.randn(1, 1, 512)
        rr = torch.randn(1, 4)

        # 保持和 model 在同一个 device
        device = next(model.parameters()).device
        x = x.to(device)
        rr = rr.to(device)

        with torch.no_grad():
            flops = FlopCountAnalysis(model, (x, rr))
            total_flops = flops.total()

        print("\nFLOPs")
        print("-" * 80)
        print(f"Total FLOPs: {total_flops:,}")
        print(f"Total FLOPs (M): {total_flops / 1e6:.3f} MFLOPs")
        print(f"Total FLOPs (G): {total_flops / 1e9:.3f} GFLOPs")
        print("-" * 80)

        print("\nFLOPs by module")
        print(flop_count_table(flops, max_depth=3))

        print("\nUnsupported operators")
        print(flops.unsupported_ops())

    except ImportError:
        print("fvcore is not installed. Please run: pip install fvcore")