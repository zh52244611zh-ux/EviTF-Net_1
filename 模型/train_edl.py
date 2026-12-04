# -*- coding: utf-8 -*-
import sys
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import collections
import numpy as np
import math
import warnings
from tqdm import tqdm

import sklearn.exceptions
from sklearn.metrics import accuracy_score, f1_score

from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW
from torch.amp import autocast, GradScaler

from utils import AverageMeter, to_device

# =================================================================
# 1. 模型导入
# =================================================================
from model_edl import DyT_MILA_Net

warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)


# =========================
# 日志辅助：打印 args 到 log
# =========================
def dump_args_to_log(args_obj):
    try:
        d = vars(args_obj).copy()
    except Exception:
        # fallback
        d = {k: getattr(args_obj, k) for k in dir(args_obj) if not k.startswith("_")}
    # 避免极端情况下打印超长结构
    for k in list(d.keys()):
        try:
            if isinstance(d[k], (list, tuple)) and len(d[k]) > 200:
                d[k] = f"<len={len(d[k])}>"
        except Exception:
            pass

    print("\n========== ARGS (final) ==========")
    print(json.dumps(d, ensure_ascii=False, indent=2))
    print("==================================\n")


# ==========================================
# 2. Loss：原版（标量）+ 新增（逐样本）版本
# ==========================================

class LabelSmoothingCrossEntropy(nn.Module):
    """标量版：返回 mean loss"""
    def __init__(self, smoothing=0.1, weight=None, num_classes=5):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        if isinstance(inputs, tuple):
            inputs = inputs[0]
        log_probs = F.log_softmax(inputs, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(inputs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, targets.data.unsqueeze(1), 1.0 - self.smoothing)
        loss = -torch.sum(true_dist * log_probs, dim=-1)
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


class EDLLoss(nn.Module):
    """标量版 EDL：返回 mean loss"""
    def __init__(self, num_classes, annealing_step=10):
        super().__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step

    def kl_divergence(self, alpha, device):
        ones = torch.ones([1, self.num_classes], device=device, dtype=alpha.dtype)
        sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=1, keepdim=True)
            + torch.lgamma(ones).sum(dim=1, keepdim=True)
            - torch.lgamma(ones.sum(dim=1, keepdim=True))
        )
        second_term = (
            (alpha - ones)
            .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
            .sum(dim=1, keepdim=True)
        )
        return first_term + second_term  # [B,1]

    def forward(self, evidence, target, epoch, device):
        alpha = evidence + 1
        target_one_hot = F.one_hot(target, num_classes=self.num_classes).float()

        S = torch.sum(alpha, dim=1, keepdim=True)
        p = alpha / S
        err = (target_one_hot - p) ** 2
        var = p * (1 - p) / (S + 1)
        loss_mse = torch.sum(err + var, dim=1).mean()

        alpha_tilde = target_one_hot + (1 - target_one_hot) * alpha
        kl_alpha = self.kl_divergence(alpha_tilde, device).mean()

        annealing_coeff = min(1.0, epoch / self.annealing_step)
        return loss_mse + annealing_coeff * kl_alpha


class MultiBranchEDLLoss(nn.Module):
    """标量版：主头 + 分支 EDL（你的原逻辑）"""
    def __init__(self, num_classes, weight=None, smoothing=0.1, annealing_step=10):
        super().__init__()
        self.main_loss_fn = LabelSmoothingCrossEntropy(smoothing, weight, num_classes)
        self.edl_fn = EDLLoss(num_classes, annealing_step)

    def forward(self, outputs, target, epoch, device):
        if not isinstance(outputs, tuple):
            return self.main_loss_fn(outputs, target)
        main_out, e_t, e_f, _, _ = outputs
        l_main = self.main_loss_fn(main_out, target)

        l_edl = 0
        if e_t is not None:
            l_edl += self.edl_fn(e_t, target, epoch, device)
        if e_f is not None:
            l_edl += self.edl_fn(e_f, target, epoch, device)
        return l_main + 0.5 * l_edl


# ----------------------------
# 新增：逐样本 loss（用于 uncertainty-aware training）
# ----------------------------

class LabelSmoothingCrossEntropyPerSample(nn.Module):
    """逐样本版：返回 [B]"""
    def __init__(self, smoothing=0.1, weight=None, num_classes=5):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight  # Tensor[K] or None
        self.num_classes = num_classes

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(true_dist * log_probs).sum(dim=-1)  # [B]
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss


class EDLLossPerSample(nn.Module):
    """逐样本 EDL：返回 [B]（建议用 float32 做 digamma/lgamma 更稳）"""
    def __init__(self, num_classes, annealing_step=10):
        super().__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step

    def kl_divergence(self, alpha, device):
        ones = torch.ones([1, self.num_classes], device=device, dtype=alpha.dtype)
        sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=1, keepdim=True)
            + torch.lgamma(ones).sum(dim=1, keepdim=True)
            - torch.lgamma(ones.sum(dim=1, keepdim=True))
        )
        second_term = (
            (alpha - ones)
            .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
            .sum(dim=1, keepdim=True)
        )
        return (first_term + second_term).squeeze(1)  # [B]

    def forward(self, evidence, target, epoch, device):
        evidence = evidence.float()
        target = target.long()

        alpha = evidence + 1.0
        target_one_hot = F.one_hot(target, num_classes=self.num_classes).float()

        S = torch.sum(alpha, dim=1, keepdim=True)
        p = alpha / S
        err = (target_one_hot - p) ** 2
        var = p * (1 - p) / (S + 1.0)
        loss_mse = torch.sum(err + var, dim=1)  # [B]

        alpha_tilde = target_one_hot + (1 - target_one_hot) * alpha
        kl = self.kl_divergence(alpha_tilde, device)  # [B]

        anneal = min(1.0, float(epoch) / float(self.annealing_step))
        return loss_mse + anneal * kl  # [B]


# ==========================================
# 3. Dataset & utils
# ==========================================

class ECGDataset(Dataset):
    def __init__(self, pt_file_path):
        super().__init__()
        # ✅ 显式 weights_only=False：消除 FutureWarning（你的数据pt不是权重）
        data = torch.load(pt_file_path, map_location='cpu', weights_only=False)
        self.samples = data['samples'].float()
        self.rr_feats = data['rr_features'].float() if 'rr_features' in data else torch.zeros(len(self.samples), 4)
        self.labels = data['labels'].long()
        if self.samples.dim() == 2:
            self.samples = self.samples.unsqueeze(1)

    def get_labels(self):
        return self.labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {'images': self.samples[index], 'features': self.rr_feats[index], 'labels': self.labels[index]}


def get_class_weight(labels_dict):
    total = sum(labels_dict.values())
    max_num = max(labels_dict.values())
    mu = 1.0 / (total / max_num)
    return {
        k: min(math.log(mu * total / float(v)), 10.0) if math.log(mu * total / float(v)) > 1.0 else 1.0
        for k, v in labels_dict.items()
    }


# ==========================================
# 4. Trainer
# ==========================================

class trainer(object):
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.log_dir = os.path.join(os.getcwd(), "log", args.save_dir)
        self.model_save_dir = os.path.join(os.getcwd(), "log", args.model_dir)
        for d in [self.log_dir, self.model_save_dir]:
            if not os.path.exists(d):
                os.makedirs(d)

        from configs.dataset_configs import get_dataset_class
        self.dataset_config = get_dataset_class(args.dataset)

        # ✅ AMP
        self.amp_enabled = (self.device.type == 'cuda')
        self.amp_device_type = self.device.type  # 'cuda' or 'cpu'
        self.scaler = GradScaler(enabled=self.amp_enabled)

    def get_model(self):
        return DyT_MILA_Net(
            num_classes=5, d_model=self.args.d_model, nhead=self.args.nhead,
            num_layers=self.args.num_layers, input_len=getattr(self.args, 'input_len', 512),
            use_rr=not self.args.no_rr, use_freq=not self.args.no_freq,
            fusion_type=self.args.fusion, freq_type=self.args.freq_type, use_aux_loss=True,
            branch=self.args.branch, use_hilo=self.args.use_hilo,
            without_mask=self.args.without_mask, without_residual=self.args.without_residual
        )

    def save_single_spectral_mask(self, model, test_set):
        """从训练好的STFTGating提取单个测试心拍的真实Mask并保存单张热力图。

        - 无需额外训练/加载模型：传入train()已经载入最佳权重的model
        - 只绘制一张热力图 + 与其等高的colorbar
        - Mask是模型内部投影特征各通道门控的平均值，不是原始ECG幅度谱
        """
        from model_edl import STFTGating
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        if getattr(self.args, "freq_type", None) != "STFTGating":
            raise ValueError("可视化需要真实训练过的STFTGating模型，而不是MSCfdconv。")
        if getattr(self.args, "without_mask", False):
            raise ValueError("without_mask=True时实际使用全1掩码，无法展示学到的Mask。")
        if getattr(self.args, "no_freq", False) or getattr(self.args, "branch", "both") == "time":
            raise ValueError("当前模型未启用频域分支。")

        gates = [m for m in model.modules() if isinstance(m, STFTGating)]
        if len(gates) != 1:
            raise RuntimeError(f"应包含1个STFTGating模块，实际找到{len(gates)}个。")
        gate = gates[0]

        sample_index = int(getattr(self.args, "mask_sample_index", 0))
        if not 0 <= sample_index < len(test_set):
            raise IndexError(f"测试集索引越界: {sample_index}, size={len(test_set)}")
        item = test_set[sample_index]
        x = item["images"].unsqueeze(0).to(self.device)
        rr = item["features"].unsqueeze(0).to(self.device)

        captures = {}
        def capture_frequency(_m, _inputs, y):
            captures["freq"] = y.detach().to(device="cpu", dtype=torch.float32)
        def capture_time(_m, _inputs, y):
            captures["time"] = y.detach().to(device="cpu", dtype=torch.float32)

        h_freq = gate.freq_gate.register_forward_hook(capture_frequency)
        h_time = gate.time_gate.register_forward_hook(capture_time)
        original_training = model.training
        try:
            model.eval()
            with torch.inference_mode():
                model(x, rr)
        finally:
            h_freq.remove()
            h_time.remove()
            model.train(original_training)

        if "freq" not in captures or "time" not in captures:
            raise RuntimeError("未捕获频谱门控输出；请确认STFTGating参与了前向传播。")
        # [B,C,F,1] × [B,C,1,T] => [B,C,F,T] => [F,T]
        mask = (captures["freq"] * captures["time"])[0].mean(dim=0).numpy()
        if mask.ndim != 2 or mask.size == 0 or not np.isfinite(mask).all():
            raise ValueError(f"生成的Mask无效: shape={mask.shape}")

        sample_rate = float(getattr(self.args, "mask_sample_rate", 360.0))
        if sample_rate <= 0:
            raise ValueError("mask_sample_rate必须大于0")
        time_end = (mask.shape[1] - 1) * gate.hop_length / sample_rate
        freq_end = sample_rate / 2.0
        fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=150)
        fig.patch.set_facecolor("white")
        heatmap = ax.imshow(
            mask, origin="lower", aspect="auto", cmap="viridis",
            interpolation="nearest", vmin=0, vmax=1,
            extent=[0, time_end, 0, freq_end]
        )
        ax.set(title="Learned Spectral Mask", xlabel="Time (s)", ylabel="Frequency (Hz)")

        # 与热力图同一高度的颜色条，而不是默认收缩的colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.5%", pad=0.12)
        colorbar = fig.colorbar(heatmap, cax=cax)
        colorbar.set_label("Mask weight")
        colorbar.set_ticks(np.linspace(0, 1, 6))
        fig.subplots_adjust(left=0.12, right=0.88, bottom=0.14, top=0.88)

        output_dir = os.path.abspath(os.path.join(self.log_dir, "mask_figures"))
        os.makedirs(output_dir, exist_ok=True)
        base = f"{self.args.model_type}_sample{sample_index}_spectral_mask"
        png = os.path.join(output_dir, base + ".png")
        pdf = os.path.join(output_dir, base + ".pdf")
        npy = os.path.join(output_dir, base + ".npy")
        try:
            fig.savefig(png, dpi=300, facecolor="white")
            fig.savefig(pdf, facecolor="white")
        finally:
            plt.close(fig)
        np.save(npy, mask)
        print(f"[SpectralMask] PNG: {png}")
        print(f"[SpectralMask] PDF: {pdf}")
        print(f"[SpectralMask] NPY: {npy}")
        print(f"[SpectralMask] shape={mask.shape}; min={mask.min():.4f}, max={mask.max():.4f}")

    def evaluate(self, model, dataset, phase="Eval"):
        model.eval()
        total_loss, pred_labels, true_labels = [], [], []
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            for b in tqdm(dataset, desc=phase):
                b = to_device(b, self.device)
                with autocast(device_type=self.amp_device_type, enabled=self.amp_enabled):
                    out = model(b['images'], b['features'])
                    logits = out[0] if isinstance(out, tuple) else out
                    loss = criterion(logits, b['labels'])
                total_loss.append(loss.item())
                pred_labels.extend(logits.argmax(1).cpu().numpy())
                true_labels.extend(b['labels'].cpu().numpy())
        return (np.mean(total_loss),
                accuracy_score(true_labels, pred_labels),
                f1_score(true_labels, pred_labels, average='macro'),
                pred_labels, true_labels)

    @staticmethod
    def _uncertainty_weight_from_evidence(e_t, e_f, num_classes, w_min=0.05, w_max=1.0, gamma=1.0):
        """
        用 EDL 总证据得到样本权重：
        evidence_sum = sum(e_t + e_f)
        w = evidence_sum / (evidence_sum + K) = 1 - u
        """
        evidence_sum = torch.sum((e_t + e_f).float(), dim=1)  # [B]
        w = evidence_sum / (evidence_sum + float(num_classes) + 1e-8)  # (0,1)
        w = torch.clamp(w, min=w_min, max=w_max)
        w = w ** float(gamma)
        return w

    def train(self):
        # ✅ 把 args 原样写进 log
        dump_args_to_log(self.args)

        train_set = ECGDataset(os.path.join(self.args.data_path, "train.pt"))
        val_set = ECGDataset(os.path.join(self.args.data_path, "val.pt"))
        test_set = ECGDataset(os.path.join(self.args.data_path, "test.pt"))

        # ✅ 数据规模写入 log
        print("========== DATASET SIZE ==========")
        print(f"train={len(train_set)} | val={len(val_set)} | test={len(test_set)}")
        print("==================================\n")

        cw = get_class_weight(collections.Counter(train_set.get_labels().numpy()))
        class_weights = torch.tensor([cw[i] for i in range(5)], dtype=torch.float32).to(self.device)

        # ✅ 类权重写入 log
        print("========== CLASS WEIGHTS =========")
        print("class_weights:", class_weights.detach().cpu().numpy().tolist())
        print("==================================\n")

        train_loader = DataLoader(train_set, batch_size=self.args.batch_size, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=self.args.batch_size)
        test_loader = DataLoader(test_set, batch_size=self.args.batch_size)

        model = self.get_model().to(self.device)

        # 优化器与调度器
        weight_decay = getattr(self.args, "weight_decay", 1e-2)
        optimizer = AdamW(model.parameters(), lr=self.args.lr, weight_decay=weight_decay)

        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=self.args.epochs, eta_min=1e-6)

        # ==========
        # 原版 criterion（标量）保留：非 EDL 模式直接用
        # ==========
        if self.args.fusion == 'edl':
            base_criterion_scalar = MultiBranchEDLLoss(
                num_classes=5, weight=class_weights, annealing_step=self.args.edl_annealing
            )
        else:
            base_criterion_scalar = LabelSmoothingCrossEntropy(
                smoothing=0.1, weight=class_weights, num_classes=5
            )

        # ==========
        # 不确定性感知训练（逐样本 loss + 权重）
        # ==========
        use_unc_weight = bool(getattr(self.args, "use_unc_weight", True))
        unc_warmup = int(getattr(self.args, "unc_warmup", 5))
        unc_gamma = float(getattr(self.args, "unc_gamma", 1.0))
        unc_w_min = float(getattr(self.args, "unc_w_min", 0.05))
        unc_w_max = float(getattr(self.args, "unc_w_max", 1.0))
        edl_coeff = float(getattr(self.args, "edl_coeff", 0.5))

        main_loss_ps = LabelSmoothingCrossEntropyPerSample(
            smoothing=0.1, weight=class_weights, num_classes=5
        )
        edl_loss_ps = EDLLossPerSample(
            num_classes=5, annealing_step=self.args.edl_annealing
        )

        # ✅ 训练配置写入 log
        print("========== TRAIN CONFIG ==========")
        print(f"device={self.device} amp_enabled={self.amp_enabled} amp_device_type={self.amp_device_type}")
        print(f"fusion={self.args.fusion} freq_type={self.args.freq_type} model_type={self.args.model_type}")
        print(f"use_unc_weight={use_unc_weight} warmup={unc_warmup} gamma={unc_gamma} w_min={unc_w_min} w_max={unc_w_max} edl_coeff={edl_coeff}")
        print("==================================\n")

        writer = SummaryWriter(log_dir=os.path.join(self.log_dir, "tensorboard"))
        best_f1 = 0.0
        best_epoch = -1
        patience_counter = 0
        patience_limit = self.args.patience

        for epoch in range(1, self.args.epochs + 1):
            model.train()
            loss_meter = AverageMeter()
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

            last_w_mean = None
            last_s_t = None
            last_s_f = None

            for b in pbar:
                b = to_device(b, self.device)
                optimizer.zero_grad()

                # forward 用 autocast（cuda开启，cpu关闭）
                with autocast(device_type=self.amp_device_type, enabled=self.amp_enabled):
                    outputs = model(b['images'], b['features'])

                # --------------------------
                # 非 EDL：走原逻辑（标量）
                # --------------------------
                if self.args.fusion != 'edl' or (not isinstance(outputs, tuple)):
                    logits = outputs[0] if isinstance(outputs, tuple) else outputs
                    with autocast(device_type=self.amp_device_type, enabled=self.amp_enabled):
                        loss = base_criterion_scalar(logits, b['labels'])

                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()

                    loss_meter.update(loss.item(), b['images'].size(0))
                    pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                    continue

                # --------------------------
                # EDL：不确定性感知加权训练
                # outputs: (logits, e_t, e_f, s_t, s_f)
                # --------------------------
                logits, e_t, e_f = outputs[0], outputs[1], outputs[2]
                s_t = outputs[3] if len(outputs) > 3 else None
                s_f = outputs[4] if len(outputs) > 4 else None

                # 数值稳定：EDL（lgamma/digamma）禁用 autocast
                with autocast(device_type=self.amp_device_type, enabled=False):
                    logits32 = logits.float()
                    labels = b['labels'].long()

                    l_main_vec = main_loss_ps(logits32, labels)  # [B]

                    if (e_t is not None) and (e_f is not None):
                        l_edl_vec = edl_loss_ps(e_t, labels, epoch, self.device) + edl_loss_ps(e_f, labels, epoch, self.device)  # [B]
                    else:
                        l_edl_vec = torch.zeros_like(l_main_vec)

                    base_loss_vec = l_main_vec + edl_coeff * l_edl_vec  # [B]

                    # 不确定性权重（epoch > warmup 才启用）
                    if use_unc_weight and (e_t is not None) and (e_f is not None) and (epoch > unc_warmup):
                        w = self._uncertainty_weight_from_evidence(
                            e_t, e_f, num_classes=5,
                            w_min=unc_w_min, w_max=unc_w_max, gamma=unc_gamma
                        ).detach()
                    else:
                        w = torch.ones_like(base_loss_vec)

                    loss = (base_loss_vec * w).mean()

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                self.scaler.step(optimizer)
                self.scaler.update()

                loss_meter.update(loss.item(), b['images'].size(0))

                # 记录监控项：w_mean / evidence（用于写log）
                last_w_mean = w.mean().item() if isinstance(w, torch.Tensor) else None
                last_s_t = s_t.mean().item() if s_t is not None else None
                last_s_f = s_f.mean().item() if s_f is not None else None

                pbar.set_postfix({'loss': f"{loss.item():.4f}", 'w_mean': f"{last_w_mean:.3f}"})

            # ===== Val =====
            val_loss, val_acc, val_f1, _, _ = self.evaluate(model, val_loader, "Val")
            scheduler.step()
            lr_now = optimizer.param_groups[0]['lr']

            # TensorBoard：记录证据/权重信息（如果有）
            if (last_s_t is not None) and (last_s_f is not None):
                writer.add_scalar('Evidence/S_Time', last_s_t, epoch)
                writer.add_scalar('Evidence/S_Freq', last_s_f, epoch)
            if last_w_mean is not None:
                writer.add_scalar('UncWeight/w_mean', last_w_mean, epoch)

            # ✅ epoch 摘要写入 log（你最关心的内容）
            print(f"[EpochSummary] epoch={epoch} "
                  f"train_loss={loss_meter.avg:.4f} "
                  f"val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f} "
                  f"lr={lr_now:.2e} "
                  f"w_mean={None if last_w_mean is None else round(last_w_mean, 4)} "
                  f"S_t={None if last_s_t is None else round(last_s_t, 3)} "
                  f"S_f={None if last_s_f is None else round(last_s_f, 3)} "
                  f"best_f1={best_f1:.4f} best_epoch={best_epoch}")

            # 兼容你之前的打印格式
            print(f"Epoch {epoch}: Val Loss {val_loss:.4f} | Val F1 {val_f1:.4f} | LR {lr_now:.2e}")

            # Early stopping + save best
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                torch.save(model.state_dict(), os.path.join(self.model_save_dir, f"{self.args.model_type}_best.pt"))
                patience_counter = 0
                print(f"[BestUpdate] epoch={epoch} new_best_val_f1={best_f1:.4f} saved={self.args.model_type}_best.pt")
            else:
                patience_counter += 1
                print(f"[Patience] {patience_counter}/{patience_limit}")
                if patience_counter >= patience_limit:
                    print(f"Early stopping at epoch {epoch}")
                    break

        print(f"\n[BestCheckpoint] best_epoch={best_epoch} best_val_f1={best_f1:.4f}\n")

        # ===== Test =====
        model.load_state_dict(
            torch.load(os.path.join(self.model_save_dir, f"{self.args.model_type}_best.pt"),
                       map_location=self.device)
        )
        _, t_acc, t_f1, _, _ = self.evaluate(model, test_loader, "Test")
        print(f"Final Test Result: Acc {t_acc:.4f} | F1 {t_f1:.4f}")
        try:
            if getattr(self.args, "plot_mask", False):
                self.save_single_spectral_mask(model, test_set)
        finally:
            writer.close()
