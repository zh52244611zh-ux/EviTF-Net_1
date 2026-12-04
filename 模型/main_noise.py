# main_noise.py
# -*- coding: utf-8 -*-
import os
import sys
import argparse
import warnings
import random
import numpy as np
import torch
import sklearn.exceptions
from sympy import false

from train_noise import trainer

warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🔒 Random Seed set to: {seed}")

class Logger(object):
    def __init__(self, filename="default.log", stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

parser = argparse.ArgumentParser(description="ECG Training Launcher (EDL + NoiseTrain)")

# --- 1. 路径设置 ---
parser.add_argument("--data_path", type=str, default=r"ecg datasets/mit_raw", help="数据文件夹路径")
parser.add_argument("--save_dir", type=str, default="mit_edl", help="日志保存目录")
parser.add_argument("--model_dir", type=str, default="mit_model_edl", help="模型权重保存目录")
parser.add_argument("--nstdb_path", type=str, default=None, help="MIT-BIH NSTDB 噪声库路径（mixed/single 训练必填）")
parser.add_argument("--run_name", type=str, default="ds", help="手动实验名，用于区分模型/日志文件名（不改变目录结构）")


# --- 2. 训练超参数 ---
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight_decay", type=float, default=0.02)
parser.add_argument("--seed_id", type=int, default=42)

# --- 3. 模型 ---
parser.add_argument("--model_type", type=str, default="DyT_MILA_EDL_NoiseTrain_qv mask")
parser.add_argument("--d_model", type=int, default=128)
parser.add_argument("--num_layers", type=int, default=2)
parser.add_argument("--nhead", type=int, default=8)
parser.add_argument("--input_len", type=int, default=250)

# --- 4. 核心策略 ---
parser.add_argument("--fusion", type=str, default="edl",
                    choices=["edl", "concat", "sum"])
parser.add_argument("--freq_type", type=str, default="AdaptiveMultiScaleLCMW",
                    choices=["fdconv", "gabor", "stft", "fft", "cmw", "mamba", "MSCfdconv", "cnn_swt", "AdaptiveMultiScaleLCMW", "STFTGating"])
parser.add_argument("--edl_annealing", type=int, default=20)

parser.add_argument("--no_rr", action="store_true", default=True, help="是否禁用 RR 分支")
parser.add_argument("--branch", choices=["both", "time", "freq"], default="both")
parser.add_argument("--use_hilo", action="store_true")
parser.add_argument("--without_mask", action="store_true", default=false)
parser.add_argument("--without_residual", action="store_true", default=True)
parser.add_argument("--no_freq", action="store_true", default=False, help="是否禁用 频域分支")
parser.add_argument("--norm", type=str, default="dynamic", choices=["dynamic", "layernorm"])
parser.add_argument("--use_aux_loss", action="store_true", default=True)

parser.add_argument("--patience", type=int, default=15)
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--dataset", default="mit", type=str)

# --- 5. Uncertainty-aware training 参数（沿用你原来定义） ---
group = parser.add_mutually_exclusive_group()
group.add_argument("--use_unc_weight", dest="use_unc_weight", action="store_true")
group.add_argument("--no_unc_weight", dest="use_unc_weight", action="store_false")
parser.set_defaults(use_unc_weight=True)

parser.add_argument("--unc_warmup", type=int, default=5)
parser.add_argument("--unc_gamma", type=float, default=1.0)
parser.add_argument("--unc_w_min", type=float, default=0.05)
parser.add_argument("--unc_w_max", type=float, default=1.0)
parser.add_argument("--edl_coeff", type=float, default=0.5)

# --- 6. ★训练噪声增强参数（新增）---
parser.add_argument("--noise_train_mode", type=str, default="none",
                    choices=["none", "mixed", "single"],
                    help="训练阶段噪声模式：none=clean-train，mixed=混噪训练，single=单噪训练")
parser.add_argument("--noise_prob", type=float, default=1.0, help="每个样本加噪概率（论文式建议=1.0）")
parser.add_argument("--snr_train_min", type=float, default=0.0, help="训练噪声 SNR 下限")
parser.add_argument("--snr_train_max", type=float, default=15.0, help="训练噪声 SNR 上限")
parser.add_argument("--noise_train_type", type=str, default="BW", choices=["BW", "EM", "MA"],
                    help="single 模式下训练噪声类型")

args = parser.parse_args()

if __name__ == "__main__":
    set_seed(args.seed_id)

    args.run_name += f"__{args.branch}_{args.fusion}_hilo{int(args.use_hilo)}_mask{int(not args.without_mask)}_res{int(not args.without_residual)}_seed{args.seed_id}"
    T = trainer(args)
    os.makedirs(T.log_dir, exist_ok=True)

    run_tag = str(args.run_name).strip()
    suffix = f"__{run_tag}" if run_tag else ""
    log_file = os.path.join(T.log_dir, f"{args.model_type}{suffix}.log")
    sys.stdout = Logger(log_file, sys.stdout)

    print("-" * 60)
    print("🚀 训练启动 | DyT-MILA (EDL + NoiseTrain)")
    print(f"🧪 Fusion={args.fusion} | Freq={args.freq_type} | noise_train={args.noise_train_mode}")
    print(f"🔢 len={args.input_len} bs={args.batch_size} lr={args.lr} wd={args.weight_decay}")
    print(f"🧷 UncWeight={args.use_unc_weight} warmup={args.unc_warmup} gamma={args.unc_gamma}")
    print("-" * 60)

    T.train()
