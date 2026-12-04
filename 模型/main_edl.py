# -*- coding: utf-8 -*-
import os
import sys
import argparse
import warnings
import random
import numpy as np
import torch
import sklearn.exceptions

from train_edl import trainer

warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🔒 Random Seed set to: {seed}")


class Logger(object):
    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


parser = argparse.ArgumentParser(
    description='ECG Training Launcher (时域+频域+EDL直接融合+轻量Transformer后处理)'
)

# 1. 路径设置
parser.add_argument('--data_path', type=str, default=r'ecg datasets/mit_raw', help='数据文件夹路径')
parser.add_argument('--save_dir', type=str, default='mit_qgl_edl', help='日志保存目录')
parser.add_argument('--model_dir', type=str, default='mit_qgl_edl_ckpt', help='模型权重保存目录')

# 2. 训练超参数
parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
parser.add_argument('--batch_size', type=int, default=216, help='批大小')
parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
parser.add_argument('--weight_decay', type=float, default=1e-2, help='权重衰减')
parser.add_argument('--seed_id', type=int, default=42, help='随机种子')
parser.add_argument('--patience', type=int, default=12, help='早停轮数')

# 3. 模型结构参数
parser.add_argument('--model_type', type=str, default='DyT_MILA_QGL_yuan_tu3', help='实验名称/模型标识')
parser.add_argument('--d_model', type=int, default=128, help='特征维度')
parser.add_argument('--num_layers', type=int, default=1, help='轻量Transformer层数，建议1或2')
parser.add_argument('--nhead', type=int, default=4, help='注意力头数，建议4')
parser.add_argument('--input_len', type=int, default=512, help='输入信号长度')
parser.add_argument('--dropout', type=float, default=0.1, help='Transformer dropout')

# 4. 核心策略控制
parser.add_argument('--fusion', type=str, default='edl', choices=['edl', 'concat', 'sum'], help='融合策略')
parser.add_argument('--freq_type', type=str, default='STFTGating',
                    choices=['MSCfdconv', 'fdconv', 'cnn_swt', 'STFTGating'],
                    help='频域分支主模块，最终版建议 MSCfdconv')
parser.add_argument('--edl_annealing', type=int, default=20, help='EDL KL退火步数')
parser.add_argument('--no_rr', action='store_true', default=True, help='是否禁用RR分支，最终版建议禁用')
parser.add_argument('--branch', choices=['both', 'time', 'freq'], default='both')
parser.add_argument('--use_hilo', action='store_true', default=True)
parser.add_argument('--without_mask', action='store_true')
parser.add_argument('--without_residual', action='store_true')
parser.add_argument('--no_freq', action='store_true', default=False, help='是否禁用频域分支')
parser.add_argument('--norm', type=str, default='dynamic', choices=['dynamic', 'layernorm'])
parser.add_argument('--use_aux_loss', action='store_true', default=True, help='开启分支EDL辅助损失')

# 5. 轻量辅助损失控制
parser.add_argument('--feat_consistency', action='store_true', default=False,
                    help='是否启用轻量特征一致性损失')
parser.add_argument('--lambda_edl', type=float, default=0.5, help='分支EDL辅助损失权重')
parser.add_argument('--lambda_feat', type=float, default=0.05, help='特征一致性损失权重')

# 6. 环境配置
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--dataset', default='mit', type=str)
# Only one single learned mask heatmap after training.
parser.add_argument('--plot_mask', action='store_true', default=True,
                    help='训练完成后从最佳模型提取并保存一张频谱Mask热力图')
parser.add_argument('--mask_sample_index', type=int, default=0,
                    help='选择test.pt中的心拍样本索引')
parser.add_argument('--mask_sample_rate', type=float, default=360.0,
                    help='数据预处理后的实际采样率Hz')


args = parser.parse_args()


if __name__ == "__main__":
    set_seed(args.seed_id)
    args.model_type += f'__{args.freq_type}_{args.branch}_{args.fusion}_hilo{int(args.use_hilo)}_mask{int(not args.without_mask)}_res{int(not args.without_residual)}_seed{args.seed_id}'
    if args.plot_mask and (
        args.freq_type != "STFTGating"
        or args.branch == "time"
        or args.no_freq
        or args.without_mask
    ):
        raise ValueError(
            "绘制真实频谱Mask必须启用STFTGating频域分支，并且不能设置without_mask。"
        )
    T = trainer(args)

    if not os.path.exists(T.log_dir):
        os.makedirs(T.log_dir)

    log_file = os.path.join(T.log_dir, f"{args.model_type}.log")
    sys.stdout = Logger(log_file, sys.stdout)

    print("-" * 72)
    print("🚀 训练启动 | 架构: 时域+频域+EDL直接融合+QGL-Transformer")
    print(f"🧪 Fusion=[{args.fusion.upper()}] | Freq=[{args.freq_type}] | no_rr=[{args.no_rr}]")
    print(f"📈 d_model=[{args.d_model}] | layers=[{args.num_layers}] | nhead=[{args.nhead}]")
    print(f"🔢 input_len=[{args.input_len}] | batch=[{args.batch_size}] | lr=[{args.lr}]")
    print("-" * 72)

    try:
        T.train()
    except KeyboardInterrupt:
        print("\n⏹️ 训练被用户手动中断")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
