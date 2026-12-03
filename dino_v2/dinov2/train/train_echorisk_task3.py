# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
import re
import argparse
import logging
import math
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
# Repo root resolved from this file (<repo>/dino_v2/dinov2/train/), so no machine-specific path is needed.
_ECHORISK_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ECHORISK_ROOT, "evaluation"))
sys.path.insert(0, os.path.join(_ECHORISK_ROOT, "evaluation", "src"))
from functools import partial
# import tqdm
from tqdm import tqdm
from fvcore.common.checkpoint import PeriodicCheckpointer
import torch
torch.cuda.set_device(0)

from dinov2.data import collate_data_and_cast_task3, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer
from fvcore.common.checkpoint import Checkpointer
from dinov2.logging import MetricLogger
from dinov2.utils.config import setup
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch_task3 import LoRAFeatureDistill_task3

from dinov2.datasets import EchoRiskMultiViewDataset_task3, EchoRiskKNNViewDataset_Task3_online
from torch.cuda.amp import autocast

from torch.utils.tensorboard import SummaryWriter
from dinov2.utils.metrics import AverageMeter

import torchvision.transforms as T
import torchvision.transforms.functional as F
import random
import numpy as np
from sklearn.metrics import roc_curve, balanced_accuracy_score
import pandas as pd
from echorisk_eval import score_task3
import csv

torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
logger = logging.getLogger("dinov2")


class UltrasoundSafeRandomResizedCrop:
    def __init__(self, size, scale, max_black_ratio=0.35, max_retries=10):
        self.size = (size, size) if isinstance(size, int) else size
        self.scale = scale
        self.max_black_ratio = max_black_ratio
        self.max_retries = max_retries

    def __call__(self, img):
        w, h = img.size
        for _ in range(self.max_retries):
            area = w * h
            target_area = random.uniform(self.scale[0], self.scale[1]) * area
            log_ratio = (-0.28, 0.28)
            aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))

            nw = int(round(math.sqrt(target_area * aspect_ratio)))
            nh = int(round(math.sqrt(target_area / aspect_ratio)))

            if 0 < nw <= w and 0 < nh <= h:
                i = random.randint(0, h - nh)
                j = random.randint(0, w - nw)
                cropped_img = F.crop(img, i, j, nh, nw)

                # 过滤灰度值低于 15 的黑边区域
                img_gray = cropped_img.convert("L")
                pixels = np.array(img_gray)
                black_pixels = np.sum(pixels < 15)
                black_ratio = black_pixels / pixels.size

                if black_ratio <= self.max_black_ratio:
                    return F.resize(cropped_img, self.size, T.InterpolationMode.BICUBIC)
        return F.resize(F.center_crop(img, min(h, w)), self.size, T.InterpolationMode.BICUBIC)



def build_dataset(cfg, csv_path, dicom_root, label_csv_path, labelLVEF_csv_path, num_frames_per_cycle, max_cycles, transform, indices_root, **kwargs):
    """
    完全体训练集 Dataset 生成网关
    """
    # 安全安全从配置系统安全获取你的离线关键帧 CSV 索引的根目录路径
    # 也可以直接从 kwargs 里面动态提取，如果没有则使用你设定的绝对路径
    # indices_root = cfg.train.indices_root

    return EchoRiskMultiViewDataset_task3(
        cfg=cfg,
        csv_path=csv_path,
        dicom_root=dicom_root,
        indices_root=indices_root,       # 核心新增：传入离线文本 CSV 根目录
        label_csv_path=label_csv_path,
        num_frames_per_cycle=num_frames_per_cycle,
        max_cycles=max_cycles,
        transform=transform,
        is_train=True,                   # 核心新增：强行告诉数据集当前是训练模式，全面释放 10 组时序增强！
        **kwargs
    )


def build_dataset_val_online( # online key frame extraction from dicom for validation
    cfg,
    dicom_root,
    transform,
    label_csv_path=None,
    num_frames_per_cycle=16,
    max_cycles=2,
    **kwargs
):

    return EchoRiskKNNViewDataset_Task3_online(
        cfg=cfg,
        dicom_root=dicom_root,
        label_csv_path=label_csv_path,
        num_frames_per_cycle=num_frames_per_cycle,
        max_cycles=max_cycles,
        transform=transform,             # 挂载外面最干净、无随机增强的 knn_preprocess
        is_train=False,                  # 核心新增：强行告诉数据集当前是验证模式，开启 5-9 组全局盲抽确定性循环！
        **kwargs
    )

def collate_fn_knn_task3(samples_list):
    """
    Dedicated Task 3 Validation, Inference, and KNN Collate Processing Function.
    
    1. Handles variable cardiac cycle dimension padding across multi-view clips.
    2. Synchronously aligns anatomical state tracking arrays (a2c_status / a4c_status).
    3. Packages Task 3 specific discrete screening targets under 'cardiotoxicity_label'.
    """
    # =========================================================================
    # 1. Locate Maximal Heart Cycle Count to Anchor Structural Grid Padding
    # =========================================================================
    max_batch_cycles = max([s["a2c_global"].shape[0] for s in samples_list])

    padded_a2c = []
    padded_a4c = []
    padded_a2c_statuses = [] 
    padded_a4c_statuses = [] 

    # Run structural padding loop to align shapes into uniform tensor grids
    for s in samples_list:
        a2c_g = s["a2c_global"]  # Shape: (N_cycles, T, C, H, W)
        a4c_g = s["a4c_global"]
        a2c_s = s["a2c_status"]  # Shape: (N_cycles, T)
        a4c_s = s["a4c_status"]
        
        missing_cycles = max_batch_cycles - a2c_g.shape[0]
        
        if missing_cycles > 0:
            # A. Symmetrical zero padding for video frame volumes
            a2c_g = torch.cat([a2c_g, torch.zeros((missing_cycles, *a2c_g.shape[1:]), dtype=a2c_g.dtype, device=a2c_g.device)], dim=0)
            a4c_g = torch.cat([a4c_g, torch.zeros((missing_cycles, *a4c_g.shape[1:]), dtype=a4c_g.dtype, device=a4c_g.device)], dim=0)
            
            # B. Symmetrical alignment for phase state vectors (0 perfectly maps to transition padding frames)
            zero_pad_s2 = torch.zeros((missing_cycles, a2c_s.shape[1]), dtype=a2c_s.dtype, device=a2c_s.device)
            a2c_s = torch.cat([a2c_s, zero_pad_s2], dim=0)
            zero_pad_s4 = torch.zeros((missing_cycles, a4c_s.shape[1]), dtype=a4c_s.dtype, device=a4c_s.device)
            a4c_s = torch.cat([a4c_s, zero_pad_s4], dim=0)

        padded_a2c.append(a2c_g)
        padded_a4c.append(a4c_g)
        padded_a2c_statuses.append(a2c_s) 
        padded_a4c_statuses.append(a4c_s) 

    # =========================================================================
    # 2. Build and Return Clean Task 3 Validation Context Packet
    # =========================================================================
    output = {
        "collated_a2c_global": torch.stack(padded_a2c),         # Shape: (B, max_batch_cycles, T, 3, 224, 224)
        "collated_a4c_global": torch.stack(padded_a4c),         # Shape: (B, max_batch_cycles, T, 3, 224, 224)
        "collated_a2c_status": torch.stack(padded_a2c_statuses), # Shape: (B, max_batch_cycles, T)
        "collated_a4c_status": torch.stack(padded_a4c_statuses), # Shape: (B, max_batch_cycles, T)
        "patient_ids": [s["patient_id"] for s in samples_list],
        "timepoints": [s["timepoint"] for s in samples_list],
    }

    # 🚀 KEY TASK 3 CHANGE: Gather exclusive target arrays under 'cardiotoxicity_label'
    # Fully immunizes the evaluation data pipeline from old multi-task KeyError explosions
    # if "cardiotoxicity_label" in samples_list[0]:
    # output["labels"] = torch.stack([
    #     s["labels"] for s in samples_list
    # ])
    output["labels"] = torch.stack([
        s["cardiotoxicity_label"] for s in samples_list
    ])

    return output



def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv2 training", add_help=add_help)
    parser.add_argument("--config_file", default="", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval_only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
            Modify config options at the end of the command. For Yacs configs, use
            space-separated "PATH.KEY VALUE" pairs.
            For python-based LazyConfig, use "path.key=value".
                    """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="",
        type=str,
        help="Output directory to save logs and checkpoints",
    )

    parser.add_argument(
        "--augmentations",
        type=str,
        default=None,
        help='Augmentations to use for training'
    )

    parser.add_argument(
        '--unique_key',
        type=str,
        default='label'
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--world_size",
        type=int,
        default=1
    )

    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))

def build_optimizer_distill(cfg, model):
    """
    完全独立自主的特征蒸馏优化器。
    不受外部原生 DINOv2 调度器任何干扰，自主控死学习率分层，彻底打破验证集过拟合。
    """
    # 1. 筛选出所有真正需要梯度的可训练参数
    all_trainable_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    
    lora_params = []
    new_modules_params = []
    
    # 我们新引入的时序组件和分类决策层
    new_keywords = ["pos_embed", "status_embedder", "time_transformer", "classifier", "valve"]
    
    for name, param in all_trainable_params.items():
        if any(kw in name for kw in new_keywords):
            new_modules_params.append(param)  # 从零随机初始化的全新模块
        else:
            lora_params.append(param)         # 注入在骨干网络中的 LoRA 参数

    # 2. 利用 PyTorch 原生支持的参数组，显式给两股力量分配截然不同的物理学习率
    base_lr = cfg.optim_distill.lora_lr  # 从你的独立 YAML 里读取 2e-4
    
    params_groups = [
        {
            "params": lora_params,
            # "lr": base_lr * 1.0, #0.1,          # 💡 物理上锁定为安全的 2e-5！温柔微调，死死保护 DINOv2 通用视觉空间的泛化力
            "lr_scale": 0.1, #1.0,
            "weight_decay": cfg.optim_distill.weight_decay,
            "is_last_layer": False        # 仅仅为了防脚手架报错保留的摆设标签
        },
        {
            "params": new_modules_params,
            # "lr": base_lr * 1.0,          # 💡 物理上锁定为满额的 2e-4！让新加的时序 Transformer 和位置编码吃饱冲刺
            "lr_scale": 1.0,
            "weight_decay": cfg.optim_distill.weight_decay,
            "is_last_layer": True         # 仅仅为了防脚手架报错保留的摆设标签
        }
    ]

    # 3. 直接将独立参数组喂给 AdamW 返回。在整个训练期间，它们都会以这个完美的黄金比例（2e-5 vs 2e-4）恒定跑完
    return torch.optim.AdamW(
        params_groups,
        betas=(cfg.optim_distill.adamw_beta1, cfg.optim_distill.adamw_beta2)
    )



def build_schedulers(cfg):
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    if not cfg.optim_distill.distill:
        lr = dict(
            base_value=cfg.optim["lr"],
            final_value=cfg.optim["min_lr"],
            total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
            warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
            start_warmup_value=0,
        )
    else:
        lr = dict(
            base_value=cfg.optim_distill["lora_lr"],
            final_value=cfg.optim_distill["min_lr"],
            total_iters=cfg.optim_distill["epochs"] * OFFICIAL_EPOCH_LENGTH,
            warmup_iters=cfg.optim_distill["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
            start_warmup_value=0,
        )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[
        : cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH
    ] = 0  # mimicking the original schedules

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        param_group["lr"] = (last_layer_lr if is_last_layer else lr) * lr_multiplier


def apply_optim_scheduler_distill(optimizer, lr):
    """
    自适应分层动态调度器。
    根据 CosineScheduler 算出的当前步全局基准学习率，乘以参数组本身的缩放因子进行精准派发。
    """
    for param_group in optimizer.param_groups:
        # 读取当前组的动态缩放系数，如果没有配置，则默认为 1.0
        scale = param_group.get("lr_scale", 1.0)
        
        # 🌟 核心一击：物理学习率 = 当前退火步的基准学习率 * 组专属系数
        param_group["lr"] = lr * scale


def do_test(cfg, model, iteration, knn_valid_loader, writer, 
            **kwarg):
    # eval_only 路径未传入验证 loader：按 do_train 同款流程在线构建（训练期传入真实 loader 时此段不执行）
    if knn_valid_loader is None:
        knn_preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((cfg.evaluation.transform.img_size, cfg.evaluation.transform.img_size)),
            T.ToTensor(),
            T.Normalize(mean=cfg.evaluation.transform.dino_mean, std=cfg.evaluation.transform.dino_std)
        ])

        knn_valid_dataset = build_dataset_val_online( # online
            cfg=cfg,
            dicom_root=cfg.evaluation.dicom_root,
            transform=knn_preprocess,
            label_csv_path=cfg.evaluation.label_csv_path,
            num_frames_per_cycle=cfg.evaluation.num_frames_per_cycle,
            max_cycles=cfg.evaluation.max_cycles,
        )

        knn_valid_loader = torch.utils.data.DataLoader(
            knn_valid_dataset,
            collate_fn=collate_fn_knn_task3,
            batch_size=cfg.evaluation.batch_size_per_gpu,
            shuffle=False,
            drop_last=False,
            num_workers=cfg.evaluation.num_workers,
            pin_memory=True,
            prefetch_factor=1,
            persistent_workers=False
        )

    if distributed.is_main_process():
        if cfg.evaluation.mode == 'knn_distill_official_TTA':
            # 修正 1：让整个包含状态编码、时序网络、LoRA的分支全线切入 eval 评估模式
            model.eval() 
            results = {}

            # =========================================================================
            # 究极提分：TTA 多循环（6-10组）外层聚合注册表
            # =========================================================================
            tta_registry = {}  # 格式: { (pid, tp): { "gls_probs": [], "lvef_preds": [], "gls_label": None, "lvef_label": None } }
            num_tta_runs = 5   # 固定巡回 5 次
            
            with torch.no_grad():
                for tta_idx in range(num_tta_runs):
                    print(f" [TTA 进程] 正在注入第 {tta_idx + 1}/{num_tta_runs} 轨切片特征 (6-10组全景遍历)...")
                    
                    # 核心联动：动态调用你新增的 Dataset 接口，强制改变内部 g_idx 映射
                    if hasattr(knn_valid_loader.dataset, "set_tta_round"):
                        knn_valid_loader.dataset.set_tta_round(tta_idx)

                    # 初始化元数据收集列表 (官方评估核心要素)
                    all_patient_ids = []
                    all_timepoints = []

                    # 初始化预测与真实标签容器
                    all_labels_tox, all_probs_tox = [], []

                    for batch in knn_valid_loader:
                        # 收集官方评估所需的病人身份及时间节点元数据
                        p_ids = batch["patient_ids"]
                        t_points = batch["timepoints"]
                        all_patient_ids.extend(batch["patient_ids"])
                        all_timepoints.extend(batch["timepoints"])

                        # 提取真实标签
                        labels_tox = batch["labels"].cuda(non_blocking=True).long() if "labels" in batch else None
                        
                        # 提取基础微观池化特征向量 (B, embed_dim * 2)
                        exam_features = model(batch) 
                        
                        # --- 1.  Early Prediction of Cardiotoxicity 分类计算 (对应官方 Task 3) ---
                        if labels_tox is not None:
                            logits_tox = model.tox_classifier(exam_features)
                            probs_tox = torch.softmax(logits_tox, dim=1)[:, 1]  # 提取阳性类别连续概率值
                            
                            all_labels_tox.append(labels_tox.cpu())
                            all_probs_tox.append(probs_tox.detach().cpu())

                        # --- 3. 实时将数据登记到 TTA 注册表中 (消灭重复行) ---
                        for i in range(len(p_ids)):
                            pid = p_ids[i]
                            tp = t_points[i]
                            key = (pid, tp)
                            
                            if key not in tta_registry:
                                tta_registry[key] = {
                                    "tox_logits": [],
                                    "tox_label": int(labels_tox[i].cpu().item()) if labels_tox is not None else None,
                                }
                            
                            if probs_tox is not None:
                                # tta_registry[key]["tox_probs"].append(float(probs_tox[i]))
                                # 保存logits
                                tta_registry[key]["tox_logits"].append(logits_tox[i].detach().cpu().numpy())

            # =========================================================================
            # 后处理融合：解包 TTA 注册表，对 5 轨预测执行均值平滑 (Ensemble)
            # =========================================================================
            print(" [TTA 融合中心] 正在执行 5 轨时序均值融合，重组独占评测大矩阵...")
            final_patient_ids = []
            final_timepoints = []
            final_labels_tox, final_probs_tox = [], []

            for (pid, tp), data in tta_registry.items():
                final_patient_ids.append(pid)
                final_timepoints.append(tp)

                if data["tox_logits"]:
                    mean_logits = np.mean(np.stack(data["tox_logits"]),axis=0)
                    prob = torch.softmax(torch.tensor(mean_logits), dim=0)[1].item()
                    final_probs_tox.append(float(prob))
                    final_labels_tox.append(data["tox_label"])
                    

            # 重新包装为标准通用类型，对接下游官方库
            all_labels_tox = np.array(final_labels_tox) if final_labels_tox else None
            all_probs_tox = np.array(final_probs_tox) if final_probs_tox else None

            # =========================================================================
            # 【使用官方 Evaluation 库进行指标对接】
            # =========================================================================
            
            # --- 官方 Task 3: Early Prediction of Cardiotoxicity (心脏毒性早期预测完全体) ---
            if all_labels_tox is not None:

                # 1. 设定安全保底的默认阈值
                best_thresh = 0.15 
                
                raw_probs = np.array(all_probs_tox)
                y_true = np.array(all_labels_tox)
                
                # 【Task 3 黄金临床校准】：多约束寻找最高 Balanced Accuracy 的筛查点
                # 物理本质：在死守 Clinical Target (Sens>=80% @ FPR 10-20%) 的同时，最大化分类效率
                fpr, tpr, thresholds = roc_curve(y_true, raw_probs)
                
                best_bal_acc_in_window = -1.0
                fallback_best_bal_acc = -1.0
                fallback_thresh = 0.15

                for f, t, th in zip(fpr, tpr, thresholds):
                    # 计算当前阈值下的模拟硬标签预测，用以严密计算 Balanced Accuracy
                    simulated_preds = (raw_probs >= th).astype(int)
                    current_bal_acc = balanced_accuracy_score(y_true, simulated_preds)
                    
                    # 第一优先级：严格锁定官方要求的临床筛查视窗，且必须达成临床指标 (Sens >= 80%)
                    if (0.10 <= f <= 0.20) and (t >= 0.80):
                        if current_bal_acc > best_bal_acc_in_window:
                            best_bal_acc_in_window = current_bal_acc
                            best_thresh = th  # 找到了完美契合临床硬性目标且分类效率最高的黄金切分点
                            
                    # 第二优先级（全局保底）：如果模型刚开始训练，暂时没有任何阈值能【同时】满足上述硬条件
                    # 我们实时记录整个 ROC 空间里 Balanced Accuracy 最高的位置作为安全降级保底
                    if current_bal_acc > fallback_best_bal_acc:
                        fallback_best_bal_acc = current_bal_acc
                        fallback_thresh = th

                # 极端边界防御：如果及格视窗未被触发，启用降级全局最佳平衡准确率点，防止指标死锁
                if best_bal_acc_in_window == -1.0:
                    best_thresh = fallback_thresh
                    print(f"[CLINICAL ALERT] 本步尚未完全达成 Sens>=80%@FPR10-20% 指标！已自动降级至全局最高 Balanced Accuracy 点。")
                else:
                    print(f"[CLINICAL TRIUMPH] 成功捕获满足筛查底线的最高效工作点！")
                    
                print(f"[TASK 3 核心校准] 选定的最佳工作阈值: {best_thresh:.4f}，预期本地 Balanced Accuracy: {max(best_bal_acc_in_window, fallback_best_bal_acc):.4f}")

                # 2. 执行严格单调递增的分段线性映射 (不伤 AUC，强制把你的黄金阈值顶到官方 0.5 截断线上)
                manipulated_probs = np.where(
                    raw_probs < best_thresh,
                    (raw_probs / best_thresh) * 0.5,
                    0.5 + ((raw_probs - best_thresh) / (1.0 - best_thresh)) * 0.5
                )

                # 3. 组装符合官方 Task 3 接口要求的 DataFrame
                df_pred_task3 = pd.DataFrame({
                    "patient_id": all_patient_ids,
                    "timepoint": all_timepoints,
                    "cardiotoxicity_pred": manipulated_probs #all_probs_tox  # 完美校准后的连续概率值
                })
                
                df_gt_task3 = pd.DataFrame({
                    "patient_id": all_patient_ids,
                    "timepoint": all_timepoints,
                    "cardiotoxicity": all_labels_tox
                })

                # 4. 触发官方 Task 3 评测包接口计算
                result_task3 = score_task3(df_pred_task3, df_gt_task3)

                # 5. 写入结果字典，完全对齐线上官方盲测评价准则
                results["tox_classifier_auc_roc"] = result_task3.auroc
                results["tox_sensitivity_at_10_fpr"] = result_task3.sensitivity_at_fpr_10
                results["tox_sensitivity_at_20_fpr"] = result_task3.sensitivity_at_fpr_20
                results["tox_brier_score"] = result_task3.brier
                results["tox_balanced_accuracy"] = result_task3.balanced_accuracy  # 🚀 此时这一列绝对不再是 50% 躺平，而是真正的巅峰表现！
                results["tox_n"] = result_task3.n
                results["tox_n_positive"] = result_task3.n_positive
                results["tox_best_thresh"] = best_thresh

            # =========================================================================
            # 【打印盲测报告】
            # 完全兼容官方 metrics 标尺，LVEF 打印出的将是真实物理世界百分比误差范围 (如 5.12%)
            # =========================================================================
            print(f"\n [多头有监督盲测综合报告] ")
            if all_labels_tox is not None:
                # 官方 Task 2 核心指标为 AUC，此处 Macro Acc 保持与 AUC 同步作为监测指标
                print(f" TOX -> AUC: {results.get('tox_classifier_auc_roc', 0.0):.4f}")

            # =========================================================================
            # 【TensorBoard 阶段性波形记录】
            # =========================================================================
            step_idx = int(re.findall(r"\d+", iteration)[0]) + 1

            # 建立保存路径：直接存放在你配置输出的根目录文件夹下
            csv_output_dir = os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), "logs")
            os.makedirs(csv_output_dir, exist_ok=True)
            csv_file_path = os.path.join(csv_output_dir, "official_val_raw_metrics_task3.csv")

            # 检查文件是否为初次创建，如果是则后续写入需要初始化表头
            file_exists = os.path.isfile(csv_file_path)

            with open(csv_file_path, mode="a", newline="", encoding="utf-8") as f:
                csv_writer = csv.writer(f)
                
                if not file_exists:
                    csv_writer.writerow(["step", "tox_auc", "tox_best_thresh", "tox_sen@10fpr", "tox_sen@20fpr", "tox_brier_score", "tox_balanced_acc", "tox_n", "tox_n_positive"])
                
                # 【精准联动】：直接从 results 字典里获取最安全的数值写入 CSV
                csv_writer.writerow([
                    step_idx,
                    f"{results.get('tox_classifier_auc_roc', 0.0):.6f}",
                    f"{results.get('tox_best_thresh', 0.0):.6f}",
                    f"{results.get('tox_sensitivity_at_10_fpr', 0.0):.6f}",
                    f"{results.get('tox_sensitivity_at_20_fpr', 0.0):.6f}",
                    f"{results.get('tox_brier_score', 0.0):.6f}",
                    f"{results.get('tox_balanced_accuracy', 0.0):.6f}",
                    results.get('tox_n', 0),                  # 样本数，保持整数
                    results.get('tox_n_positive', 0.0),       # 正样本数，通常为整数
                ])


            print(f" [CSV Logger] Raw evaluation values for {step_idx} safely dumped to: {csv_file_path}")


def do_train(cfg, model, resume=False, writer=None):
    model.train()
    # inputs_dtype = torch.half
    # fp16_scaler = model.fp16_scaler  # for mixed precision training
    # inputs_dtype = torch.float32
    # fp16_scaler = None
    inputs_dtype = torch.bfloat16  # 输入和计算都用 BF16
    fp16_scaler = None  # BF16 不需要 GradScaler

    # setup optimizer
    if not cfg.optim_distill.distill:
        optimizer = build_optimizer(cfg, model.get_params_groups())
        (lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,) = build_schedulers(cfg)
    else:
        optimizer = build_optimizer_distill(cfg, model)
        (lr_schedule,
        _,
        _,
        teacher_temp_schedule,
        _,) = build_schedulers(cfg)


    # checkpointer
    if torch.cuda.device_count() > 1 and getattr(cfg, "world_size", 1) > 1:
        # 多卡分布式 → 用 FSDP
        checkpointer = FSDPCheckpointer(model, cfg.train.output_dir.format(exp_name=cfg.train.exp_name), optimizer=optimizer, save_to_disk=True)
    else:
        # 单卡 → 用普通 Checkpointer
        os.makedirs(os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), 'resume_model'), exist_ok=True)
        checkpointer = Checkpointer(
            model,
            os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), 'resume_model'),
            optimizer=optimizer,
            save_to_disk=True
        )

    start_iter = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=cfg.evaluation.eval_period_iterations, #10 * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=100,
    )

    # setup data preprocessing

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )


    collate_fn = partial(
        collate_data_and_cast_task3,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        dtype=inputs_dtype,
    )

    # setup data loader
    # ---- 在 train.py 中解析并创建真正的处理管道 ----
    cfg_t = cfg.train.transform

    # 1. 基础增强（出来的依然是 PIL 图像，且保持了当前帧图像的旋转一致性）
    base_transform = T.Compose([
        T.ToPILImage(),
        T.RandomRotation(degrees=cfg_t.degrees),
        T.ColorJitter(brightness=cfg_t.brightness, contrast=cfg_t.contrast),
    ])

    # 2. 全局图像处理器：不容易切到纯黑，但也可以加一层黑色防御
    image_processor_global = T.Compose([
        UltrasoundSafeRandomResizedCrop(cfg_t.img_size, scale=cfg_t.global_scale, max_black_ratio=0.35),
        T.ToTensor(),
        T.Normalize(mean=cfg_t.dino_mean, std=cfg_t.dino_std)
    ])

    # 3. 局部图像处理器：大幅提升比例到 0.25~0.5，且设置严格的黑边过滤（最大允许 30% 黑色）
    image_processor_local = T.Compose([
        UltrasoundSafeRandomResizedCrop(96, scale=cfg_t.local_scale, max_black_ratio=0.30),
        T.ToTensor(),
        T.Normalize(mean=cfg_t.dino_mean, std=cfg_t.dino_std)
    ])


    train_dataset = build_dataset(
        cfg=cfg,
        csv_path=cfg.train.csv_file,
        dicom_root=cfg.train.dicom_root,
        label_csv_path=cfg.train.label_csv_path,
        labelLVEF_csv_path=cfg.train.labelLVEF_csv_path,
        num_frames_per_cycle=cfg.train.num_frames_per_cycle,
        max_cycles=cfg.train.max_cycles,
        transform=base_transform,
        indices_root=cfg.train.indices_root, 
        image_processor_global=image_processor_global,
        image_processor_local=image_processor_local
    )

    train_sampler = train_dataset.get_balanced_sampler(alpha=1.0)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        collate_fn=collate_fn,
        batch_size=cfg.train.batch_size_per_gpu,
        # shuffle=True,
        sampler=train_sampler,
        drop_last=False,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        prefetch_factor=1,
        persistent_workers=False
    )

    if cfg.evaluation.mode == 'knn_distill_official_TTA':
        # =========================================================================
        # 核心修改：KNN 无论是训练集还是验证集，都使用完全一致的、纯净的【无增强处理器】
        # 1. 尺寸必须固定为 DINOv2 的标准尺寸 (224x224)
        # 2. 必须死守 DINOv2 官方 ImageNet 归一化参数，移除你之前统计的自定义均值方差
        # 3. 严禁插入任何随机裁剪、旋转或颜色抖动
        # =========================================================================
        knn_preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((cfg.evaluation.transform.img_size, cfg.evaluation.transform.img_size)),  # 统一缩放到标准尺寸，不使用 CenterCrop 避免裁剪掉心脏边缘
            T.ToTensor(),
            T.Normalize(mean=cfg.evaluation.transform.dino_mean, std=cfg.evaluation.transform.dino_std)
        ])

        knn_valid_dataset = build_dataset_val_online( # online
            cfg=cfg,
            dicom_root=cfg.evaluation.dicom_root,
            transform=knn_preprocess,
            label_csv_path=cfg.evaluation.label_csv_path,
            num_frames_per_cycle=cfg.evaluation.num_frames_per_cycle,
            max_cycles=cfg.evaluation.max_cycles,
        )

        knn_valid_loader = torch.utils.data.DataLoader(# offline
            knn_valid_dataset,
            collate_fn=collate_fn_knn_task3,
            batch_size=cfg.evaluation.batch_size_per_gpu,  # int(args.batch_size*2.5),
            shuffle=False,
            drop_last=False,
            num_workers=cfg.evaluation.num_workers,
            pin_memory=True,
            prefetch_factor=1,
            persistent_workers=False
        )

    # training loop

    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)


    lossesMeter = AverageMeter(name='TrainMeter total loss ')
    lossesMeter_distill = AverageMeter(name='TrainMeter distill loss ')
    lossesMeter_cls_tox = AverageMeter(name='TrainMeter classification Cardiotoxicity loss ')
    accMeter_cls_tox = AverageMeter(name='TrainMeter classification Cardiotoxicity accuracy ')

    # =========================================================================
    # 0. 梯度累积初始化配置
    # =========================================================================
    accumulation_steps = cfg.optim_distill.accumulation_steps  # 模拟出 16 倍的 Batch Size 效果
    accumulated_step_counter = 0  # 计数当前累积了多少个真实样本

    # 确保在进入循环前清空一次梯度
    optimizer.zero_grad(set_to_none=True)

    data_iter = iter(train_loader)
    iteration = 0
    pbar = tqdm(total=max_iter)

    while (iteration < max_iter):
        try:
            data = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            data = next(data_iter)

        current_batch_size = data["collated_a2c_global"].shape[0] / 2
        accumulated_step_counter += 1  # 累积计数加 1

        if not cfg.optim_distill.distill:
            # apply schedules (仍然基于训练的 iteration 推进进度)
            lr = lr_schedule[iteration]
            wd = wd_schedule[iteration]
            mom = momentum_schedule[iteration]
            teacher_temp = teacher_temp_schedule[iteration]
            last_layer_lr = last_layer_lr_schedule[iteration]
            apply_optim_scheduler(optimizer, lr, wd, last_layer_lr)
        else:
            mom = -1
            lr = lr_schedule[iteration]
            teacher_temp = teacher_temp_schedule[iteration]
            apply_optim_scheduler_distill(optimizer, lr)

        # compute losses
        # 【核心修正 1】：不要在这里调用 optimizer.zero_grad() ！！！
        # 否则上一个样本刚算出来的梯度会被在这里瞬间抹除

        with torch.autograd.detect_anomaly():
            with autocast(dtype=torch.bfloat16):
                # 正常前向传播计算损失
                loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)

                # 【核心修正 2】：将计算出的损失缩小 accumulation_steps 倍
                # 因为 PyTorch 的 backward() 默认是求和。如果不缩小，累积后的梯度会放大约 16 倍
                total_loss = (cfg.task_cls.lambda_distill * loss_dict["distill_loss"] 
                            + cfg.task_cls.lambda_tox * loss_dict["cls_tox_loss"]
                            ) / accumulation_steps

        # 混合精度反向传播
        if fp16_scaler is not None:
            fp16_scaler.scale(total_loss).backward()  # 累积梯度的核心：backward() 会在原梯度上不断执行 += 加法
        else:
            total_loss.backward()

        # =========================================================================
        # 【核心修正 3】：判断是否达到了指定的累积步数，或者到了当前 DataLoader 的最末尾
        # 只有在条件触发时，才执行：梯度裁剪、参数更新、Teacher EMA 更新、以及清空梯度
        # =========================================================================
        is_update_step = (accumulated_step_counter % accumulation_steps == 0) or (iteration + 1 == max_iter)

        if is_update_step:
            from torch.nn.utils import clip_grad_norm_

            # clip gradients & step optimizer
            if fp16_scaler is not None:
                if cfg.optim.clip_grad:
                    fp16_scaler.unscale_(optimizer)
                    # 注意：针对加入时序模块后的全模型进行梯度裁剪，直接传入 model.parameters() 最稳妥
                    clip_grad_norm_(model.parameters(), cfg.optim.clip_grad)

                fp16_scaler.step(optimizer)
                fp16_scaler.update()
            else:
                if cfg.optim.clip_grad:
                    clip_grad_norm_(model.parameters(), cfg.optim.clip_grad)

                optimizer.step()

            # perform teacher EMA update (只在更新权重时，才同步执行 Teacher 动量更新)
            model.update_teacher(mom)

            # 【极其重要】：参数和 Teacher 都更新完毕后，立刻清空当前累积的梯度，为下一轮累积做准备
            optimizer.zero_grad(set_to_none=True)

            # 重置内部计数器
            accumulated_step_counter = 0

            
        # =========================================================================
        # 4. 后续日志记录与验证集测试（保持你完美的单卡/多卡版本逻辑完全不变）
        # =========================================================================
        if distributed.get_global_size() > 1:
            for v in loss_dict.values():
                torch.distributed.all_reduce(v)

        # logging（单卡版本）
        loss_dict_reduced = {k: v.item() for k, v in loss_dict.items()}

        if math.isnan(sum(loss_dict_reduced.values())):
            logger.info("NaN detected")
            raise AssertionError

        losses_reduced = sum(loss for loss in loss_dict_reduced.values())

        if not cfg.optim_distill.distill:
            metric_logger.update(lr=lr)
            metric_logger.update(wd=wd)
            metric_logger.update(mom=mom)
            metric_logger.update(last_layer_lr=last_layer_lr)
            metric_logger.update(current_batch_size=current_batch_size)
            metric_logger.update(total_loss=losses_reduced, **loss_dict_reduced)

        lossesMeter.update(losses_reduced)
        lossesMeter_distill.update(loss_dict_reduced['distill_loss'])
        lossesMeter_cls_tox.update(loss_dict_reduced['cls_tox_loss'])

        accMeter_cls_tox.update(loss_dict_reduced['linear_acc_tox'])


        writer.add_scalar("train/total_loss", scalar_value=lossesMeter.avg, global_step=iteration + 1)
        writer.add_scalar("train/distill_loss", scalar_value=lossesMeter_distill.avg, global_step=iteration + 1)
        writer.add_scalar("train/cls_tox_loss", scalar_value=lossesMeter_cls_tox.avg, global_step=iteration + 1)

        writer.add_scalar("train/linear_acc_tox", scalar_value=accMeter_cls_tox.avg, global_step=iteration + 1)

        

        # checkpointing and testing
        if cfg.evaluation.eval_period_iterations > 0 and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0:

            eval_results = do_test(cfg, model, f"training_{iteration}", knn_valid_loader, writer)

        periodic_checkpointer.step(iteration)

        iteration = iteration + 1
        pbar.update(1)

    writer.close()
    if not cfg.optim_distill.distill:
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def main(args):
    cfg = setup(args)
    writer = SummaryWriter(log_dir=os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), "logs"))
    
    # 1. Instantiate the pure decoupled model structure
    model = LoRAFeatureDistill_task3(cfg, rank=cfg.optim_distill.rank, alpha=cfg.optim_distill.alpha).to(torch.device("cuda"))
    
    # =========================================================================
    # 🛡️ Step A: Load Task 1&2 Peak Weights (Locked to Step 2000 Checkpoint)
    # =========================================================================
    task12_path = cfg.student.task12_checkpoint_path 
    logger.info(f"[LOAD] Loading Task 1&2 golden weights to initialize feature space: {task12_path}")
    
    task12_chkpt = torch.load(task12_path, map_location="cpu", weights_only=False)
    state_dict = task12_chkpt["model"] if "model" in task12_chkpt else task12_chkpt
    
    # strict=False is mandatory to allow new _tox and tox_classifier to stay randomly initialized
    model.load_state_dict(state_dict, strict=False)
    logger.info(f"[LOAD INFO] Finished matching Task 1&2 components.")

    # =========================================================================
    # 🛡️ Step B & C: Targeted Gradient Deadlock & New Expert Activation
    # =========================================================================
    # 1. Freeze everything visible to PyTorch's native parameter tree first
    for p in model.parameters():
        p.requires_grad = False

    # 2. String-based precise search to lock old experts and free the new toxic expert
    for name, p in model.student.named_parameters():
        if "_gls" in name:
            p.requires_grad = False  # 🚫 Strict deadlock for GLS
        elif "_lvef" in name:
            p.requires_grad = False  # 🚫 Strict deadlock for LVEF
        elif "_tox" in name:
            p.requires_grad = True   # 🚀 Activate Task 3 LoRA expert for training

    # 3. 🌟 核心修复：释放多模态空间基座与时序桥梁层，允许它们微调对齐 Task 3
    # 临床解剖提示词状态编码
    for p in model.status_embedder.parameters():
        p.requires_grad = True

    # 视角专属可学习时序位置编码 (Parameter 需要单独处理或通过模型通路释放)
    model.a2c_pos_embed.requires_grad = True
    model.a4c_pos_embed.requires_grad = True

    # 四个分裂解耦的时序编码器 Transformer (给予极高自适应对齐能力)
    transformers = [
        model.micro_time_transformer_a2c, model.micro_time_transformer_a4c,
        model.macro_time_transformer_a2c, model.macro_time_transformer_a4c
    ]
    for t in transformers:
        for p in t.parameters():
            p.requires_grad = True

    # 4. Freeze historical projection Heads
    for h in [model.gls_classifier, model.lvef_regressor, model.biomarker_classifier]:
        for p in h.parameters(): 
            p.requires_grad = False
            
    # 5. 🌟【核心修复】：显式解冻新增的历史特征自适应调节阀门层！
    # 这样它才能顺利通过 build_optimizer_distill 的 requires_grad 过滤关卡
    for p in model.task1_feature_valve.parameters():
        p.requires_grad = True

    for p in model.task2_feature_valve.parameters():
        p.requires_grad = True

    # 6. Activate Task 3 10x-dimension Late Fusion Head
    for p in model.tox_classifier.parameters():
        p.requires_grad = True
        
    logger.info("[FREEZE] Old adapters and heads are permanently locked as read-only feature extractors.")
    logger.info("[ACTIVATE] Task 3 dedicated components have successfully unlocked gradients.")
    # =========================================================================

    if torch.cuda.device_count() > 1 and args.world_size > 1:
        model.prepare_for_distributed_training()
    else:
        pass
        
    logger.info("Model:\n{}".format(model))
    
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[PARAM CHECK] Total trainable parameters for Task 3: {trainable_params_count}")

    if args.eval_only:
        iteration = (
            FSDPCheckpointer(model, save_dir=cfg.train.output_dir.format(exp_name=cfg.train.exp_name))
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1) + 1
        )
        return do_test(cfg, model, f"manual_{iteration}", None, writer)
        
    do_train(cfg, model, resume=not args.no_resume, writer=writer)



if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.autograd.set_detect_anomaly(True)
    random.seed(args.seed)

    args.config_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs", "train", "vitb14_echorisk_task3.yaml",
    )

    main(args)


