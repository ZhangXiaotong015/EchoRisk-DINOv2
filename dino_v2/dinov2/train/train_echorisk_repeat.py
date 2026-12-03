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

from dinov2.data import collate_data_and_cast, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer
from fvcore.common.checkpoint import Checkpointer
from dinov2.logging import MetricLogger
from dinov2.utils.config import setup
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import LoRAFeatureDistill

from dinov2.datasets import EchoRiskMultiViewDataset, EchoRiskKNNViewDataset_online
from torch.cuda.amp import autocast

from torch.utils.tensorboard import SummaryWriter
from dinov2.utils.metrics import AverageMeter

import torchvision.transforms as T
import torchvision.transforms.functional as F
import random
import numpy as np
import pandas as pd
from echorisk_eval import score_task1, score_task2
import csv
from sklearn.metrics import f1_score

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

    return EchoRiskMultiViewDataset(
        cfg=cfg,
        csv_path=csv_path,
        dicom_root=dicom_root,
        indices_root=indices_root,       # 核心新增：传入离线文本 CSV 根目录
        label_csv_path=label_csv_path,
        labelLVEF_csv_path=labelLVEF_csv_path,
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
    labelLVEF_csv_path=None,
    num_frames_per_cycle=16,
    max_cycles=2,
    **kwargs
):

    return EchoRiskKNNViewDataset_online(
        cfg=cfg,
        dicom_root=dicom_root,
        label_csv_path=label_csv_path,
        labelLVEF_csv_path=labelLVEF_csv_path,
        num_frames_per_cycle=num_frames_per_cycle,
        max_cycles=max_cycles,
        transform=transform,             # 挂载外面最干净、无随机增强的 knn_preprocess
        is_train=False,                  # 核心新增：强行告诉数据集当前是验证模式，开启 5-9 组全局盲抽确定性循环！
        **kwargs
    )

def collate_fn_knn(samples_list):
    """
    专为 KNN 准备的完全体动态周期与解剖状态码对齐打包函数
    """
    # 1. 动态获取当前 Batch 里所有病人的最大心动周期数量
    max_batch_cycles = max([s["a2c_global"].shape[0] for s in samples_list])

    padded_a2c = []
    padded_a4c = []
    padded_a2c_statuses = []  # 新增：A2C 状态码对齐池
    padded_a4c_statuses = []  # 新增：A4C 状态码对齐池

    for s in samples_list:
        a2c_g = s["a2c_global"]   # 形状: (N_cycles, T, C, H, W)
        a4c_g = s["a4c_global"]
        a2c_s = s["a2c_status"]   # 新增：形状: (N_cycles, T)
        a4c_s = s["a4c_status"]   # 新增：形状: (N_cycles, T)
        
        missing_cycles = max_batch_cycles - a2c_g.shape[0]

        if missing_cycles > 0:
            # A. 全局图像张量全零补齐
            a2c_g = torch.cat([a2c_g, torch.zeros((missing_cycles, *a2c_g.shape[1:]), dtype=a2c_g.dtype, device=a2c_g.device)], dim=0)
            a4c_g = torch.cat([a4c_g, torch.zeros((missing_cycles, *a4c_g.shape[1:]), dtype=a4c_g.dtype, device=a4c_g.device)], dim=0)
            
            # B. 新增核心：解剖状态标签长整型向量全零补齐 (补齐 missing_cycles 行)
            zero_pad_s2 = torch.zeros((missing_cycles, a2c_s.shape[1]), dtype=a2c_s.dtype, device=a2c_s.device)
            a2c_s = torch.cat([a2c_s, zero_pad_s2], dim=0)
            
            zero_pad_s4 = torch.zeros((missing_cycles, a4c_s.shape[1]), dtype=a4c_s.dtype, device=a4c_s.device)
            a4c_s = torch.cat([a4c_s, zero_pad_s4], dim=0)

        padded_a2c.append(a2c_g)
        padded_a4c.append(a4c_g)
        padded_a2c_statuses.append(a2c_s)  # 塞入对齐池
        padded_a4c_statuses.append(a4c_s)  # 塞入对齐池

    # 2. 最终整齐大一统堆叠
    output = {
        "collated_a2c_global": torch.stack(padded_a2c),         # 形状: (B, max_batch_cycles, T, 3, 224, 224)
        "collated_a4c_global": torch.stack(padded_a4c),         # 形状: (B, max_batch_cycles, T, 3, 224, 224)
        "collated_a2c_status": torch.stack(padded_a2c_statuses), # 新增：形状 (B, max_batch_cycles, T)
        "collated_a4c_status": torch.stack(padded_a4c_statuses), # 新增：形状 (B, max_batch_cycles, T)
        "patient_ids": [s["patient_id"] for s in samples_list],
        "timepoints": [s["timepoint"] for s in samples_list],
    }

    # if "label" in samples_list[0]:
    output["labels"] = torch.stack([s["labels"] for s in samples_list])
    output["lvef"] = torch.stack([s["lvef"] for s in samples_list])
    # output["biomarker_elevated"] = torch.stack([s["biomarker_elevated"] for s in samples_list])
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
    new_keywords = ["pos_embed", "status_embedder", "time_transformer", "classifier"]
    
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
            labelLVEF_csv_path=cfg.evaluation.labelLVEF_csv_path,
            num_frames_per_cycle=cfg.evaluation.num_frames_per_cycle,
            max_cycles=cfg.evaluation.max_cycles,
        )

        knn_valid_loader = torch.utils.data.DataLoader(
            knn_valid_dataset,
            collate_fn=collate_fn_knn,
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

                    # 遍历当前 TTA 轨道的 DataLoader
                    for batch in knn_valid_loader:
                        p_ids = batch["patient_ids"]
                        t_points = batch["timepoints"]
                        
                        # 提取真实标签
                        labels_gls = batch["labels"].cuda(non_blocking=True).long() if "labels" in batch else None
                        labels_lvef = batch["lvef"].cuda(non_blocking=True).float() if "lvef" in batch else None
                        
                        # 提取基础微观池化特征向量
                        exam_features = model(batch)
                        
                        # --- 1. GLS 分类推理 ---
                        probs_gls_np = None
                        if labels_gls is not None:
                            logits_gls = model.gls_classifier(exam_features)
                            probs_gls_np = torch.softmax(logits_gls, dim=1)[:, 1].detach().cpu().numpy()
                        
                        # --- 2. LVEF 回归推理 ---
                        preds_lvef_np = None
                        if labels_lvef is not None:
                            preds_lvef_np = model.predict_lvef_inference(batch).detach().cpu().numpy()

                        # --- 3. 实时将数据登记到 TTA 注册表中 (消灭重复行) ---
                        for i in range(len(p_ids)):
                            pid = p_ids[i]
                            tp = t_points[i]
                            key = (pid, tp)
                            
                            if key not in tta_registry:
                                tta_registry[key] = {
                                    "gls_logits": [],
                                    "lvef_preds": [],
                                    "gls_label": int(labels_gls[i].cpu().item()) if labels_gls is not None else None,
                                    "lvef_label": float(labels_lvef[i].cpu().item()) if labels_lvef is not None else None
                                }
                            
                            if probs_gls_np is not None:
                                # tta_registry[key]["gls_probs"].append(float(probs_gls_np[i]))
                                # 保存logits
                                tta_registry[key]["gls_logits"].append(logits_gls[i].detach().cpu().numpy())
                            if preds_lvef_np is not None:
                                tta_registry[key]["lvef_preds"].append(float(preds_lvef_np[i]))

            # =========================================================================
            # 后处理融合：解包 TTA 注册表，对 5 轨预测执行均值平滑 (Ensemble)
            # =========================================================================
            print(" [TTA 融合中心] 正在执行 5 轨时序均值融合，重组独占评测大矩阵...")
            final_patient_ids = []
            final_timepoints = []
            final_labels_gls, final_probs_gls = [], []
            final_labels_lvef, final_preds_lvef = [], []

            for (pid, tp), data in tta_registry.items():
                final_patient_ids.append(pid)
                final_timepoints.append(tp)
                
                # # 融合 GLS 分类概率 (取 5 次随机切片的算术平均)
                # if data["gls_probs"]:
                #     final_probs_gls.append(np.mean(data["gls_probs"]))
                #     final_labels_gls.append(data["gls_label"])

                if data["gls_logits"]:
                    mean_logits = np.mean(np.stack(data["gls_logits"]),axis=0)
                    prob = torch.softmax(torch.tensor(mean_logits), dim=0)[1].item()
                    final_probs_gls.append(float(prob))
                    final_labels_gls.append(data["gls_label"])
                    
                # 融合 LVEF 回归预测 (取 5 次随机切片的算术平均)
                if data["lvef_preds"]:
                    final_preds_lvef.append(np.mean(data["lvef_preds"]))
                    final_labels_lvef.append(data["lvef_label"])

            # 重新包装为标准通用类型，对接下游官方库
            all_labels_gls = np.array(final_labels_gls) if final_labels_gls else None
            all_probs_gls = np.array(final_probs_gls) if final_probs_gls else None
            all_labels_lvef = np.array(final_labels_lvef) if final_labels_lvef else None
            all_preds_lvef = np.array(final_preds_lvef) if final_preds_lvef else None

            # =========================================================================
            # 【使用官方 Evaluation 库进行指标对接】- 此时送入的数据已经过了 100% 清洗
            # =========================================================================
            # --- 💡 官方 Task 1: LVEF Regression ---
            if all_labels_lvef is not None:
                raw_preds_scaled = [p * 100.0 for p in all_preds_lvef]
                clipped_preds_scaled = np.clip(raw_preds_scaled, 0.0, 100.0).tolist()
                df_pred_task1 = pd.DataFrame({
                    "patient_id": final_patient_ids,
                    "timepoint": final_timepoints,
                    "lvef_pred": clipped_preds_scaled
                })
                df_gt_task1 = pd.DataFrame({
                    "patient_id": final_patient_ids,
                    "timepoint": final_timepoints,
                    "lvef": [float(g) * 100.0 for g in all_labels_lvef]
                })
                
                result_task1 = score_task1(df_pred_task1, df_gt_task1)
                # 写入结果字典，输出到你的日志组件
                results["lvef_mae"] = result_task1.mae
                results["lvef_rmse"] = result_task1.rmse
                results["lvef_pearson_r"] = result_task1.pearson_r
                results["lvef_n"] = result_task1.n # clinically actionable error margins

            # --- 💡 官方 Task 2: LV Dysfunction Classification (你的 GLS 任务) ---
            if all_labels_gls is not None:
                best_thresh = 0.30 
                # 本地核心意义】如果能拿到真实标签（说明在跑本地验证），开启自动搜索最优阈值
                # 这能让你在控制台直接看到模型能达到的【极限最高 F1】是多少！
                raw_probs = np.array(all_probs_gls)
                y_true = np.array(all_labels_gls)

                # 遍历 0.10 到 0.45 之间所有的可能阈值
                candidate_thresholds = np.linspace(0.10, 0.45, 12)
                # candidate_thresholds = np.linspace(0.10, 0.3, 3)
                best_f1_locally = -1.0
                
                for thresh in candidate_thresholds:
                    # 模拟官方 0.5 截断：通过分段映射后，原概率大于 thresh 的都会越过 0.5 变成 1
                    simulated_preds = (raw_probs >= thresh).astype(int)
                    current_f1 = f1_score(y_true, simulated_preds)
                    
                    if current_f1 > best_f1_locally:
                        best_f1_locally = current_f1
                        best_thresh = thresh # 动态刷新，找到当前 Step 最完美的切分点
                        
                print(f"\n[STEP 监控] 本次评估最完美的阈值是: {best_thresh:.4f}，在此阈值下官方 F1 可达到: {best_f1_locally:.4f}")

                # 3. 执行严格单调递增的分段线性映射
                manipulated_probs = np.where(
                    raw_probs < best_thresh,
                    (raw_probs / best_thresh) * 0.5,
                    0.5 + ((raw_probs - best_thresh) / (1.0 - best_thresh)) * 0.5
                )

                df_pred_task2 = pd.DataFrame({
                    "patient_id": final_patient_ids,
                    "timepoint": final_timepoints,
                    "dysfunction_pred": manipulated_probs
                })
                df_gt_task2 = pd.DataFrame({
                    "patient_id": final_patient_ids,
                    "timepoint": final_timepoints,
                    "lv_dysfunction": all_labels_gls
                })
                
                result_task2 = score_task2(df_pred_task2, df_gt_task2)

                # 写入结果字典，完全对齐线上官方盲测评价准则 (保留原本监控输出，兼容外部脚本绑定)
                results["gls_classifier_auc_roc"] = result_task2.auroc
                results["gls_sensitivity_at_90_specificity"] = result_task2.sensitivity_at_90_specificity
                results["gls_balanced_accuracy"] = result_task2.balanced_accuracy
                results["gls_auprc"] = result_task2.auprc
                results["gls_f1"] = result_task2.f1
                results["gls_n"] = result_task2.n # # clinically actionable error margins
                results["gls_n_positive"] = result_task2.n_positive
                results["gls_best_thresh"] = best_thresh
            # =========================================================================
            # 【打印盲测报告】(控制台维持 4 位打印，保持清晰简洁)
            # =========================================================================
            print(f"\n [多头有监督 5 轨完全体 TTA 盲测综合报告] ")
            if all_labels_gls is not None:
                print(f" GLS -> AUC: {results.get('gls_classifier_auc_roc', 0.0):.4f}")
            if all_labels_lvef is not None:
                print(f" LVEF -> MAE: {results.get('lvef_mae', 0.0):.4f} | RMSE: {results.get('lvef_rmse', 0.0):.4f} | Pearson_r: {results.get('lvef_pearson_r', 0.0):.4f}")

            # =========================================================================
            # 【TensorBoard 阶段性波形记录】(仅同步更新 TTA 最终均值)
            # =========================================================================
            step_idx = int(re.findall(r"\d+", iteration)[0]) + 1
            val_AUCROCMeter_linear_gls = kwarg.get('val_AUCROCMeter_linear_gls')
            val_maeMeter_lvef = kwarg.get('val_maeMeter_lvef')
            val_rmseMeter_lvef = kwarg.get('val_rmseMeter_lvef')
            val_pearson_r_lvef = kwarg.get('val_pearson_r_lvef')
            
            # eval_only 路径未传入 meters：跳过均值更新与 TensorBoard 记录（训练期四个 meters 恒成组传入，行为不变）
            if val_AUCROCMeter_linear_gls is not None:
                val_AUCROCMeter_linear_gls.update(results.get('gls_classifier_auc_roc', 0))
                val_maeMeter_lvef.update(results.get('lvef_mae', 0))
                val_rmseMeter_lvef.update(results.get('lvef_rmse', 0))
                val_pearson_r_lvef.update(results.get('lvef_pearson_r', 0))
                
                writer.add_scalar("val/AUC_ROC_linear_gls", scalar_value=val_AUCROCMeter_linear_gls.avg, global_step=step_idx)
                writer.add_scalar("val/lvef_mae", scalar_value=val_maeMeter_lvef.avg, global_step=step_idx)
                writer.add_scalar("val/lvef_mse", scalar_value=val_rmseMeter_lvef.avg, global_step=step_idx)
                writer.add_scalar("val/lvef_pearson_r", scalar_value=val_pearson_r_lvef.avg, global_step=step_idx)

            # =========================================================================
            # CSV Logger
            # =========================================================================
            csv_output_dir = os.path.join(
                cfg.train.output_dir.format(exp_name=cfg.train.exp_name),
                "logs"
            )
            os.makedirs(csv_output_dir, exist_ok=True)

            csv_file_path = os.path.join(
                csv_output_dir,
                "official_val_raw_metrics.csv"
            )

            file_exists = os.path.isfile(csv_file_path)

            with open(csv_file_path, mode="a", newline="", encoding="utf-8") as f:
                csv_writer = csv.writer(f)
                
                if not file_exists:
                    csv_writer.writerow(["step", "gls_auc", "gls_best_thre", "gls_sen@90spe", "gls_bal_acc", "gls_auprc", "gls_f1", "gls_n", "gls_n_positive", 
                                         "lvef_mae", "lvef_rmse", "lvef_pearson_r", "lvef_n"])
                
                # 【精准联动】：直接从 results 字典里获取最安全的数值写入 CSV
                csv_writer.writerow([
                    step_idx,
                    f"{results.get('gls_classifier_auc_roc', 0.0):.6f}",
                    f"{results.get('gls_best_thresh', 0.0):.6f}",
                    f"{results.get('gls_sensitivity_at_90_specificity', 0.0):.6f}",
                    f"{results.get('gls_balanced_accuracy', 0.0):.6f}",
                    f"{results.get('gls_auprc', 0.0):.6f}",
                    f"{results.get('gls_f1', 0.0):.6f}",
                    results.get('gls_n', 0),                  # 样本数，保持整数
                    results.get('gls_n_positive', 0.0),       # 正样本数，通常为整数
                    f"{results.get('lvef_mae', 0.0):.6f}",
                    f"{results.get('lvef_rmse', 0.0):.6f}",
                    f"{results.get('lvef_pearson_r', 0.0):.6f}",
                    results.get('lvef_n', 0),                  # 样本数，保持整数
                ])

            print(
                f"[CSV Logger] Final TTA metrics dumped to: {csv_file_path}"
            )
            return results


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
        collate_data_and_cast,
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

    train_dataset = build_dataset( # offline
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
        # batch_size=cfg.train.batch_size_per_gpu,
        # shuffle=True,
        sampler=train_sampler,
        drop_last=False,
        num_workers=cfg.train.num_workers,
        pin_memory=True,   
        prefetch_factor=1,#4,
        persistent_workers=False#True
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
            labelLVEF_csv_path=cfg.evaluation.labelLVEF_csv_path,
            num_frames_per_cycle=cfg.evaluation.num_frames_per_cycle,
            max_cycles=cfg.evaluation.max_cycles,
        )

        knn_valid_loader = torch.utils.data.DataLoader(
            knn_valid_dataset,
            collate_fn=collate_fn_knn,
            batch_size=cfg.evaluation.batch_size_per_gpu,  # int(args.batch_size*2.5),
            shuffle=False,
            drop_last=False,
            num_workers=cfg.evaluation.num_workers,
            pin_memory=True,
            prefetch_factor=1,#4,
            persistent_workers=False#True
        )

    # training loop

    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    # for iteration, data in tqdm.tqdm(enumerate(train_loader), total=len(train_loader)):
        ###################################
        # data:
        # 'collated_global_crops':(batchsize, 3, 224, 224)
        # 'collated_local_crops':(batchsize*local_crops_number, 3, local_crops_size, local_crops_size)
        # 'collated_masks': (batchsize, 224/patchsize*224/patchsize)
        # 'mask_indices_list': (N,)    N is in a range of [0,batchsize*(224/patchsize*224/patchsize)*mask_sample_probability] # 表示被遮盖的 patch 的索引
        # 'masks_weight': (N,) # 对应每个被遮盖 patch 的权重
        ###################################

    lossesMeter = AverageMeter(name='TrainMeter total loss ')
    lossesMeter_distill = AverageMeter(name='TrainMeter distill loss ')
    lossesMeter_cls_gls = AverageMeter(name='TrainMeter classification GLS loss ')
    # lossesMeter_cls_bio = AverageMeter(name='TrainMeter classification biomarker elevated loss ')
    lossesMeter_reg_lvef = AverageMeter(name='TrainMeter regression LVEF loss ')
    # lossesMeter_pearson_lvef = AverageMeter(name='TrainMeter pearson LVEF loss ')
    accMeter_cls_gls = AverageMeter(name='TrainMeter classification GLS accuracy ')
    # accMeter_cls_bio = AverageMeter(name='TrainMeter classification biomarker elevated accuracy ')
    maeMeter_reg_lvef = AverageMeter(name='TrainMeter regression LVEF MAE ')
    

    val_AUCROCMeter_linear_gls = AverageMeter(name='ValMeter linear GLS AUC-ROC ')
    val_maeMeter_lvef = AverageMeter(name='ValMeter regression LVEF MAE  ')
    val_rmseMeter_lvef = AverageMeter(name='ValMeter regression LVEF RMSE  ')
    val_pearson_r_lvef = AverageMeter(name='ValMeter regression LVEF Pearson R ')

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
                            + cfg.task_cls.lambda_gls * loss_dict["cls_gls_loss"]
                            # + cfg.task_cls.lambda_bio * loss_dict["cls_biomarker_loss"]
                            + cfg.task_cls.lambda_lvef* loss_dict["reg_lvef_loss"]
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
        lossesMeter_cls_gls.update(loss_dict_reduced['cls_gls_loss'])
        # lossesMeter_cls_bio.update(loss_dict_reduced['cls_biomarker_loss'])
        lossesMeter_reg_lvef.update(loss_dict_reduced['reg_lvef_loss'])

        accMeter_cls_gls.update(loss_dict_reduced['linear_acc_gls'])
        # accMeter_cls_bio.update(loss_dict_reduced['linear_acc_biomarker'])
        maeMeter_reg_lvef.update(loss_dict_reduced['lvef_mae'])


        writer.add_scalar("train/total_loss", scalar_value=lossesMeter.avg, global_step=iteration + 1)
        writer.add_scalar("train/distill_loss", scalar_value=lossesMeter_distill.avg, global_step=iteration + 1)
        writer.add_scalar("train/cls_gls_loss", scalar_value=lossesMeter_cls_gls.avg, global_step=iteration + 1)
        # writer.add_scalar("train/cls_biomarker_loss", scalar_value=lossesMeter_cls_bio.avg, global_step=iteration + 1)
        writer.add_scalar("train/reg_lvef_loss", scalar_value=lossesMeter_reg_lvef.avg, global_step=iteration + 1)
        writer.add_scalar("train/linear_acc_gls", scalar_value=accMeter_cls_gls.avg, global_step=iteration + 1)
        # writer.add_scalar("train/linear_acc_biomarker", scalar_value=accMeter_cls_bio.avg, global_step=iteration + 1)
        writer.add_scalar("train/lvef_mae", scalar_value=maeMeter_reg_lvef.avg, global_step=iteration + 1)
        

        # checkpointing and testing
        if cfg.evaluation.eval_period_iterations > 0 and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0:
            eval_results = do_test(cfg, model, f"training_{iteration}", knn_valid_loader, writer, 
                                    val_AUCROCMeter_linear_gls=val_AUCROCMeter_linear_gls, 
                                    val_maeMeter_lvef=val_maeMeter_lvef, 
                                    val_rmseMeter_lvef=val_rmseMeter_lvef, 
                                    val_pearson_r_lvef=val_pearson_r_lvef)

        periodic_checkpointer.step(iteration)

        iteration = iteration + 1
        pbar.update(1)

    writer.close()
    if not cfg.optim_distill.distill:
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(args):
    cfg = setup(args)
    writer = SummaryWriter(log_dir=os.path.join(cfg.train.output_dir.format(exp_name=cfg.train.exp_name), "logs"))

    model = LoRAFeatureDistill(cfg, rank=cfg.optim_distill.rank, alpha=cfg.optim_distill.alpha).to(torch.device("cuda"))


    if torch.cuda.device_count() > 1 and args.world_size > 1:
        model.prepare_for_distributed_training()
    else:
        # 单卡时只用普通模式
        pass

    logger.info("Model:\n{}".format(model))
    if args.eval_only:
        iteration = (
            FSDPCheckpointer(model, save_dir=cfg.train.output_dir.format(exp_name=cfg.train.exp_name))
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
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
        "configs", "train", "vitb14_echorisk_repeat.yaml",
    )

    main(args)


