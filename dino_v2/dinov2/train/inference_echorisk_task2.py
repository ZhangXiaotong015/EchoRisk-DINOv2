# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
import gc
import argparse
import logging
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
# Repo root resolved from this file (<repo>/dino_v2/dinov2/train/), so no machine-specific path is needed.
_ECHORISK_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ECHORISK_ROOT, "evaluation"))
sys.path.insert(0, os.path.join(_ECHORISK_ROOT, "evaluation", "src"))
# import tqdm
from tqdm import tqdm
import torch
torch.cuda.set_device(0)

from dinov2.utils.config import setup

from dinov2.train.ssl_meta_arch import LoRAFeatureDistill

from dinov2.datasets import EchoRiskKNNViewDataset_online

import torchvision.transforms as T
import random
import numpy as np
import pandas as pd
from echorisk_eval import score_task2
import csv

torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
logger = logging.getLogger("dinov2")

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
    # output["lvef"] = torch.stack([s["lvef"] for s in samples_list])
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



def do_test(cfg, model, knn_inference_loader):
    # 修正 1：让整个包含状态编码、时序网络、LoRA的分支全线切入 eval 评估模式
    model.eval() 
    
    results = {}
    # =========================================================================
    # 核心重构：多头多任务（GLS/Biomarker/LVEF）官方评估包对接流
    # =========================================================================

    # 初始化元数据收集列表 (官方评估核心要素)
    all_patient_ids = []
    all_timepoints = []

    # 初始化预测与真实标签容器
    all_labels_gls, all_probs_gls = [], []
    # all_labels_lvef, all_preds_lvef = [], [] 

    with torch.no_grad():
        # for batch in knn_inference_loader:
        for batch in tqdm(knn_inference_loader, desc="Model Online Inferenceing"):
            # 收集官方评估所需的病人身份及时间节点元数据
            all_patient_ids.extend(batch["patient_ids"])
            all_timepoints.extend(batch["timepoints"])

            # 🌟 核心防御：将 batch 字典中所有的 Tensor 自动成批搬运到当前 GPU
            batch = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            # 提取真实标签
            labels_gls = batch["labels"].cuda(non_blocking=True).long() if "labels" in batch else None
            # labels_lvef = batch["lvef"].cuda(non_blocking=True).float() if "lvef" in batch else None
            
            # 提取基础微观池化特征向量 (B, embed_dim * 2)
            exam_features = model(batch) 

            # --- 1. GLS 分类计算 (对应官方 Task 2) ---
            if labels_gls is not None:
                logits_gls = model.gls_classifier(exam_features)
                probs_gls = torch.softmax(logits_gls, dim=1)[:, 1]  # 提取阳性类别连续概率值
                
                all_labels_gls.append(labels_gls.cpu())
                all_probs_gls.append(probs_gls.detach().cpu())

            # 🌟 核心防御：显式斩断迭代变量引用，强制释放大视频 Tensor 的内存空间
            del batch

        # 循环结束后统一做一次大体积垃圾回收
        gc.collect()
        torch.cuda.empty_cache()
    # 转换为主内存大矩阵合并
    def safe_cat_numpy(tensor_list):
        return torch.cat(tensor_list).numpy() if tensor_list else None

    all_labels_gls, all_probs_gls = safe_cat_numpy(all_labels_gls), safe_cat_numpy(all_probs_gls)
    # all_labels_lvef, all_preds_lvef = safe_cat_numpy(all_labels_lvef), safe_cat_numpy(all_preds_lvef)

    # =========================================================================
    # 【使用官方 Evaluation 库进行指标对接】
    # =========================================================================
        
    # --- 官方 Task 2: LV Dysfunction Classification (GLS 任务) ---
    if all_labels_gls is not None:
        best_thresh = 0.1

        raw_probs = np.array(all_probs_gls)

        # 3. 执行严格单调递增的分段线性映射
        manipulated_probs = np.where(
            raw_probs < best_thresh,
            (raw_probs / best_thresh) * 0.5,
            0.5 + ((raw_probs - best_thresh) / (1.0 - best_thresh)) * 0.5
        )

        # ===================================================================

        df_pred_task2 = pd.DataFrame({
            "patient_id": all_patient_ids,
            "timepoint": all_timepoints,
            "dysfunction_pred": manipulated_probs   #  直接传入不经过硬截断的尖锐连续校准概率值
        })
        df_gt_task2 = pd.DataFrame({
            "patient_id": all_patient_ids,
            "timepoint": all_timepoints,
            "lv_dysfunction": all_labels_gls
        })
        
        # 触发官方评测包接口计算
        result_task2 = score_task2(df_pred_task2, df_gt_task2)
        # 打印出这个 Task2Result 对象里的所有可用属性名，一目了然
        # print("\n[DEBUG] Task2Result elements are:", dir(result_task2))
        # print("[DEBUG] Task2Result raw dictionary view:", vars(result_task2))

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
    # 【打印盲测报告】
    # 完全兼容官方 metrics 标尺，LVEF 打印出的将是真实物理世界百分比误差范围 (如 5.12%)
    # =========================================================================
    print(f"\n [多头有监督盲测综合报告] ")
    if all_labels_gls is not None:
        # 官方 Task 2 核心指标为 AUC，此处 Macro Acc 保持与 AUC 同步作为监测指标
        print(f" GLS -> AUC: {results.get('gls_classifier_auc_roc', 0.0):.4f}")

    # 建立保存路径：直接存放在你配置输出的根目录文件夹下
    csv_output_dir = os.path.join(cfg.inference.output_dir.format(exp_name=cfg.inference.exp_name), "logs")
    os.makedirs(csv_output_dir, exist_ok=True)
    csv_file_path = os.path.join(csv_output_dir, "official_val_raw_metrics.csv")

    # 检查文件是否为初次创建，如果是则后续写入需要初始化表头
    file_exists = os.path.isfile(csv_file_path)

    with open(csv_file_path, mode="a", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        
        if not file_exists:
            # csv_writer.writerow(["step", "gls_auc", "gls_best_thre", "gls_sen@90spe", "gls_bal_acc", "gls_auprc", "gls_f1", "gls_n", "gls_n_positive", 
            #                         "lvef_mae", "lvef_rmse", "lvef_pearson_r", "lvef_n"])
            csv_writer.writerow(["gls_auc", "gls_best_thre", "gls_sen@90spe", "gls_bal_acc", "gls_auprc", "gls_f1", "gls_n", "gls_n_positive", 
                                    ])
        
        # 【精准联动】：直接从 results 字典里获取最安全的数值写入 CSV
        csv_writer.writerow([
            # step_idx,
            f"{results.get('gls_classifier_auc_roc', 0.0):.6f}",
            f"{results.get('gls_best_thresh', 0.0):.6f}",
            f"{results.get('gls_sensitivity_at_90_specificity', 0.0):.6f}",
            f"{results.get('gls_balanced_accuracy', 0.0):.6f}",
            f"{results.get('gls_auprc', 0.0):.6f}",
            f"{results.get('gls_f1', 0.0):.6f}",
            results.get('gls_n', 0),                  # 样本数，保持整数
            results.get('gls_n_positive', 0.0),       # 正样本数，通常为整数
            # f"{results.get('lvef_mae', 0.0):.6f}",
            # f"{results.get('lvef_rmse', 0.0):.6f}",
            # f"{results.get('lvef_pearson_r', 0.0):.6f}",
            # results.get('lvef_n', 0),                  # 样本数，保持整数
        ])


    print(f" [CSV Logger] Raw evaluation values safely dumped to: {csv_file_path}")


def main(args):
    cfg = setup(args)

    task2_path = cfg.inference.task2_checkpoint_path 
    logger.info(f"[LOAD] Loading Task 2 golden weights to initialize feature space: {task2_path}")
    
    task2_chkpt = torch.load(task2_path, map_location="cpu", weights_only=False)
    state_dict = task2_chkpt["model"] if "model" in task2_chkpt else task2_chkpt


    model = LoRAFeatureDistill(cfg, rank=cfg.optim_distill.rank, alpha=cfg.optim_distill.alpha).to(torch.device("cuda"))

    # strict=False is mandatory to allow new _tox and tox_classifier to stay randomly initialized
    model.load_state_dict(state_dict, strict=False)


    if torch.cuda.device_count() > 1 and args.world_size > 1:
        model.prepare_for_distributed_training()
    else:
        # 单卡时只用普通模式
        pass

    logger.info("Model:\n{}".format(model))

    # =========================================================================
    # 核心修改：KNN 无论是训练集还是验证集，都使用完全一致的、纯净的【无增强处理器】
    # 1. 尺寸必须固定为 DINOv2 的标准尺寸 (224x224)
    # 2. 必须死守 DINOv2 官方 ImageNet 归一化参数，移除你之前统计的自定义均值方差
    # 3. 严禁插入任何随机裁剪、旋转或颜色抖动
    # =========================================================================
    knn_preprocess = T.Compose([
        T.ToPILImage(),
        T.Resize((cfg.inference.transform.img_size, cfg.inference.transform.img_size)),  # 统一缩放到标准尺寸，不使用 CenterCrop 避免裁剪掉心脏边缘
        T.ToTensor(),
        T.Normalize(mean=cfg.inference.transform.dino_mean, std=cfg.inference.transform.dino_std)
    ])
        
    knn_valid_dataset = build_dataset_val_online( # online
        cfg=cfg,
        dicom_root=cfg.inference.dicom_root,
        transform=knn_preprocess,
        label_csv_path=cfg.inference.label_csv_path,
        labelLVEF_csv_path=cfg.inference.labelLVEF_csv_path,
        num_frames_per_cycle=cfg.inference.num_frames_per_cycle,
        max_cycles=cfg.inference.max_cycles,
    )

    knn_valid_loader = torch.utils.data.DataLoader(
        knn_valid_dataset,
        collate_fn=collate_fn_knn,
        batch_size=cfg.inference.batch_size_per_gpu,  
        shuffle=False,
        drop_last=False,
        num_workers=cfg.inference.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )

    eval_results = do_test(cfg, model, knn_valid_loader)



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


