# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
import gc
import argparse
import logging
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# import albumentations as A
# from albumentations.pytorch import ToTensorV2
# import tqdm
from tqdm import tqdm
import torch
# torch.cuda.set_device(0)

from dinov2.utils.config import setup

from dinov2.train.ssl_meta_arch import LoRAFeatureDistill

from dinov2.datasets import EchoRiskKNNViewDataset_online
# from torch.cuda.amp import autocast

import torchvision.transforms as T
import random
import numpy as np
import csv
from pathlib import Path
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
    # output["labels"] = torch.stack([s["labels"] for s in samples_list])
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


def do_infer_submit(cfg, model, knn_inference_loader):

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
    all_preds_lvef = []

    # --- 1. 提前读取任务配置，获取 fallback 值 ---
    raw_task_id = os.environ.get("TASK_ID")
    if raw_task_id is None:
        raise RuntimeError("error: TASK_ID environment variable is missing!")
    task_id = int(raw_task_id)

    TASK_CONFIGS = {
        1: {"col": "lvef_pred", "min": 0.0, "max": 100.0, "fallback": 55.0},
        2: {"col": "dysfunction_pred", "min": 0.0, "max": 1.0, "fallback": 0.5},
        3: {"col": "cardiotoxicity_pred", "min": 0.0, "max": 1.0, "fallback": 0.5},
    }
    config = TASK_CONFIGS[task_id]
    fallback_val = config["fallback"]

    # 初始化推理阶段的错误计数
    n_fallback = 0

    with torch.no_grad():
        for batch in tqdm(knn_inference_loader, desc="Model Online Inferenceing"):
            # 收集官方评估所需的病人身份及时间节点元数据
            all_patient_ids.extend(batch["patient_ids"])
            all_timepoints.extend(batch["timepoints"])

            try:
                # 核心防御：将 batch 字典中所有的 Tensor 自动成批搬运到当前 GPU
                batch = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # --- LVEF 回归计算 (对应官方 Task 1) ---
                preds_lvef = model.predict_lvef_inference(batch)  # 包含 Max/Min 轮廓锚定的完全体特征推理
                all_preds_lvef.append(preds_lvef.detach().cpu() * 100.0)

                # 核心防御：显式斩断迭代变量引用，强制释放大视频 Tensor 的内存空间
                del batch

            except Exception as e:
                # 打印单例失败警告
                print(f"Warning: Case ({pid}, {tp}) inference failed with error {e}. Using fallback.", flush=True)
                
                # 直接追加 fallback 值到列表，确保数据对齐
                all_preds_lvef.append(fallback_val)
                n_fallback += 1

        # 循环结束后统一做一次大体积垃圾回收
        gc.collect()
        torch.cuda.empty_cache()
    # 转换为主内存大矩阵合并
    def safe_cat_numpy(tensor_list):
        return torch.cat(tensor_list).numpy() if tensor_list else None

    all_preds_lvef = safe_cat_numpy(all_preds_lvef)

    # =========================================================================
    # 【使用官方 Evaluation 库进行指标对接】
    # =========================================================================
    # 乘回 100.0 并使用 np.clip 强行裁剪越界值，确保 100% 满足官方 [0, 100] 的校验规则
    raw_preds_scaled = [float(p) * 1.0 for p in all_preds_lvef]
    clipped_preds_scaled = np.clip(raw_preds_scaled, 0.0, 100.0).tolist()

    # --- 官方 Task 1: LVEF Regression ---

    OUTPUT_DIR = Path("/output")
    OUTPUT_PATH = OUTPUT_DIR / "predictions.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_total = len(all_patient_ids)

    with OUTPUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "timepoint", config["col"]])
        writer.writeheader()

        for idx in range(n_total):
            pid = all_patient_ids[idx]
            tp = all_timepoints[idx]
            
            try:
                val = float(clipped_preds_scaled[idx])

                if not (config["min"] <= val <= config["max"]):
                    print(f"Warning: Case ({pid}, {tp}) pred {val} out of range. Using fallback.", flush=True)
                    val = fallback_val
                    # 如果之前推理没报错但这里超限，继续累加计数
                    if clipped_preds_scaled[idx] != fallback_val:
                        n_fallback += 1

            except Exception as e:
                print(f"Warning: Case ({pid}, {tp}) failed with error {e}. Using fallback.", flush=True)
                val = fallback_val
                n_fallback += 1

            writer.writerow({
                "patient_id": pid,
                "timepoint": tp,
                config["col"]: val
            })

    print(f">> Wrote {n_total} predictions to {OUTPUT_PATH} ({n_fallback} used fallback).", flush=True)
    
    return results

def main(args):
    cfg = setup(args)

    task1_path = cfg.inference.task1_checkpoint_path 
    logger.info(f"[LOAD] Loading Task 1 golden weights to initialize feature space: {task1_path}")
    
    task1_chkpt = torch.load(task1_path, map_location="cpu", weights_only=False)
    state_dict = task1_chkpt["model"] if "model" in task1_chkpt else task1_chkpt


    model = LoRAFeatureDistill(cfg, rank=cfg.optim_distill.rank, alpha=cfg.optim_distill.alpha).to(torch.device("cuda"))

    # strict=False is mandatory to allow new _tox and tox_classifier to stay randomly initialized
    msg = model.load_state_dict(state_dict, strict=False)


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
        prefetch_factor=1,
        persistent_workers=False
    )

    # eval_results = do_test(cfg, model, knn_valid_loader)
    eval_results = do_infer_submit(cfg, model, knn_valid_loader)
    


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

    args.config_file = "/app/dino_v2/dinov2/configs/train/vitb14_echorisk_repeat.yaml"

    main(args)


