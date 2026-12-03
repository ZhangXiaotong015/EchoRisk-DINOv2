import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from dinov2.utils.config import setup
import argparse
import pydicom
import ast
import random
import torchvision.transforms as T

def parse_indices(x):
    """把 '[7, 52, 97]' 或 '[2]' 或 '[]' 解析成 list[int]"""
    if pd.isna(x) or x == '' or x == '[]':
        return []
    if isinstance(x, list):
        return x
    return list(ast.literal_eval(x))

def load_dicom_frames(dicom_path):
    """极致高速版：只读盘不执行任何多余计算，死守高压缩比 uint8 格式"""
    import pydicom
    import numpy as np
    import os
    
    # 🌟 核心修正：加入铜墙铁壁般的路径安全防御线
    # 如果路径是 None，或者物理磁盘上根本不存在这个视频文件，直接返回 None，绝不报致命错！
    if dicom_path is None or not os.path.exists(dicom_path):
        return None
        
    ds = pydicom.dcmread(dicom_path)
    return ds.pixel_array.astype(np.uint8)

def pair_cycles_a2c(row):
    a2c_ed = parse_indices(row["a2c_pred_ed_idx"])
    a2c_es = parse_indices(row["a2c_pred_es_idx"])
    if len(a2c_ed) == len(a2c_es) + 1:
        a2c_ed = a2c_ed[:-1]
    elif len(a2c_es) == len(a2c_ed) + 1:
        a2c_es = a2c_es[1:]
    n_cycles = min(len(a2c_ed), len(a2c_es))
    return a2c_ed[:n_cycles], a2c_es[:n_cycles]

def align_a4c_to_a2c_cycles(a4c_ed_list, a4c_es_list, a2c_ed_list, a2c_es_list):
    if len(a4c_ed_list) == 0 or len(a4c_es_list) == 0:
        return None, None
    a4c_ed_arr, a4c_es_arr = np.array(a4c_ed_list), np.array(a4c_es_list)
    aligned_ed, aligned_es = [], []
    for ed_a2c, es_a2c in zip(a2c_ed_list, a2c_es_list):
        aligned_ed.append(int(a4c_ed_arr[np.argmin(np.abs(a4c_ed_arr - ed_a2c))]))
        aligned_es.append(int(a4c_es_arr[np.argmin(np.abs(a4c_es_arr - es_a2c))]))
    return aligned_ed, aligned_es

def sample_between(ed_idx, es_idx, num_frames, max_len):
    """
    在 [ed_idx, es_idx] 区间内均匀采样 num_frames 个帧索引。
    如果 es_idx <= ed_idx，则退化为单点或很短区间。
    max_len 用于 clip 到视频长度范围内。
    """
    ed_idx = int(ed_idx)
    es_idx = int(es_idx)
    start = max(0, min(ed_idx, max_len - 1))
    end = max(0, min(es_idx, max_len - 1))
    if end <= start:
        # 退化情况：就重复 start
        return [start] * num_frames
    indices = np.linspace(start, end, num_frames)
    indices = np.clip(indices, 0, max_len - 1).astype(int).tolist()
    return indices

def extract_and_save_indices_to_csv_EDESInEachGroup(cfg, csv_path, dicom_root, output_dir, num_frames=8, max_cycles=2, n_groups=10):
    df = pd.read_csv(csv_path)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="离线生成人类可读的 CSV 时序索引"):
        pid = row["patient_id"]
        tpt = row["timepoint"]
        case_folder = row['patient_id']
        time_folder = row['timepoint']
        
        # 构建一模一样的文件夹层次结构
        target_folder_dir = os.path.join(output_dir, case_folder, time_folder)
        os.makedirs(target_folder_dir, exist_ok=True)
        save_path = os.path.join(target_folder_dir, "keyframes_indices.csv")
        
        if os.path.exists(save_path):
            continue
            
        a2c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a2c"]) if isinstance(row["video_a2c"], str) and row["video_a2c"] != "" else None
        a4c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a4c"]) if isinstance(row["video_a4c"], str) and row["video_a4c"] != "" else None
        
        # 只提取 Shape 获取总帧数，CPU 绝不执行多余运算
        a2c_frames_raw = load_dicom_frames(a2c_full_path)
        a4c_frames_raw = load_dicom_frames(a4c_full_path)
        T2 = a2c_frames_raw.shape[0] if a2c_frames_raw is not None else 0
        T4 = a4c_frames_raw.shape[0] if a4c_frames_raw is not None else 0

        # 多视角主轴弹性降级逻辑
        a2c_ed_list, a2c_es_list = [], []
        if a2c_frames_raw is not None:
            a2c_ed_list, a2c_es_list = pair_cycles_a2c(row)

        a4c_ed_raw = parse_indices(row["a4c_pred_ed_idx"])
        a4c_es_raw = parse_indices(row["a4c_pred_es_idx"])
        if len(a4c_ed_raw) == len(a4c_es_raw) + 1: a4c_ed_raw = a4c_ed_raw[:-1]
        elif len(a4c_es_raw) == len(a4c_ed_raw) + 1: a4c_es_raw = a4c_es_raw[1:]

        if len(a2c_ed_list) > 0 and a2c_frames_raw is not None:
            n_cycles = min(len(a2c_ed_list), max_cycles)
            a2c_ed_list, a2c_es_list = a2c_ed_list[:n_cycles], a2c_es_list[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = align_a4c_to_a2c_cycles(a4c_ed_raw, a4c_es_raw, a2c_ed_list, a2c_es_list)
            using_a4c_as_master = False
        elif len(a4c_ed_raw) > 0 and a4c_frames_raw is not None:
            n_cycles = min(len(a4c_ed_raw), max_cycles)
            a4c_ed_raw, a4c_es_raw = a4c_ed_raw[:n_cycles], a4c_es_raw[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = a4c_ed_raw, a4c_es_raw
            using_a4c_as_master = True
        else:
            continue

        csv_rows = []
        for g in range(n_groups):
            for i in range(n_cycles):
                row_dict = {"group_idx": g, "cycle_idx": i}
                
                # 🌟 核心防线：第 0 组保持绝对纯净用于验证集，其余组激活安全临床时序抖动
                jitter_range = (-1, 1) if g > 0 else (0, 0)
                
                # ---- A2C 时序处理 ----
                if a2c_frames_raw is not None and not using_a4c_as_master:
                    ed_j = max(0, min(T2 - 1, a2c_ed_list[i] + random.randint(*jitter_range)))
                    es_j = max(0, min(T2 - 1, a2c_es_list[i] + random.randint(*jitter_range)))
                    if ed_j >= es_j and a2c_ed_list[i] < a2c_es_list[i]: ed_j, es_j = a2c_ed_list[i], a2c_es_list[i]
                    idx2_list = list(sample_between(ed_j, es_j, num_frames, T2))
                    for f_idx, val in enumerate(idx2_list): row_dict[f"a2c_f{f_idx}"] = int(val)
                elif a2c_frames_raw is not None and using_a4c_as_master:
                    a2c_ed_back, a2c_es_back = align_a4c_to_a2c_cycles(parse_indices(row["a2c_pred_ed_idx"]), parse_indices(row["a2c_pred_es_idx"]), a4c_ed_raw, a4c_es_raw)
                    if a2c_ed_back is not None:
                        ed_j = max(0, min(T2 - 1, a2c_ed_back[i] + random.randint(*jitter_range)))
                        es_j = max(0, min(T2 - 1, a2c_es_back[i] + random.randint(*jitter_range)))
                        if ed_j >= es_j and a2c_ed_back[i] < a2c_es_back[i]: ed_j, es_j = a2c_ed_back[i], a2c_es_back[i]
                        idx2_list = list(sample_between(ed_j, es_j, num_frames, T2))
                        for f_idx, val in enumerate(idx2_list): row_dict[f"a2c_f{f_idx}"] = int(val)
                    else:
                        for f_idx in range(num_frames): row_dict[f"a2c_f{f_idx}"] = -1
                else:
                    for f_idx in range(num_frames): row_dict[f"a2c_f{f_idx}"] = -1

                # ---- A4C 时序处理 ----
                if a4c_frames_raw is not None and a4c_ed_aligned is not None:
                    ed_j = max(0, min(T4 - 1, a4c_ed_aligned[i] + random.randint(*jitter_range)))
                    es_j = max(0, min(T4 - 1, a4c_es_aligned[i] + random.randint(*jitter_range)))
                    if ed_j >= es_j and a4c_ed_aligned[i] < a4c_es_aligned[i]: ed_j, es_j = a4c_ed_aligned[i], a4c_es_aligned[i]
                    idx4_list = list(sample_between(ed_j, es_j, num_frames, T4))
                    for f_idx, val in enumerate(idx4_list): row_dict[f"a4c_f{f_idx}"] = int(val)
                else:
                    for f_idx in range(num_frames): row_dict[f"a4c_f{f_idx}"] = -1

                csv_rows.append(row_dict)

        out_df = pd.DataFrame(csv_rows)
        out_df.to_csv(save_path, index=False)

def extract_and_save_indices_to_csv(cfg, csv_path, dicom_root, output_dir, num_frames=8, max_cycles=2, n_groups=10):
    """
    终极多模态解耦版：离线计算帧索引（_f）与解剖学状态标签（_s）
    
    10组划分逻辑：
    - g == 0: 绝对精准的收缩期等分，不带任何抖动，包含绝对端点 ED/ES。
    - 1 <= g <= 4: 大范围时序滑动窗口，引入舒张期帧，ED/ES 在序列内部漂移。
    - g >= 5: 彻底丢弃周期，100% 模拟最终推理阶段的【全局等距离盲抽】。
    
    体积：~1.5KB。
    """

    df = pd.read_csv(csv_path)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="离线生成解剖提示词 CSV 索引"):
        pid = row["patient_id"]
        tpt = row["timepoint"]
        case_folder = row['patient_id']
        time_folder = row['timepoint']
        
        # 1. 建立和原数据集一模一样的文件夹层次结构
        target_folder_dir = os.path.join(output_dir, case_folder, time_folder)
        os.makedirs(target_folder_dir, exist_ok=True)
        save_path = os.path.join(target_folder_dir, "keyframes_indices.csv")
        
        if os.path.exists(save_path):
            continue
            
        a2c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a2c"]) if isinstance(row["video_a2c"], str) and row["video_a2c"] != "" else None
        a4c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a4c"]) if isinstance(row["video_a4c"], str) and row["video_a4c"] != "" else None
        
        # 只提取 Shape 获取总帧数，CPU 绝不执行多余计算
        a2c_frames_raw = load_dicom_frames(a2c_full_path)
        a4c_frames_raw = load_dicom_frames(a4c_full_path)
        T2 = a2c_frames_raw.shape[0] if a2c_frames_raw is not None else 0
        T4 = a4c_frames_raw.shape[0] if a4c_frames_raw is not None else 0

        # 多视角主轴弹性降级逻辑
        a2c_ed_list, a2c_es_list = [], []
        if a2c_frames_raw is not None:
            a2c_ed_list, a2c_es_list = pair_cycles_a2c(row)

        a4c_ed_raw = parse_indices(row["a4c_pred_ed_idx"])
        a4c_es_raw = parse_indices(row["a4c_pred_es_idx"])
        if len(a4c_ed_raw) == len(a4c_es_raw) + 1: a4c_ed_raw = a4c_ed_raw[:-1]
        elif len(a4c_es_raw) == len(a4c_ed_raw) + 1: a4c_es_raw = a4c_es_raw[1:]

        if len(a2c_ed_list) > 0 and a2c_frames_raw is not None:
            n_cycles = min(len(a2c_ed_list), max_cycles)
            a2c_ed_list, a2c_es_list = a2c_ed_list[:n_cycles], a2c_es_list[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = align_a4c_to_a2c_cycles(a4c_ed_raw, a4c_es_raw, a2c_ed_list, a2c_es_list)
            using_a4c_as_master = False
        elif len(a4c_ed_raw) > 0 and a4c_frames_raw is not None:
            n_cycles = min(len(a4c_ed_raw), max_cycles)
            a4c_ed_raw, a4c_es_raw = a4c_ed_raw[:n_cycles], a4c_es_raw[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = a4c_ed_raw, a4c_es_raw
            using_a4c_as_master = True
        else:
            continue

        csv_rows = []
        for g in range(n_groups):
            for i in range(n_cycles):
                row_dict = {
                    "group_idx": g,
                    "cycle_idx": i,
                }
                
                # -----------------------------------------------------------------
                # 【核心逻辑区】：根据当前组别（g）动态选择采样矩阵，并精准打上 ED/ES 标签
                # -----------------------------------------------------------------
                
                # ---- A2C 视角处理 ----
                if a2c_full_path is not None:
                    # 抓取未受任何干扰的真实临床黄金 ED/ES 帧号作为基准线
                    true_ed_2 = a2c_ed_list[i] if not using_a4c_as_master and len(a2c_ed_list) > i else -999
                    true_es_2 = a2c_es_list[i] if not using_a4c_as_master and len(a2c_es_list) > i else -999
                    
                    if using_a4c_as_master:
                        # 降级处理：A4C为主轴，通过对齐找回 A2C 的真实极值点
                        a2c_ed_back, a2c_es_back = align_a4c_to_a2c_cycles(parse_indices(row["a2c_pred_ed_idx"]), parse_indices(row["a2c_pred_es_idx"]), a4c_ed_raw, a4c_es_raw)
                        true_ed_2 = a2c_ed_back[i] if a2c_ed_back else -999
                        true_es_2 = a2c_es_back[i] if a2c_es_back else -999

                    # 分组段落处理
                    if g == 0:
                        # 第一段：教科书精准组
                        idx2_list = list(sample_between(true_ed_2, true_es_2, num_frames, T2)) if true_ed_2 != -999 else []
                    elif 1 <= g <= 4:
                        # 第二段：大范围时序滑行组（允许边界产生 ±3 到 ±5 帧的大幅度震荡）
                        j_range = (-5, 5)
                        ed_j = max(0, min(T2 - 1, true_ed_2 + random.randint(*j_range))) if true_ed_2 != -999 else -999
                        es_j = max(0, min(T2 - 1, true_es_2 + random.randint(*j_range))) if true_es_2 != -999 else -999
                        if ed_j >= es_j and true_ed_2 < true_es_2: ed_j, es_j = true_ed_2, true_es_2
                        idx2_list = list(sample_between(ed_j, es_j, num_frames, T2)) if ed_j != -999 else []
                    else:
                        # 第三段：100% 模拟推理的【全局等距离盲抽】（在 0 到 T2-1 之间均匀平分）
                        start_blind = random.randint(0, max(0, min(4, T2 - num_frames)))
                        idx2_list = list(np.linspace(start_blind, T2 - 1, num_frames, dtype=int))

                    # 写入 CSV 并动态打上状态码
                    if len(idx2_list) > 0:
                        for f_idx, val in enumerate(idx2_list):
                            row_dict[f"a2c_f{f_idx}"] = int(val)
                            # 🌟 核心高亮：1=ED, 2=ES, 0=过渡
                            if int(val) == true_ed_2: row_dict[f"a2c_s{f_idx}"] = 1
                            elif int(val) == true_es_2: row_dict[f"a2c_s{f_idx}"] = 2
                            else: row_dict[f"a2c_s{f_idx}"] = 0
                    else:
                        for f_idx in range(num_frames):
                            row_dict[f"a2c_f{f_idx}"] = -1
                            row_dict[f"a2c_s{f_idx}"] = 0
                else:
                    for f_idx in range(num_frames):
                        row_dict[f"a2c_f{f_idx}"] = -1
                        row_dict[f"a2c_s{f_idx}"] = 0

                # ---- A4C 视角处理 ----
                if a4c_full_path is not None and a4c_ed_aligned is not None:
                    true_ed_4 = a4c_ed_aligned[i]
                    true_es_4 = a4c_es_aligned[i]

                    if g == 0:
                        idx4_list = list(sample_between(true_ed_4, true_es_4, num_frames, T4))
                    elif 1 <= g <= 4:
                        j_range = (-5, 5)
                        ed_j = max(0, min(T4 - 1, true_ed_4 + random.randint(*j_range)))
                        es_j = max(0, min(T4 - 1, true_es_4 + random.randint(*j_range)))
                        if ed_j >= es_j and true_ed_4 < true_es_4: ed_j, es_j = true_ed_4, true_es_4
                        idx4_list = list(sample_between(ed_j, es_j, num_frames, T4))
                    else:
                        start_blind = random.randint(0, max(0, min(4, T4 - num_frames)))
                        idx4_list = list(np.linspace(start_blind, T4 - 1, num_frames, dtype=int))

                    for f_idx, val in enumerate(idx4_list):
                        row_dict[f"a4c_f{f_idx}"] = int(val)
                        # 🌟 核心高亮：1=ED, 2=ES, 0=过渡
                        if int(val) == true_ed_4: row_dict[f"a4c_s{f_idx}"] = 1
                        elif int(val) == true_es_4: row_dict[f"a4c_s{f_idx}"] = 2
                        else: row_dict[f"a4c_s{f_idx}"] = 0
                else:
                    for f_idx in range(num_frames):
                        row_dict[f"a4c_f{f_idx}"] = -1
                        row_dict[f"a4c_s{f_idx}"] = 0

                csv_rows.append(row_dict)

        # 5. 保存纯文本 CSV
        out_df = pd.DataFrame(csv_rows)
        out_df.to_csv(save_path, index=False)


def load_dicom_frames_clean(dicom_path):
    """
    自适应通道读取：统一剥离多余颜色通道，死守最纯净的 3 维 (T, H, W) uint8 灰度帧
    """
    if not dicom_path or not os.path.exists(dicom_path):
        return None
    ds = pydicom.dcmread(dicom_path)
    arr = ds.pixel_array.astype(np.uint8)
    if arr.ndim == 4 and arr.shape[-1] == 3:
        arr = arr[:, :, :, 0] 
    return arr

def do_granular_tensor_solidification_old(cfg, csv_path, dicom_root, output_dir, num_frames=8, max_cycles=2, n_groups=10):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    
    g_size = 224
    
    # 🌟 核心修正 1：离线端处理器彻底瘦身！只缩放尺寸，绝对不转 float32，绝对不做归一化！
    # 这样大面积纯黑背景的整数特征能够被无损 ZIP 算法完美压缩！
    pure_resize_processor = T.Compose([
        T.ToPILImage(),
        T.Resize((g_size, g_size))
    ])

    for _, row in tqdm(df.iterrows(), total=len(df), desc="离线固化 224 规格 uint8 分块张量"):
        pid = row["patient_id"]
        tpt = row["timepoint"]
        case_folder = row['patient_id']
        time_folder = row['timepoint']
        
        target_folder_dir = os.path.join(output_dir, case_folder, time_folder)
        os.makedirs(target_folder_dir, exist_ok=True)
        
        # 完备性检查：如果该 Exam 的最后一组 group_9 完好，说明已经处理过，直接跳过
        if os.path.exists(os.path.join(target_folder_dir, "group_9.pth")):
            continue
            
        a2c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a2c"]) if isinstance(row["video_a2c"], str) and row["video_a2c"] != "" else None
        a4c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a4c"]) if isinstance(row["video_a4c"], str) and row["video_a4c"] != "" else None
        
        a2c_video = load_dicom_frames_clean(a2c_full_path)
        a4c_video = load_dicom_frames_clean(a4c_full_path)
        
        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        a2c_ed_list, a2c_es_list = [], []
        if a2c_video is not None: 
            a2c_ed_list, a2c_es_list = pair_cycles_a2c(row)

        a4c_ed_raw = parse_indices(row["a4c_pred_ed_idx"])
        a4c_es_raw = parse_indices(row["a4c_pred_es_idx"])
        if len(a4c_ed_raw) == len(a4c_es_raw) + 1: a4c_ed_raw = a4c_ed_raw[:-1]
        elif len(a4c_es_raw) == len(a4c_ed_raw) + 1: a4c_es_raw = a4c_es_raw[1:]

        if len(a2c_ed_list) > 0 and a2c_video is not None:
            n_cycles = min(len(a2c_ed_list), max_cycles)
            a2c_ed_list, a2c_es_list = a2c_ed_list[:n_cycles], a2c_es_list[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = align_a4c_to_a2c_cycles(a4c_ed_raw, a4c_es_raw, a2c_ed_list, a2c_es_list)
            using_a4c_as_master = False
        elif len(a4c_ed_raw) > 0 and a4c_video is not None:
            n_cycles = min(len(a4c_ed_raw), max_cycles)
            a4c_ed_raw, a4c_es_raw = a4c_ed_raw[:n_cycles], a4c_es_raw[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = a4c_ed_raw, a4c_es_raw
            using_a4c_as_master = True
        else:
            continue

        for g in range(n_groups):
            a2c_group_tensors = []
            a4c_group_tensors = []
            a2c_group_statuses = []
            a4c_group_statuses = []
            
            jitter_range = (-5, 5) if 1 <= g <= 4 else (0, 0)
            
            for i in range(n_cycles):
                # ---- A2C 视角切片 ----
                f2_t_list, f2_s_list = [], []
                if a2c_video is not None:
                    true_ed_2 = a2c_ed_list[i] if not using_a4c_as_master and len(a2c_ed_list) > i else -999
                    true_es_2 = a2c_es_list[i] if not using_a4c_as_master and len(a2c_es_list) > i else -999
                    if using_a4c_as_master:
                        a2c_ed_back, a2c_es_back = align_a4c_to_a2c_cycles(parse_indices(row["a2c_pred_ed_idx"]), parse_indices(row["a2c_pred_es_idx"]), a4c_ed_raw, a4c_es_raw)
                        true_ed_2 = a2c_ed_back[i] if a2c_ed_back and len(a2c_ed_back) > i else -999
                        true_es_2 = a2c_es_back[i] if a2c_es_back and len(a2c_es_back) > i else -999

                    if g == 0: idx2 = list(sample_between(true_ed_2, true_es_2, num_frames, T2)) if true_ed_2 != -999 else []
                    elif 1 <= g <= 4:
                        ed_j = max(0, min(T2 - 1, true_ed_2 + random.randint(*jitter_range))) if true_ed_2 != -999 else -999
                        es_j = max(0, min(T2 - 1, true_es_2 + random.randint(*jitter_range))) if true_es_2 != -999 else -999
                        if ed_j >= es_j and true_ed_2 < true_es_2: ed_j, es_j = true_ed_2, true_es_2
                        idx2 = list(sample_between(ed_j, es_j, num_frames, T2)) if ed_j != -999 else []
                    else:
                        start_blind = random.randint(0, max(0, min(4, T2 - num_frames)))
                        idx2 = list(np.linspace(start_blind, T2 - 1, num_frames, dtype=int))

                    if len(idx2) > 0:
                        for val in idx2:
                            img_3c = np.stack([a2c_video[int(val)]] * 3, axis=-1).astype(np.uint8)
                            pil_resized = pure_resize_processor(img_3c)
                            # 🌟 核心提分修正 2：强行用 torch.from_numpy 转化为最极致的单字节 uint8 图像张量
                            f2_t_list.append(torch.from_numpy(np.array(pil_resized, dtype=np.uint8)))
                            f2_s_list.append(1 if int(val) == true_ed_2 else (2 if int(val) == true_es_2 else 0))
                    else:
                        for _ in range(num_frames):
                            f2_t_list.append(torch.zeros((g_size, g_size, 3), dtype=torch.uint8))
                            f2_s_list.append(0)
                else:
                    for _ in range(num_frames):
                        f2_t_list.append(torch.zeros((224, 224, 3), dtype=torch.uint8))
                        f2_s_list.append(0)

                # ---- A4C 视角切片 ----
                f4_t_list, f4_s_list = [], []
                if a4c_video is not None:
                    true_ed_4 = a4c_ed_raw[i] if using_a4c_as_master and len(a4c_ed_raw) > i else -999
                    true_es_4 = a4c_es_raw[i] if using_a4c_as_master and len(a4c_es_raw) > i else -999
                    if not using_a4c_as_master:
                        true_ed_4 = a4c_ed_aligned[i] if a4c_ed_aligned and len(a4c_ed_aligned) > i else -999
                        true_es_4 = a4c_es_aligned[i] if a4c_es_aligned and len(a4c_es_aligned) > i else -999

                    if g == 0: idx4 = list(sample_between(true_ed_4, true_es_4, num_frames, T4)) if true_ed_4 != -999 else []
                    elif 1 <= g <= 4:
                        ed_j = max(0, min(T4 - 1, true_ed_4 + random.randint(*jitter_range))) if true_ed_4 != -999 else -999
                        es_j = max(0, min(T4 - 1, true_es_4 + random.randint(*jitter_range))) if true_es_4 != -999 else -999
                        if ed_j >= es_j and true_ed_4 < true_es_4: ed_j, es_j = true_ed_4, true_es_4
                        idx4 = list(sample_between(ed_j, es_j, num_frames, T4)) if ed_j != -999 else []
                    else:
                        start_blind = random.randint(0, max(0, min(4, T4 - num_frames)))
                        idx4 = list(np.linspace(start_blind, T4 - 1, num_frames, dtype=int))

                    if len(idx4) > 0:
                        for val in idx4:
                            img_3c = np.stack([a4c_video[int(val)]] * 3, axis=-1).astype(np.uint8)
                            pil_resized = pure_resize_processor(img_3c)
                            f4_t_list.append(torch.from_numpy(np.array(pil_resized, dtype=np.uint8)))
                            f4_s_list.append(1 if int(val) == true_ed_4 else (2 if int(val) == true_es_4 else 0))
                    else:
                        for _ in range(num_frames):
                            f4_t_list.append(torch.zeros((g_size, g_size, 3), dtype=torch.uint8))
                            f4_s_list.append(0)
                else:
                    for _ in range(num_frames):
                        f4_t_list.append(torch.zeros((224, 224, 3), dtype=torch.uint8))
                        f4_s_list.append(0)

                # 堆叠出来的基础图像矩阵尺寸为: (N_cycles, T_frames, 224, 224, 3) 纯整数
                a2c_group_tensors.append(torch.stack(f2_t_list, dim=0))   
                a4c_group_tensors.append(torch.stack(f4_t_list, dim=0))
                a2c_group_statuses.append(torch.tensor(f2_s_list, dtype=torch.long)) 
                a4c_group_statuses.append(torch.tensor(f4_s_list, dtype=torch.long))

            # =========================================================================
            # 🌟 核心封装：每个组文件内只存当前组所需的 ~2M 的纯正 uint8 数据！
            # =========================================================================
            group_payload = {
                "n_cycles": int(n_cycles),
                "a2c_global_raw": torch.stack(a2c_group_tensors, dim=0), # 形状: (N, T, 224, 224, 3) 
                "a4c_global_raw": torch.stack(a4c_group_tensors, dim=0), # 形状: (N, T, 224, 224, 3)
                "a2c_status": torch.stack(a2c_group_statuses, dim=0),   # 形状: (N, T)
                "a4c_status": torch.stack(a4c_group_statuses, dim=0),   # 形状: (N, T)
            }
            
            group_save_path = os.path.join(target_folder_dir, f"group_{g}.pth")
            torch.save(group_payload, group_save_path, _use_new_zipfile_serialization=True, pickle_protocol=5)

def do_granular_tensor_solidification(cfg, csv_path, dicom_root, output_dir, num_frames=8, max_cycles=2, n_groups=10):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    
    g_size = 224
    
    # 纯净的 224 uint8 空间缩放拦截器
    pure_resize_processor = T.Compose([
        T.ToPILImage(),
        T.Resize((g_size, g_size))
    ])

    for _, row in tqdm(df.iterrows(), total=len(df), desc="精准逆向补齐单视角 uint8 分块"):
        pid = row["patient_id"]
        tpt = row["timepoint"]
        case_folder = row['patient_id']
        time_folder = row['timepoint']
        
        target_folder_dir = os.path.join(output_dir, case_folder, time_folder)
        os.makedirs(target_folder_dir, exist_ok=True)
        
        # =========================================================================
        # 【核心修改：断点精准补齐门控】
        # 检查当前患者目录下，是不是 10 个分块文件（group_0 到 group_9）全都完整存在。
        # 如果 10 个都在，说明你之前已经无损跑完了，秒级跳过，绝对不重复重写！
        # =========================================================================
        is_completed = True
        for g_check in range(n_groups):
            if not os.path.exists(os.path.join(target_folder_dir, f"group_{g_check}.pth")):
                is_completed = False
                break
                
        if is_completed:
            continue # 10个文件健全的完美多数派直接跳过，零开销！

        # 只有缺失分块的单视角少数派才会走到下面，开始精准补齐修复：
        a2c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a2c"]) if isinstance(row["video_a2c"], str) and row["video_a2c"] != "" else None
        a4c_full_path = os.path.join(dicom_root, case_folder, time_folder, row["video_a4c"]) if isinstance(row["video_a4c"], str) and row["video_a4c"] != "" else None
        
        a2c_video = load_dicom_frames_clean(a2c_full_path)
        a4c_video = load_dicom_frames_clean(a4c_full_path)
        
        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        # ---- A2C 原始周期解析 ----
        a2c_ed_list, a2c_es_list = [], []
        if a2c_video is not None: 
            a2c_ed_list, a2c_es_list = pair_cycles_a2c(row)

        # ---- A4C 原始周期解析 ----
        a4c_ed_raw = parse_indices(row["a4c_pred_ed_idx"])
        a4c_es_raw = parse_indices(row["a4c_pred_es_idx"])
        if len(a4c_ed_raw) == len(a4c_es_raw) + 1: a4c_ed_raw = a4c_ed_raw[:-1]
        elif len(a4c_es_raw) == len(a4c_ed_raw) + 1: a4c_es_raw = a4c_es_raw[1:]

        # 多轴降维自适应弹性对齐防御网
        if len(a2c_ed_list) > 0 and a2c_video is not None:
            n_cycles = min(len(a2c_ed_list), max_cycles)
            a2c_ed_list, a2c_es_list = a2c_ed_list[:n_cycles], a2c_es_list[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = align_a4c_to_a2c_cycles(a4c_ed_raw, a4c_es_raw, a2c_ed_list, a2c_es_list)
            using_a4c_as_master = False
        elif len(a4c_ed_raw) > 0 and a4c_video is not None:
            n_cycles = min(len(a4c_ed_raw), max_cycles)
            a4c_ed_raw, a4c_es_raw = a4c_ed_raw[:n_cycles], a4c_es_raw[:n_cycles]
            a4c_ed_aligned, a4c_es_aligned = a4c_ed_raw, a4c_es_raw
            using_a4c_as_master = True
        else:
            n_cycles = max_cycles
            using_a4c_as_master = False
            a4c_ed_aligned, a4c_es_aligned = None, None

        for g in range(n_groups):
            a2c_group_tensors = []
            a4c_group_tensors = []
            a2c_group_statuses = []
            a4c_group_statuses = []

            ############################
            a2c_group_indices = []
            a4c_group_indices = []
            #############################
            
            jitter_range = (-5, 5) if 1 <= g <= 4 else (0, 0)
            
            for i in range(n_cycles):
                # ---- 4.1 A2C 独立鲁棒固化区 ----
                f2_t_list, f2_s_list = [], []
                if a2c_video is not None and len(a2c_ed_list) > 0:
                    true_ed_2 = a2c_ed_list[i] if not using_a4c_as_master and len(a2c_ed_list) > i else -999
                    true_es_2 = a2c_es_list[i] if not using_a4c_as_master and len(a2c_es_list) > i else -999
                    if using_a4c_as_master:
                        a2c_ed_back, a2c_es_back = align_a4c_to_a2c_cycles(parse_indices(row["a2c_pred_ed_idx"]), parse_indices(row["a2c_pred_es_idx"]), a4c_ed_raw, a4c_es_raw)
                        true_ed_2 = a2c_ed_back[i] if a2c_ed_back and len(a2c_ed_back) > i else -999
                        true_es_2 = a2c_es_back[i] if a2c_es_back and len(a2c_es_back) > i else -999

                    if g == 0: idx2 = list(sample_between(true_ed_2, true_es_2, num_frames, T2)) if true_ed_2 != -999 else []
                    elif 1 <= g <= 4:
                        ed_j = max(0, min(T2 - 1, true_ed_2 + random.randint(*jitter_range))) if true_ed_2 != -999 else -999
                        es_j = max(0, min(T2 - 1, true_es_2 + random.randint(*jitter_range))) if true_es_2 != -999 else -999
                        if ed_j >= es_j and true_ed_2 < true_es_2: ed_j, es_j = true_ed_2, true_es_2
                        idx2 = list(sample_between(ed_j, es_j, num_frames, T2)) if ed_j != -999 else []
                    else:
                        start_blind = random.randint(0, max(0, min(4, T2 - num_frames)))
                        idx2 = list(np.linspace(start_blind, T2 - 1, num_frames, dtype=int))

                    if len(idx2) > 0:
                        for val in idx2:
                            img_3c = np.stack([a2c_video[int(val)]] * 3, axis=-1).astype(np.uint8)
                            pil_resized = pure_resize_processor(img_3c)
                            f2_t_list.append(torch.from_numpy(np.array(pil_resized, dtype=np.uint8)))
                            f2_s_list.append(1 if int(val) == true_ed_2 else (2 if int(val) == true_es_2 else 0))
                    else:
                        for _ in range(num_frames):
                            f2_t_list.append(torch.zeros((g_size, g_size, 3), dtype=torch.uint8))
                            f2_s_list.append(0)
                else:
                    if a2c_video is not None and g >= 5:
                        start_blind = random.randint(0, max(0, min(4, T2 - num_frames)))
                        idx2 = list(np.linspace(start_blind, T2 - 1, num_frames, dtype=int))
                        for val in idx2:
                            img_3c = np.stack([a2c_video[int(val)]] * 3, axis=-1).astype(np.uint8)
                            pil_resized = pure_resize_processor(img_3c)
                            f2_t_list.append(torch.from_numpy(np.array(pil_resized, dtype=np.uint8)))
                            f2_s_list.append(0)
                    else:
                        for _ in range(num_frames):
                            f2_t_list.append(torch.zeros((g_size, g_size, 3), dtype=torch.uint8))
                            f2_s_list.append(0)

                # ---- 4.2 A4C 独立鲁棒固化区 ----
                f4_t_list, f4_s_list = [], []
                if a4c_video is not None and (using_a4c_as_master or a4c_ed_aligned is not None):
                    true_ed_4 = a4c_ed_raw[i] if using_a4c_as_master and len(a4c_ed_raw) > i else -999
                    true_es_4 = a4c_es_raw[i] if using_a4c_as_master and len(a4c_es_raw) > i else -999
                    if not using_a4c_as_master:
                        true_ed_4 = a4c_ed_aligned[i] if a4c_ed_aligned and len(a4c_ed_aligned) > i else -999
                        true_es_4 = a4c_es_aligned[i] if a4c_es_aligned and len(a4c_es_aligned) > i else -999

                    if g == 0: idx4 = list(sample_between(true_ed_4, true_es_4, num_frames, T4)) if true_ed_4 != -999 else []
                    elif 1 <= g <= 4:
                        ed_j = max(0, min(T4 - 1, true_ed_4 + random.randint(*jitter_range))) if true_ed_4 != -999 else -999
                        es_j = max(0, min(T4 - 1, true_es_4 + random.randint(*jitter_range))) if true_es_4 != -999 else -999
                        if ed_j >= es_j and true_ed_4 < true_es_4: ed_j, es_j = true_ed_4, true_es_4
                        idx4 = list(sample_between(ed_j, es_j, num_frames, T4)) if ed_j != -999 else []
                    else:
                        start_blind = random.randint(0, max(0, min(4, T4 - num_frames)))
                        idx4 = list(np.linspace(start_blind, T4 - 1, num_frames, dtype=int))

                    if len(idx4) > 0:
                        for val in idx4:
                            img_3c = np.stack([a4c_video[int(val)]] * 3, axis=-1).astype(np.uint8)
                            pil_resized = pure_resize_processor(img_3c)
                            f4_t_list.append(torch.from_numpy(np.array(pil_resized, dtype=np.uint8)))
                            f4_s_list.append(1 if int(val) == true_ed_4 else (2 if int(val) == true_es_4 else 0))
                    else:
                        for _ in range(num_frames):
                            f4_t_list.append(torch.zeros((g_size, g_size, 3), dtype=torch.uint8))
                            f4_s_list.append(0)
                else:
                    if a4c_video is not None and g >= 5:
                        start_blind = random.randint(0, max(0, min(4, T4 - num_frames)))
                        idx4 = list(np.linspace(start_blind, T4 - 1, num_frames, dtype=int))
                        for val in idx4:
                            img_3c = np.stack([a4c_video[int(val)]] * 3, axis=-1).astype(np.uint8)
                            pil_resized = pure_resize_processor(img_3c)
                            f4_t_list.append(torch.from_numpy(np.array(pil_resized, dtype=np.uint8)))
                            f4_s_list.append(0)
                    else:
                        for _ in range(num_frames):
                            f4_t_list.append(torch.zeros((g_size, g_size, 3), dtype=torch.uint8))
                            f4_s_list.append(0)

                ################################################################
                # =========================
                # 保存 A2C indices
                # =========================
                if 'idx2' in locals() and len(idx2) > 0:
                    a2c_group_indices.append(
                        torch.tensor(idx2, dtype=torch.long)
                    )
                else:
                    a2c_group_indices.append(
                        torch.full(
                            (num_frames,),
                            -1,
                            dtype=torch.long
                        )
                    )
                # =========================
                # 保存 A4C indices
                # =========================
                if 'idx4' in locals() and len(idx4) > 0:
                    a4c_group_indices.append(
                        torch.tensor(idx4, dtype=torch.long)
                    )
                else:
                    a4c_group_indices.append(
                        torch.full(
                            (num_frames,),
                            -1,
                            dtype=torch.long
                        )
                    )

                ##############################################################

                a2c_group_tensors.append(torch.stack(f2_t_list, dim=0))   
                a4c_group_tensors.append(torch.stack(f4_t_list, dim=0))
                a2c_group_statuses.append(torch.tensor(f2_s_list, dtype=torch.long))
                a4c_group_statuses.append(torch.tensor(f4_s_list, dtype=torch.long))
                # group_payload = {"n_cycles": int(n_cycles),"a2c_global_raw": torch.stack(a2c_group_tensors, dim=0),"a4c_global_raw": torch.stack(a4c_group_tensors, dim=0),"a2c_status": torch.stack(a2c_group_statuses, dim=0),"a4c_status": torch.stack(a4c_group_statuses, dim=0),}
                group_payload = {
                    "n_cycles": int(n_cycles),
                    "a2c_global_raw": torch.stack(
                        a2c_group_tensors,
                        dim=0
                    ),
                    "a4c_global_raw": torch.stack(
                        a4c_group_tensors,
                        dim=0
                    ),
                    "a2c_status": torch.stack(
                        a2c_group_statuses,
                        dim=0
                    ),
                    "a4c_status": torch.stack(
                        a4c_group_statuses,
                        dim=0
                    ),
                    # =========================
                    # 新增：保存frame索引
                    # =========================
                    "a2c_indices": torch.stack(
                        a2c_group_indices,
                        dim=0
                    ),
                    "a4c_indices": torch.stack(
                        a4c_group_indices,
                        dim=0
                    ),
                }
                group_save_path = os.path.join(target_folder_dir, f"group_{g}.pth")
                torch.save(group_payload, group_save_path, _use_new_zipfile_serialization=True, pickle_protocol=5)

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

if __name__ == "__main__":

    args = get_args_parser(add_help=True).parse_args()
    args.config_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs", "train", "vitb14_echorisk.yaml",
    )

    cfg = setup(args)

    'trainset'
    # Build the training shards consumed by train.indices_root:
    #   <indices_root>/<patient_id>/<timepoint>/group_0..9.pth
    # Frame and cycle counts come from the YAML so the shards match what the dataset expects.
    do_granular_tensor_solidification(
        cfg=cfg,
        csv_path=cfg.train.csv_file,
        dicom_root=cfg.train.dicom_root,
        output_dir=cfg.train.indices_root,
        num_frames=cfg.train.num_frames_per_cycle,
        max_cycles=cfg.train.max_cycles,
        n_groups=10,
    )

    # # output_dir = "/mnt/d/EchoRisk/Task2_public/Task2/public/sampled_frames/train"

    # # extract_and_save_indices_to_csv(cfg, cfg.train.csv_file, cfg.train.dicom_root, output_dir, 
    # #                                         num_frames=cfg.train.num_frames_per_cycle, max_cycles=cfg.train.max_cycles, n_groups=10)
    
    # num_frames = 32 #16 #8 # per cycle
    # max_cycles = 2
    # n_groups = 10
    # output_dir = f"/mnt/d/EchoRisk/Task2_public/Task2/public/sharded_dino_tensors_{num_frames}FramesPerCycle/train"

    # do_granular_tensor_solidification(cfg, cfg.train.csv_file, cfg.train.dicom_root, output_dir, num_frames, max_cycles, n_groups)

    'valset'
    # output_dir = "/mnt/d/EchoRisk/Task2_public/Task2/public/sampled_frames/val"

    # extract_and_save_indices_to_csv(cfg, cfg.evaluation.csv_file, cfg.evaluation.dicom_root, output_dir, 
    #                                         num_frames=cfg.evaluation.num_frames_per_cycle, max_cycles=cfg.evaluation.max_cycles, n_groups=10)
    
    # Validation builds its keyframes online from evaluation.dicom_root, so no val shards are needed.
    # (evaluation.indices_root is not read by the code; it is kept in the YAML for reference only.)