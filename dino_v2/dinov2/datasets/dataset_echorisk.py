import os
import ast
import pandas as pd
import numpy as np
import pydicom
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import random
import math
import torchvision.transforms.functional as F
from torch.utils.data import WeightedRandomSampler
from torch.utils.data import Sampler
from PIL import Image
import gc


def parse_indices(x):
    """把 '[7, 52, 97]' 或 '[2]' 或 '[]' 解析成 list[int]"""
    if pd.isna(x) or x == '' or x == '[]':
        return []
    if isinstance(x, list):
        return x
    return list(ast.literal_eval(x))


def load_dicom_frames(dicom_path):
    """读取 DICOM，返回 (num_frames, H, W) 的 numpy 数组"""
    ds = pydicom.dcmread(dicom_path)
    # 假设是多帧 DICOM：PixelData -> (num_frames, H, W)
    # 🌟 唯一动作：直接拿原生的 uint8 矩阵
    arr = ds.pixel_array.astype(np.uint8)
    # # 归一化到 [0,1]
    # arr = arr - arr.min()
    # if arr.max() > 0:
    #     arr = arr / arr.max()
    return arr  # (T, H, W)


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


class EchoRiskMultiViewDataset_fromDICOM_EDES(Dataset):
    def __init__(
            self,
            cfg,  # 显式接收你的完整配置 yaml 对象
            csv_path,
            dicom_root,
            label_csv_path=None,
            num_frames_per_cycle=8,
            max_cycles=None,
            transform=None,  # 接收你的 base_transform (转PIL->旋转->抖动)
            **kwargs  # 动态接收多余参数
    ):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self.transform = transform if transform is not None else T.ToPILImage()

        # 安全地从 kwargs 或 cfg 提取全局/局部裁剪处理器
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]

        # 提取 DINOv2 官方均值和方差参数
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])

        # 1. 动态生成 Global 处理器
        self.image_processor_global = kwargs.get("image_processor_global", T.Compose([
            UltrasoundSafeRandomResizedCrop(
                size=cfg_t.get("img_size", 224),
                scale=cfg_t.get("global_scale", [0.6, 1.0]),
                max_black_ratio=0.35
            ),
            T.ToTensor(),
            T.Normalize(mean=dino_mean, std=dino_std)
        ]))

        # 2. 动态生成 Local 处理器
        self.image_processor_local = kwargs.get("image_processor_local", T.Compose([
            UltrasoundSafeRandomResizedCrop(
                size=96,
                scale=cfg_t.get("local_scale", [0.25, 0.5]),
                max_black_ratio=0.30
            ),
            T.ToTensor(),
            T.Normalize(mean=dino_mean, std=dino_std)
        ]))

        # 缓存输出尺寸，用于处理空数据时的零占位
        self.g_size = cfg_t.get("img_size", 224)
        self.l_size = 96

        # 方便按 (patient_id, timepoint) 索引
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

    def __len__(self):
        return len(self.samples)

    def _get_row(self, pid, tpt):
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1
        return rows.iloc[0]

    def _get_label(self, pid, tpt):
        if self.label_df is None:
            return None
        try:
            return float(self.label_df.loc[(pid, tpt), "lv_dysfunction"])
        except KeyError:
            raise KeyError(f"Label not found for patient: {pid}, timepoint: {tpt}")

    def _pair_cycles_a2c(self, row):
        a2c_ed = parse_indices(row["a2c_pred_ed_idx"])
        a2c_es = parse_indices(row["a2c_pred_es_idx"])
        if len(a2c_ed) == len(a2c_es) + 1:
            a2c_ed = a2c_ed[:-1]
        elif len(a2c_es) == len(a2c_ed) + 1:
            a2c_es = a2c_es[1:]
        n_cycles = min(len(a2c_ed), len(a2c_es))
        return a2c_ed[:n_cycles], a2c_es[:n_cycles]

    def _align_a4c_to_a2c_cycles(self, a4c_ed_list, a4c_es_list, a2c_ed_list, a2c_es_list):
        if len(a4c_ed_list) == 0 or len(a4c_es_list) == 0:
            return None, None
        a4c_ed_arr, a4c_es_arr = np.array(a4c_ed_list), np.array(a4c_es_list)
        aligned_ed, aligned_es = [], []
        for ed_a2c, es_a2c in zip(a2c_ed_list, a2c_es_list):
            aligned_ed.append(int(a4c_ed_arr[np.argmin(np.abs(a4c_ed_arr - ed_a2c))]))
            aligned_es.append(int(a4c_es_arr[np.argmin(np.abs(a4c_es_arr - es_a2c))]))
        return aligned_ed, aligned_es

    def __getitem__(self, idx):
        pid, tpt = self.samples[idx]
        row = self._get_row(pid, tpt)

        # 读取视频帧
        case_folder = row['patient_id']
        time_folder = row['timepoint']
        a2c_frames = load_dicom_frames(
            os.path.join(self.dicom_root, case_folder, time_folder, row["video_a2c"])) if isinstance(row["video_a2c"],
                                                                                                     str) and row[
                                                                                              "video_a2c"] != "" else None
        a4c_frames = load_dicom_frames(
            os.path.join(self.dicom_root, case_folder, time_folder, row["video_a4c"])) if isinstance(row["video_a4c"],
                                                                                                     str) and row[
                                                                                              "video_a4c"] != "" else None

        # ---------- 核心修改区 1：多视角弹性周期获取逻辑 ----------
        a2c_ed_list, a2c_es_list = [], []
        if a2c_frames is not None:
            a2c_ed_list, a2c_es_list = self._pair_cycles_a2c(row)

        a4c_ed_raw, a4c_es_raw = [], []
        if a4c_frames is not None:
            a4c_ed_raw = parse_indices(row["a4c_pred_ed_idx"])
            a4c_es_raw = parse_indices(row["a4c_pred_es_idx"])
            if len(a4c_ed_raw) == len(a4c_es_raw) + 1:
                a4c_ed_raw = a4c_ed_raw[:-1]
            elif len(a4c_es_raw) == len(a4c_ed_raw) + 1:
                a4c_es_raw = a4c_es_raw[1:]

        # 智能判定：优先使用 A2C 作为主轴；若 A2C 缺失则无缝降级切换至 A4C 作为主轴
        if len(a2c_ed_list) > 0 and a2c_frames is not None:
            n_cycles = len(a2c_ed_list)
            if self.max_cycles is not None:
                n_cycles = min(n_cycles, self.max_cycles)
                a2c_ed_list, a2c_es_list = a2c_ed_list[:n_cycles], a2c_es_list[:n_cycles]

            # A4C 帧向 A2C 对齐
            a4c_ed_aligned, a4c_es_aligned = self._align_a4c_to_a2c_cycles(a4c_ed_raw, a4c_es_raw, a2c_ed_list,
                                                                           a2c_es_list)
            using_a4c_as_master = False
        elif len(a4c_ed_raw) > 0 and a4c_frames is not None:
            n_cycles = len(a4c_ed_raw)
            if self.max_cycles is not None:
                n_cycles = min(n_cycles, self.max_cycles)
                a4c_ed_raw, a4c_es_raw = a4c_ed_raw[:n_cycles], a4c_es_raw[:n_cycles]

            # A4C 升级为主时间轴
            a4c_ed_aligned, a4c_es_aligned = a4c_ed_raw, a4c_es_raw
            using_a4c_as_master = True
        else:
            raise RuntimeError(f"No valid cycles found in BOTH A2C and A4C for {pid} {tpt}")

        T2 = a2c_frames.shape[0] if a2c_frames is not None else 0
        T4 = a4c_frames.shape[0] if a4c_frames is not None else 0

        # ---------- 核心修改区 2：多视角按需采样与全零兜底 ----------
        a2c_g_cycles, a2c_l_cycles = [], []
        a4c_g_cycles, a4c_l_cycles = [], []

        for i in range(n_cycles):
            # ---- 2.1 处理 A2C 视角 ----
            if a2c_frames is not None and not using_a4c_as_master:
                # 正常提取 A2C 特征
                idx2_list = sample_between(a2c_ed_list[i], a2c_es_list[i], self.num_frames_per_cycle, T2)
                f2_g, f2_l = [], []
                for fi in idx2_list:
                    img = a2c_frames[fi]
                    if len(img.shape) == 2:
                        img = np.stack([img, img, img], axis=-1).astype(np.uint8)
                    pil_base = self.transform(img)
                    f2_g.append(self.image_processor_global(pil_base))
                    f2_l.append(self.image_processor_local(pil_base))
                a2c_g_cycles.append(torch.stack(f2_g, dim=0))
                a2c_l_cycles.append(torch.stack(f2_l, dim=0))
            elif a2c_frames is not None and using_a4c_as_master:
                # A4C 为主轴但 A2C 视频文件完好，利用 A4C 周期反向对齐 A2C 提取（极其鲁棒）
                a2c_ed_back, a2c_es_back = self._align_a4c_to_a2c_cycles(
                    parse_indices(row["a2c_pred_ed_idx"]), parse_indices(row["a2c_pred_es_idx"]), a4c_ed_raw, a4c_es_raw
                )
                if a2c_ed_back is not None:
                    idx2_list = sample_between(a2c_ed_back[i], a2c_es_back[i], self.num_frames_per_cycle, T2)
                    f2_g, f2_l = [], []
                    for fi in idx2_list:
                        img = a2c_frames[fi]
                        if len(img.shape) == 2:
                            img = np.stack([img, img, img], axis=-1).astype(np.uint8)
                        pil_base = self.transform(img)
                        f2_g.append(self.image_processor_global(pil_base))
                        f2_l.append(self.image_processor_local(pil_base))
                    a2c_g_cycles.append(torch.stack(f2_g, dim=0))
                    a2c_l_cycles.append(torch.stack(f2_l, dim=0))
                else:
                    a2c_g_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.g_size, self.g_size)))
                    a2c_l_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.l_size, self.l_size)))
            else:
                # A2C 彻底缺失，全零张量无缝占位
                a2c_g_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.g_size, self.g_size)))
                a2c_l_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.l_size, self.l_size)))

            # ---- 2.2 处理 A4C 视角 ----
            if a4c_frames is not None and a4c_ed_aligned is not None:
                # 正常提取 A4C 特征
                idx4_list = sample_between(a4c_ed_aligned[i], a4c_es_aligned[i], self.num_frames_per_cycle, T4)
                f4_g, f4_l = [], []
                for fi in idx4_list:
                    img = a4c_frames[fi]
                    if len(img.shape) == 2:
                        img = np.stack([img, img, img], axis=-1).astype(np.uint8)
                    pil_base = self.transform(img)
                    f4_g.append(self.image_processor_global(pil_base))
                    f4_l.append(self.image_processor_local(pil_base))
                a4c_g_cycles.append(torch.stack(f4_g, dim=0))
                a4c_l_cycles.append(torch.stack(f4_l, dim=0))
            else:
                # A4C 彻底缺失，全零张量无缝占位
                a4c_g_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.g_size, self.g_size)))
                a4c_l_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.l_size, self.l_size)))

        # ---------- 3. 完整输出打包 ----------
        label = self._get_label(pid, tpt)
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),  # 形状: (N_cycles, T, 3, 224, 224)
            "a2c_local": torch.stack(a2c_l_cycles, dim=0),  # 形状: (N_cycles, T, 3, 96, 96)
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),  # 形状: (N_cycles, T, 3, 224, 224)
            "a4c_local": torch.stack(a4c_l_cycles, dim=0),  # 形状: (N_cycles, T, 3, 96, 96)
        }

        # 弹性处理：如果不是测试集，就强行打包带梯度或Loss计算用的 label
        if label is not None:
            out_dict["label"] = torch.tensor(label, dtype=torch.long)

        return out_dict


class EchoRiskKNNViewDataset_fromDICOM_EDES(Dataset):
    def __init__(
            self,
            cfg,
            csv_path,
            dicom_root,
            label_csv_path=None,
            num_frames_per_cycle=8,
            max_cycles=None,
            transform=None,  # 外部传入纯净无增强的 knn_preprocess
            **kwargs
    ):
        """
        专门为 KNN Feature Bank 建立与验证集评估定制的纯净版 Dataset。
        1. 移除了复杂的 Local Crop 和重试循环，大幅提升特征提取速度。
        2. 全局视图使用干净的标准的 Resize，不添加任何随机空间偏置，保证特征空间的一致性。
        """
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles

        # 获取基础配置尺寸，用于空视角的零占位
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        self.g_size = cfg_t.get("img_size", 224)

        # 1. 核心改进：显式、确定地构建 KNN 专属的无随机增强 Global 处理器
        if transform is not None:
            self.image_processor_global = transform
        else:
            dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
            dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])
            self.image_processor_global = T.Compose([
                T.ToPILImage(),
                T.Resize((self.g_size, self.g_size)),
                T.ToTensor(),
                T.Normalize(mean=dino_mean, std=dino_std)
            ])

        # 2. 建立索引映射
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

    def __len__(self):
        return len(self.samples)

    def _get_row(self, pid, tpt):
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1
        return rows.iloc[0]

    def _get_label(self, pid, tpt):
        if self.label_df is None:
            return None
        try:
            return float(self.label_df.loc[(pid, tpt), "lv_dysfunction"])
        except KeyError:
            return None  # 允许测试集无 label 时平滑降级

    def _pair_cycles_a2c(self, row):
        a2c_ed = parse_indices(row["a2c_pred_ed_idx"])
        a2c_es = parse_indices(row["a2c_pred_es_idx"])
        if len(a2c_ed) == len(a2c_es) + 1:
            a2c_ed = a2c_ed[:-1]
        elif len(a2c_es) == len(a2c_ed) + 1:
            a2c_es = a2c_es[1:]
        n_cycles = min(len(a2c_ed), len(a2c_es))
        return a2c_ed[:n_cycles], a2c_es[:n_cycles]

    def _align_a4c_to_a2c_cycles(self, a4c_ed_list, a4c_es_list, a2c_ed_list, a2c_es_list):
        if len(a4c_ed_list) == 0 or len(a4c_es_list) == 0:
            return None, None
        a4c_ed_arr, a4c_es_arr = np.array(a4c_ed_list), np.array(a4c_es_list)
        aligned_ed, aligned_es = [], []
        for ed_a2c, es_a2c in zip(a2c_ed_list, a2c_es_list):
            aligned_ed.append(int(a4c_ed_arr[np.argmin(np.abs(a4c_ed_arr - ed_a2c))]))
            aligned_es.append(int(a4c_es_arr[np.argmin(np.abs(a4c_es_arr - es_a2c))]))
        return aligned_ed, aligned_es

    def __getitem__(self, idx):
        pid, tpt = self.samples[idx]
        row = self._get_row(pid, tpt)

        # 读取原始视频帧
        case_folder = row['patient_id']
        time_folder = row['timepoint']
        a2c_frames = load_dicom_frames(
            os.path.join(self.dicom_root, case_folder, time_folder, row["video_a2c"])) if isinstance(row["video_a2c"],
                                                                                                     str) and row[
                                                                                              "video_a2c"] != "" else None
        a4c_frames = load_dicom_frames(
            os.path.join(self.dicom_root, case_folder, time_folder, row["video_a4c"])) if isinstance(row["video_a4c"],
                                                                                                     str) and row[
                                                                                              "video_a4c"] != "" else None

        # ---------- 核心修改区 1：KNN 多视角弹性周期获取逻辑 ----------
        a2c_ed_list, a2c_es_list = [], []
        if a2c_frames is not None:
            a2c_ed_list, a2c_es_list = self._pair_cycles_a2c(row)

        a4c_ed_raw, a4c_es_raw = [], []
        if a4c_frames is not None:
            a4c_ed_raw = parse_indices(row["a4c_pred_ed_idx"])
            a4c_es_raw = parse_indices(row["a4c_pred_es_idx"])
            if len(a4c_ed_raw) == len(a4c_es_raw) + 1:
                a4c_ed_raw = a4c_ed_raw[:-1]
            elif len(a4c_es_raw) == len(a4c_ed_raw) + 1:
                a4c_es_raw = a4c_es_raw[1:]

        # 弹性主轴判定
        if len(a2c_ed_list) > 0 and a2c_frames is not None:
            n_cycles = len(a2c_ed_list)
            if self.max_cycles is not None:
                n_cycles = min(n_cycles, self.max_cycles)
                a2c_ed_list, a2c_es_list = a2c_ed_list[:n_cycles], a2c_es_list[:n_cycles]

            a4c_ed_aligned, a4c_es_aligned = self._align_a4c_to_a2c_cycles(a4c_ed_raw, a4c_es_raw, a2c_ed_list,
                                                                           a2c_es_list)
            using_a4c_as_master = False
        elif len(a4c_ed_raw) > 0 and a4c_frames is not None:
            n_cycles = len(a4c_ed_raw)
            if self.max_cycles is not None:
                n_cycles = min(n_cycles, self.max_cycles)
                a4c_ed_raw, a4c_es_raw = a4c_ed_raw[:n_cycles], a4c_es_raw[:n_cycles]

            a4c_ed_aligned, a4c_es_aligned = a4c_ed_raw, a4c_es_raw
            using_a4c_as_master = True
        else:
            raise RuntimeError(f"No valid cycles found in BOTH A2C and A4C for {pid} {tpt}")

        T2 = a2c_frames.shape[0] if a2c_frames is not None else 0
        T4 = a4c_frames.shape[0] if a4c_frames is not None else 0

        # ---------- 核心修改区 2：单尺度采样与全零占位补齐 ----------
        a2c_g_cycles = []
        a4c_g_cycles = []

        for i in range(n_cycles):
            # ---- 2.1 处理 A2C ----
            if a2c_frames is not None and not using_a4c_as_master:
                idx2_list = sample_between(a2c_ed_list[i], a2c_es_list[i], self.num_frames_per_cycle, T2)
                f2_g = []
                for fi in idx2_list:
                    img = a2c_frames[fi]
                    if len(img.shape) == 2:
                        img = np.stack([img, img, img], axis=-1).astype(np.uint8)
                    f2_g.append(self.image_processor_global(img))
                a2c_g_cycles.append(torch.stack(f2_g, dim=0))
            elif a2c_frames is not None and using_a4c_as_master:
                a2c_ed_back, a2c_es_back = self._align_a4c_to_a2c_cycles(
                    parse_indices(row["a2c_pred_ed_idx"]), parse_indices(row["a2c_pred_es_idx"]), a4c_ed_raw, a4c_es_raw
                )
                if a2c_ed_back is not None:
                    idx2_list = sample_between(a2c_ed_back[i], a2c_es_back[i], self.num_frames_per_cycle, T2)
                    f2_g = []
                    for fi in idx2_list:
                        img = a2c_frames[fi]
                        if len(img.shape) == 2:
                            img = np.stack([img, img, img], axis=-1).astype(np.uint8)
                        f2_g.append(self.image_processor_global(img))
                    a2c_g_cycles.append(torch.stack(f2_g, dim=0))
                else:
                    a2c_g_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.g_size, self.g_size)))
            else:
                a2c_g_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.g_size, self.g_size)))

            # ---- 2.2 处理 A4C ----
            if a4c_frames is not None and a4c_ed_aligned is not None:
                idx4_list = sample_between(a4c_ed_aligned[i], a4c_es_aligned[i], self.num_frames_per_cycle, T4)
                f4_g = []
                for fi in idx4_list:
                    img = a4c_frames[fi]
                    if len(img.shape) == 2:
                        img = np.stack([img, img, img], axis=-1).astype(np.uint8)
                    f4_g.append(self.image_processor_global(img))
                a4c_g_cycles.append(torch.stack(f4_g, dim=0))
            else:
                a4c_g_cycles.append(torch.zeros((self.num_frames_per_cycle, 3, self.g_size, self.g_size)))

        # ---------- 3. 输出打包 ----------
        label = self._get_label(pid, tpt)
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),
        }
        if label is not None:
            out_dict["label"] = torch.tensor(label, dtype=torch.long)

        return out_dict



class EchoRiskMultiViewDataset_GLS(Dataset):
    def __init__(
            self,
            cfg,                       # 显式接收你的完整配置 yaml 对象
            csv_path,                  # 原始数据集索引 CSV 路径
            dicom_root,                # DICOM 数据的总根目录（新版本里主要保留兼容）
            indices_root,              # 🌟 核心修正：此时指向你新生成的 sharded_uint8_dino_tensors 2M 分块总根目录！
            label_csv_path=None,       # 真实的标签 CSV 路径
            num_frames_per_cycle=8,    # 每个周期采样的固定帧数
            max_cycles=2,              # 最多保留的心动周期数量
            transform=None,            # 接收你的空间随机增强（如：旋转/微弱平移）
            is_train=True,             # True=训练集模式(0-9组完全随机轮询)；False=验证集模式(5-9组等距模数循环)
            **kwargs                   # 动态接收其余多余参数
    ):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.indices_root = indices_root # 固化 2M 分块数据存放目录
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        
        # 🌟 核心保留：如果外部传入了旋转等增强算子，予以保留，用于内存中对 uint8 原图做多态扩增
        self.transform = transform if transform is not None else lambda x: x
        self.is_train = is_train         # 激活训练/测试模式门控开关

        # 安全地从 cfg 提取全局 DINOv2 官方参数
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])

        # 🌟 【大瘦身修正】：彻底扔掉沉重的在线 RandomResizedCrop 裁剪！
        # 建立专属于 2M 轻量 uint8 矩阵的“内存闪电转换器”
        # T.ToTensor() 会极其聪明地将单张 uint8 原图自动转化为 0.0~1.0 区间的 float32，并排好通道！
        # self.dino_converter = T.Compose([
        #     T.ToTensor(),
        #     T.Normalize(mean=dino_mean, std=dino_std)
        # ])
        self.dino_converter = T.Compose([
            T.ToPILImage(), # 将 uint8 numpy 矩阵转换成 PIL 容器以便处理
            
            # 动态注入你的 YAML 规则：温和的旋转、微弱的平移，模拟探头的物理晃动
            T.RandomAffine(degrees=(-cfg.train.transform.degrees, cfg.train.transform.degrees), translate=(0.03, 0.03)),
            
            # 动态注入你的 YAML 规则：亮度与对比度抖动，完美消除不同超声机器间的增益噪声 (Gain Variance)
            T.ColorJitter(brightness=cfg.train.transform.brightness, contrast=cfg.train.transform.contrast),
            
            T.ToTensor(), # 将图像重塑为 (3, 224, 224) 浮点范围
            T.Normalize(mean=cfg.train.transform.dino_mean, std=cfg.train.transform.dino_std) # 套用 ImageNet 黄金分布防线
        ])


        # 缓存输出基本尺寸，用于处理空缺失视角视频时的零张量占位对齐
        self.g_size = cfg_t.get("img_size", 224)
        self.l_size = 96

        # 方便按 (patient_id, timepoint) 进行最高速的主键序列化索引
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        # 读取并建立标签库的联合主键索引
        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

    def _get_row(self, pid, tpt):
        """根据患者 ID 和时间点，秒级锁定 CSV 表格里的对应行数据"""
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1, f"❌ 数据不唯一或缺失: {pid} {tpt}"
        return rows.iloc[0]

    def _get_label(self, pid, tpt):
        """根据联合主键秒级获取临床标签，并平滑支持无标签测试集"""
        if self.label_df is None:
            return None
        try:
            return int(self.label_df.loc[(pid, tpt), "lv_dysfunction"])
        except KeyError:
            return None # 允许验证集/测试集无标签时平滑降级

    def __len__(self):
        # 稳健返回数据集的真实物理样本数量
        return len(self.samples)


    def __getitem__(self, idx):
        pid, tpt = self.samples[idx]
        
        # =========================================================================
        # 1. 动态自适应确定当前迭代的时序数据增强组别 (0 - 9)
        # =========================================================================
        if self.is_train:
            g_idx = random.randint(0, 9) # 训练集：10 组全部轮询，榨干多样性
        else:
            g_idx = 5 + (idx % 5)        # 验证/测试集：5-9 组等距盲抽轮询，确保真实且稳定

        # =========================================================================
        # 2. 🌟 狙击手式精准读盘：直接载入只有 2-4MB 的当前组高压缩 uint8 像素块
        # 此时 self.indices_root 传入的就是你新生成的 sharded_uint8_dino_tensors 根目录
        # 磁盘读取只需不到 1 毫秒，彻底斩断 CPU IO 雪崩！
        # =========================================================================
        target_group_file = os.path.join(self.indices_root, pid, tpt, f"group_{g_idx}.pth")
        payload = torch.load(target_group_file, map_location="cpu", weights_only=False)
        
        n_cycles = payload["n_cycles"]

        # 3. 内存直接闪电提取原始 uint8 图像立方体与解剖状态码
        a2c_raw_cube = payload["a2c_global_raw"].numpy()  # 维度: (N_cycles, T_frames, 224, 224, 3) 
        a4c_raw_cube = payload["a4c_global_raw"].numpy()  # 维度: (N_cycles, T_frames, 224, 224, 3)
        a2c_status_tensor = payload["a2c_status"]          # 维度: (N_cycles, T_frames)
        a4c_status_tensor = payload["a4c_status"]          # 维度: (N_cycles, T_frames)

        # 🌟 提示：请确保你在当前类的 __init__ 内部已经声明好了你的特征转换锁：
        # self.dino_converter = T.Compose([T.ToTensor(), T.Normalize(mean=dino_mean, std=dino_std)])
        # T.ToTensor() 极其聪明，会自动把普通的 uint8 像素点等比例除以 255 转化为 0.0~1.0 的 float32

        a2c_g_cycles = []
        a4c_g_cycles = []

        # =========================================================================
        # 4. 纯内存高速数据增强与 DINOv2 均值方差归一化转换
        # =========================================================================
        for i in range(n_cycles):
            
            # ---- 4.1 内存实时处理 A2C 视角 ----
            f2_g = []
            a2c_seq = a2c_raw_cube[i] # 拿到当前周期的 (T, 224, 224, 3) uint8 序列
            for fi in range(self.num_frames_per_cycle):
                img = a2c_seq[fi]
                # 兼容性防御：确保其必定是标准的 3 通道 (224, 224, 3)
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                    
                # 💡 强力提分通道：由于离线存的是原始 uint8 像素，如果你现在想做任何
                # 空间数据增强（如旋转、缩放、颜色抖动），直接把增强算子施加在 img_3c 上！
                pil_base = self.dino_converter(img_3c) 
                f2_g.append(pil_base)
            a2c_g_cycles.append(torch.stack(f2_g, dim=0))

            # ---- 4.2 内存实时处理 A4C 视角 ----
            f4_g = []
            a4c_seq = a4c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a4c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                    
                pil_base = self.dino_converter(img_3c)
                f4_g.append(pil_base)
            a4c_g_cycles.append(torch.stack(f4_g, dim=0))

        # =========================================================================
        # 5. 补全自监督时期的 local 局部裁剪零占位符，保护有监督主模型接口不受损
        # =========================================================================
        a2c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))
        a4c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))

        # =========================================================================
        # 6. 打包完全体输出
        # =========================================================================
        label = self._get_label(pid, tpt)
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),  # 完美满足主模型所需的 5D float32 视频立方体
            "a2c_local": a2c_local_tensor,
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),
            "a4c_local": a4c_local_tensor,
            "a2c_status": a2c_status_tensor,                  # 完美的长整型解剖状态提示向量
            "a4c_status": a4c_status_tensor,
        }

        if label is not None:
            out_dict["label"] = torch.tensor(label, dtype=torch.long)

        return out_dict

    def get_balanced_sampler(self, alpha=1.0):
        """
        Class-wise Balancing Protocol:
        Calculates sampling probabilities based on the joint primary labels index.
        Forces your train loop to pull Class 1 batches 4.5x more frequently!
        """
        
        # 1. Gather all label values in the exact array index order of self.samples
        ordered_labels = []
        for pid, tpt in self.samples:
            lbl = self._get_label(pid, tpt)
            # If label is missing, default it to Class 0 to secure the system mapping
            ordered_labels.append(lbl if lbl is not None else 0)

        # 2. Count class frequencies dynamically from the ordered sequence
        labels_series = pd.Series(ordered_labels)
        class_counts = labels_series.value_counts()

        # 3. Compute sample weights using inverse frequency ratios raised to power alpha
        # w = (1 / count) ** alpha
        sample_weights = labels_series.map(lambda c: (1.0 / class_counts[c]) ** alpha)

        # 4. Construct the balanced sampler component container
        sampler = WeightedRandomSampler(
            weights=sample_weights.values,
            num_samples=len(sample_weights),
            replacement=True # Allows resampling rare class items multiple times per epoch
        )
        
        print(f"⚖️ [Class Balance Active] Samples: {len(sample_weights)} | Distribution: {dict(class_counts)}")
        return sampler


class EchoRiskKNNViewDataset_GLS(Dataset):
    def __init__(
            self,
            cfg,                       # 显式接收你的完整配置 yaml 对象
            csv_path,                  # 原始数据集索引 CSV 路径
            dicom_root,                # DICOM 数据的根目录（新版本作为兼容保留）
            indices_root,              # 核心修正：此时指向你新生成的 sharded_uint8_dino_tensors 2M 分块总根目录！
            label_csv_path=None,       # 真实的标签 CSV 路径
            num_frames_per_cycle=8,    # 每个周期采样的固定帧数
            max_cycles=2,              # 最多保留的心动周期数量
            transform=None,            # 接收你的基础增强（注意：KNN 模式下外部会传入纯净的 knn_preprocess）
            is_train=False,            # 核心修正：对于 KNN 特征提取和验证，直接写死默认 False（进入盲抽模式）
            **kwargs                   # 动态接收其余多余参数
    ):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.indices_root = indices_root # 固化 2M 分块数据存放目录
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        
        # 验证和 KNN 阶段，保持最纯净的转换
        self.transform = transform if transform is not None else lambda x: x
        self.is_train = is_train         

        # 安全地从 cfg 提取全局 DINOv2 官方参数
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])
        self.g_size = cfg_t.get("img_size", 224)

        # =========================================================================
        # 🌟 【核心大瘦身】：扔掉所有 RandomResizedCrop 处理器！
        # 直接使用专属于 2M 轻量 uint8 矩阵的“内存闪电转换器”
        # =========================================================================
        self.dino_converter = T.Compose([
            T.ToTensor(), # 自动把 uint8 映射到 [0.0, 1.0] 的 float32 上
            T.Normalize(mean=dino_mean, std=dino_std)
        ])

        # 方便按 (patient_id, timepoint) 进行序列化主键索引
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        # 读取并建立标签库的联合主键索引
        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

    def _get_row(self, pid, tpt):
        """根据患者 ID 和时间点，秒级锁定 CSV 表格里的对应行数据"""
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1, f"❌ 数据不唯一或缺失: {pid} {tpt}"
        return rows.iloc[0]

    def _get_label(self, pid, tpt):
        """根据联合主键秒级获取临床标签，并平滑支持无标签测试集"""
        if self.label_df is None:
            return None
        try:
            return int(self.label_df.loc[(pid, tpt), "lv_dysfunction"])
        except KeyError:
            return None 

    def __len__(self):
        return len(self.samples)

    # =========================================================================
    # 🌟 【核心大瘦身】：专为 KNN 特征提取定制的光速加载 getItem
    # =========================================================================
    def __getitem__(self, idx):
        pid, tpt = self.samples[idx]
        
        # 门控开关：KNN 是评估阶段，锁死在 5-9 组全局盲抽组中进行确定性平分循环
        if self.is_train:
            g_idx = random.randint(0, 9)
        else:
            g_idx = 5 + (idx % 5)

        # 闪电读盘：显式关闭 PyTorch 2.6 安全锁（weights_only=False）
        target_group_file = os.path.join(self.indices_root, pid, tpt, f"group_{g_idx}.pth")
        payload = torch.load(target_group_file, map_location="cpu", weights_only=False)
        
        n_cycles = payload["n_cycles"]

        # 从内存字典中直接获取原始高压缩整数矩阵 
        a2c_raw_cube = payload["a2c_global_raw"].numpy()  # 维度: (N_cycles, T, 224, 224, 3) 
        a4c_raw_cube = payload["a4c_global_raw"].numpy()  # 维度: (N_cycles, T, 224, 224, 3)
        a2c_status_tensor = payload["a2c_status"]          # 维度: (N_cycles, T)
        a4c_status_tensor = payload["a4c_status"]          # 维度: (N_cycles, T)

        a2c_g_cycles = []
        a4c_g_cycles = []

        # 内存指针高速归一化（不需要 local 分支，极大节省计算显存开销）
        for i in range(n_cycles):
            # ---- 处理 A2C 视角 ----
            f2_g = []
            a2c_seq = a2c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a2c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                # 干净转换，完全没有任何多余的增强和空间变形
                f2_g.append(self.dino_converter(img_3c))
            a2c_g_cycles.append(torch.stack(f2_g, dim=0))

            # ---- 处理 A4C 视角 ----
            f4_g = []
            a4c_seq = a4c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a4c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                f4_g.append(self.dino_converter(img_3c))
            a4c_g_cycles.append(torch.stack(f4_g, dim=0))

        label = self._get_label(pid, tpt)
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),  # 形状: (N_cycles, T, 3, 224, 224)
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),  # 形状: (N_cycles, T, 3, 224, 224)
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
        }

        if label is not None:
            out_dict["label"] = torch.tensor(label, dtype=torch.long)

        return out_dict


class EchoRiskInferenceDataset_GLS(Dataset):
    def __init__(
            self,
            cfg,
            csv_path,                  # 包含要推理测试的患者索引 CSV（只需包含 patient_id, timepoint, video_a2c, video_a4c）
            dicom_root,                # 原始 DICOM 视频文件的总根目录
            transform=None,            # 外部传入的纯净无随机增强处理器（例如：knn_preprocess）
            **kwargs
    ):
        """
        生产环境推理专属数据集（Inference 完全体）：
        1. 彻底不依赖任何离线预处理 CSV 索引，不依赖任何 ED/ES 周期和锚点。
        2. 100% 在线、直接读取原始 heavy 的 DICOM 视频文件。
        3. 采用严格的全局等距离均匀采样（盲抽），最大化平滑捕捉心脏宏观动态。
        4. 在线为模型自动补齐全零解剖状态码（0），保证蒸馏后的时序网络绝不崩溃，平滑降级。
        """
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        
        # 外部如果传入了纯净的 knn_preprocess，则直接使用；否则在这里兜底初始化官方标准流
        self.transform = transform if transform is not None else T.ToPILImage()

        # 安全地从 yaml 配置中读取 DINOv2 官方参数与主模型期望的时序长度
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])
        
        # 主模型期望的第一维（N_cycles）必须固定为 max_cycles 
        # 第二维（T_frames）必须固定为 num_frames_per_cycle
        self.num_frames_per_cycle = cfg["train"].get("num_frames_per_cycle", 8)
        self.max_cycles = cfg["train"].get("max_cycles", 2)
        
        # 推理时的终极总抽帧数锁死在 16 帧
        self.total_target_frames = self.max_cycles * self.num_frames_per_cycle 
        self.g_size = cfg_t.get("img_size", 224)

        # 生产推理专用处理器：严格严禁插入任何随机裁剪重试、旋转或颜色抖动！
        # 只做标准的 Resize 到 224x224 和 DINOv2 官方 ImageNet 均值方差归一化
        self.image_processor_inference = T.Compose([
            T.Resize((self.g_size, self.g_size)),
            T.ToTensor(),
            T.Normalize(mean=dino_mean, std=dino_std)
        ])

        # 提取推理样本队列
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

    def __len__(self):
        return len(self.samples)

    def _get_row(self, pid, tpt):
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1
        return rows.iloc[0]

    def _uniform_sample_indices(self, total_video_frames, num_samples):
        """
        盲抽核心算法：在一整部未知长度的超声视频中，进行数学上绝对均等的等距离采样
        """
        if total_video_frames <= 0:
            return [0] * num_samples
        if total_video_frames <= num_samples:
            # 防御：如果原始视频极为极端、总帧数比 16 帧还要短，通过复制最后一帧强行塞满
            indices = list(range(total_video_frames))
            while len(indices) < num_samples:
                indices.append(total_video_frames - 1)
            return indices
            
        # 产生标准且均匀分布的 16 个绝对位置浮点数，再向下强转整型索引号
        return [int(x) for x in np.linspace(0, total_video_frames - 1, num_samples)]

    def __getitem__(self, idx):
        pid, tpt = self.samples[idx]
        row = self._get_row(pid, tpt)
        
        case_folder = row['patient_id']
        time_folder = row['timepoint']

        # 1. 生产环境直接读盘载入原始完整视频 uint8 矩阵（卸掉过早归一化的包袱，CPU 零压力开销）
        a2c_frames = load_dicom_frames(os.path.join(self.dicom_root, case_folder, time_folder, row["video_a2c"])) if isinstance(row["video_a2c"], str) and row["video_a2c"] != "" else None
        a4c_frames = load_dicom_frames(os.path.join(self.dicom_root, case_folder, time_folder, row["video_a4c"])) if isinstance(row["video_a4c"], str) and row["video_a4c"] != "" else None

        # 2. 针对 A2C 视角执行绝对等距离均匀盲抽（跨越全视频抽 16 帧）
        if a2c_frames is not None:
            # 拿到视频真正的总帧数，执行平分计算
            a2c_sampled_idx = self._uniform_sample_indices(a2c_frames.shape[0], self.total_target_frames)
            a2c_g_list = []
            for fi in a2c_sampled_idx:
                img = a2c_frames[fi]
                img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                # 走标准的非随机纯净 Resize 与官方归一化
                a2c_g_list.append(self.image_processor_inference(self.transform(img_3c)))
                
            # 核心伪装变形：通过 .view() 强行将 16 帧展平张量，重塑为主模型日夜思念的 (2, 8, 3, 224, 224) 6D 视频立方体！
            a2c_tensor = torch.stack(a2c_g_list, dim=0).view(self.max_cycles, self.num_frames_per_cycle, 3, self.g_size, self.g_size)
        else:
            # 缺失视角全零安全占位对齐
            a2c_tensor = torch.zeros((self.max_cycles, self.num_frames_per_cycle, 3, self.g_size, self.g_size))

        # 3. 针对 A4C 视角独立执行绝对等距离均匀盲抽（跨越全视频抽 16 帧）
        if a4c_frames is not None:
            a4c_sampled_idx = self._uniform_sample_indices(a4c_frames.shape[0], self.total_target_frames)
            a4c_g_list = []
            for fi in a4c_sampled_idx:
                img = a4c_frames[fi]
                img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                a4c_g_list.append(self.image_processor_inference(self.transform(img_3c)))
            a4c_tensor = torch.stack(a4c_g_list, dim=0).view(self.max_cycles, self.num_frames_per_cycle, 3, self.g_size, self.g_size)
        else:
            a4c_tensor = torch.zeros((self.max_cycles, self.num_frames_per_cycle, 3, self.g_size, self.g_size))

        # 4. 解剖学提示词在线虚拟补齐（100% 杜绝模型前向传播发生 Key 缺失或者维度冲突崩溃）
        # 因为我们是等距离盲抽，直接捏造全零的提示向量（全为 0，代表普通过渡帧）
        # 形状自动被对齐锁定为 (2, 8)
        a2c_status_tensor = torch.zeros((self.max_cycles, self.num_frames_per_cycle), dtype=torch.long)
        a4c_status_tensor = torch.zeros((self.max_cycles, self.num_frames_per_cycle), dtype=torch.long)

        # 5. 返回完全契合主模型 forward_backward 和前向特征提取所需的标准字典
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": a2c_tensor,          # 完美保持维度 (2, 8, 3, 224, 224)
            "a4c_global": a4c_tensor,          # 完美保持维度 (2, 8, 3, 224, 224)
            "a2c_status": a2c_status_tensor,  # 完美补齐状态维度 (2, 8)
            "a4c_status": a4c_status_tensor,  # 完美补齐状态维度 (2, 8)
        }
        
        # 弹性支持：有些测试集表格可能会自带真实的评估 label 用于最终算榜，这里予以平滑保留
        try:
            label = float(row["lv_dysfunction"]) if "lv_dysfunction" in row else None
            if label is not None and not np.isnan(label):
                out_dict["label"] = torch.tensor(int(label), dtype=torch.long)
        except Exception:
            pass

        return out_dict


# offline training with extracted key frames
class EchoRiskMultiViewDataset(Dataset):
    def __init__(
            self,
            cfg,                       # 显式接收你的完整配置 yaml 对象
            csv_path,                  # 原始数据集索引 CSV 路径
            dicom_root,                # DICOM 数据的总根目录（新版本里主要保留兼容）
            indices_root,              # 核心修正：此时指向你新生成的 sharded_uint8_dino_tensors 2M 分块总根目录！
            label_csv_path=None,       # 真实的标签 CSV 路径
            labelLVEF_csv_path=None,
            num_frames_per_cycle=8,    # 每个周期采样的固定帧数
            max_cycles=2,              # 最多保留的心动周期数量
            transform=None,            # 接收你的空间随机增强（如：旋转/微弱平移）
            is_train=True,             # True=训练集模式(0-9组完全随机轮询)；False=验证集模式(5-9组等距模数循环)
            **kwargs                   # 动态接收其余多余参数
    ):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.indices_root = indices_root # 固化 2M 分块数据存放目录
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        
        # 核心保留：如果外部传入了旋转等增强算子，予以保留，用于内存中对 uint8 原图做多态扩增
        self.transform = transform if transform is not None else lambda x: x
        self.is_train = is_train         # 激活训练/测试模式门控开关

        # 安全地从 cfg 提取全局 DINOv2 官方参数
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])

        # 🌟 【大瘦身修正】：彻底扔掉沉重的在线 RandomResizedCrop 裁剪！
        # 建立专属于 2M 轻量 uint8 矩阵的“内存闪电转换器”
        # T.ToTensor() 会极其聪明地将单张 uint8 原图自动转化为 0.0~1.0 区间的 float32，并排好通道！
        # self.dino_converter = T.Compose([
        #     T.ToTensor(),
        #     T.Normalize(mean=dino_mean, std=dino_std)
        # ])
        self.dino_converter = T.Compose([
            T.ToPILImage(), # 将 uint8 numpy 矩阵转换成 PIL 容器以便处理
            
            # 动态注入你的 YAML 规则：温和的旋转、微弱的平移，模拟探头的物理晃动
            T.RandomAffine(degrees=(-cfg.train.transform.degrees, cfg.train.transform.degrees), translate=(0.03, 0.03)),
            
            # 动态注入你的 YAML 规则：亮度与对比度抖动，完美消除不同超声机器间的增益噪声 (Gain Variance)
            T.ColorJitter(brightness=cfg.train.transform.brightness, contrast=cfg.train.transform.contrast),
            
            T.ToTensor(), # 将图像重塑为 (3, 224, 224) 浮点范围
            T.Normalize(mean=cfg.train.transform.dino_mean, std=cfg.train.transform.dino_std) # 套用 ImageNet 黄金分布防线
        ])


        # 缓存输出基本尺寸，用于处理空缺失视角视频时的零张量占位对齐
        self.g_size = cfg_t.get("img_size", 224)
        self.l_size = 96

        # 方便按 (patient_id, timepoint) 进行最高速的主键序列化索引
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        # 读取并建立标签库的联合主键索引
        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

        self.labelLVEF_df = None
        if labelLVEF_csv_path is not None:
            raw_labelLVEF_df = pd.read_csv(labelLVEF_csv_path)
            self.labelLVEF_df = raw_labelLVEF_df.set_index(["patient_id", "timepoint"])

    def _get_row(self, pid, tpt):
        """根据患者 ID 和时间点，秒级锁定 CSV 表格里的对应行数据"""
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1, f"❌ 数据不唯一或缺失: {pid} {tpt}"
        return rows.iloc[0]

    def _get_label(self, pid, tpt):
        """
        根据联合主键秒级获取临床三大任务的标签，并平滑支持无标签测试集。
        返回：(gls_label, lvef_value, biomarker_label)
        """
        import pandas as pd
        if self.label_df is None:
            return None, None, None
        try:
            # 1. 提取 Task 1 疾病分类标签（GLS恶化）
            v1 = self.label_df.loc[(pid, tpt), "lv_dysfunction"]
            gls_label = int(v1) if not pd.isna(v1) else 0
            
            # 2. 💡 提取 Task 2 LVEF 射血分数连续值（回归任务）
            v2 = self.labelLVEF_df.loc[(pid, tpt), "lvef"]
            lvef_val = (float(v2) / 100.0) if not pd.isna(v2) else 0.0
            
            # 3. 💡 提取 Task 3 Biomarker 标志物二分类标签
            v3 = self.labelLVEF_df.loc[(pid, tpt), "biomarker_elevated"]
            biomarker_label = int(v3) if not pd.isna(v3) else 0
            
            return gls_label, lvef_val, biomarker_label
        except KeyError:
            return None, None, None


    def __len__(self):
        # 稳健返回数据集的真实物理样本数量
        return len(self.samples)


    def __getitem__(self, idx):
        # =========================================================================
        # 【终极防御截断】：自适应兼容 PyTorch 套娃 List 索引冲突
        # 如果 idx 是一个列表（如 [3, 4]），说明外层框架发生了套娃，
        # 我们直接使用列表推导式递归调用自身，把这一整批数据打包成列表返回！
        # =========================================================================
        if isinstance(idx, (list, tuple, np.ndarray)):
            return [self.__getitem__(int(i)) for i in idx]
            
        # 确保 idx 是一个干净的纯整数索引
        idx = int(idx)

        pid, tpt = self.samples[idx]
        
        # =========================================================================
        # 1. 动态自适应确定当前迭代的时序数据增强组别 (0 - 9)
        # =========================================================================
        if self.is_train:
            g_idx = random.randint(0, 9) # 训练集：10 组全部轮询，榨干多样性
        else:
            g_idx = 5 + (idx % 5)        # 验证/测试集：5-9 组等距盲抽轮询，确保真实且稳定

        # =========================================================================
        # 2. 🌟 狙击手式精准读盘：直接载入只有 2-4MB 的当前组高压缩 uint8 像素块
        # 此时 self.indices_root 传入的就是你新生成的 sharded_uint8_dino_tensors 根目录
        # 磁盘读取只需不到 1 毫秒，彻底斩断 CPU IO 雪崩！
        # =========================================================================
        target_group_file = os.path.join(self.indices_root, pid, tpt, f"group_{g_idx}.pth")
        payload = torch.load(target_group_file, map_location="cpu", weights_only=False)
        
        n_cycles = payload["n_cycles"]

        # 3. 内存直接闪电提取原始 uint8 图像立方体与解剖状态码
        a2c_raw_cube = payload["a2c_global_raw"].numpy()  # 维度: (N_cycles, T_frames, 224, 224, 3) 
        a4c_raw_cube = payload["a4c_global_raw"].numpy()  # 维度: (N_cycles, T_frames, 224, 224, 3)
        a2c_status_tensor = payload["a2c_status"]          # 维度: (N_cycles, T_frames)
        a4c_status_tensor = payload["a4c_status"]          # 维度: (N_cycles, T_frames)

        # 🌟 提示：请确保你在当前类的 __init__ 内部已经声明好了你的特征转换锁：
        # self.dino_converter = T.Compose([T.ToTensor(), T.Normalize(mean=dino_mean, std=dino_std)])
        # T.ToTensor() 极其聪明，会自动把普通的 uint8 像素点等比例除以 255 转化为 0.0~1.0 的 float32

        a2c_g_cycles = []
        a4c_g_cycles = []

        # =========================================================================
        # 4. 纯内存高速数据增强与 DINOv2 均值方差归一化转换
        # =========================================================================
        for i in range(n_cycles):
            
            # ---- 4.1 内存实时处理 A2C 视角 ----
            f2_g = []
            a2c_seq = a2c_raw_cube[i] # 拿到当前周期的 (T, 224, 224, 3) uint8 序列
            for fi in range(self.num_frames_per_cycle):
                img = a2c_seq[fi]
                # 兼容性防御：确保其必定是标准的 3 通道 (224, 224, 3)
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                    
                # 💡 强力提分通道：由于离线存的是原始 uint8 像素，如果你现在想做任何
                # 空间数据增强（如旋转、缩放、颜色抖动），直接把增强算子施加在 img_3c 上！
                pil_base = self.dino_converter(img_3c) 
                f2_g.append(pil_base)
            a2c_g_cycles.append(torch.stack(f2_g, dim=0))

            # ---- 4.2 内存实时处理 A4C 视角 ----
            f4_g = []
            a4c_seq = a4c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a4c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                    
                pil_base = self.dino_converter(img_3c)
                f4_g.append(pil_base)
            a4c_g_cycles.append(torch.stack(f4_g, dim=0))

        # =========================================================================
        # 5. 补全自监督时期的 local 局部裁剪零占位符，保护有监督主模型接口不受损
        # =========================================================================
        a2c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))
        a4c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))

        # =========================================================================
        # 6. 打包完全体输出
        # =========================================================================
        gls_label, lvef_val, biomarker_label = self._get_label(pid, tpt)
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),  # 完美满足主模型所需的 5D float32 视频立方体
            "a2c_local": a2c_local_tensor,
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),
            "a4c_local": a4c_local_tensor,
            "a2c_status": a2c_status_tensor,                  # 完美的长整型解剖状态提示向量
            "a4c_status": a4c_status_tensor,
        }

        if gls_label is not None:
            out_dict["labels"] = torch.tensor(gls_label, dtype=torch.long)                # 匹配前向计算的 labels
            out_dict["lvef"] = torch.tensor(lvef_val, dtype=torch.float)                 # 匹配前向计算的 labels_lvef
            out_dict["biomarker_elevated"] = torch.tensor(biomarker_label, dtype=torch.long) # 匹配前向计算的 labels_biomarker

        return out_dict

    def get_balanced_sampler(self, alpha=1.0):
        """
        升级版：双向提分打榜专用「类别均衡化患者捆绑批次采样器」
        1. 基于患者全局的最大功能障碍严重度计算采样概率，保证 15% 的稀有阳性类别被高频抓取 (死守 0.75+ AUC)。
        2. 将同一个被抽中病人的所有随访时间点 (T1-T5) 强制捆绑并作为连续块输出，完美喂饱时序趋势 Loss (暴刷 Pearson r)。
        """

        # =========================================================================
        # Step 1: 扫描全体样本，按照 patient_id 对数据索引进行随访点分组归类
        # =========================================================================
        patient_to_indices = {}
        patient_max_label = {}  # 记录该病人的所有随访中是否存在至少一个阳性功能障碍 (Class 1)

        for idx, (pid, tpt) in enumerate(self.samples):
            if pid not in patient_to_indices:
                patient_to_indices[pid] = []
                patient_max_label[pid] = 0  # 默认初始化为阴性健康人

            patient_to_indices[pid].append(idx)
            
            # 安全读取该样本的 GLS 标签
            res = self._get_label(pid, tpt)
            if res is not None and res != (None, None, None):
                gls_label = res[0] # 精准解包元组第一个值 GLS 标签
                if gls_label is not None and not pd.isna(gls_label):
                    # 🌟 只要这个病人在随访程中发生过一次恶化，全局状态即锚定为 Class 1
                    if int(gls_label) == 1:
                        patient_max_label[pid] = 1

        # =========================================================================
        # Step 2: 在【病人级别】计算频次反比权重，实现全局多任务类别均衡
        # =========================================================================
        unique_pids = list(patient_to_indices.keys())
        pid_labels = [patient_max_label[pid] for pid in unique_pids]
        
        pid_labels_series = pd.Series(pid_labels)
        class_counts = pid_labels_series.value_counts()
        
        # 使用频次反比的 alpha 次幂计算病人级的采样权重
        pid_weights = pid_labels_series.map(lambda c: (1.0 / class_counts[c]) ** alpha).values
        # 进行归一化
        pid_weights = pid_weights / np.sum(pid_weights)

        # =========================================================================
        # Step 3: 内置特制自定义 Batch 采样器子类，全面重组外层指针流
        # =========================================================================
        class BalancedPatientBatchSampler(Sampler):
            def __init__(self, pids, weights, patient_maps, batch_size):
                self.pids = pids
                self.weights = weights
                self.patient_maps = patient_maps
                self.batch_size = batch_size
                
                # 计算全数据集总共包含多少个 Exam 样本
                self.total_samples = sum(len(indices) for indices in patient_maps.values())

            def __iter__(self):
                # 依据我们计算出的【均衡权重】进行高频、有放回的病人级重采样
                sampled_pids = np.random.choice(
                    self.pids, 
                    size=len(self.pids), 
                    replace=True, 
                    p=self.weights
                ).tolist()

                current_batch = []
                for pid in sampled_pids:
                    indices = self.patient_maps[pid]
                    
                    # 安全截断防御：如果当前随访点过多导致单个病人溢出了 Batch 限制
                    if len(indices) > self.batch_size:
                        indices = indices[:self.batch_size]

                    # 🌟 捆绑注入：如果当前 Batch 塞得下，整捆连带血缘塞进当前批次
                    if len(current_batch) + len(indices) <= self.batch_size:
                        current_batch.extend(indices)
                    else:
                        # 满了，吐出旧批次
                        yield current_batch
                        # 当前病人的系列时间点自动组成下一个 Batch 的地基，绝对不被切断！
                        current_batch = list(indices)
                
                if len(current_batch) > 0:
                    yield current_batch

            def __len__(self):
                # 🌟 向上取整以防丢掉最后一个非满额 Batch 碎片，完美对齐训练主循环
                return int(np.ceil(self.total_samples / self.batch_size))

        # =========================================================================
        # 🛠️ 【=== 核心修改地方：精准对齐你的 YAML 配置键名 ===】
        # 将原先报错的 self.cfg.train.batch_size 修改为具有绝对防御力的多重获取
        # =========================================================================
        batch_size_placeholder = None
        if hasattr(self, "cfg") and self.cfg is not None:
            if "train" in self.cfg:
                # 动态捕捉你在 YAML 中显式定义的 batch_size_per_gpu，若无则向前兼容
                batch_size_placeholder = self.cfg.train.get("batch_size_per_gpu") or \
                                         self.cfg.train.get("batch_size")

        # 终极安全防线：如果以上获取都失效，直接使用默认整型进行兜底
        if batch_size_placeholder is None:
            batch_size_placeholder = 2
        else:
            batch_size_placeholder = int(batch_size_placeholder)

        print(f"⚖️🧬 [双任务提分均衡捆绑采样器已激活] 独立病人总数: {len(unique_pids)} | 病人级全局功能障碍比例分布: {dict(class_counts)} | 批次容量: {batch_size_placeholder}")
        
        return BalancedPatientBatchSampler(
            pids=unique_pids,
            weights=pid_weights,
            patient_maps=patient_to_indices,
            batch_size=batch_size_placeholder
        )

    def get_balanced_sampler_old(self, alpha=1.0):
        """
        类别级均衡协议：
        基于主分类标签 (GLS / lv_dysfunction) 的联合索引计算采样概率。
        强制训练循环拉取稀有样本（Class 1）的频率提升！
        """
        import pandas as pd
        
        # 1. 严格按照 self.samples 的数组索引顺序收集主任务标签
        ordered_labels = []
        for pid, tpt in self.samples:
            # 解包由新版 _get_label 返回的三任务元组
            res = self._get_label(pid, tpt)
            
            # 安全防线：如果返回了 None 或者空元组，默认归为 Class 0
            if res is None or res == (None, None, None):
                gls_label = 0
            else:
                gls_label, lvef_val, biomarker_label = res
                
            # 二级安全兜底：再次确保数值不是 NaN
            if gls_label is None or pd.isna(gls_label):
                gls_label = 0
            else:
                gls_label = int(gls_label) # 锁定为硬整型
                
            ordered_labels.append(gls_label)

        # 2. 从有序序列中动态计算主分类的各类频次
        labels_series = pd.Series(ordered_labels)
        class_counts = labels_series.value_counts()

        # 3. 使用频次反比的 alpha 次幂计算每个样本的采样权重
        # w = (1 / count) ** alpha
        sample_weights = labels_series.map(lambda c: (1.0 / class_counts[c]) ** alpha)

        # 4. 构建 PyTorch 官方均衡采样器组件容器
        sampler = WeightedRandomSampler(
            weights=sample_weights.values,
            num_samples=len(sample_weights),
            replacement=True # 允许在每个 epoch 内对稀有类别物品进行多次重采样
        )
        
        print(f"⚖️ [类别均衡器已激活] 总样本数: {len(sample_weights)} | 主任务 (GLS) 类别分布: {dict(class_counts)}")
        return sampler

# online training with online key frame extraction from dicom
class EchoRiskMultiViewDataset_online(Dataset):
    def __init__(
        self,
        cfg,
        csv_path,
        dicom_root,
        label_csv_path=None,
        labelLVEF_csv_path=None,
        num_frames_per_cycle=16,
        max_cycles=2,
        transform=None,
        is_train=False,
        **kwargs):

        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self.is_train = is_train

        self.row_map = {}
        for _, row in self.df.iterrows():
            self.row_map[
                (
                    row["patient_id"],
                    row["timepoint"]
                )
            ] = row

        cfg_t = (
            cfg.train.transform
            if hasattr(cfg, "train")
            else cfg["train"]["transform"]
        )

        dino_mean = cfg_t.get(
            "dino_mean",
            [0.485, 0.456, 0.406]
        )

        dino_std = cfg_t.get(
            "dino_std",
            [0.229, 0.224, 0.225]
        )

        self.g_size = cfg_t.get(
            "img_size",
            224
        )

        self.dino_converter = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=dino_mean,
                std=dino_std
            )
        ])

        self.pure_resize_processor = T.Compose([
            T.ToPILImage(),
            T.Resize((self.g_size, self.g_size))
        ])

        self.samples = []

        self.label_df = None
        self.labelLVEF_df = None

        if (label_csv_path is not None and os.path.exists(label_csv_path)):
            self.label_df = pd.read_csv(label_csv_path).set_index(["patient_id", "timepoint"])

        if (labelLVEF_csv_path is not None and os.path.exists(labelLVEF_csv_path)):
            self.labelLVEF_df = pd.read_csv(labelLVEF_csv_path).set_index(["patient_id", "timepoint"])

        self._auto_scan_dicom_root()

    def _auto_scan_dicom_root(self):

        if not os.path.exists(self.dicom_root):
            raise ValueError(
                f"Dicom root not found: {self.dicom_root}"
            )

        for pid in sorted(os.listdir(self.dicom_root)):

            pid_dir = os.path.join(
                self.dicom_root,
                pid
            )

            if not os.path.isdir(pid_dir):
                continue

            for tpt in sorted(os.listdir(pid_dir)):

                tpt_dir = os.path.join(
                    pid_dir,
                    tpt
                )

                if not os.path.isdir(tpt_dir):
                    continue

                a2c_path = None
                a4c_path = None

                for f in os.listdir(tpt_dir):

                    fu = f.upper()

                    if not fu.endswith(".DCM"):
                        continue

                    if "_A2C" in fu:
                        a2c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                    if "_A4C" in fu:
                        a4c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                # 注意这里必须在 for f 外面
                if a2c_path is not None or a4c_path is not None:

                    self.samples.append({
                        "patient_id": pid,
                        "timepoint": tpt,
                        "a2c_path": a2c_path,
                        "a4c_path": a4c_path,
                    })

        print(
            f"Found {len(self.samples)} inference samples"
        )

    def _get_label(self, pid, tpt):
        """
        根据联合主键秒级获取临床三大任务的标签，并平滑支持无标签测试集。
        返回：(gls_label, lvef_value, biomarker_label)
        """
        import pandas as pd
        if self.label_df is None:
            return None, None
        try:
            # 1. 提取 Task 1 疾病分类标签（GLS恶化）
            v1 = self.label_df.loc[(pid, tpt), "lv_dysfunction"]
            gls_label = int(v1) if not pd.isna(v1) else 0
            
            # 2. 提取 Task 2 LVEF 射血分数连续值（回归任务）
            v2 = self.labelLVEF_df.loc[(pid, tpt), "lvef"]
            lvef_val = (float(v2) / 100.0) if not pd.isna(v2) else 0.0
            
            return gls_label, lvef_val
        except KeyError:
            return None, None

    def __len__(self):
        return len(self.samples)

    def _build_payload_from_dicom(
        self,
        a2c_path,
        a4c_path,
        row,
        g_idx):

        a2c_video = (
            load_dicom_frames_clean(a2c_path)
            if a2c_path is not None
            else None
        )

        a4c_video = (
            load_dicom_frames_clean(a4c_path)
            if a4c_path is not None
            else None
        )

        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        a2c_group_tensors = []
        a4c_group_tensors = []

        a2c_group_statuses = []
        a4c_group_statuses = []

        # ==================================================
        # Parse ED / ES
        # ==================================================

        a2c_ed = parse_indices(
            row["a2c_pred_ed_idx"]
        )

        a2c_es = parse_indices(
            row["a2c_pred_es_idx"]
        )

        a4c_ed = parse_indices(
            row["a4c_pred_ed_idx"]
        )

        a4c_es = parse_indices(
            row["a4c_pred_es_idx"]
        )

        # 与 Offline 保持一致
        if len(a4c_ed) == len(a4c_es) + 1:
            a4c_ed = a4c_ed[:-1]

        elif len(a4c_es) == len(a4c_ed) + 1:
            a4c_es = a4c_es[1:]

        # 与 Offline 更接近
        if len(a2c_ed) > 0:
            n_cycles = min(
                len(a2c_ed),
                self.max_cycles
            )

        elif len(a4c_ed) > 0:
            n_cycles = min(
                len(a4c_ed),
                self.max_cycles
            )

        else:
            n_cycles = self.max_cycles

        # ==================================================
        # Cycle loop
        # ==================================================

        for i in range(n_cycles):

            # =============================================
            # A2C
            # =============================================

            f2_t_list = []
            f2_s_list = []

            if a2c_video is not None:

                true_ed = (
                    a2c_ed[i]
                    if i < len(a2c_ed)
                    else -999
                )

                true_es = (
                    a2c_es[i]
                    if i < len(a2c_es)
                    else -999
                )

                idx2 = []

                # ---------------------------
                # group 0
                # ---------------------------

                if (
                    g_idx == 0
                    and true_ed != -999
                    and true_es != -999
                ):

                    idx2 = list(
                        sample_between(
                            true_ed,
                            true_es,
                            self.num_frames_per_cycle,
                            T2
                        )
                    )

                # ---------------------------
                # group 1~4
                # ---------------------------

                elif (
                    1 <= g_idx <= 4
                    and true_ed != -999
                    and true_es != -999
                ):

                    ed_j = max(
                        0,
                        min(
                            T2 - 1,
                            true_ed + random.randint(-5, 5)
                        )
                    )

                    es_j = max(
                        0,
                        min(
                            T2 - 1,
                            true_es + random.randint(-5, 5)
                        )
                    )

                    if (
                        ed_j >= es_j
                        and true_ed < true_es
                    ):
                        ed_j = true_ed
                        es_j = true_es

                    idx2 = list(
                        sample_between(
                            ed_j,
                            es_j,
                            self.num_frames_per_cycle,
                            T2
                        )
                    )

                # ---------------------------
                # group 5~9
                # ---------------------------

                else:

                    start_blind = random.randint(
                        0,
                        max(
                            0,
                            min(
                                4,
                                T2 - self.num_frames_per_cycle
                            )
                        )
                    )

                    idx2 = list(
                        np.linspace(
                            start_blind,
                            T2 - 1,
                            self.num_frames_per_cycle,
                            dtype=int
                        )
                    )

                for val in idx2:

                    img = a2c_video[int(val)]

                    img_3c = (
                        np.stack(
                            [img] * 3,
                            axis=-1
                        ).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(
                        img_3c
                    )

                    f2_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    if int(val) == true_ed:
                        f2_s_list.append(1)
                    elif int(val) == true_es:
                        f2_s_list.append(2)
                    else:
                        f2_s_list.append(0)

            else:

                for _ in range(
                    self.num_frames_per_cycle
                ):
                    f2_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f2_s_list.append(0)

            # =============================================
            # A4C
            # =============================================

            f4_t_list = []
            f4_s_list = []

            if a4c_video is not None:

                true_ed = (
                    a4c_ed[i]
                    if i < len(a4c_ed)
                    else -999
                )

                true_es = (
                    a4c_es[i]
                    if i < len(a4c_es)
                    else -999
                )

                idx4 = []
                if (
                    g_idx == 0
                    and true_ed != -999
                    and true_es != -999
                ):

                    idx4 = list(
                        sample_between(
                            true_ed,
                            true_es,
                            self.num_frames_per_cycle,
                            T4
                        )
                    )
                elif (
                    1 <= g_idx <= 4
                    and true_ed != -999
                    and true_es != -999
                ):
                    ed_j = max(
                        0,
                        min(
                            T4 - 1,
                            true_ed + random.randint(-5, 5)
                        )
                    )

                    es_j = max(
                        0,
                        min(
                            T4 - 1,
                            true_es + random.randint(-5, 5)
                        )
                    )
                    if (
                        ed_j >= es_j
                        and true_ed < true_es
                    ):
                        ed_j = true_ed
                        es_j = true_es

                    idx4 = list(
                        sample_between(
                            ed_j,
                            es_j,
                            self.num_frames_per_cycle,
                            T4
                        )
                    )
                else:
                    start_blind = random.randint(
                        0,
                        max(
                            0,
                            min(
                                4,
                                T4 - self.num_frames_per_cycle
                            )
                        )
                    )

                    idx4 = list(
                        np.linspace(
                            start_blind,
                            T4 - 1,
                            self.num_frames_per_cycle,
                            dtype=int
                        )
                    )
                for val in idx4:

                    img = a4c_video[int(val)]

                    img_3c = (
                        np.stack(
                            [img] * 3,
                            axis=-1
                        ).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(
                        img_3c
                    )

                    f4_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    if int(val) == true_ed:
                        f4_s_list.append(1)
                    elif int(val) == true_es:
                        f4_s_list.append(2)
                    else:
                        f4_s_list.append(0)
            else:
                for _ in range(
                    self.num_frames_per_cycle
                ):
                    f4_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f4_s_list.append(0)
            a2c_group_tensors.append(
                torch.stack(
                    f2_t_list,
                    dim=0
                )
            )
            a4c_group_tensors.append(
                torch.stack(
                    f4_t_list,
                    dim=0
                )
            )
            a2c_group_statuses.append(
                torch.tensor(
                    f2_s_list,
                    dtype=torch.long
                )
            )
            a4c_group_statuses.append(
                torch.tensor(
                    f4_s_list,
                    dtype=torch.long
                )
            )
        del a2c_video
        del a4c_video
        gc.collect()
        return {
            "n_cycles": n_cycles,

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
        }

    def __getitem__(self, idx):

        # =====================================================
        # 兼容 BalancedPatientBatchSampler 返回的 list 索引
        # =====================================================
        if isinstance(idx, (list, tuple, np.ndarray)):
            return [
                self.__getitem__(int(i))
                for i in idx
            ]

        idx = int(idx)

        if self.is_train:
            g_idx = random.randint(0, 9)
        else:
            g_idx = 5 + (idx % 5)

        sample = self.samples[idx]

        pid = sample["patient_id"]
        tpt = sample["timepoint"]

        row = self.row_map[(pid, tpt)]

        payload = self._build_payload_from_dicom(
            sample["a2c_path"],
            sample["a4c_path"],
            row,
            g_idx)


        n_cycles = payload["n_cycles"]

        a2c_raw_cube = payload["a2c_global_raw"].numpy()
        a4c_raw_cube = payload["a4c_global_raw"].numpy()

        a2c_status_tensor = payload["a2c_status"]
        a4c_status_tensor = payload["a4c_status"]

        a2c_g_cycles = []
        a4c_g_cycles = []

        for i in range(n_cycles):

            f2_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a2c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f2_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a2c_g_cycles.append(
                torch.stack(f2_g, dim=0)
            )

            f4_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a4c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f4_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a4c_g_cycles.append(
                torch.stack(f4_g, dim=0)
            )

        out = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(
                a2c_g_cycles,
                dim=0
            ),
            "a4c_global": torch.stack(
                a4c_g_cycles,
                dim=0
            ),
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
        }

        label, lvef_val = self._get_label(pid, tpt)
        

        if label is not None:
            out["labels"] = torch.tensor(label,dtype=torch.long)
            out["lvef"] = torch.tensor(lvef_val, dtype=torch.float)                 # 匹配前向计算的 labels_lvef

        return out

    def get_balanced_sampler(self, alpha=1.0):
        """
        升级版：双向提分打榜专用「类别均衡化患者捆绑批次采样器」
        1. 基于患者全局的最大功能障碍严重度计算采样概率，保证 15% 的稀有阳性类别被高频抓取 (死守 0.75+ AUC)。
        2. 将同一个被抽中病人的所有随访时间点 (T1-T5) 强制捆绑并作为连续块输出，完美喂饱时序趋势 Loss (暴刷 Pearson r)。
        """

        # =========================================================================
        # Step 1: 扫描全体样本，按照 patient_id 对数据索引进行随访点分组归类
        # =========================================================================
        patient_to_indices = {}
        patient_max_label = {}  # 记录该病人的所有随访中是否存在至少一个阳性功能障碍 (Class 1)

        for idx, sample in enumerate(self.samples):

            pid = sample["patient_id"]
            tpt = sample["timepoint"]

            if pid not in patient_to_indices:
                patient_to_indices[pid] = []
                patient_max_label[pid] = 0

            patient_to_indices[pid].append(idx)

            res = self._get_label(pid, tpt)

            if (
                res is not None
                and res[0] is not None
            ):

                gls_label = int(res[0])

                if gls_label == 1:
                    patient_max_label[pid] = 1

        # =========================================================================
        # Step 2: 在【病人级别】计算频次反比权重，实现全局多任务类别均衡
        # =========================================================================
        unique_pids = list(patient_to_indices.keys())
        pid_labels = [patient_max_label[pid] for pid in unique_pids]
        
        pid_labels_series = pd.Series(pid_labels)
        class_counts = pid_labels_series.value_counts()
        
        # 使用频次反比的 alpha 次幂计算病人级的采样权重
        pid_weights = pid_labels_series.map(lambda c: (1.0 / class_counts[c]) ** alpha).values
        # 进行归一化
        pid_weights = pid_weights / np.sum(pid_weights)

        # =========================================================================
        # Step 3: 内置特制自定义 Batch 采样器子类，全面重组外层指针流
        # =========================================================================
        class BalancedPatientBatchSampler(Sampler):
            def __init__(self, pids, weights, patient_maps, batch_size):
                self.pids = pids
                self.weights = weights
                self.patient_maps = patient_maps
                self.batch_size = batch_size
                
                # 计算全数据集总共包含多少个 Exam 样本
                self.total_samples = sum(len(indices) for indices in patient_maps.values())

            def __iter__(self):
                # 依据我们计算出的【均衡权重】进行高频、有放回的病人级重采样
                sampled_pids = np.random.choice(
                    self.pids, 
                    size=len(self.pids), 
                    replace=True, 
                    p=self.weights
                ).tolist()

                current_batch = []
                for pid in sampled_pids:
                    indices = self.patient_maps[pid]
                    
                    # 安全截断防御：如果当前随访点过多导致单个病人溢出了 Batch 限制
                    if len(indices) > self.batch_size:
                        indices = indices[:self.batch_size]

                    # 🌟 捆绑注入：如果当前 Batch 塞得下，整捆连带血缘塞进当前批次
                    if len(current_batch) + len(indices) <= self.batch_size:
                        current_batch.extend(indices)
                    else:
                        # 满了，吐出旧批次
                        yield current_batch
                        # 当前病人的系列时间点自动组成下一个 Batch 的地基，绝对不被切断！
                        current_batch = list(indices)
                
                if len(current_batch) > 0:
                    yield current_batch

            def __len__(self):
                # 🌟 向上取整以防丢掉最后一个非满额 Batch 碎片，完美对齐训练主循环
                return int(np.ceil(self.total_samples / self.batch_size))

        # =========================================================================
        # 🛠️ 【=== 核心修改地方：精准对齐你的 YAML 配置键名 ===】
        # 将原先报错的 self.cfg.train.batch_size 修改为具有绝对防御力的多重获取
        # =========================================================================
        batch_size_placeholder = None
        if hasattr(self, "cfg") and self.cfg is not None:
            if "train" in self.cfg:
                # 动态捕捉你在 YAML 中显式定义的 batch_size_per_gpu，若无则向前兼容
                batch_size_placeholder = self.cfg.train.get("batch_size_per_gpu") or \
                                         self.cfg.train.get("batch_size")

        # 终极安全防线：如果以上获取都失效，直接使用默认整型进行兜底
        if batch_size_placeholder is None:
            batch_size_placeholder = 2
        else:
            batch_size_placeholder = int(batch_size_placeholder)

        print(f"⚖️🧬 [双任务提分均衡捆绑采样器已激活] 独立病人总数: {len(unique_pids)} | 病人级全局功能障碍比例分布: {dict(class_counts)} | 批次容量: {batch_size_placeholder}")
        
        return BalancedPatientBatchSampler(
            pids=unique_pids,
            weights=pid_weights,
            patient_maps=patient_to_indices,
            batch_size=batch_size_placeholder
        )


# offline validation with extracted key frames
class EchoRiskKNNViewDataset(Dataset):
    def __init__(
            self,
            cfg,                       # 显式接收你的完整配置 yaml 对象
            csv_path,                  # 原始数据集索引 CSV 路径
            dicom_root,                # DICOM 数据的根目录（新版本作为兼容保留）
            indices_root,              # 核心修正：此时指向你新生成的 sharded_uint8_dino_tensors 2M 分块总根目录！
            label_csv_path=None,       # 真实的标签 CSV 路径
            labelLVEF_csv_path=None,
            num_frames_per_cycle=8,    # 每个周期采样的固定帧数
            max_cycles=2,              # 最多保留的心动周期数量
            transform=None,            # 接收你的基础增强（注意：KNN 模式下外部会传入纯净的 knn_preprocess）
            is_train=False,            # 核心修正：对于 KNN 特征提取和验证，直接写死默认 False（进入盲抽模式）
            **kwargs                   # 动态接收其余多余参数
    ):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.indices_root = indices_root # 固化 2M 分块数据存放目录
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self._current_tta_round = 0

        
        # 验证和 KNN 阶段，保持最纯净的转换
        self.transform = transform if transform is not None else lambda x: x
        self.is_train = is_train         

        # 安全地从 cfg 提取全局 DINOv2 官方参数
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])
        self.g_size = cfg_t.get("img_size", 224)

        # =========================================================================
        # 🌟 【核心大瘦身】：扔掉所有 RandomResizedCrop 处理器！
        # 直接使用专属于 2M 轻量 uint8 矩阵的“内存闪电转换器”
        # =========================================================================
        self.dino_converter = T.Compose([
            T.ToTensor(), # 自动把 uint8 映射到 [0.0, 1.0] 的 float32 上
            T.Normalize(mean=dino_mean, std=dino_std)
        ])

        # 方便按 (patient_id, timepoint) 进行序列化主键索引
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        # 读取并建立标签库的联合主键索引
        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

        self.labelLVEF_df = None
        if labelLVEF_csv_path is not None:
            raw_labelLVEF_df = pd.read_csv(labelLVEF_csv_path)
            self.labelLVEF_df = raw_labelLVEF_df.set_index(["patient_id", "timepoint"])

    def _get_row(self, pid, tpt):
        """根据患者 ID 和时间点，秒级锁定 CSV 表格里的对应行数据"""
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1, f"❌ 数据不唯一或缺失: {pid} {tpt}"
        return rows.iloc[0]

    def _get_label(self, pid, tpt):
        """
        根据联合主键秒级获取临床三大任务的标签，并平滑支持无标签测试集。
        返回：(gls_label, lvef_value, biomarker_label)
        """
        import pandas as pd
        if self.label_df is None:
            return None, None, None
        try:
            # 1. 提取 Task 1 疾病分类标签（GLS恶化）
            v1 = self.label_df.loc[(pid, tpt), "lv_dysfunction"]
            gls_label = int(v1) if not pd.isna(v1) else 0
            
            # 2. 💡 提取 Task 2 LVEF 射血分数连续值（回归任务）
            v2 = self.labelLVEF_df.loc[(pid, tpt), "lvef"]
            lvef_val = (float(v2) / 100.0) if not pd.isna(v2) else 0.0
            
            # 3. 💡 提取 Task 3 Biomarker 标志物二分类标签
            v3 = self.labelLVEF_df.loc[(pid, tpt), "biomarker_elevated"]
            biomarker_label = int(v3) if not pd.isna(v3) else 0
            
            return gls_label, lvef_val, biomarker_label
        except KeyError:
            return None, None, None

    def __len__(self):
        return len(self.samples)

    def set_tta_round(self, round_idx):
        """供外层评估脚本在每轮循环时主动调用修改"""
        self._current_tta_round = round_idx % 5

    # =========================================================================
    # 【核心大瘦身】：专为 KNN 特征提取定制的光速加载 getItem
    # =========================================================================
    def __getitem__(self, idx):
        pid, tpt = self.samples[idx]
        
        # 门控开关：KNN 是评估阶段，锁死在 5-9 组全局盲抽组中进行确定性平分循环
        if self.is_train:
            g_idx = random.randint(0, 9)
        else:
            # g_idx = 5 + (idx % 5)
            # 完美解耦：第 0 轮 TTA 全局都看第 5 组，第 1 轮全局都看第 6 组……
            # 这确保了在 5 轮外层大循环走完后，每个样本都被模型完整看过了 6-10 组，实现 100% 全景 TTA
            # g_idx = 5 + random.randint(0, 4) 
            g_idx = getattr(self, "_current_tta_round", 0)

        # 闪电读盘：显式关闭 PyTorch 2.6 安全锁（weights_only=False）
        target_group_file = os.path.join(self.indices_root, pid, tpt, f"group_{g_idx}.pth")
        payload = torch.load(target_group_file, map_location="cpu", weights_only=False)
        
        n_cycles = payload["n_cycles"]

        # 从内存字典中直接获取原始高压缩整数矩阵 
        a2c_raw_cube = payload["a2c_global_raw"].numpy()  # 维度: (N_cycles, T, 224, 224, 3) 
        a4c_raw_cube = payload["a4c_global_raw"].numpy()  # 维度: (N_cycles, T, 224, 224, 3)
        a2c_status_tensor = payload["a2c_status"]          # 维度: (N_cycles, T)
        a4c_status_tensor = payload["a4c_status"]          # 维度: (N_cycles, T)

        a2c_g_cycles = []
        a4c_g_cycles = []

        # 内存指针高速归一化（不需要 local 分支，极大节省计算显存开销）
        for i in range(n_cycles):
            # ---- 处理 A2C 视角 ----
            f2_g = []
            a2c_seq = a2c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a2c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                # 干净转换，完全没有任何多余的增强和空间变形
                f2_g.append(self.dino_converter(img_3c))
            a2c_g_cycles.append(torch.stack(f2_g, dim=0))

            # ---- 处理 A4C 视角 ----
            f4_g = []
            a4c_seq = a4c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a4c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                f4_g.append(self.dino_converter(img_3c))
            a4c_g_cycles.append(torch.stack(f4_g, dim=0))

        # 调用重构后的多任务标签抓取函数
        gls_label, lvef_val, biomarker_label = self._get_label(pid, tpt)
        
        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),  # 💡 建议统一加上 "collated_" 前缀，完美匹配你前向前传接口的解包 Key 名字
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),  
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
        }

        # 核心新增：安全判断并推入三大任务的测试/验证集真实监督标签
        if gls_label is not None:
            out_dict["labels"] = torch.tensor(gls_label, dtype=torch.long)                # 匹配前向计算的 labels
            out_dict["lvef"] = torch.tensor(lvef_val, dtype=torch.float)                 # 匹配前向计算的 labels_lvef
            out_dict["biomarker_elevated"] = torch.tensor(biomarker_label, dtype=torch.long) # 匹配前向计算的 labels_biomarker

        return out_dict

# online validation with online key frame extraction from dicom
class EchoRiskKNNViewDataset_online(Dataset):
    def __init__(
        self,
        cfg,
        dicom_root,
        label_csv_path=None,
        labelLVEF_csv_path=None,
        num_frames_per_cycle=16,
        max_cycles=2,
        transform=None,
        is_train=False,
        **kwargs):

        self.cfg = cfg
        self.dicom_root = dicom_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self.is_train = is_train

        cfg_t = (
            cfg.train.transform
            if hasattr(cfg, "train")
            else cfg["train"]["transform"]
        )

        dino_mean = cfg_t.get(
            "dino_mean",
            [0.485, 0.456, 0.406]
        )

        dino_std = cfg_t.get(
            "dino_std",
            [0.229, 0.224, 0.225]
        )

        self.g_size = cfg_t.get(
            "img_size",
            224
        )

        self.dino_converter = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=dino_mean,
                std=dino_std
            )
        ])

        self.pure_resize_processor = T.Compose([
            T.ToPILImage(),
            T.Resize((self.g_size, self.g_size))
        ])

        self.samples = []

        self.label_df = None
        self.labelLVEF_df = None

        if (label_csv_path is not None and os.path.exists(label_csv_path)):
            self.label_df = pd.read_csv(label_csv_path).set_index(["patient_id", "timepoint"])

        if (labelLVEF_csv_path is not None and os.path.exists(labelLVEF_csv_path)):
            self.labelLVEF_df = pd.read_csv(labelLVEF_csv_path).set_index(["patient_id", "timepoint"])

        self._auto_scan_dicom_root()

    def _auto_scan_dicom_root(self):

        if not os.path.exists(self.dicom_root):
            raise ValueError(
                f"Dicom root not found: {self.dicom_root}"
            )

        for pid in sorted(os.listdir(self.dicom_root)):

            pid_dir = os.path.join(
                self.dicom_root,
                pid
            )

            if not os.path.isdir(pid_dir):
                continue

            for tpt in sorted(os.listdir(pid_dir)):

                tpt_dir = os.path.join(
                    pid_dir,
                    tpt
                )

                if not os.path.isdir(tpt_dir):
                    continue

                a2c_path = None
                a4c_path = None

                for f in os.listdir(tpt_dir):

                    fu = f.upper()

                    if not fu.endswith(".DCM"):
                        continue

                    if "_A2C" in fu:
                        a2c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                    if "_A4C" in fu:
                        a4c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                # 注意这里必须在 for f 外面
                if a2c_path is not None or a4c_path is not None:

                    self.samples.append({
                        "patient_id": pid,
                        "timepoint": tpt,
                        "a2c_path": a2c_path,
                        "a4c_path": a4c_path,
                    })

        print(
            f"Found {len(self.samples)} inference samples"
        )

    def _get_label(self, pid, tpt):
        """
        根据联合主键秒级获取临床三大任务的标签，并平滑支持无标签测试集。
        返回：(gls_label, lvef_value, biomarker_label)
        """
        import pandas as pd
        if self.label_df is None:
            return None, None
        try:
            # 1. 提取 Task 1 疾病分类标签（GLS恶化）
            v1 = self.label_df.loc[(pid, tpt), "lv_dysfunction"]
            gls_label = int(v1) if not pd.isna(v1) else 0
            
            # 2. 提取 Task 2 LVEF 射血分数连续值（回归任务）
            v2 = self.labelLVEF_df.loc[(pid, tpt), "lvef"]
            lvef_val = (float(v2) / 100.0) if not pd.isna(v2) else 0.0
            
            return gls_label, lvef_val
        except KeyError:
            return None, None

    def __len__(self):
        return len(self.samples)

    def _build_payload_from_dicom(
        self,
        a2c_path,
        a4c_path,
        ):

        a2c_video = (
            load_dicom_frames_clean(a2c_path)
            if a2c_path is not None
            else None
        )

        a4c_video = (
            load_dicom_frames_clean(a4c_path)
            if a4c_path is not None
            else None
        )

        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        a2c_group_tensors = []
        a4c_group_tensors = []

        a2c_group_statuses = []
        a4c_group_statuses = []

        a2c_idx_list = []
        a4c_idx_list = []

        for _ in range(self.max_cycles):

            # ===========================
            # A2C
            # ===========================
            f2_t_list = []
            f2_s_list = []

            if T2 > 0:

                start_blind = random.randint(
                    0,
                    max(
                        0,
                        min(
                            4,
                            T2 - self.num_frames_per_cycle
                        )
                    )
                )

                idx2 = np.linspace(
                    start_blind,
                    T2 - 1,
                    self.num_frames_per_cycle,
                    dtype=int
                )

                for val in idx2:

                    img = a2c_video[int(val)]

                    img_3c = (
                        np.stack([img] * 3, axis=-1).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(img_3c)

                    f2_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    f2_s_list.append(0)

                a2c_idx_list.append(idx2)

            else:

                for _ in range(self.num_frames_per_cycle):

                    f2_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f2_s_list.append(0)

            # ===========================
            # A4C
            # ===========================
            f4_t_list = []
            f4_s_list = []

            if T4 > 0:

                start_blind = random.randint(
                    0,
                    max(
                        0,
                        min(
                            4,
                            T4 - self.num_frames_per_cycle
                        )
                    )
                )

                idx4 = np.linspace(
                    start_blind,
                    T4 - 1,
                    self.num_frames_per_cycle,
                    dtype=int
                )

                for val in idx4:

                    img = a4c_video[int(val)]

                    img_3c = (
                        np.stack([img] * 3, axis=-1).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(img_3c)

                    f4_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    f4_s_list.append(0)

                a4c_idx_list.append(idx4)

            else:

                for _ in range(self.num_frames_per_cycle):

                    f4_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f4_s_list.append(0)

            a2c_group_tensors.append(
                torch.stack(f2_t_list, dim=0)
            )

            a4c_group_tensors.append(
                torch.stack(f4_t_list, dim=0)
            )

            a2c_group_statuses.append(
                torch.tensor(
                    f2_s_list,
                    dtype=torch.long
                )
            )

            a4c_group_statuses.append(
                torch.tensor(
                    f4_s_list,
                    dtype=torch.long
                )
            )

        del a2c_video
        del a4c_video
        gc.collect()
        return {
            "n_cycles": self.max_cycles,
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
            "a2c_idx": a2c_idx_list,
            "a4c_idx": a4c_idx_list
        }

    # =========================================================================
    # 【核心大瘦身】：专为 KNN 特征提取定制的光速加载 getItem
    # =========================================================================
    def __getitem__(self, idx):

        sample = self.samples[idx]

        pid = sample["patient_id"]
        tpt = sample["timepoint"]

        payload = self._build_payload_from_dicom(
            sample["a2c_path"],
            sample["a4c_path"],
        )
  
        n_cycles = payload["n_cycles"]

        a2c_raw_cube = payload["a2c_global_raw"].numpy()
        a4c_raw_cube = payload["a4c_global_raw"].numpy()

        a2c_status_tensor = payload["a2c_status"]
        a4c_status_tensor = payload["a4c_status"]

        a2c_g_cycles = []
        a4c_g_cycles = []

        for i in range(n_cycles):

            f2_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a2c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f2_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a2c_g_cycles.append(
                torch.stack(f2_g, dim=0)
            )

            f4_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a4c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f4_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a4c_g_cycles.append(
                torch.stack(f4_g, dim=0)
            )

        out = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(
                a2c_g_cycles,
                dim=0
            ),
            "a4c_global": torch.stack(
                a4c_g_cycles,
                dim=0
            ),
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
        }

        label, lvef_val = self._get_label(pid, tpt)
        

        if label is not None:
            out["labels"] = torch.tensor(label,dtype=torch.long)
            out["lvef"] = torch.tensor(lvef_val, dtype=torch.float)                 # 匹配前向计算的 labels_lvef

        return out



class EchoRiskKNNViewDataset_Inference(Dataset):

    def __init__(
        self,
        cfg,
        dicom_root,
        label_csv_path=None,
        num_frames_per_cycle=16,
        max_cycles=2,
        transform=None,
        is_train=False,
        **kwargs
    ):

        self.cfg = cfg
        self.dicom_root = dicom_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self.is_train = is_train

        cfg_t = (
            cfg.train.transform
            if hasattr(cfg, "train")
            else cfg["train"]["transform"]
        )

        dino_mean = cfg_t.get(
            "dino_mean",
            [0.485, 0.456, 0.406]
        )

        dino_std = cfg_t.get(
            "dino_std",
            [0.229, 0.224, 0.225]
        )

        self.g_size = cfg_t.get(
            "img_size",
            224
        )

        self.dino_converter = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=dino_mean,
                std=dino_std
            )
        ])

        self.pure_resize_processor = T.Compose([
            T.ToPILImage(),
            T.Resize((self.g_size, self.g_size))
        ])

        self.samples = []

        self.label_df = None

        if (
            label_csv_path is not None
            and os.path.exists(label_csv_path)
        ):
            self.label_df = pd.read_csv(
                label_csv_path
            ).set_index(
                ["patient_id", "timepoint"]
            )

        self._auto_scan_dicom_root()

    def _auto_scan_dicom_root(self):

        if not os.path.exists(self.dicom_root):
            raise ValueError(
                f"Dicom root not found: {self.dicom_root}"
            )

        for pid in sorted(os.listdir(self.dicom_root)):

            pid_dir = os.path.join(
                self.dicom_root,
                pid
            )

            if not os.path.isdir(pid_dir):
                continue

            for tpt in sorted(os.listdir(pid_dir)):

                tpt_dir = os.path.join(
                    pid_dir,
                    tpt
                )

                if not os.path.isdir(tpt_dir):
                    continue

                a2c_path = None
                a4c_path = None

                for f in os.listdir(tpt_dir):

                    fu = f.upper()

                    if not fu.endswith(".DCM"):
                        continue

                    if "_A2C" in fu:
                        a2c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                    if "_A4C" in fu:
                        a4c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                # 注意这里必须在 for f 外面
                if a2c_path is not None or a4c_path is not None:

                    self.samples.append({
                        "patient_id": pid,
                        "timepoint": tpt,
                        "a2c_path": a2c_path,
                        "a4c_path": a4c_path,
                    })

        print(
            f"Found {len(self.samples)} inference samples"
        )

    def _get_label(self, pid, tpt):
        """
        根据联合主键秒级获取临床三大任务的标签，并平滑支持无标签测试集。
        返回：(gls_label, lvef_value, biomarker_label)
        """
        import pandas as pd
        if self.label_df is None:
            return None#, None, None
        try:
            # 1. 提取 Task 1 疾病分类标签（GLS恶化）
            v1 = self.label_df.loc[(pid, tpt), "lv_dysfunction"]
            gls_label = int(v1) if not pd.isna(v1) else 0
            
            # # 2. 💡 提取 Task 2 LVEF 射血分数连续值（回归任务）
            # v2 = self.labelLVEF_df.loc[(pid, tpt), "lvef"]
            # lvef_val = (float(v2) / 100.0) if not pd.isna(v2) else 0.0
            
            # # 3. 💡 提取 Task 3 Biomarker 标志物二分类标签
            # v3 = self.labelLVEF_df.loc[(pid, tpt), "biomarker_elevated"]
            # biomarker_label = int(v3) if not pd.isna(v3) else 0
            
            return gls_label#, lvef_val, biomarker_label
        except KeyError:
            return None#, None, None

    def __len__(self):
        return len(self.samples)

    def _build_payload_from_dicom(
        self,
        a2c_path,
        a4c_path,
        g_idx):

        a2c_video = (
            load_dicom_frames_clean(a2c_path)
            if a2c_path is not None
            else None
        )

        a4c_video = (
            load_dicom_frames_clean(a4c_path)
            if a4c_path is not None
            else None
        )

        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        a2c_group_tensors = []
        a4c_group_tensors = []

        a2c_group_statuses = []
        a4c_group_statuses = []

        a2c_idx_list = []
        a4c_idx_list = []

        for _ in range(self.max_cycles):

            # ===========================
            # A2C
            # ===========================
            f2_t_list = []
            f2_s_list = []

            if T2 > 0:

                start_blind = random.randint(
                    0,
                    max(
                        0,
                        min(
                            4,
                            T2 - self.num_frames_per_cycle
                        )
                    )
                )

                idx2 = np.linspace(
                    start_blind,
                    T2 - 1,
                    self.num_frames_per_cycle,
                    dtype=int
                )

                for val in idx2:

                    img = a2c_video[int(val)]

                    img_3c = (
                        np.stack([img] * 3, axis=-1).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(img_3c)

                    f2_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    f2_s_list.append(0)

            else:

                for _ in range(self.num_frames_per_cycle):

                    f2_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f2_s_list.append(0)

            # ===========================
            # A4C
            # ===========================
            f4_t_list = []
            f4_s_list = []

            if T4 > 0:

                start_blind = random.randint(
                    0,
                    max(
                        0,
                        min(
                            4,
                            T4 - self.num_frames_per_cycle
                        )
                    )
                )

                idx4 = np.linspace(
                    start_blind,
                    T4 - 1,
                    self.num_frames_per_cycle,
                    dtype=int
                )

                for val in idx4:

                    img = a4c_video[int(val)]

                    img_3c = (
                        np.stack([img] * 3, axis=-1).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(img_3c)

                    f4_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    f4_s_list.append(0)

            else:

                for _ in range(self.num_frames_per_cycle):

                    f4_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f4_s_list.append(0)

            a2c_group_tensors.append(
                torch.stack(f2_t_list, dim=0)
            )

            a4c_group_tensors.append(
                torch.stack(f4_t_list, dim=0)
            )

            a2c_group_statuses.append(
                torch.tensor(
                    f2_s_list,
                    dtype=torch.long
                )
            )

            a4c_group_statuses.append(
                torch.tensor(
                    f4_s_list,
                    dtype=torch.long
                )
            )

            a2c_idx_list.append(idx2)
            a4c_idx_list.append(idx4)

        return {
            "n_cycles": self.max_cycles,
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
            "a2c_idx": a2c_idx_list,
            "a4c_idx": a4c_idx_list
        }

    # =========================================================================
    # 【核心大瘦身】：专为 KNN 特征提取定制的光速加载 getItem
    # =========================================================================
    def __getitem__(self, idx):

        sample = self.samples[idx]

        pid = sample["patient_id"]
        tpt = sample["timepoint"]

        if self.is_train:
            g_idx = random.randint(0, 9)
        else:
            g_idx = 5 + random.randint(0, 4)

        payload = self._build_payload_from_dicom(
            sample["a2c_path"],
            sample["a4c_path"],
            g_idx
        )
  
        n_cycles = payload["n_cycles"]

        a2c_raw_cube = payload["a2c_global_raw"].numpy()
        a4c_raw_cube = payload["a4c_global_raw"].numpy()

        a2c_status_tensor = payload["a2c_status"]
        a4c_status_tensor = payload["a4c_status"]

        a2c_g_cycles = []
        a4c_g_cycles = []

        for i in range(n_cycles):

            f2_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a2c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f2_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a2c_g_cycles.append(
                torch.stack(f2_g, dim=0)
            )

            f4_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a4c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f4_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a4c_g_cycles.append(
                torch.stack(f4_g, dim=0)
            )

        out = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(
                a2c_g_cycles,
                dim=0
            ),
            "a4c_global": torch.stack(
                a4c_g_cycles,
                dim=0
            ),
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
        }

        label = self._get_label(pid, tpt)

        if label is not None:
            out["labels"] = torch.tensor(
                label,
                dtype=torch.long
            )

        return out



class EchoRiskKNNViewDataset_Inference_old(Dataset):
    def __init__(self, 
        cfg, 
        dicom_root,           # 物理 DICOM 根目录
        label_csv_path=None,  # 可选的验证表格
        num_frames_per_cycle=8, 
        max_cycles=2, 
        **kwargs):
        """
        生产环境免表格、自适应物理路径扫描的最终推理 Dataset。
        不包含无用的 local 占位符，但保留网络前向所需的恒零 status 张量。
        """
        self.cfg = cfg
        self.dicom_root = dicom_root
        self.num_frames = num_frames_per_cycle
        self.max_cycles = max_cycles
        
        # 1. 提取基础变换参数
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])
        self.g_size = cfg_t.get("img_size", 224)

        self.pure_resize_processor = T.Compose([
            T.ToPILImage(),
            T.Resize((self.g_size, self.g_size))
        ])
        
        self.dino_converter = T.Compose([
            T.ToTensor(),  
            T.Normalize(mean=dino_mean, std=dino_std)
        ])

        # 预分配全黑帧提升运行时内存效率
        self.black_tensor = self.dino_converter(Image.new("RGB", (self.g_size, self.g_size), (0, 0, 0)))

        # 2. 如果传入了标签表格，构建验证索引字典
        self.label_df = None
        if label_csv_path is not None and os.path.exists(label_csv_path):
            # 🌟 注意：已根据你上一版代码的修改同步为 "lv_dysfunction" 列名
            self.label_df = pd.read_csv(label_csv_path).set_index(["patient_id", "timepoint"])
            print(f"--> [验证模式激活] 成功载入标签，用于 Inference 精度对齐。")

        # 3. 执行物理路径自动扫描与 A2C/A4C 动态配对
        self.samples = []
        self._auto_scan_dicom_root()
        print(f"--> [扫描完成] 共发现并成功配对 {len(self.samples)} 个有效推理样本。")

    def _auto_scan_dicom_root(self):
        if not os.path.exists(self.dicom_root):
            print(f"Error: 找不到指定的物理根目录 {self.dicom_root}")
            return
            
        for pid in sorted(os.listdir(self.dicom_root)):
            pid_path = os.path.join(self.dicom_root, pid)
            if not os.path.isdir(pid_path):
                continue
                
            for tpt in sorted(os.listdir(pid_path)):
                tpt_path = os.path.join(pid_path, tpt)
                if not os.path.isdir(tpt_path):
                    continue
                
                files = os.listdir(tpt_path)
                video_a2c_file = None
                video_a4c_file = None
                
                # 🌟 注意缩进：for f 必须严格属于 tpt 循环内部，处理当前时间步文件夹
                for f in files:
                    if not f.endswith(".dcm") and not f.endswith(".DCM"):
                        continue
                        
                    f_upper = f.upper()
                    
                    # 斩断互斥：两个独立的 if 并列执行，确保同时捕捉 A2C 和 A4C
                    if "_A2C.DCM" in f_upper:
                        video_a2c_file = f
                    if "_A4C.DCM" in f_upper:
                        video_a4c_file = f

                # 🌟 注意缩进：拼装样本的判断同样属于 tpt 循环内部，每个物理时间步文件夹对应一个推理样本
                if video_a2c_file or video_a4c_file:
                    self.samples.append({
                        "pid": pid,
                        "tpt": tpt,
                        "a2c_path": os.path.join(tpt_path, video_a2c_file) if video_a2c_file else None,
                        "a4c_path": os.path.join(tpt_path, video_a4c_file) if video_a4c_file else None
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 🌟 PERFECT COMPATIBILITY LAYER: Replicate the Group 5-9 Modulo Rotation
        # This mirrors 'g_idx = 5 + (idx % 5)' from your original validation setup
        g_idx = 5 + (idx % 5)
        
        # 🌟 Create a bulletproof seed unique to this patient, timepoint, and group index.
        # This completely bypasses any worker thread/global seed state drift.
        unique_str = f"{sample['pid']}_{sample['tpt']}_group_{g_idx}"
        # Use a stable hash to generate a seed under 2**32
        local_seed = abs(hash(unique_str)) % (2**32)
        
        # Temporarily isolate the random state for this specific item extraction
        old_state = random.getstate()
        random.seed(local_seed)

        # 1. Stream physical DICOM arrays
        a2c_video = load_dicom_frames_clean(sample["a2c_path"]) if sample["a2c_path"] else None
        a4c_video = load_dicom_frames_clean(sample["a4c_path"]) if sample["a4c_path"] else None

        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        a2c_group_tensors, a4c_group_tensors = [], []
        a2c_group_statuses, a4c_group_statuses = [], []

        for _ in range(self.max_cycles):
            # ---------------- 2.1 A2C Repetitive Blind Sampling ----------------
            f2_t_list, f2_s_list = [], []
            if T2 > 0:
                # This random pick will now be 100% identical to the day you ran the preprocessing
                start_blind_2 = random.randint(0, max(0, min(4, T2 - self.num_frames)))
                idx2 = list(np.linspace(start_blind_2, T2 - 1, self.num_frames, dtype=int))
                # raise ValueError(sample["pid"],sample["tpt"],idx2)
                for val in idx2:
                    img = a2c_video[val]
                    img_3c = np.stack([img] * 3, axis=-1).astype(np.uint8) if img.ndim == 2 else img.astype(np.uint8)
                    f2_t_list.append(self.dino_converter(self.pure_resize_processor(img_3c)))
                    f2_s_list.append(0)  
            else:
                for _ in range(self.num_frames):
                    f2_t_list.append(self.black_tensor)
                    f2_s_list.append(0)

            # ---------------- 2.2 A4C Repetitive Blind Sampling ----------------
            f4_t_list, f4_s_list = [], []
            if T4 > 0:
                start_blind_4 = random.randint(0, max(0, min(4, T4 - self.num_frames)))
                idx4 = list(np.linspace(start_blind_4, T4 - 1, self.num_frames, dtype=int))
                
                for val in idx4:
                    img = a4c_video[val]
                    img_3c = np.stack([img] * 3, axis=-1).astype(np.uint8) if img.ndim == 2 else img.astype(np.uint8)
                    f4_t_list.append(self.dino_converter(self.pure_resize_processor(img_3c)))
                    f4_s_list.append(0)  
            else:
                for _ in range(self.num_frames):
                    f4_t_list.append(self.black_tensor)
                    f4_s_list.append(0)

            a2c_group_tensors.append(torch.stack(f2_t_list, dim=0))   
            a4c_group_tensors.append(torch.stack(f4_t_list, dim=0))
            a2c_group_statuses.append(torch.tensor(f2_s_list, dtype=torch.long))
            a4c_group_statuses.append(torch.tensor(f4_s_list, dtype=torch.long))

        # Restore the main thread random state safely
        random.setstate(old_state)

        # 3. Label Extraction
        label = -1
        if self.label_df is not None and (sample["pid"], sample["tpt"]) in self.label_df.index:
            label = int(self.label_df.loc[(sample["pid"], sample["tpt"])]["lv_dysfunction"])

        return {
            "patient_id": sample["pid"],  
            "timepoint": sample["tpt"],
            "a2c_global": torch.stack(a2c_group_tensors, dim=0),
            "a4c_global": torch.stack(a4c_group_tensors, dim=0),
            "a2c_status": torch.stack(a2c_group_statuses, dim=0),  
            "a4c_status": torch.stack(a4c_group_statuses, dim=0),  
            "labels": torch.tensor(label, dtype=torch.long)
        }




# offline training with extracted key frames
class EchoRiskMultiViewDataset_task3(Dataset):
    def __init__(
            self,
            cfg,                       # 显式接收你的完整配置 yaml 对象
            csv_path,                  # 原始数据集索引 CSV 路径
            dicom_root,                # DICOM 数据的总根目录（新版本里主要保留兼容）
            indices_root,              # 核心修正：此时指向你新生成的 sharded_uint8_dino_tensors 2M 分块总根目录！
            label_csv_path=None,       # 真实的标签 CSV 路径
            num_frames_per_cycle=8,    # 每个周期采样的固定帧数
            max_cycles=2,              # 最多保留的心动周期数量
            transform=None,            # 接收你的空间随机增强（如：旋转/微弱平移）
            is_train=True,             # True=训练集模式(0-9组完全随机轮询)；False=验证集模式(5-9组等距模数循环)
            **kwargs                   # 动态接收其余多余参数
    ):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.dicom_root = dicom_root
        self.indices_root = indices_root # 固化 2M 分块数据存放目录
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        
        # 核心保留：如果外部传入了旋转等增强算子，予以保留，用于内存中对 uint8 原图做多态扩增
        self.transform = transform if transform is not None else lambda x: x
        self.is_train = is_train         # 激活训练/测试模式门控开关

        # 安全地从 cfg 提取全局 DINOv2 官方参数
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])

        # 【大瘦身修正】：彻底扔掉沉重的在线 RandomResizedCrop 裁剪！
        # 建立专属于 2M 轻量 uint8 矩阵的“内存闪电转换器”
        # T.ToTensor() 会极其聪明地将单张 uint8 原图自动转化为 0.0~1.0 区间的 float32，并排好通道！
        # self.dino_converter = T.Compose([
        #     T.ToTensor(),
        #     T.Normalize(mean=dino_mean, std=dino_std)
        # ])
        self.dino_converter = T.Compose([
            T.ToPILImage(), # 将 uint8 numpy 矩阵转换成 PIL 容器以便处理
            
            # 动态注入你的 YAML 规则：温和的旋转、微弱的平移，模拟探头的物理晃动
            T.RandomAffine(degrees=(-cfg.train.transform.degrees, cfg.train.transform.degrees), translate=(0.03, 0.03)),
            
            # 动态注入你的 YAML 规则：亮度与对比度抖动，完美消除不同超声机器间的增益噪声 (Gain Variance)
            T.ColorJitter(brightness=cfg.train.transform.brightness, contrast=cfg.train.transform.contrast),
            
            T.ToTensor(), # 将图像重塑为 (3, 224, 224) 浮点范围
            T.Normalize(mean=cfg.train.transform.dino_mean, std=cfg.train.transform.dino_std) # 套用 ImageNet 黄金分布防线
        ])


        # 缓存输出基本尺寸，用于处理空缺失视角视频时的零张量占位对齐
        self.g_size = cfg_t.get("img_size", 224)
        self.l_size = 96

        # 方便按 (patient_id, timepoint) 进行最高速的主键序列化索引
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        # 读取并建立标签库的联合主键索引
        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

    def _get_row(self, pid, tpt):
        """根据患者 ID 和时间点，秒级锁定 CSV 表格里的对应行数据（保持原样，完全兼容）"""
        rows = self.df[(self.df["patient_id"] == pid) & (self.df["timepoint"] == tpt)]
        assert len(rows) == 1, f" 🚀 Task 3 数据不唯一或缺失: {pid} {tpt}"
        return rows.iloc[0]

    def _get_label_tox(self, pid, tpt):
        """
        🚀 Task 3 专属：根据联合主键秒级获取心脏毒性分类标签。
        平滑支持无标签测试集/盲测集，如果找不到标签或处于测试打榜阶段，安全返回 -100 或 0，绝不崩溃！
        """
        # 防御机制 A：如果外部根本没有传入真实的 label_csv_path（例如线上测试集推理），直接安全返回 -100 保底
        if self.label_df is None:
            return -100  
            
        try:
            # 依据联合主键（patient_id, timepoint）在 DataFrame 中进行 O(1) 级别的字典抓取
            row = self.label_df.loc[(pid, tpt)]
            
            # 🌟 核心修正：精准匹配你 Task 3 标签表里的未来心脏毒性二分类列名
            # 请确保你的真实标签 CSV 中这一列叫 "cardiotoxicity_label" 或者是对应的列名
            v_tox = row["cardiotoxicity_label"]
            
            # 防御机制 B：如果该患者有这行数据，但标签格是空的（NaN），平滑处理为阴性 0
            tox_label = int(v_tox) if not pd.isna(v_tox) else 0
            return tox_label
            
        except KeyError:
            # 防御机制 C：极端异常情况，如果某个样本在标签表里完全没有出现，直接安全保底返回 0，严防跑通宵时崩溃
            return 0


    def __len__(self):
        # 稳健返回数据集的真实物理样本数量
        return len(self.samples)


    def __getitem__(self, idx):
        # =========================================================================
        # 【终极防御截断】：自适应兼容 PyTorch 套娃 List 索引冲突
        # 如果 idx 是一个列表（如 [3, 4]），说明外层框架发生了套娃，
        # 我们直接使用列表推导式递归调用自身，把这一整批数据打包成列表返回！
        # =========================================================================
        if isinstance(idx, (list, tuple, np.ndarray)):
            return [self.__getitem__(int(i)) for i in idx]
            
        # 确保 idx 是一个干净的纯整数索引
        idx = int(idx)

        pid, tpt = self.samples[idx]
        
        # =========================================================================
        # 1. 动态自适应确定当前迭代的时序数据增强组别 (0 - 9)
        # =========================================================================
        if self.is_train:
            g_idx = random.randint(0, 9) # 训练集：10 组全部轮询，榨干多样性
        else:
            g_idx = 5 + (idx % 5)        # 验证/测试集：5-9 组等距盲抽轮询，确保真实且稳定

        # =========================================================================
        # 2. 狙击手式精准读盘：直接载入只有 2-4MB 的当前组高压缩 uint8 像素块
        # 此时 self.indices_root 传入的就是你新生成的 sharded_uint8_dino_tensors 根目录
        # 磁盘读取只需不到 1 毫秒，彻底斩断 CPU IO 雪崩！
        # =========================================================================
        target_group_file = os.path.join(self.indices_root, pid, tpt, f"group_{g_idx}.pth")
        payload = torch.load(target_group_file, map_location="cpu", weights_only=False)
        
        n_cycles = payload["n_cycles"]

        # 3. 内存直接闪电提取原始 uint8 图像立方体与解剖状态码
        a2c_raw_cube = payload["a2c_global_raw"].numpy()  # 维度: (N_cycles, T_frames, 224, 224, 3) 
        a4c_raw_cube = payload["a4c_global_raw"].numpy()  # 维度: (N_cycles, T_frames, 224, 224, 3)
        a2c_status_tensor = payload["a2c_status"]          # 维度: (N_cycles, T_frames)
        a4c_status_tensor = payload["a4c_status"]          # 维度: (N_cycles, T_frames)

        # 提示：请确保你在当前类的 __init__ 内部已经声明好了你的特征转换锁：
        # self.dino_converter = T.Compose([T.ToTensor(), T.Normalize(mean=dino_mean, std=dino_std)])
        # T.ToTensor() 极其聪明，会自动把普通的 uint8 像素点等比例除以 255 转化为 0.0~1.0 的 float32

        a2c_g_cycles = []
        a4c_g_cycles = []

        # =========================================================================
        # 4. 纯内存高速数据增强与 DINOv2 均值方差归一化转换
        # =========================================================================
        for i in range(n_cycles):
            
            # ---- 4.1 内存实时处理 A2C 视角 ----
            f2_g = []
            a2c_seq = a2c_raw_cube[i] # 拿到当前周期的 (T, 224, 224, 3) uint8 序列
            for fi in range(self.num_frames_per_cycle):
                img = a2c_seq[fi]
                # 兼容性防御：确保其必定是标准的 3 通道 (224, 224, 3)
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                    
                # 💡 强力提分通道：由于离线存的是原始 uint8 像素，如果你现在想做任何
                # 空间数据增强（如旋转、缩放、颜色抖动），直接把增强算子施加在 img_3c 上！
                pil_base = self.dino_converter(img_3c) 
                f2_g.append(pil_base)
            a2c_g_cycles.append(torch.stack(f2_g, dim=0))

            # ---- 4.2 内存实时处理 A4C 视角 ----
            f4_g = []
            a4c_seq = a4c_raw_cube[i]
            for fi in range(self.num_frames_per_cycle):
                img = a4c_seq[fi]
                if img.ndim == 2:
                    img_3c = np.stack([img, img, img], axis=-1).astype(np.uint8)
                else:
                    img_3c = img.astype(np.uint8)
                    
                pil_base = self.dino_converter(img_3c)
                f4_g.append(pil_base)
            a4c_g_cycles.append(torch.stack(f4_g, dim=0))

        # =========================================================================
        # 5. 补全自监督时期的 local 局部裁剪零占位符，保护有监督主模型接口不受损
        # =========================================================================
        a2c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))
        a4c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))

        # =========================================================================
        # 6. 🚀【Task 3 专属打包区】：精准重组外层输出键名，完美喂饱前向计算流
        # =========================================================================
        # 🌟 核心修正：调用你在上一阶段追加的 Task 3 专属毒性标签解析器
        cardiotoxicity_label = self._get_label_tox(pid, tpt)

        out_dict = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),  # 完美满足主模型所需的 5D float32 视频立方体
            "a2c_local": a2c_local_tensor,
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),
            "a4c_local": a4c_local_tensor,
            "a2c_status": a2c_status_tensor,                # 完美的长整型解剖状态提示向量
            "a4c_status": a4c_status_tensor,
        }

        # 🌟 核心修正：打包为 "cardiotoxicity_label"，精准对接 forward_backward_task3 内部的解包要求
        # 抛弃原先的 "labels"，防止下游多任务脚本产生健壮性冲突
        out_dict["cardiotoxicity_label"] = torch.tensor(cardiotoxicity_label, dtype=torch.long)

        return out_dict


    def get_balanced_sampler(self, alpha=1.0):
        """
        🚀 Task 3 Exclusive Balanced Sampler (With Multi-Type Fail-Safe Alignment)
        Forces proper alignment between int/str mismatched index keys to rescue positive labels.
        """
        import pandas as pd
        import numpy as np
        from torch.utils.data import WeightedRandomSampler

        tox_labels = []
        key_error_logged = 0

        # =========================================================================
        # Step 1: Scan samples with active multi-type type alignment defense
        # =========================================================================
        for pid, tpt in self.samples:
            # First, try utilizing your native label retriever
            tox_label = self._get_label_tox(pid, tpt)
            
            # 🛡️ If it returns 0 or fallback, check if it's due to an unaligned KeyError 
            # (e.g., label_df index contains integers, but pid is passed as a string)
            if (tox_label == 0 or tox_label == -100) and self.label_df is not None:
                # Build type alternatives
                pid_alt = int(pid) if str(pid).isdigit() else str(pid)
                tpt_alt = int(tpt) if str(tpt).isdigit() else str(tpt)
                
                # Check cross-combinations to rescue the true label
                found_match = False
                for p_k in [pid, pid_alt]:
                    for t_k in [tpt, tpt_alt]:
                        if (p_k, t_k) in self.label_df.index:
                            v_tox = self.label_df.loc[(p_k, t_k), "cardiotoxicity"]
                            tox_label = int(v_tox) if not pd.isna(v_tox) else 0
                            found_match = True
                            break
                    if found_match:
                        break
                
                # High-visibility debugging wrapper if tracking keys are completely broken
                if not found_match and key_error_logged < 3:
                    print(f"\n[❌ INDEX MISMATCH ALERT] Cannot match pid: {pid} ({type(pid)}), tpt: {tpt} ({type(tpt)})")
                    print(f"[DEBUG] Available label index sample: {list(self.label_df.index[:3])}")
                    key_error_logged += 1
            
            tox_labels.append(int(tox_label))

        # =========================================================================
        # Step 2: Compute sampling priority weights safely
        # =========================================================================
        labels_series = pd.Series(tox_labels)
        class_counts = labels_series.value_counts()
        
        # Guard clause: If your CSV indexing is so broken that it still registers 0 positives,
        # fallback to a uniform random sampler instead of crashing with a division by zero error.
        if len(class_counts) < 2:
            print(f"\n[⚠️ CRITICAL ERROR] Dataset distribution still frozen at {dict(class_counts)}!")
            print(f"Check your label CSV! Ensure 'cardiotoxicity_label' column exists and IDs align perfectly.")
            sample_weights = np.ones(len(self.samples)) / len(self.samples)
        else:
            # Map inverse frequencies
            sample_weights = labels_series.map(lambda c: (1.0 / class_counts[c]) ** alpha).values
            sample_weights = sample_weights / np.sum(sample_weights)

        print(f"⚖️🧬 [Task 3 Balanced Sampler] Total Samples: {len(self.samples)} | Final Distribution: {dict(class_counts)}")
        
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

# offline validation with extracted key frames
class EchoRiskKNNViewDataset_Task3(Dataset):
    def __init__(
        self, 
        cfg, 
        csv_path, 
        indices_root, 
        label_csv_path=None, 
        num_frames_per_cycle=8, 
        max_cycles=2, 
        is_train=False,  # Hardcoded to False to maintain deterministic validation
        **kwargs
    ):
        """
        Pure Validation and Inference Dataset Container for Task 3.
        Keeps image processing deterministic (No spatial augmentations or jitter).
        """
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.indices_root = indices_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self.is_train = is_train  # Dominates the blind evaluation regime

        # Extract native foundation parameters from YAML configuration safely
        cfg_t = cfg.train.transform if hasattr(cfg, "train") else cfg["train"]["transform"]
        dino_mean = cfg_t.get("dino_mean", [0.485, 0.456, 0.406])
        dino_std = cfg_t.get("dino_std", [0.229, 0.224, 0.225])
        self.g_size = cfg_t.get("img_size", 224)

        # 🌟 Clean Flash Converter: No random rotation, affine warps, or color jitters.
        # This keeps your validation baseline predictions entirely reproducible.
        self.dino_converter = T.Compose([
            T.ToTensor(),  # Maps uint8 automatically to [0.0, 1.0] float32
            T.Normalize(mean=dino_mean, std=dino_std)
        ])

        # Seralize index mapping
        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append((row["patient_id"], row["timepoint"]))

        # Build ground-truth validation dictionary using master joint indexing
        self.label_df = None
        if label_csv_path is not None:
            raw_label_df = pd.read_csv(label_csv_path)
            self.label_df = raw_label_df.set_index(["patient_id", "timepoint"])

    def _get_label_tox(self, pid, tpt):
        """Secures task-specific target columns with robust blind test failure defense."""

        row = self.label_df.loc[(pid, tpt)]
        v_tox = row["cardiotoxicity"]
        return int(v_tox) 


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Symmetrical list packaging adapter
        if isinstance(idx, (list, tuple, np.ndarray)):
            return [self.__getitem__(int(i)) for i in idx]
            
        idx = int(idx)
        pid, tpt = self.samples[idx]

        # 🌟 Deterministic Group Selection for Validation (Groups 5-9 mod rotation)
        # Avoids randomness (random.randint) to make sure every validation run is identical
        g_idx = 5 + (idx % 5)

        # Sub-millisecond tensor stream from disk cache
        target_group_file = os.path.join(self.indices_root, pid, tpt, f"group_{g_idx}.pth")
        payload = torch.load(target_group_file, map_location="cpu", weights_only=False)
        
        n_cycles = payload["n_cycles"]
        a2c_raw_cube = payload["a2c_global_raw"].numpy()
        a4c_raw_cube = payload["a4c_global_raw"].numpy()
        a2c_status_tensor = payload["a2c_status"]
        a4c_status_tensor = payload["a4c_status"]

        a2c_g_cycles, a4c_g_cycles = [], []

        # Convert array data directly without shifting pixels
        for i in range(n_cycles):
            # A2C Flow
            f2_g = []
            for fi in range(self.num_frames_per_cycle):
                img = a2c_raw_cube[i, fi]
                img_3c = np.stack([img]*3, axis=-1).astype(np.uint8) if img.ndim == 2 else img.astype(np.uint8)
                f2_g.append(self.dino_converter(img_3c))
            a2c_g_cycles.append(torch.stack(f2_g, dim=0))

            # A4C Flow
            f4_g = []
            for fi in range(self.num_frames_per_cycle):
                img = a4c_raw_cube[i, fi]
                img_3c = np.stack([img]*3, axis=-1).astype(np.uint8) if img.ndim == 2 else img.astype(np.uint8)
                f4_g.append(self.dino_converter(img_3c))
            a4c_g_cycles.append(torch.stack(f4_g, dim=0))

        # Spatial dimensional placeholder padding
        a2c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))
        a4c_local_tensor = torch.zeros((n_cycles, self.num_frames_per_cycle, 3, 96, 96))

        # Unpack Task 3 target label
        cardiotoxicity_label = self._get_label_tox(pid, tpt)
        
        return {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(a2c_g_cycles, dim=0),
            "a2c_local": a2c_local_tensor,
            "a4c_global": torch.stack(a4c_g_cycles, dim=0),
            "a4c_local": a4c_local_tensor,
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
            "labels": torch.tensor(cardiotoxicity_label, dtype=torch.long)
        }

# online validation with online key frame extraction from dicom
class EchoRiskKNNViewDataset_Task3_online(Dataset):
    def __init__(
        self,
        cfg,
        dicom_root,
        label_csv_path=None,
        num_frames_per_cycle=16,
        max_cycles=2,
        transform=None,
        is_train=False,
        **kwargs):

        self.cfg = cfg
        self.dicom_root = dicom_root
        self.num_frames_per_cycle = num_frames_per_cycle
        self.max_cycles = max_cycles
        self.is_train = is_train

        cfg_t = (
            cfg.train.transform
            if hasattr(cfg, "train")
            else cfg["train"]["transform"]
        )

        dino_mean = cfg_t.get(
            "dino_mean",
            [0.485, 0.456, 0.406]
        )

        dino_std = cfg_t.get(
            "dino_std",
            [0.229, 0.224, 0.225]
        )

        self.g_size = cfg_t.get(
            "img_size",
            224
        )

        self.dino_converter = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=dino_mean,
                std=dino_std
            )
        ])

        self.pure_resize_processor = T.Compose([
            T.ToPILImage(),
            T.Resize((self.g_size, self.g_size))
        ])

        self.samples = []

        self.label_df = None

        if (label_csv_path is not None and os.path.exists(label_csv_path)):
            self.label_df = pd.read_csv(label_csv_path).set_index(["patient_id", "timepoint"])

        self._auto_scan_dicom_root()

    def _auto_scan_dicom_root(self):

        if not os.path.exists(self.dicom_root):
            raise ValueError(
                f"Dicom root not found: {self.dicom_root}"
            )

        for pid in sorted(os.listdir(self.dicom_root)):

            pid_dir = os.path.join(
                self.dicom_root,
                pid
            )

            if not os.path.isdir(pid_dir):
                continue

            for tpt in sorted(os.listdir(pid_dir)):

                tpt_dir = os.path.join(
                    pid_dir,
                    tpt
                )

                if not os.path.isdir(tpt_dir):
                    continue

                a2c_path = None
                a4c_path = None

                for f in os.listdir(tpt_dir):

                    fu = f.upper()

                    if not fu.endswith(".DCM"):
                        continue

                    if "_A2C" in fu:
                        a2c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                    if "_A4C" in fu:
                        a4c_path = os.path.join(
                            tpt_dir,
                            f
                        )

                # 注意这里必须在 for f 外面
                if a2c_path is not None or a4c_path is not None:

                    self.samples.append({
                        "patient_id": pid,
                        "timepoint": tpt,
                        "a2c_path": a2c_path,
                        "a4c_path": a4c_path,
                    })

        print(
            f"Found {len(self.samples)} inference samples"
        )

    def _get_label(self, pid, tpt):
        import pandas as pd
        if self.label_df is None:
            return None
        try:
            v1 = self.label_df.loc[(pid, tpt), "cardiotoxicity"]
            tox_label = int(v1) if not pd.isna(v1) else 0
            
            return tox_label
        except KeyError:
            return None

    def __len__(self):
        return len(self.samples)

    def _build_payload_from_dicom(
        self,
        a2c_path,
        a4c_path,
        ):

        a2c_video = (
            load_dicom_frames_clean(a2c_path)
            if a2c_path is not None
            else None
        )

        a4c_video = (
            load_dicom_frames_clean(a4c_path)
            if a4c_path is not None
            else None
        )

        T2 = a2c_video.shape[0] if a2c_video is not None else 0
        T4 = a4c_video.shape[0] if a4c_video is not None else 0

        a2c_group_tensors = []
        a4c_group_tensors = []

        a2c_group_statuses = []
        a4c_group_statuses = []

        a2c_idx_list = []
        a4c_idx_list = []

        for _ in range(self.max_cycles):

            # ===========================
            # A2C
            # ===========================
            f2_t_list = []
            f2_s_list = []

            if T2 > 0:

                start_blind = random.randint(
                    0,
                    max(
                        0,
                        min(
                            4,
                            T2 - self.num_frames_per_cycle
                        )
                    )
                )

                idx2 = np.linspace(
                    start_blind,
                    T2 - 1,
                    self.num_frames_per_cycle,
                    dtype=int
                )

                for val in idx2:

                    img = a2c_video[int(val)]

                    img_3c = (
                        np.stack([img] * 3, axis=-1).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(img_3c)

                    f2_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    f2_s_list.append(0)

                a2c_idx_list.append(idx2)

            else:

                for _ in range(self.num_frames_per_cycle):

                    f2_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f2_s_list.append(0)

            # ===========================
            # A4C
            # ===========================
            f4_t_list = []
            f4_s_list = []

            if T4 > 0:

                start_blind = random.randint(
                    0,
                    max(
                        0,
                        min(
                            4,
                            T4 - self.num_frames_per_cycle
                        )
                    )
                )

                idx4 = np.linspace(
                    start_blind,
                    T4 - 1,
                    self.num_frames_per_cycle,
                    dtype=int
                )

                for val in idx4:

                    img = a4c_video[int(val)]

                    img_3c = (
                        np.stack([img] * 3, axis=-1).astype(np.uint8)
                        if img.ndim == 2
                        else img.astype(np.uint8)
                    )

                    img_224 = self.pure_resize_processor(img_3c)

                    f4_t_list.append(
                        torch.from_numpy(
                            np.array(
                                img_224,
                                dtype=np.uint8
                            )
                        )
                    )

                    f4_s_list.append(0)

                a4c_idx_list.append(idx4)

            else:

                for _ in range(self.num_frames_per_cycle):

                    f4_t_list.append(
                        torch.zeros(
                            (
                                self.g_size,
                                self.g_size,
                                3
                            ),
                            dtype=torch.uint8
                        )
                    )

                    f4_s_list.append(0)

            a2c_group_tensors.append(
                torch.stack(f2_t_list, dim=0)
            )

            a4c_group_tensors.append(
                torch.stack(f4_t_list, dim=0)
            )

            a2c_group_statuses.append(
                torch.tensor(
                    f2_s_list,
                    dtype=torch.long
                )
            )

            a4c_group_statuses.append(
                torch.tensor(
                    f4_s_list,
                    dtype=torch.long
                )
            )

        del a2c_video
        del a4c_video
        gc.collect()
        return {
            "n_cycles": self.max_cycles,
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
            "a2c_idx": a2c_idx_list,
            "a4c_idx": a4c_idx_list
        }

    # =========================================================================
    # 【核心大瘦身】：专为 KNN 特征提取定制的光速加载 getItem
    # =========================================================================
    def __getitem__(self, idx):

        sample = self.samples[idx]

        pid = sample["patient_id"]
        tpt = sample["timepoint"]

        payload = self._build_payload_from_dicom(
            sample["a2c_path"],
            sample["a4c_path"],
        )
  
        n_cycles = payload["n_cycles"]

        a2c_raw_cube = payload["a2c_global_raw"].numpy()
        a4c_raw_cube = payload["a4c_global_raw"].numpy()

        a2c_status_tensor = payload["a2c_status"]
        a4c_status_tensor = payload["a4c_status"]

        a2c_g_cycles = []
        a4c_g_cycles = []

        for i in range(n_cycles):

            f2_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a2c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f2_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a2c_g_cycles.append(
                torch.stack(f2_g, dim=0)
            )

            f4_g = []

            for fi in range(self.num_frames_per_cycle):

                img = a4c_raw_cube[i][fi]

                if img.ndim == 2:
                    img = np.stack([img] * 3, axis=-1)

                f4_g.append(
                    self.dino_converter(
                        img.astype(np.uint8)
                    )
                )

            a4c_g_cycles.append(
                torch.stack(f4_g, dim=0)
            )

        out = {
            "patient_id": pid,
            "timepoint": tpt,
            "a2c_global": torch.stack(
                a2c_g_cycles,
                dim=0
            ),
            "a4c_global": torch.stack(
                a4c_g_cycles,
                dim=0
            ),
            "a2c_status": a2c_status_tensor,
            "a4c_status": a4c_status_tensor,
        }

        label = self._get_label(pid, tpt)
        

        if label is not None:
            out["cardiotoxicity_label"] = torch.tensor(label,dtype=torch.long)

        return out

