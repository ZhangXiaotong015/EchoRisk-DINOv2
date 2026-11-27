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
# from concurrent.futures import ThreadPoolExecutor
# from tqdm import tqdm
import sys
import csv
from pathlib import Path
from typing import Final
INPUT_DIR: Final[Path] = Path("/input")
MANIFEST_PATH: Final[Path] = INPUT_DIR / "manifest.csv"
VIDEOS_DIR: Final[Path] = INPUT_DIR / "videos"
REQUIRED_MANIFEST_COLS: Final[tuple[str, ...]] = (
    "patient_id",
    "timepoint",
    "video_a4c",
    "video_a2c",
)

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

# 1. 核心加载逻辑（保持单条样本处理）
def process_single_sample(sample):
    sample["a2c_video"] = (
        load_dicom_frames_clean(sample["a2c_path"])
        if sample["a2c_path"] is not None
        else None
    )
    sample["a4c_video"] = (
        load_dicom_frames_clean(sample["a4c_path"])
        if sample["a4c_path"] is not None
        else None
    )
    return sample

def _load_manifest() -> list[dict[str, str]]:
    """Read and validate the case manifest. Fails loudly on schema errors."""
    if not MANIFEST_PATH.exists():
        print(f"error: manifest not found at {MANIFEST_PATH}.", file=sys.stderr)
        sys.exit(1)

    with MANIFEST_PATH.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print("error: manifest.csv has no header row.", file=sys.stderr)
            sys.exit(1)
        missing_cols = set(REQUIRED_MANIFEST_COLS) - set(reader.fieldnames)
        if missing_cols:
            print(
                f"error: manifest is missing required columns: {sorted(missing_cols)}.",
                file=sys.stderr,
            )
            sys.exit(1)
        rows = list(reader)

    if len(rows) == 0:
        print("error: manifest.csv contains no case rows.", file=sys.stderr)
        sys.exit(1)
    return rows

def _resolve_view(filename: str) -> Path | None:
    """Resolve a manifest video filename to a path.

    Returns None if the manifest cell is an empty string (missing view per
    the manifest convention, not a file-existence check).
    """
    if filename.strip() == "":
        return None
    path = VIDEOS_DIR / filename
    if not path.exists():
        # File referenced but not found on disk. This is a data integrity
        # problem distinct from "missing view"; treat as a per-case failure
        # so the row still gets written with a fallback value (see §4).
        raise FileNotFoundError(f"referenced video not found: {path}")
    return path


# /input/
# ├── manifest.csv
# └── videos/
#     ├── ECHORISK_0001/
#     │   └── T1/
#     │       ├── ECHORISK_0001_T1_A4C.dcm
#     │       └── ECHORISK_0001_T1_A2C.dcm
#     ├── ECHORISK_0002/
#     │   ├── T1/
#     │   │   └── ECHORISK_0002_T1_A4C.dcm
#     │   └── T2/
#     │       ├── ECHORISK_0002_T2_A4C.dcm
#     │       └── ECHORISK_0002_T2_A2C.dcm
#     └── ...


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

        # if (label_csv_path is not None and os.path.exists(label_csv_path)):
        #     self.label_df = pd.read_csv(label_csv_path).set_index(["patient_id", "timepoint"])

        # if (labelLVEF_csv_path is not None and os.path.exists(labelLVEF_csv_path)):
        #     self.labelLVEF_df = pd.read_csv(labelLVEF_csv_path).set_index(["patient_id", "timepoint"])

        # self._auto_scan_dicom_root()
        self.samples = []
        manifest_rows = _load_manifest()
        for row in manifest_rows:
            patient_id = row["patient_id"]
            timepoint = row["timepoint"]
            a4c_path = _resolve_view(row["video_a4c"])
            a2c_path = _resolve_view(row["video_a2c"])
            self.samples.append({
                "patient_id": patient_id,
                "timepoint": timepoint,
                "a2c_path": a2c_path,
                "a4c_path": a4c_path,
            })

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

    
        # # 启用多线程，线程数可以设为 4 到 8，充分利用 40GB RAM
        # num_threads = 2
        
        # with ThreadPoolExecutor(max_workers=num_threads) as executor:
        #     # 使用 tqdm 包装 executor.map
        #     # total 参数告诉进度条一共有多少个样本
        #     self.preloaded_samples = list(tqdm(
        #         executor.map(process_single_sample, self.samples),
        #         total=len(self.samples),
        #         desc="Preloading DICOM Videos"
        #     ))
            
        # print(f"Successfully preloaded {len(self.preloaded_samples)} samples using {num_threads} threads.")

    def _get_label(self, pid, tpt):
        """
        根据联合主键秒级获取临床三大任务的标签，并平滑支持无标签测试集。
        返回：(gls_label, lvef_value, biomarker_label)
        """
        if self.label_df is None:
            return None, None
        try:
            # 1. 提取 Task 1 疾病分类标签（GLS恶化）
            v1 = self.label_df.loc[(pid, tpt), "lv_dysfunction"]
            gls_label = int(v1) if not pd.isna(v1) else 0
            
            # # 2. 提取 Task 2 LVEF 射血分数连续值（回归任务）
            # v2 = self.labelLVEF_df.loc[(pid, tpt), "lvef"]
            # lvef_val = (float(v2) / 100.0) if not pd.isna(v2) else 0.0
            
            return gls_label, None #lvef_val
        except KeyError:
            return None, None

    def __len__(self):
        return len(self.samples)

    def _build_payload_from_dicom(
        self,
        idx,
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

        # """直接从预加载好的内存中根据索引获取视频数据"""
        # sample = self.preloaded_samples[idx]
        
        # # 核心：直接从内存获取，不需要再运行 load_dicom_frames_clean 读盘了！
        # a2c_video = sample["a2c_video"]
        # a4c_video = sample["a4c_video"]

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
            idx,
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

        # # label, lvef_val = self._get_label(pid, tpt)
        # label, _ = self._get_label(pid, tpt)
        

        # if label is not None:
        #     out["labels"] = torch.tensor(label,dtype=torch.long)
        #     # out["lvef"] = torch.tensor(lvef_val, dtype=torch.float)                 # 匹配前向计算的 labels_lvef

        return out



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

        # if (label_csv_path is not None and os.path.exists(label_csv_path)):
        #     self.label_df = pd.read_csv(label_csv_path).set_index(["patient_id", "timepoint"])

        # self._auto_scan_dicom_root()
        self.samples = []
        manifest_rows = _load_manifest()
        for row in manifest_rows:
            patient_id = row["patient_id"]
            timepoint = row["timepoint"]
            a4c_path = _resolve_view(row["video_a4c"])
            a2c_path = _resolve_view(row["video_a2c"])
            self.samples.append({
                "patient_id": patient_id,
                "timepoint": timepoint,
                "a2c_path": a2c_path,
                "a4c_path": a4c_path,
            })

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

