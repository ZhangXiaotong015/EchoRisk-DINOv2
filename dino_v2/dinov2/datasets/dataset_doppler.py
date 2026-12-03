from torch.utils.data import Dataset, WeightedRandomSampler
import pandas as pd
import random
import os
import numpy as np
import imageio
import pydicom
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms.functional as F
import torch

def read_dicom_file(dicom_path: str, output_path: str = None):
    """ Read a DICOM file and return the image array.
    """
    dicom = pydicom.dcmread(dicom_path)

    try:
        image = dicom.pixel_array
    except:
        raise ValueError(dicom_path)

    # save image as PNG if output_path is not None:
    if output_path is not None:
        output_path = output_path + '.png'
        imageio.imwrite(output_path, image)
        print(f"Saved image to {output_path}")

    # convert to uint8:
    if image.dtype != "uint8":
        #image[image < np.percentile(image, 0.01)] = np.percentile(image, 0.01)
        #image[image > np.percentile(image, 0.99)] = np.percentile(image, 0.99)
        print(image.min())
        image[image == np.min(image)] = np.min(image[image > np.min(image)])
        print(image.min())
        image = (image - np.min(image) / (np.max(image) + 0.001) * 255).astype("uint8")


    return image, dicom

class CsvDataset_ClassBalanced_SingleIntention(Dataset):
    def __init__(self, cfg, csv_path, img_directory=None, image_processor=None, augmentations=None, balanced=True, monitor_dir=None, **kwargs):
        self.cfg = cfg
        self.img_directory = img_directory if img_directory is not None else ''
        self.csv_path = csv_path
        self.key_img, self.key_txt = 'image', 'label'
        self.unique_key = kwargs.get('unique_key', 'label')
        self.monitor_dir = monitor_dir
        self.data = pd.read_csv(self.csv_path)
        self.unique_labels = self.data[self.unique_key].unique()
        self.label_to_idx = {lbl: i for i, lbl in enumerate(self.unique_labels)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_to_idx.items()}
        self.image_processor = image_processor
        self.augmentations = augmentations
        self.balanced = balanced
        # 定义大类分组（全称）
        self.group_map = {
            "AV": ["Aortic Regurgitation", "Aortic Valve Opening", "Left Ventricular Outflow Tract"],
            "MV": ["Mitral Regurgitation", "Mitral Valve Trace", "Mitral Valve E-wave Acceleration"],
            "PV": ["Pulmonic Regurgitation", "Pulmonary Vein Opening", "Right Ventricular Outflow Tract"],
            "TV": ["Tricuspid Regurgitation", "Tricuspid Valve E-wave Acceleration"],
            "NoOrgan": ["No Organ"],
            "PVein": ["Pulmonary Vein"],
            "SEP": ["Septum"],
            "LAT": ["Lateral Wall"],
            "RV": ["Right Ventricle"]
        }

        # 给每个样本打上大类标签
        self.data["group"] = self.data[self.unique_key].apply(self._map_to_group)

    def _map_to_group(self, label):
        for group, members in self.group_map.items():
            if label in members:
                return group
        return "Unknown"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.balanced:
            # 训练模式：强制 fine class 均衡
            classes = list(self.data[self.unique_key].unique())
            cls = classes[idx % len(classes)]
            sample_idx = random.choice(self.data[self.data[self.unique_key] == cls].index.tolist())
        else:
            # 验证模式：保持原始分布
            sample_idx = idx
            # cls = self.data.loc[sample_idx, self.unique_key]

        row = self.data.loc[sample_idx]
        img_path = os.path.join(self.img_directory, row[self.key_img])
        txt = row[self.key_txt]  # 文本标签，例如 "Aortic Regurgitation"
        label = self.label_to_idx[txt]  # 文本 → 数字映射

        img, ds = read_dicom_file(img_path)
        img = Image.fromarray(img)

        if self.augmentations is not None:
            img = self.augmentations(image=np.array(img))['image']
            img = Image.fromarray(img)

        if self.image_processor is not None:
            # img = self.image_processor(img)
            img = self.image_processor(image=np.array(img))['image'] # (3,224,224)

        group = row["group"]   # 同时返回 group
        # 返回 img, fine class idx, fine class, group
        return img, label, txt, group, self.idx_to_label, img_path.replace('TrainingData','TrainingDataPNG')+'.png'

    def get_balanced_sampler(self, alpha=1.0):  # class-wise balancing
        class_counts = self.data[self.unique_key].value_counts()
        weights = self.data[self.unique_key].map(lambda c: (1.0 / class_counts[c]) ** alpha)
        return WeightedRandomSampler(weights.values, num_samples=len(weights), replacement=True)

    def monitor_distribution(self, epoch, sampled_groups=None, sampled_fine_labels=None):
        if self.monitor_dir is None:
            return
        os.makedirs(self.monitor_dir, exist_ok=True)

        # === Group distribution ===
        if sampled_groups is None and sampled_fine_labels is not None:
            # 如果没有直接传 group，就用 fine label 映射回 group
            sampled_groups = [self._map_to_group(lbl) for lbl in sampled_fine_labels]

        if sampled_groups is not None:
            group_counts = pd.Series(sampled_groups).value_counts()
        else:
            group_counts = self.data["group"].value_counts()

        plt.figure(figsize=(12,6))
        ax = group_counts.plot(kind="bar")
        plt.title(f"Group distribution at epoch {epoch}")
        plt.ylabel("Count")
        plt.tight_layout()
        for container in ax.containers:
            ax.bar_label(container, label_type='edge')
        plt.savefig(f"{self.monitor_dir}/group_distribution.png")
        plt.close()

        with open(f"{self.monitor_dir}/group_distribution.txt", "a") as f:
            f.write(f"\nEpoch {epoch}\n")
            f.write(group_counts.to_string())
            f.write("\n" + "="*40 + "\n")

        # === Fine class distribution ===
        if sampled_fine_labels is not None:
            fine_counts = pd.Series(sampled_fine_labels).value_counts()
        else:
            fine_counts = self.data[self.unique_key].value_counts()

        plt.figure(figsize=(12,6))
        ax = fine_counts.plot(kind="bar")
        plt.title(f"Fine class distribution at epoch {epoch}")
        plt.ylabel("Count")
        plt.tight_layout()
        for container in ax.containers:
            ax.bar_label(container, label_type='edge')
        plt.savefig(f"{self.monitor_dir}/fine_distribution.png")
        plt.close()

        with open(f"{self.monitor_dir}/fine_distribution.txt", "a") as f:
            f.write(f"\nEpoch {epoch}\n")
            f.write(fine_counts.to_string())
            f.write("\n" + "="*40 + "\n")


class CsvDataset_FineTune_ClassBalanced_SingleIntention(Dataset):
    def __init__(self, cfg, csv_path, img_directory=None, image_processor_global=None, image_processor_local=None, augmentations=None, balanced=True, monitor_dir=None, **kwargs):
        self.cfg = cfg
        self.img_directory = img_directory if img_directory is not None else ''
        self.csv_path = csv_path
        self.key_img, self.key_txt = 'image', 'label'
        self.unique_key = kwargs.get('unique_key', 'label')
        self.monitor_dir = monitor_dir.format(exp_name=cfg.train.exp_name)
        self.data = pd.read_csv(self.csv_path)
        self.unique_labels = self.data[self.unique_key].unique()
        self.label_to_idx = {lbl: i for i, lbl in enumerate(self.unique_labels)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_to_idx.items()}
        self.image_processor_global = image_processor_global
        self.image_processor_local = image_processor_local
        self.augmentations = augmentations
        self.balanced = balanced
        # 定义大类分组（全称）
        self.group_map = {
            "AV": ["Aortic Regurgitation", "Aortic Valve Opening", "Left Ventricular Outflow Tract"],
            "MV": ["Mitral Regurgitation", "Mitral Valve Trace", "Mitral Valve E-wave Acceleration"],
            "PV": ["Pulmonic Regurgitation", "Pulmonary Vein Opening", "Right Ventricular Outflow Tract"],
            "TV": ["Tricuspid Regurgitation", "Tricuspid Valve E-wave Acceleration"],
            "NoOrgan": ["No Organ"],
            "PVein": ["Pulmonary Vein"],
            "SEP": ["Septum"],
            "LAT": ["Lateral Wall"],
            "RV": ["Right Ventricle"]
        }

        # 给每个样本打上大类标签
        self.data["group"] = self.data[self.unique_key].apply(self._map_to_group)

    def _map_to_group(self, label):
        for group, members in self.group_map.items():
            if label in members:
                return group
        return "Unknown"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.balanced:
            # 训练模式：强制 fine class 均衡
            classes = list(self.data[self.unique_key].unique())
            cls = classes[idx % len(classes)]
            sample_idx = random.choice(self.data[self.data[self.unique_key] == cls].index.tolist())
        else:
            # 验证模式：保持原始分布
            sample_idx = idx
            # cls = self.data.loc[sample_idx, self.unique_key]

        row = self.data.loc[sample_idx]
        img_path = os.path.join(self.img_directory, row[self.key_img])
        txt = row[self.key_txt]  # 文本标签，例如 "Aortic Regurgitation"
        label = self.label_to_idx[txt]  # 文本 → 数字映射

        img, ds = read_dicom_file(img_path)
        img = Image.fromarray(img)

        ## Local Crop ##
        if os.path.basename(img_path) in ['HC373I9M','I1KKNT98']:
            Bmode_loc = {'HC373I9M':{'y0': 0, 'y1': 211, 'x0': 364, 'x1': 617},
                         'I1KKNT98':{'y0': 0, 'y1': 209, 'x0': 371, 'x1': 634}}
            local_crops = self.local_crop_noBmodeCoords(ds, img, img_path, Bmode_loc)
        elif os.path.basename(img_path) in ['EC2CB396']:
            local_crops = self.local_crop_layoutLR(ds, img, img_path)
        else:
            local_crops = self.local_crop(ds, img, img_path)

        processed_local_crops = []
        for crop in local_crops:
            arr = np.array(crop) # (128,128,3)

            # 如果定义了 augmentations，先做增强
            if self.augmentations is not None:
                arr = self.augmentations(image=arr)['image']

            # 再做 local preprocess
            if self.image_processor_local is not None:
                arr = self.image_processor_local(image=arr)['image'] # (3,128,128)

            processed_local_crops.append(arr)

        ## Global Crop ##
        # if self.augmentations is not None:
        #     img = self.augmentations(image=np.array(img))['image']
        #     img = Image.fromarray(img)
        # if self.image_processor_global is not None:
        #     # img = self.image_processor(img)
        #     img = self.image_processor_global(image=np.array(img))['image'].unsqueeze(0) # (1,3,224,224)

        ## Global Crop ##
        global_crops = []
        for _ in range(2):
            img_aug = img
            if self.augmentations is not None:
                img_aug = self.augmentations(image=np.array(img))['image']
                img_aug = Image.fromarray(img_aug)

            if self.image_processor_global is not None:
                arr = self.image_processor_global(image=np.array(img_aug))['image']  # (3,224,224)
                global_crops.append(arr)

        group = row["group"]   # 同时返回 group
        # 返回 img, fine class idx, fine class, group
        # return img, label, txt, group, self.idx_to_label, img_path.replace('TrainingData','TrainingDataPNG')+'.png'
        return ({
            "global_crops": global_crops,
            "local_crops": processed_local_crops,
            "label": label,
            "txt": txt,
            "group": row["group"],
            "idx_to_label": self.idx_to_label,
            "img_path": img_path.replace('TrainingData','TrainingDataPNG')+'.png'
        }, label)

    def local_crop(self, ds, img, img_path):
        H, W = ds.Rows, ds.Columns
        regions = ds[0x00186011]
        item_bmode = regions[0]

        # B-mode ROI
        x0 = int(item_bmode[0x00186018].value)
        y0 = int(item_bmode[0x0018601A].value)
        x1 = int(item_bmode[0x0018601C].value)
        y1 = int(item_bmode[0x0018601E].value)

        # Spectrum ROI：取第一段的 x0_ 和最后一段的 x1_
        item_first = regions[1]
        item_last = regions[-1]

        x0_ = int(item_first[0x00186018].value)
        y0_ = int(item_first[0x0018601A].value)
        x1_ = int(item_last[0x0018601C].value)
        y1_ = int(item_last[0x0018601E].value)

        # clip 坐标防止越界
        x0_ = np.clip(x0_, 0, W)
        x1_ = np.clip(x1_, 0, W)
        y0_ = np.clip(y0_, 0, H)
        y1_ = np.clip(y1_, 0, H)

        img_np = np.array(img)
        local_crops = []

        target_size = (self.cfg.crops.local_crops_size, self.cfg.crops.local_crops_size)

        # ---- B-mode crop ----
        Bmode_roi = img_np[y0:y1, x0:x1]
        Bmode_crop = F.resize(torch.from_numpy(Bmode_roi).permute(2, 0, 1),
                              size=target_size)
        # local_crops.append(Bmode_crop.permute(1,2,0))
        # 检查异常
        Bmode_crop_check = Bmode_crop.float()
        if torch.isnan(Bmode_crop_check).any() or torch.isinf(Bmode_crop_check).any() \
                or Bmode_crop_check.mean() <= 1e-6 or Bmode_crop_check.std() <= 1e-6:
            raise ValueError(f"Invalid crop detected at {img_path}: x0_:{x0_}, y0_:{y0_}, x1_:{x1_}, y1_:{y1_}")
        else:
            local_crops.append(Bmode_crop.permute(1,2,0))

        # ---- Spectrum ROI ----
        spectrum_roi = img_np[y0_:y1_, x0_:x1_].copy()
        bw = x1 - x0  # B-mode 宽度


        for _ in range(self.cfg.crops.local_crops_number - 1):
            if (x1_ - x0_) > bw:
                start_x = random.randint(x0_, x1_ - bw) - x0_
                end_x = start_x + bw
            else:
                start_x, end_x = x0_ - x0_, x1_ - x0_

            spectrum_crop_ = spectrum_roi[:, start_x:end_x].copy()
            try:
                spectrum_crop = F.resize(torch.from_numpy(spectrum_crop_).permute(2, 0, 1), size=target_size) # (3,128,128)
            except:
                raise ValueError(f"Invalid crop detected at {img_path}: x0_:{x0_}, y0_:{y0_}, x1_:{x1_}, y1_:{y1_}, bw:{bw}, start_x:{start_x}, end_x:{end_x}, img_np:{img_np.shape}, spectrum_roi:{spectrum_roi.shape}, spectrum_crop_:{spectrum_crop_.shape}")
            # local_crops.append(spectrum_crop.permute(1,2,0))
            # 检查异常
            spectrum_crop_check = spectrum_crop.float()
            if torch.isnan(spectrum_crop_check).any() or torch.isinf(spectrum_crop_check).any() \
                    or spectrum_crop_check.mean() <= 1e-6 or spectrum_crop_check.std() <= 1e-6:
                raise ValueError(f"Invalid crop detected at {img_path}")
            else:
                local_crops.append(spectrum_crop.permute(1,2,0))

        return local_crops

    def local_crop_noBmodeCoords(self, ds, img, img_path, Bmode_loc):
        H, W = ds.Rows, ds.Columns
        regions = ds[0x00186011]
        case_name = os.path.basename(img_path)

        # B-mode ROI
        x0 = int(Bmode_loc[case_name]['x0'])
        y0 = int(Bmode_loc[case_name]['y0'])
        x1 = int(Bmode_loc[case_name]['x1'])
        y1 = int(Bmode_loc[case_name]['y1'])

        # Spectrum ROI：取第一段的 x0_ 和最后一段的 x1_
        item_first = regions[0]
        item_last = regions[-1]

        x0_ = int(item_first[0x00186018].value)
        y0_ = int(item_first[0x0018601A].value)
        x1_ = int(item_last[0x0018601C].value)
        y1_ = int(item_last[0x0018601E].value)

        # clip 坐标防止越界
        x0_ = np.clip(x0_, 0, W)
        x1_ = np.clip(x1_, 0, W)
        y0_ = np.clip(y0_, 0, H)
        y1_ = np.clip(y1_, 0, H)

        img_np = np.array(img)
        local_crops = []

        target_size = (self.cfg.crops.local_crops_size, self.cfg.crops.local_crops_size)

        # ---- B-mode crop ----
        Bmode_roi = img_np[y0:y1, x0:x1]
        Bmode_crop = F.resize(torch.from_numpy(Bmode_roi).permute(2, 0, 1),
                              size=target_size)
        # local_crops.append(Bmode_crop.permute(1,2,0))
        # 检查异常
        Bmode_crop_check = Bmode_crop.float()
        if torch.isnan(Bmode_crop_check).any() or torch.isinf(Bmode_crop_check).any() \
                or Bmode_crop_check.mean() <= 1e-6 or Bmode_crop_check.std() <= 1e-6:
            raise ValueError(f"Invalid crop detected at {img_path}: x0_:{x0_}, y0_:{y0_}, x1_:{x1_}, y1_:{y1_}")
        else:
            local_crops.append(Bmode_crop.permute(1,2,0))

        # ---- Spectrum ROI ----
        spectrum_roi = img_np[y0_:y1_, x0_:x1_].copy()
        bw = x1 - x0  # B-mode 宽度


        for _ in range(self.cfg.crops.local_crops_number - 1):
            if (x1_ - x0_) > bw:
                start_x = random.randint(x0_, x1_ - bw) - x0_
                end_x = start_x + bw
            else:
                start_x, end_x = x0_ - x0_, x1_ - x0_

            spectrum_crop_ = spectrum_roi[:, start_x:end_x].copy()
            try:
                spectrum_crop = F.resize(torch.from_numpy(spectrum_crop_).permute(2, 0, 1), size=target_size) # (3,128,128)
            except:
                raise ValueError(f"Invalid crop detected at {img_path}: x0_:{x0_}, y0_:{y0_}, x1_:{x1_}, y1_:{y1_}, bw:{bw}, start_x:{start_x}, end_x:{end_x}, img_np:{img_np.shape}, spectrum_roi:{spectrum_roi.shape}, spectrum_crop_:{spectrum_crop_.shape}")
            # local_crops.append(spectrum_crop.permute(1,2,0))
            # 检查异常
            spectrum_crop_check = spectrum_crop.float()
            if torch.isnan(spectrum_crop_check).any() or torch.isinf(spectrum_crop_check).any() \
                    or spectrum_crop_check.mean() <= 1e-6 or spectrum_crop_check.std() <= 1e-6:
                raise ValueError(f"Invalid crop detected at {img_path}")
            else:
                local_crops.append(spectrum_crop.permute(1,2,0))

        return local_crops

    def local_crop_layoutLR(self, ds, img, img_path):
        H, W = ds.Rows, ds.Columns
        regions = ds[0x00186011]
        item_bmode = regions[0]

        # B-mode ROI
        x0 = int(item_bmode[0x00186018].value)
        y0 = int(item_bmode[0x0018601A].value)
        x1 = int(item_bmode[0x0018601C].value)
        y1 = int(item_bmode[0x0018601E].value)

        # Spectrum ROI：取第一段的 x0_ 和最后一段的 x1_
        item_first = regions[1]
        item_last = regions[-1]

        x0_ = int(item_first[0x00186018].value)
        y0_ = int(item_first[0x0018601A].value)
        x1_ = int(item_last[0x0018601C].value)
        y1_ = int(item_last[0x0018601E].value)

        # clip 坐标防止越界
        x0_ = np.clip(x0_, 0, W)
        x1_ = np.clip(x1_, 0, W)
        y0_ = np.clip(y0_, 0, H)
        y1_ = np.clip(y1_, 0, H)

        img_np = np.array(img)
        local_crops = []

        target_size = (self.cfg.crops.local_crops_size, self.cfg.crops.local_crops_size)

        # ---- B-mode crop ----
        Bmode_roi = img_np[y0:y1, x0:x1]
        Bmode_crop = F.resize(torch.from_numpy(Bmode_roi).permute(2, 0, 1),
                              size=target_size)
        # local_crops.append(Bmode_crop.permute(1,2,0))
        # 检查异常
        Bmode_crop_check = Bmode_crop.float()
        if torch.isnan(Bmode_crop_check).any() or torch.isinf(Bmode_crop_check).any() \
                or Bmode_crop_check.mean() <= 1e-6 or Bmode_crop_check.std() <= 1e-6:
            raise ValueError(f"Invalid crop detected at {img_path}: x0_:{x0_}, y0_:{y0_}, x1_:{x1_}, y1_:{y1_}")
        else:
            local_crops.append(Bmode_crop.permute(1,2,0))

        # ---- Spectrum ROI ----
        spectrum_roi = img_np[y0_:y1_, x0_:x1_].copy()
        bw = (x1_ - x0_) // 2


        for _ in range(self.cfg.crops.local_crops_number - 1):
            if (x1_ - x0_) > bw:
                start_x = random.randint(x0_, x1_ - bw) - x0_
                end_x = start_x + bw
            else:
                start_x, end_x = x0_ - x0_, x1_ - x0_

            spectrum_crop_ = spectrum_roi[:, start_x:end_x].copy()
            try:
                spectrum_crop = F.resize(torch.from_numpy(spectrum_crop_).permute(2, 0, 1), size=target_size) # (3,128,128)
            except:
                raise ValueError(f"Invalid crop detected at {img_path}: x0_:{x0_}, y0_:{y0_}, x1_:{x1_}, y1_:{y1_}, bw:{bw}, start_x:{start_x}, end_x:{end_x}, img_np:{img_np.shape}, spectrum_roi:{spectrum_roi.shape}, spectrum_crop_:{spectrum_crop_.shape}")
            # local_crops.append(spectrum_crop.permute(1,2,0))
            # 检查异常
            spectrum_crop_check = spectrum_crop.float()
            if torch.isnan(spectrum_crop_check).any() or torch.isinf(spectrum_crop_check).any() \
                    or spectrum_crop_check.mean() <= 1e-6 or spectrum_crop_check.std() <= 1e-6:
                raise ValueError(f"Invalid crop detected at {img_path}")
            else:
                local_crops.append(spectrum_crop.permute(1,2,0))

        return local_crops

    def get_balanced_sampler(self, alpha=1.0):  # class-wise balancing
        class_counts = self.data[self.unique_key].value_counts()
        weights = self.data[self.unique_key].map(lambda c: (1.0 / class_counts[c]) ** alpha)
        return WeightedRandomSampler(weights.values, num_samples=len(weights), replacement=True)

    def monitor_distribution(self, iter, sampled_groups=None, sampled_fine_labels=None):
        if self.monitor_dir is None:
            return

        os.makedirs(self.monitor_dir, exist_ok=True)

        # === Group distribution ===
        if sampled_groups is None and sampled_fine_labels is not None:
            # 如果没有直接传 group，就用 fine label 映射回 group
            sampled_groups = [self._map_to_group(lbl) for lbl in sampled_fine_labels]

        if sampled_groups is not None:
            group_counts = pd.Series(sampled_groups).value_counts()
        else:
            group_counts = self.data["group"].value_counts()

        plt.figure(figsize=(12,6))
        ax = group_counts.plot(kind="bar")
        plt.title(f"Group distribution at iteration {iter}")
        plt.ylabel("Count")
        plt.tight_layout()
        for container in ax.containers:
            ax.bar_label(container, label_type='edge')
        plt.savefig(f"{self.monitor_dir}/group_distribution.png")
        plt.close()

        with open(f"{self.monitor_dir}/group_distribution.txt", "a") as f:
            f.write(f"\nIteration {iter}\n")
            f.write(group_counts.to_string())
            f.write("\n" + "="*40 + "\n")

        # === Fine class distribution ===
        if sampled_fine_labels is not None:
            fine_counts = pd.Series(sampled_fine_labels).value_counts()
        else:
            fine_counts = self.data[self.unique_key].value_counts()

        plt.figure(figsize=(12,6))
        ax = fine_counts.plot(kind="bar")
        plt.title(f"Fine class distribution at iteration {iter}")
        plt.ylabel("Count")
        plt.tight_layout()
        for container in ax.containers:
            ax.bar_label(container, label_type='edge')
        plt.savefig(f"{self.monitor_dir}/fine_distribution.png")
        plt.close()

        with open(f"{self.monitor_dir}/fine_distribution.txt", "a") as f:
            f.write(f"\nIteration {iter}\n")
            f.write(fine_counts.to_string())
            f.write("\n" + "="*40 + "\n")