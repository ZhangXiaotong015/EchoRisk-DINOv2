import csv
import os
import random
import pandas as pd
import json

random.seed(42)  # 固定随机性


def data_split():
    data_directory = '/mnt/d/DopplerRecognition/TrainingData'
    out_dir = '/path/to/dino_v2/dinov2/files/training_files/MeasureRecog_Balanced_single_intention'
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, "training_measureRecog_{}.csv")
    folder_label_map = "/path/to/dino_v2/dinov2/files/cardiac_measure_types_single_intention.json"

    # 固定比例
    validation_ratio = 0.2
    train_ratios = [0.2, 0.4, 0.6, 0.8, 1.0]  # of 80% of the full data

    # 获取所有文件
    all_frames = []
    for root, dirs, files in os.walk(data_directory):
        if ".svn" in dirs:
            dirs.remove(".svn")
        for file in files:
            if root.split('/')[-1] in ['ARAVO', 'MRMvtrace', 'PRPVO']:
                continue
            all_frames.append(os.path.join(root, file))
    print(f"Found {len(all_frames)} frames in {data_directory}")

    # folder -> label 映射
    with open(folder_label_map) as f:
        folder_to_label = json.load(f)

    list_of_possible_folder_names = list(folder_to_label.keys())

    # 构建数据
    data = []
    for frame_path in all_frames:
        id = frame_path.replace(data_directory, "")
        full_path_to_folder_name = os.path.dirname(frame_path)
        folder_name = os.path.basename(full_path_to_folder_name)
        while folder_name not in list_of_possible_folder_names:
            full_path_to_folder_name = os.path.dirname(full_path_to_folder_name)
            folder_name = os.path.basename(full_path_to_folder_name)
        gt_label = folder_to_label.get(folder_name)
        image = os.path.relpath(frame_path, data_directory)
        data.append({"image": image, "label": gt_label, "id": id, "folder": folder_name})

    df = pd.DataFrame(data)

    # 按最深 folder 分组
    validation_data = []
    train_data = []
    for folder, group_df in df.groupby("folder"):
        indices = group_df.index.tolist()
        random.shuffle(indices)
        n_val = int(len(indices) * validation_ratio)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        validation_data.extend(df.loc[val_idx].to_dict("records"))
        train_data.extend(df.loc[train_idx].to_dict("records"))

    # 写 validation 固定集
    val_file = output_file.format(f"{len(validation_data)}_validation")
    pd.DataFrame(validation_data).to_csv(val_file, index=False)
    print(f"Validation data written to {val_file}")

    # 写不同比例的 training 子集
    for ratio in train_ratios:
        subset = []
        for folder, group_df in pd.DataFrame(train_data).groupby("folder"):
            indices = group_df.index.tolist()
            random.shuffle(indices)
            n_sub = int(len(indices) * ratio)
            sub_idx = indices[:n_sub]
            subset.extend(group_df.loc[sub_idx].to_dict("records"))

        train_file = output_file.format(f"{len(subset)}_train_{int(ratio * 100)}")
        pd.DataFrame(subset).to_csv(train_file, index=False)
        print(f"Training subset ({int(ratio * 100)}%) written to {train_file}")


if __name__ == "__main__":
    data_split()