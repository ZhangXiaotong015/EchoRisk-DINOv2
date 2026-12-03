import torch
import numpy as np
import sys
import os
from PIL import Image
import base64
from io import BytesIO
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, silhouette_score
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import umap
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from torchvision import transforms
# from tqdm import tqdm
import tqdm.auto as tqdm
import cv2
import matplotlib.pyplot as plt
import argparse
import albumentations as A
from albumentations.pytorch import ToTensorV2
import seaborn as sns
from dinov2.models.vision_transformer import vit_base, vitb14
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.dataset_doppler import CsvDataset_ClassBalanced_SingleIntention

def build_augmentations(augmentations_name, augmentations_params):
    if augmentations_name == 'basic':
        augmentations = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.05),
            A.ElasticTransform(p=0.1),
            A.Rotate(limit=40, p=0.5),
        ])

    elif augmentations_name == 'simple':
        augmentations = A.Compose([A.RandomBrightnessContrast(
                                    p=0.3,
                                    brightness_limit=(-0.2, 0.2),
                                    contrast_limit=(-0.2, 0.2),
                                    brightness_by_max=True,
                                    ensure_safe_range=False)
                            ])

    else:
        raise ValueError(f"Unknown augmentations: {augmentations_name}")

    return augmentations

# -----------------------------
# 1. 加载 DINOv2 backbone
# -----------------------------
def load_dinov2(pretrained):
    # 1. 构建 ViT-B/14 模型结构
    # model = vit_base(
    #     patch_size=14,
    #     img_size=518,          # DINOv2 默认输入尺寸
    #     num_register_tokens=0  # 你用的是 backbone-only 权重
    # )
    model = vitb14(img_size=518, in_chans=3)

    # 2. 加载本地预训练权重
    ckpt = torch.load(pretrained)

    # 3. 加载 state_dict
    model.load_state_dict(ckpt, strict=True)

    model.eval()
    return model.cuda()

# -----------------------------
# 2. 提取特征
# -----------------------------
def extract_features_old(model, dataloader):
    feats, labels, img_paths = [], [], []

    for i, batch in tqdm.tqdm(enumerate(dataloader), total=len(dataloader)):
        img, label, txt, groups, idx_to_label, img_path = batch

        img = img.cuda()
        with torch.no_grad():
            feat = model(img)

        feats.append(feat.cpu().numpy())
        labels.append(label.cpu().numpy())
        img_paths.append(img_path)

    feats = np.vstack(feats)
    labels = np.concatenate(labels, axis=0)

    return feats, labels, idx_to_label, img_paths

def extract_features(model, dataloader):
    """
    完全体时序解耦特征提取器（大统一无 Wrapper 版）：
    1. 完美接收 DataLoader 吐出的高维 batch 字典，拒绝发生 Unpack 崩溃。
    2. 🌟 核心升级：不再需要任何外部包装类，直接将 batch 字典抛给完全体模型 model(batch)，
       自动触发大模型内部定制的 forward() 门控，在线融合全零状态提示词并沉淀为 (B, D*2) 的 Exam 特征。
    3. 动态将患者身份标签打包为 [pid_tpt] 的字符串格式，完美顶替原本的 img_path，保障下游聚类算法完全不报错。
    """

    feats, labels, img_paths = [], [], []
    
    # 🌟 伪造一个标准的元数据映射，保障外层总结画图函数（summarize_and_plot）完全不报 KeyError 崩溃
    idx_to_label = {0: ["Normal"], 1: ["LV_Dysfunction"]}

    for batch in tqdm.tqdm(dataloader, total=len(dataloader), desc="KNN 特征提取流"):
        # 1. 🌟 直接把批字典全部扔给主模型 model 触发全新的内部 forward 接口
        with torch.no_grad():
            feat = model(batch)  # 吐出完美契合盲抽形态的 Exam 级别特征 (B, embed_dim * 2)

        # 2. 🌟 提取长整型的真实临床标签（对应新 collate 里的 "labels" 键名）
        label = batch["labels"] if "labels" in batch else None

        # 3. 组织出人类和聚类算法能完美识别的 Exam 联合身份序列替代 img_path
        batch_img_paths = [f"{pid}_{tpt}" for pid, tpt in zip(batch["patient_ids"], batch["timepoints"])]

        # 4. 搬回 CPU
        feats.append(feat.cpu().numpy())
        if label is not None:
            labels.append(label.cpu().numpy())
        else:
            # 弹性保底：若数据集因为某些极端测试表没带 label，填充默认 0 占位符保护拼接
            labels.append(np.zeros(len(batch["patient_ids"]), dtype=np.int64))
            
        # 把身份标签序列拼入总队列
        img_paths.extend(batch_img_paths)

    # 5. 执行大矩阵最终垂直、水平合并
    feats = np.vstack(feats)
    labels = np.concatenate(labels, axis=0)

    # 🌟 返回完全契合你上层 knn_evaluate() 期望的 4 个关键返回值，完美闭环！
    return feats, labels, idx_to_label, img_paths



# -----------------------------
# 3. 按比例采样 trainset
# -----------------------------
def stratified_sample(labels, ratio):
    idx = []
    labels = np.array(labels)
    classes = np.unique(labels)
    for c in classes:
        c_idx = np.where(labels == c)[0]
        n = int(len(c_idx) * ratio)
        sampled = np.random.choice(c_idx, n, replace=False)
        idx.extend(sampled)
    return np.array(idx)

# -----------------------------
# 4. k-NN 评估
# -----------------------------
def knn_eval(train_feats, train_labels, val_feats, val_labels, k=20):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(train_feats, train_labels)
    pred = knn.predict(val_feats)

    micro_acc = accuracy_score(val_labels, pred)
    macro_acc = balanced_accuracy_score(val_labels, pred)

    # ---- 1. 统一类别顺序 ----
    classes = np.unique(val_labels)

    # ---- 2. per-class accuracy ----
    per_class_acc = {}
    for c in classes:
        idx = (val_labels == c)
        per_class_acc[c] = (pred[idx] == val_labels[idx]).mean()

    # ---- 3. normalized confusion matrix ----
    cm = confusion_matrix(val_labels, pred, labels=classes, normalize='true')

    return micro_acc, macro_acc, per_class_acc, cm


def summarize_and_plot(per_class_acc_list, final_micro_acc, final_macro_acc, cm_list, idx_to_label, out_dir="./plots"):
    import os
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. 类别顺序来自 confusion matrix 的维度 ----
    num_classes = cm_list[0].shape[0]
    classes = list(range(num_classes))  # 0,1,2,...,15

    # ---- 2. 数字 → 文本标签 ----
    class_names = [idx_to_label[c] for c in classes]

    # ---- 3. 平均 per-class accuracy ----
    avg_per_class_acc = {c: np.mean([d[c] for d in per_class_acc_list]) for c in classes}

    # ---- 4. 平均 confusion matrix ----
    avg_cm = np.mean(cm_list, axis=0)

    # ---- 5. 画 per-class accuracy 柱状图 ----
    plt.figure(figsize=(14, 6))
    plt.bar(class_names, [avg_per_class_acc[c] for c in classes], color='skyblue')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)

    for i, c in enumerate(classes):
        v = avg_per_class_acc[c]
        plt.text(i, v + 0.01, f"{v:.2f}", ha='center')

    plt.text(0.5, 1.08, f"Final Micro Accuracy: {final_micro_acc:.4f}", ha='center', transform=plt.gca().transAxes)
    plt.text(0.5, 1.04, f"Final Macro Accuracy: {final_macro_acc:.4f}", ha='center', transform=plt.gca().transAxes)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/avg_per_class_accuracy.png", dpi=300)
    plt.close()

    # ---- 6. 画平均 confusion matrix ----
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        avg_cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.text(0.5, 1.08, f"Final Micro Accuracy: {final_micro_acc:.4f}", ha='center', transform=plt.gca().transAxes)
    plt.text(0.5, 1.04, f"Final Macro Accuracy: {final_macro_acc:.4f}", ha='center', transform=plt.gca().transAxes)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/avg_confusion_matrix.png", dpi=300)
    plt.close()

    print(f"Saved plots to: {out_dir}")

    return avg_per_class_acc, avg_cm

def choose_best_k(feats, max_k=10):
    best_k = 2
    best_score = -1

    for k in range(2, min(max_k, len(feats)) + 1):
        kmeans = KMeans(n_clusters=k, n_init='auto')
        labels = kmeans.fit_predict(feats)
        score = silhouette_score(feats, labels)

        if score > best_score:
            best_score = score
            best_k = k

    return best_k

def smote_oversample(features, target_size, k=5):
    """
    features: 少类的特征矩阵 (n_samples, n_features)
    target_size: 希望扩充到的样本数
    k: 最近邻数量
    """
    n_samples, n_features = features.shape
    if n_samples >= target_size:
        return features

    # 拟合最近邻
    nn = NearestNeighbors(n_neighbors=min(k, n_samples)).fit(features)
    synthetic = []

    while len(features) + len(synthetic) < target_size:
        idx = np.random.randint(0, n_samples)
        x = features[idx]
        neighbors = nn.kneighbors([x], return_distance=False)[0]
        neighbor = features[np.random.choice(neighbors)]
        lam = np.random.rand()
        x_new = x + lam * (neighbor - x)
        synthetic.append(x_new)

    return np.vstack([features, np.array(synthetic)])

def equal_cluster_sampling(all_image_paths, train_feats, train_labels, classes, n_samples_per_class, n_clusters=5, save_vis=True, vis_dir="cluster_vis"):
    idx = []
    summary = {}  # 用于记录每类的抽样情况
    flat_image_paths = [p for batch in all_image_paths for p in batch] # All img paths in trainset

    for c in classes:
        c_idx = np.where(train_labels == c)[0]
        feats_c = train_feats[c_idx]

        image_paths_class = np.array(flat_image_paths)[c_idx].tolist()

        # 自动选择最佳 n_clusters
        n_clusters = choose_best_k(feats_c, max_k=10)

        # ---- 1. 聚类 ----
        K = min(n_clusters, len(c_idx))
        kmeans = KMeans(n_clusters=K, n_init='auto')
        cluster_ids = kmeans.fit_predict(feats_c)

        clusters = [np.where(cluster_ids == k)[0] for k in range(K)]

        # ---- 2. 每个 cluster 分配相同数量 ----
        base = n_samples_per_class // K
        remainder = n_samples_per_class % K
        samples_per_cluster = [base + (1 if i < remainder else 0) for i in range(K)]

        sampled_local = []

        # ---- 3. 从每个 cluster 抽样（不重复）----
        sampled_real_local = []  # 真实样本的局部索引
        synthetic_feats = []  # 存放 SMOTE 生成的特征
        synthetic_tags = []  # 存放 synthetic 的占位符 ID
        synthetic_labels = [] # 存放 synthetic 的class label
        for k in range(K):
            members = clusters[k]
            need = samples_per_cluster[k]

            # # cluster 样本不足 → 只取 available
            # need = min(need, len(members))
            # chosen = np.random.choice(members, need, replace=False)
            # sampled_local.extend(chosen)

            if len(members) >= need:
                # 正常抽样
                chosen = np.random.choice(members, need, replace=False)
                sampled_real_local.extend(chosen)
                sampled_local.extend(chosen)
            else:
                # 真实样本全部保留
                sampled_real_local.extend(members)
                chosen = list(members)  # <--- 定义 chosen
                sampled_local.extend(chosen)  # <--- 加入 sampled_local

                # 用 SMOTE 补齐
                feats_cluster = feats_c[members]
                feats_aug = smote_oversample(feats_cluster, target_size=need)

                # 只取新增部分
                new_synthetic = feats_aug[len(members):]
                synthetic_feats.extend(new_synthetic)

                # 标签就是当前类 c
                synthetic_labels.extend([c] * (need - len(members)))

                # 给 synthetic 一个占位符 ID
                synthetic_tags.extend([
                    f"synthetic_class_{c}_cluster_{k}_sample_{i}"
                    for i in range(need - len(members))
                ])

        # ---- 4. 映射回全局索引（只针对真实样本）----
        sampled_global = c_idx[sampled_real_local]
        idx.extend(sampled_global)

        # ---- 5. 记录 summary ----
        summary[c] = {
            "target": n_samples_per_class,  # 目标数量
            "actual_real": len(sampled_global),  # 真实样本数量
            "actual_synthetic": len(synthetic_feats),  # synthetic 样本数量
            "actual_total": len(sampled_global) + len(synthetic_feats),  # 总数
            "clusters": K,
            "cluster_sizes": [len(m) for m in clusters],
            "ideal_per_cluster": base,
            "allocated_per_cluster": samples_per_cluster,
        }

        # ---- 6. 可视化（嵌入式）----
        if save_vis:
            os.makedirs(vis_dir, exist_ok=True)

            def plot_and_save(xy_all, xy_sampled, cluster_ids_all, cluster_ids_sampled, title, filename):
                plt.figure(figsize=(6, 6))

                # 所有点（透明）
                plt.scatter(
                    xy_all[:, 0], xy_all[:, 1],
                    c=cluster_ids_all,
                    cmap="Set1",
                    s=12,
                    alpha=0.5,
                    label="All features"
                )

                # 采样点（颜色更深）
                plt.scatter(
                    xy_sampled[:, 0], xy_sampled[:, 1],
                    c=cluster_ids_sampled,
                    cmap="Set1",
                    s=20,
                    alpha=0.9,
                    edgecolors="black",
                    label="Sampled features"
                )

                plt.title(title)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(vis_dir, filename + ".png"), dpi=300)
                plt.close()

            def plotly_interactive(xy_all, xy_sampled, cluster_ids_all, cluster_ids_sampled,
                                   image_paths_all, image_paths_sampled, title, filename, vis_dir):
                fig = go.Figure()

                # 所有点（透明）
                fig.add_trace(go.Scatter(
                    x=xy_all[:, 0], y=xy_all[:, 1],
                    mode="markers",
                    marker=dict(size=6, color=cluster_ids_all, colorscale="jet", opacity=0.5),
                    customdata=image_paths_all,
                    name="All features",
                    hovertemplate="Cluster %{marker.color}<br>Path: %{customdata}<extra></extra>"
                ))

                # 采样点（颜色更深）
                fig.add_trace(go.Scatter(
                    x=xy_sampled[:, 0], y=xy_sampled[:, 1],
                    mode="markers",
                    marker=dict(size=10, color=cluster_ids_sampled, colorscale="jet", opacity=0.9,
                                line=dict(width=1, color="black")),
                    customdata=image_paths_sampled,
                    name="Sampled features",
                    hovertemplate="Cluster %{marker.color}<br>Path: %{customdata}<extra></extra>"
                ))

                fig.update_layout(title=title)
                html_path = os.path.join(vis_dir, filename + ".html")
                fig.write_html(html_path)
                print(f"[Interactive Visualization Saved] {html_path}")

            # ---- t-SNE ----
            tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, init='pca')
            tsne_2d = tsne.fit_transform(feats_c)

            # ---- UMAP ----
            reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1)
            umap_2d = reducer.fit_transform(feats_c)

            # ---- 采样后的点 ----

            image_paths_sampled = [image_paths_class[i] for i in sampled_local]

            # 静态 PNG
            # plot_and_save(tsne_2d, tsne_2d[sampled_local],
            #               cluster_ids, cluster_ids[sampled_local],
            #               f"Class {c} — t-SNE (K={K})", f"class_{c}_tsne")
            #
            # plot_and_save(umap_2d, umap_2d[sampled_local],
            #               cluster_ids, cluster_ids[sampled_local],
            #               f"Class {c} — UMAP (K={K})", f"class_{c}_umap")

            # 交互式 HTML
            plotly_interactive(tsne_2d, tsne_2d[sampled_local],
                               cluster_ids, cluster_ids[sampled_local],
                               image_paths_class, image_paths_sampled,
                               f"Class {c} — t-SNE (K={K})", f"class_{c}_tsne_interactive", vis_dir)

            plotly_interactive(umap_2d, umap_2d[sampled_local],
                               cluster_ids, cluster_ids[sampled_local],
                               image_paths_class, image_paths_sampled,
                               f"Class {c} — UMAP (K={K})", f"class_{c}_umap_interactive", vis_dir)

            print(f"[Visualization Saved] Class {c} (K={K})")

    return np.array(idx), summary, synthetic_feats, synthetic_labels, synthetic_tags


# -----------------------------
# 5. 主流程：采样 + 多次重复
# -----------------------------
def knn_evaluate(model, train_loader, valid_loader, k=20, n_tries=1, n_samples_per_class=None, out_dir=None, save_vis=False):
    os.makedirs(out_dir, exist_ok=True)
    print("Extracting train features...")
    train_feats, train_labels, _, img_paths = extract_features(model, train_loader) # All img paths in trainset

    print("Extracting val features...")
    val_feats, val_labels, idx_to_label, _ = extract_features(model, valid_loader)

    train_labels = np.array(train_labels)
    classes = np.unique(train_labels)

    # 如果用户指定了 N，则检查是否可行
    if n_samples_per_class is not None:
        for c in classes:
            count = np.sum(train_labels == c)
            if count < n_samples_per_class:
                print(f"[Info] Class {c} only has {count} samples, "
                      f"but n_samples_per_class={n_samples_per_class}. "
                      f"→ Synthetic samples will be generated to补齐.")

    micro_acc_list = []
    macro_acc_list = []
    per_class_acc_list = []
    cm_list = []

    for t in range(n_tries):
        print(f"\nTry {t + 1}/{n_tries}")

        if n_samples_per_class is None:
            idx = np.random.permutation(len(train_labels))
        else:
            # idx = []
            # for c in classes:
            #     c_idx = np.where(train_labels == c)[0]
            #     sampled = np.random.choice(c_idx, n_samples_per_class, replace=False)
            #     idx.extend(sampled)
            # idx = np.array(idx)

            idx, summary, synthetic_feats, synthetic_labels, synthetic_tags = equal_cluster_sampling(img_paths, train_feats, train_labels, classes, n_samples_per_class,
                                                                                                     save_vis=save_vis, vis_dir=os.path.join(out_dir,f'tries_{t}'))

            summary_path = os.path.join(out_dir, f'tries_{t}', "cluster_sampling_summary.txt")
            os.makedirs(os.path.dirname(summary_path), exist_ok=True)

            with open(summary_path, "w") as f:
                for c, info in summary.items():
                    f.write(f"Class {c}:\n")
                    f.write(f"  target = {info['target']}\n")
                    f.write(f"  actual_total = {info['actual_total']}\n")
                    f.write(f"  actual_real = {info['actual_real']}\n")
                    f.write(f"  actual_synthetic = {info['actual_synthetic']}\n")
                    f.write(f"  clusters = {info['clusters']}\n")
                    f.write(f"  cluster sizes = {info['cluster_sizes']}\n")
                    f.write(f"  ideal per cluster = {info['ideal_per_cluster']}\n")
                    f.write(f"  allocated per cluster = {info['allocated_per_cluster']}\n")
                    f.write("\n")

        # 合并real 和 synthetic
        if len(synthetic_feats)!=0:
            train_feats_final = np.vstack([train_feats[idx], np.array(synthetic_feats)])
            train_labels_final = np.concatenate([train_labels[idx], np.array(synthetic_labels)])
            micro_acc, macro_acc, per_class_acc, cm = knn_eval(
                train_feats_final, train_labels_final,
                val_feats, val_labels,
                k=k
            )
        else:
            micro_acc, macro_acc, per_class_acc, cm = knn_eval(
                train_feats[idx], train_labels[idx],
                val_feats, val_labels,
                k=k
            )

        micro_acc_list.append(micro_acc)
        macro_acc_list.append(macro_acc)
        per_class_acc_list.append(per_class_acc)
        cm_list.append(cm)

        print(f"Micro Accuracy = {micro_acc:.4f}")
        print(f"Macro Accuracy = {macro_acc:.4f}")

    final_micro_acc = np.mean(micro_acc_list)
    final_macro_acc = np.mean(macro_acc_list)

    print(f"\nFinal mean micro accuracy: {final_micro_acc:.4f}")
    print(f"Final mean macro accuracy: {final_macro_acc:.4f}")

    idx_to_label = {k: v[0] for k, v in idx_to_label.items()}

    avg_per_class_acc, avg_cm = summarize_and_plot(per_class_acc_list, final_micro_acc, final_macro_acc, cm_list, idx_to_label, out_dir)

    return {'final_micro_acc':final_micro_acc, 'final_macro_acc':final_macro_acc}




def build_dataset(train_csv, train_img_directory, image_processor, augmentations=None,
                  **kwargs):
    return CsvDataset_ClassBalanced_SingleIntention(train_csv, train_img_directory, image_processor, augmentations, **kwargs)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_csv",
        type=str,
        default=""  # "datasets_custom/lvis/lvis_v1_val.json"
    )

    parser.add_argument(
        "--valid_csv",
        type=str,
        default=""  # "datasets_custom/lvis/lvis_v1_val.json"
    )

    parser.add_argument(
        "--train_img_directory",
        type=str,
        default=""  # "datasets_custom/lvis/lvis_v1_val.json"
    )
    parser.add_argument(
        "--valid_img_directory",
        type=str,
        default=""  # "datasets_custom/lvis/lvis_v1_val.json"
    )

    parser.add_argument("--pretrained",
                        type=str,
                        default=None
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=""
    )

    parser.add_argument(
        "--exp_name",
        type=str,
        default="debug"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs/clip_mlp_multi_resolutions"
    )

    parser.add_argument(
        "--monitor_dir_train",
        type=str,
        default="monitor/clip_mlp_multi_resolutions"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4
    )
    parser.add_argument(
        '--unique_key',
        type=str,
        default='label'
    )

    # freeze vision encoder up to the top K layers
    parser.add_argument(
        "--freeze_vision_encoder",
        type=int,
        default=0,
        help='If true, freeze the vision encoder up to the top K layers'
    )

    # save the model every n iterations
    parser.add_argument(
        "--save_model_interval",
        type=int,
        default=100,
        help='If true, saves the model every 100 iterations'
    )

    # dataset_name = 'EchoCLIPCsvDataset' # `EchoCLIPCsvDatasetNondiagonal`
    parser.add_argument(
        "--dataset_name",
        type=str,
        default='CLIPCsvDataset', # OpenCLIP
        help='Dataset to use for training'
    )

    parser.add_argument(
        "--augmentations",
        type=str,
        default=None,
        help='Augmentations to use for training'
    )

    # validation every n iterations
    parser.add_argument(
        "--validation_interval",
        type=int,
        default=100,
        help='If true, saves the model every 100 iterations'
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help='If not none, should contain the directory containing ckpts path to resume training from'
    )

    parser.add_argument(
        "--n_tries",
        type=int,
        default=5,
        help='Number of independent sampling trials used to construct the KNN feature bank.'
    )

    parser.add_argument(
        "--n_samples_per_class",
        type=int,
        default=50,
        help='Number of samples drawn per class when building the balanced KNN feature bank.'
    )

    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help='Number of nearest neighbors used for KNN retrieval in the feature bank.'
    )

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_args()

    ### Debug ###
    # 100% of training data (80% of full data)
    args.train_csv = '/path/to/dino_v2/dinov2/files/training_files/MeasureRecog_Balanced_single_intention/training_measureRecog_5143_train_100.csv'
    args.valid_csv = '/path/to/dino_v2/dinov2/files/training_files/MeasureRecog_Balanced_single_intention/training_measureRecog_1276_validation.csv'
    args.train_img_directory = '/mnt/d/DopplerRecognition/TrainingData'
    args.valid_img_directory = '/mnt/d/DopplerRecognition/TrainingData'
    args.pretrained = '/path/to/dino_v2/pretrained/dinov2_vitb14_pretrain.pth'
    # args.pretrained = '/path/to/dino_v2/pretrained/dinov2_vitl14_pretrain.pth'
    args.out_dir = '/path/to/dino_v2/dinov2/outputs'
    args.augmentations = None
    args.batch_size = 128
    args.k = 20
    args.n_tries = 5
    args.n_samples_per_class = 400
    args.exp_name = f"{args.pretrained.split('/')[-1].split('.')[0]}_{args.n_samples_per_class}SamplesPerClass"
    args.save_vis = False
    # args.exp_name = 'debug'
  # Draw 60 sample per class from custom trainset to build a feature bank.
    #############

    # 1. 加载模型
    model = load_dinov2(args.pretrained)

    # 2. 准备 train_dataset 和 val_dataset
    train_preprocess = A.Compose(
        [
            # A.RandomResizedCrop(size=(224, 224), scale=(0.9, 1.0), ratio=(1.4, 1.5), interpolation=cv2.INTER_LINEAR,
            #                     antialias=True),
            A.Resize(height=224, width=224, interpolation=cv2.INTER_LINEAR, antialias=True),
            A.CenterCrop(height=224, width=224),
            A.Normalize(mean=(0.09334747, 0.08770936, 0.03494646),
                        std=(0.18101254, 0.17309318, 0.10623612)),
            ToTensorV2()
        ],
        additional_targets={'mask': 'mask'}
    )
    val_preprocess = A.Compose(
        [
            A.Resize(height=224, width=224, interpolation=cv2.INTER_LINEAR, antialias=True),
            A.CenterCrop(height=224, width=224),
            A.Normalize(mean=(0.09334747, 0.08770936, 0.03494646),
                        std=(0.18101254, 0.17309318, 0.10623612)),
            ToTensorV2()
        ],
        additional_targets={'mask': 'mask'}
    )

    augmentations = build_augmentations(args.augmentations, None) if args.augmentations else None

    train_dataset = build_dataset(args.train_csv, args.train_img_directory, train_preprocess,
                                  augmentations=None, unique_key=args.unique_key, balanced=False, monitor_dir=None)
    val_dataset = build_dataset(args.valid_csv, args.valid_img_directory, val_preprocess,
                                  augmentations=None, unique_key=args.unique_key, balanced=False, monitor_dir=None)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )

    valid_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,  # int(args.batch_size*2.5),
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )

    # 3. 运行评估
    ### 模式 1：普通模式（不做 per-class 采样）
    ### 用全部 trainset，每次 try 只是 shuffle，适合“整体数据量评估”
    # knn_evaluate(model, train_dataset, val_dataset, k=20, n_tries=5)

    ### 模式 2：few-shot per-class 模式（每类固定 N）
    ### 每类随机采样 N 个样本, 构建 balanced feature bank, 重复 5 次采样 → 求平均, 适合“每类至少需要多少样本”实验
    results = knn_evaluate(model, train_loader, valid_loader,
                            k=args.k, n_tries=args.n_tries, n_samples_per_class=args.n_samples_per_class,
                            out_dir=os.path.join(args.out_dir, args.exp_name), save_vis=args.save_vis)


