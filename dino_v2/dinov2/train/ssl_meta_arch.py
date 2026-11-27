# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from functools import partial
import logging
import math
import torch
from torch import nn
from torch.nn import functional as F
from dinov2.loss import DINOLoss, iBOTPatchLoss, KoLeoLoss, FocalLoss
from dinov2.models import build_model_from_cfg
from dinov2.layers import DINOHead
from dinov2.utils.utils import has_batchnorms
from dinov2.utils.param_groups import get_params_groups_with_decay, fuse_params_groups
from dinov2.fsdp import get_fsdp_wrapper, ShardedGradScaler, get_fsdp_modules, reshard_fsdp_model

from dinov2.models.vision_transformer import BlockChunk


try:
    from xformers.ops import fmha
except ImportError:
    raise AssertionError("xFormers is required for training")


logger = logging.getLogger("dinov2")

def interpolate_pos_embed(state_dict, model):
    if "pos_embed" in state_dict:
        pos_embed_checkpoint = state_dict["pos_embed"]
        pos_embed_model = model.pos_embed

        if pos_embed_checkpoint.shape != pos_embed_model.shape:
            logger.info(f"Interpolating position embedding from {pos_embed_checkpoint.shape} to {pos_embed_model.shape}")

            # 拆分 cls_token 和 patch tokens
            cls_token = pos_embed_checkpoint[:, 0:1, :]
            pos_tokens = pos_embed_checkpoint[:, 1:, :]

            # 原始 patch grid
            num_patches = pos_tokens.shape[1]
            orig_size = int(num_patches ** 0.5)   # 假设是方形
            pos_tokens = pos_tokens.reshape(1, orig_size, orig_size, -1).permute(0, 3, 1, 2)

            # 目标 patch grid
            num_patches_new = pos_embed_model.shape[1] - 1
            new_size = int(num_patches_new ** 0.5)

            # 插值到目标大小
            pos_tokens = F.interpolate(pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).reshape(1, new_size*new_size, -1)

            # 拼回 cls_token
            new_pos_embed = torch.cat((cls_token, pos_tokens), dim=1)
            state_dict["pos_embed"] = new_pos_embed

    return state_dict


class LoRALinear(nn.Module):
    def __init__(self, linear_layer, rank=4, alpha=1.0):
        super().__init__()
        self.linear = linear_layer
        self.rank = rank
        self.alpha = alpha

        # 定义低秩分解矩阵
        self.lora_A = nn.Linear(linear_layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, linear_layer.out_features, bias=False)

        # 严格遵循行业标准的初始化方式
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        # 【核心修复】：使用 rsLoRA 缩放因子，在大 rank 下防止梯度骤变导致表征崩溃
        self.scaling = self.alpha / math.sqrt(self.rank)

    def forward(self, x):
        # 原线性层输出 + 带正确缩放的 LoRA 增量输出
        return self.linear(x) + self.lora_B(self.lora_A(x)) * self.scaling

class LoRAFeatureDistill(nn.Module):
    def __init__(self, cfg, rank=4, alpha=1.0):
        """
        完全体多模态三任务版（双专家 LoRA 究极提分版）：支持 6D 视频输入、A4C/A2C 双视角融合。
        彻底解耦 Task 1 (GLS分类) 与 Task 2 (LVEF回归) 在主干网络中的特异性特征表达。
        """
        super().__init__()
        self.cfg = cfg

        # A. 从配置构建骨干网络 (需确保外部 build_model_from_cfg 函数可用)
        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)

        # B. 加载预训练权重
        chkpt = torch.load(cfg.student.pretrained_weights, map_location="cpu")
        state_dict = chkpt["model"] if "model" in chkpt else chkpt
        state_dict = interpolate_pos_embed(state_dict, student_backbone)
        student_backbone.load_state_dict(state_dict, strict=False)
        teacher_backbone.load_state_dict(state_dict, strict=False)

        # C. 固定 Teacher 参数，冻结 Student 基座
        for p in teacher_backbone.parameters():
            p.requires_grad = False
        for p in student_backbone.parameters():
            p.requires_grad = False

        # =========================================================================
        # 🛠️ 【=== 究极提分重构：双专家 LoRA 独立分家注入 ===】
        # 为分类(GLS)和回归(LVEF)在同一个主干网络上定制完全独立的特征通路，彻底阻断负迁移
        # =========================================================================
        lora_targets = []
        for name, module in student_backbone.named_modules():
            if isinstance(module, nn.Linear):
                if any(target in name for target in ["qkv"]):
                    lora_targets.append((name, module))

        for name, module in lora_targets:
            parent = student_backbone
            name_parts = name.split(".")
            for p in name_parts[:-1]:
                parent = getattr(parent, p)

            # 专家 1：专供 GLS 分类与特征蒸馏的微观运动 LoRA 旁路
            new_lora_gls = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, name_parts[-1] + "_gls", new_lora_gls)
            
            # 专家 2：专供 LVEF 连续回归的宏观极限轮廓容积 LoRA 旁路
            new_lora_lvef = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, name_parts[-1] + "_lvef", new_lora_lvef)

            # 激活双专家分支的所有可训练梯度
            for p in new_lora_gls.lora_A.parameters(): p.requires_grad = True
            for p in new_lora_gls.lora_B.parameters(): p.requires_grad = True
            for p in new_lora_lvef.lora_A.parameters(): p.requires_grad = True
            for p in new_lora_lvef.lora_B.parameters(): p.requires_grad = True

        self.teacher = teacher_backbone
        self.student = student_backbone
        self.embed_dim = embed_dim

        # =========================================================================
        # 1. 临床解剖提示词状态编码层 (多任务共享空间基座)
        # =========================================================================
        self.status_embedder = nn.Embedding(3, embed_dim)
        nn.init.normal_(self.status_embedder.weight, std=0.02)
        for p in self.status_embedder.parameters(): 
            p.requires_grad = True

        self.status_dropout = nn.Dropout(p=0.2)

        # =========================================================================
        # 2. 视角专属的可学习时序位置编码 (解决 Transformer 时间盲区)
        # =========================================================================
        self.max_frames = cfg.train.max_cycles * cfg.train.num_frames_per_cycle
        
        self.a2c_pos_embed = nn.Parameter(torch.zeros(1, self.max_frames, embed_dim))
        self.a4c_pos_embed = nn.Parameter(torch.zeros(1, self.max_frames, embed_dim))
        
        nn.init.normal_(self.a2c_pos_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.a4c_pos_embed, mean=0.0, std=0.02)

        self.a2c_pos_embed.requires_grad = True
        self.a4c_pos_embed.requires_grad = True

        # =========================================================================
        # 3. 时序编码器分裂解耦 (解决宏观腔体容积与微观肌壁毒性的时间特征冲突)
        # =========================================================================
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=8, dim_feedforward=embed_dim * 2, batch_first=True
        )
        
        # Branch A: 负责捕捉连续斑点滑行轨迹的 [微观运动学时序编码器] (专供 GLS 与 Biomarker)
        self.micro_time_transformer_a2c = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.micro_time_transformer_a4c = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Branch B: 负责捕捉极限轮廓容积变化的 [宏观运动学时序编码器] (专供 LVEF)
        self.macro_time_transformer_a2c = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.macro_time_transformer_a4c = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # 激活时序网络所有梯度
        for t in [self.micro_time_transformer_a2c, self.micro_time_transformer_a4c, 
                  self.macro_time_transformer_a2c, self.macro_time_transformer_a4c]:
            for p in t.parameters(): 
                p.requires_grad = True

        # =========================================================================
        # ⚖️ Instantiate Focal Loss Once for Class Imbalance Defense
        # =========================================================================
        self.gls_focal_loss = FocalLoss(alpha=0.25, gamma=1.0, reduction='mean')

        # =========================================================================
        # 4. 三位一体独立决策分类/回归 Head 阵列 (Late Fusion 强拼接维度翻倍)
        # =========================================================================
        # Task 1: LV Dysfunction 二分类 Head (比赛核心主指标)
        self.gls_classifier = nn.Linear(embed_dim * 2, cfg.task_cls.num_classes)
        
        # Task 2: LVEF 射血分数连续回归 Head (MAE 考评)
        self.lvef_regressor = nn.Sequential(
            nn.Linear(embed_dim * 6, embed_dim * 2), # 承接拓展到 6 倍维度的极值特征
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1) # 输出 Exam 级别的单个连续百分比数值 [0, 1] 归一化值
        )
        
        # Task 3: Biomarker Elevated 标志物二分类 Head (强力提分辅助项)
        self.biomarker_classifier = nn.Linear(embed_dim * 2, cfg.task_cls.num_classes)

        # 激活所有决策头梯度
        for h in [self.gls_classifier, self.lvef_regressor, self.biomarker_classifier]:
            for p in h.parameters(): 
                p.requires_grad = True

        print(f"[究极提分重构成功] 成功注入 A/B 双独立专家 LoRA 旁路。主干底层特征空间针对分类与回归任务实现绝对隔离。")

    def forward_features(self, x, model):
        """帧级特征提取：安全提取最后一层特征块的 [CLS] Token"""
        intermediate_layers = model.get_intermediate_layers(x, n=1)
        last_layer_tensor = intermediate_layers[0]  # [B_flat, N_tokens+1, D]
        cls_token = last_layer_tensor[:, 0]         # [B_flat, D]
        return cls_token

    def _process_video_view(self, video_tensor, status_tensor, backbone_model, time_transformer, pos_embed):
        """
        核心处理区：融汇视觉特征与临床标记。
        自适应适配：无论是传入 micro_time_transformer 还是 macro_time_transformer 都能完美吐出视角向量。
        """
        B, N_cycles, T_frames, C, H, W = video_tensor.shape
        
        # 1. 压扁前三维送到 DINOv2 基座提取帧级 CLS 表征 -> (B * N * T, D)，此时 N*T = 16
        x_flat = video_tensor.view(B * N_cycles * T_frames, C, H, W)
        frames_feat = self.forward_features(x_flat, backbone_model)
        
        # 2. 融入临床解剖提示词
        if status_tensor is not None:
            status_flat = status_tensor.view(B * N_cycles * T_frames).long()
            
            # 【反作弊强化】：针对 16 帧短序列的精细化反作弊
            if self.training:
                mask = (torch.rand(status_flat.shape, device=status_flat.device) > 0.25).long()
                status_flat = status_flat * mask
            
            status_vectors = self.status_embedder(status_flat)
            frames_feat = frames_feat + status_vectors
        
        # 3. 恢复时序序列送入 Transformer -> (B, 16, D)
        seq_len = N_cycles * T_frames
        x_seq = frames_feat.view(B, seq_len, self.embed_dim)
        
        # 4. 注入专属时序位置编码
        x_seq = x_seq + pos_embed[:, :seq_len, :]
        
        # 5. 时序网络编码并沉淀
        x_seq_encoded = time_transformer(x_seq)
        view_feat = x_seq_encoded.mean(dim=1) # 时序均值池化 -> (B, D)
        
        return frames_feat, view_feat

    def _activate_lora_expert(self, expert_type="gls"):
        """
        核心控制流：动态切换主干网络中的 LoRA 专家。
        将原本指向基础全连接层的线性变换，平滑平移至专精当前任务的独立低秩旁路通路。
        """
        for name, module in self.student.named_modules():
            name_parts = name.split(".")
            parent = self.student
            for p in name_parts[:-1]:
                parent = getattr(parent, p)
            
            # 检查当前层在 __init__ 中是否存在对应的专属专家实例
            expert_name = name_parts[-1] + f"_{expert_type}"
            if hasattr(parent, expert_name):
                # 动态重定向：将网络运行时看到的特征通路指向专属专家
                target_expert = getattr(parent, expert_name)
                setattr(parent, name_parts[-1], target_expert)

    def forward_backward_old(self, images, teacher_temp=None):
        """
        双专家多任务前向后向一体化最终打榜版（JAHA 机制 + 双专家通路 + Huber Loss 升级）：
        Task 1 (LVEF回归) 与 Task 2 (GLS分类) 从底层主干特征到决策头全链路彻底隔离。
        """
        # =========================================================================
        # 1. 强力解包多任务全量 Batch 数据字典
        # =========================================================================
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)
        
        labels_gls = images['labels'].cuda(non_blocking=True).long()                         # GLS恶化二分类标签
        labels_lvef = images['lvef'].cuda(non_blocking=True).float().unsqueeze(-1)          # LVEF连续标签 (B, 1)
        labels_biomarker = images['biomarker_elevated'].cuda(non_blocking=True).long()       # 标志物二分类标签

        B, N, T, C, H, W = a2c_global.shape
        seq_len = N * T  # 16帧

        # =========================================================================
        # 2. 教师网络特征抽取 (保持冻结，不受学生动态专家切换影响)
        # =========================================================================
        with torch.no_grad():
            a2c_flat_t = a2c_global.view(B * N * T, C, H, W)
            a4c_flat_t = a4c_global.view(B * N * T, C, H, W)
            
            teacher_a2c_feat = self.forward_features(a2c_flat_t, self.teacher)
            teacher_a4c_feat = self.forward_features(a4c_flat_t, self.teacher)
            
            teacher_all_feat = torch.cat([teacher_a2c_feat, teacher_a4c_feat], dim=0)
            teacher_feat_norm = F.normalize(teacher_all_feat, dim=-1, p=2)

        # =========================================================================
        # 3.【激活 GLS 专家通路】抽取微观特征并计算分类损失与特征蒸馏
        # =========================================================================
        self._activate_lora_expert(expert_type="gls")

        # 送入微观时序网络
        a2c_frames_micro_raw, a2c_view_micro = self._process_video_view(
            a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
        )
        a4c_frames_micro_raw, a4c_view_micro = self._process_video_view(
            a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
        )
        exam_features_micro = torch.cat([a2c_view_micro, a4c_view_micro], dim=-1) # (B, D * 2)

        # 计算特征对齐与时序差分蒸馏 (基于 GLS 专家特征进行概率拓扑约束)
        if teacher_temp is None:
            student_all_feat = torch.cat([a2c_frames_micro_raw, a4c_frames_micro_raw], dim=0)
            student_feat_norm = F.normalize(student_all_feat, dim=-1, p=2)
            loss_distill = F.mse_loss(student_feat_norm, teacher_feat_norm)
        else:
            student_all_feat = torch.cat([a2c_frames_micro_raw, a4c_frames_micro_raw], dim=0)
            student_feat_norm = F.normalize(student_all_feat, dim=-1, p=2)
            
            teacher_soft = F.softmax(teacher_feat_norm / teacher_temp, dim=-1)
            student_log_soft = F.log_softmax(student_feat_norm / teacher_temp, dim=-1)
            loss_kl = F.kl_div(student_log_soft, teacher_soft, reduction="batchmean") * (teacher_temp ** 2)

            # JAHA 运动速度场时序差分
            student_feat_seq = student_feat_norm.view(B * 2, seq_len, self.embed_dim)
            teacher_feat_seq = teacher_feat_norm.view(B * 2, seq_len, self.embed_dim)
            student_diff = student_feat_seq[:, 1:, :] - student_feat_seq[:, :-1, :]
            teacher_diff = teacher_feat_seq[:, 1:, :] - teacher_feat_seq[:, :-1, :]
            student_diff_norm = F.normalize(student_diff, dim=-1, p=2)
            teacher_diff_norm = F.normalize(teacher_diff, dim=-1, p=2)
            loss_speckle = F.mse_loss(student_diff_norm, teacher_diff_norm)

            loss_distill = loss_kl + 0.5 * loss_speckle

        # 计算 Task 2 (官方分类) 损失
        logits_gls = self.gls_classifier(exam_features_micro)
        # loss_cls_gls = F.cross_entropy(logits_gls, labels_gls)
        loss_cls_gls = self.gls_focal_loss(logits_gls, labels_gls)

        # 辅助 Biomarker 分类
        logits_biomarker = self.biomarker_classifier(exam_features_micro)
        loss_cls_biomarker = F.cross_entropy(logits_biomarker, labels_biomarker)

        # =========================================================================
        # 4. 🌟【一键切流：激活 LVEF 专家通路】纯净抽取宏观特征并计算连续回归损失
        # =========================================================================
        self._activate_lora_expert(expert_type="lvef")

        # 再次调用基础函数，此时由于底层线性层被动态拦截，提取出的全量帧特征完全隶属于 LVEF 专属空间
        a2c_frames_lvef_raw, _ = self._process_video_view(
            a2c_global, a2c_status, self.student, self.macro_time_transformer_a2c, self.a2c_pos_embed
        )
        a4c_frames_lvef_raw, _ = self._process_video_view(
            a4c_global, a4c_status, self.student, self.macro_time_transformer_a4c, self.a4c_pos_embed
        )

        # 注入宏观 Transformer 编码交互
        a2c_seq_macro = a2c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a2c_pos_embed[:, :seq_len, :]
        a4c_seq_macro = a4c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a4c_pos_embed[:, :seq_len, :]
        a2c_frames_macro_encoded = self.macro_time_transformer_a2c(a2c_seq_macro)
        a4c_frames_macro_encoded = self.macro_time_transformer_a4c(a4c_seq_macro)

        # JAHA 极限轮廓容积锚定 (Mean + Max + Min 强强拼接)
        anchor_macro_a2c = torch.cat([a2c_frames_macro_encoded.mean(dim=1), a2c_frames_macro_encoded.max(dim=1)[0], a2c_frames_macro_encoded.min(dim=1)[0]], dim=-1)
        anchor_macro_a4c = torch.cat([a4c_frames_macro_encoded.mean(dim=1), a4c_frames_macro_encoded.max(dim=1)[0], a4c_frames_macro_encoded.min(dim=1)[0]], dim=-1)
        exam_features_macro = torch.cat([anchor_macro_a2c, anchor_macro_a4c], dim=-1) # (B, D * 6)

        pred_lvef = self.lvef_regressor(exam_features_macro)

        loss_reg_lvef = F.smooth_l1_loss(pred_lvef, labels_lvef, beta=0.1)

        with torch.no_grad():
            predictions_gls = logits_gls.argmax(dim=-1)
            linear_acc_gls = (predictions_gls == labels_gls).float().mean()
            predictions_bio = logits_biomarker.argmax(dim=-1)
            linear_acc_bio = (predictions_bio == labels_biomarker).float().mean()

            lvef_mae_step = torch.abs(pred_lvef - labels_lvef).mean()

        return {
            "distill_loss": loss_distill,
            "cls_gls_loss": loss_cls_gls,
            "cls_biomarker_loss": loss_cls_biomarker,
            "reg_lvef_loss": loss_reg_lvef,
            "linear_acc_gls": linear_acc_gls,
            "linear_acc_biomarker": linear_acc_bio,
            "lvef_mae": lvef_mae_step,
        }

    def forward_backward(self, images, teacher_temp=None):
        """
        双专家多任务前向后向一体化最终打榜版（JAHA 机制 + 双专家通路 + Huber Loss 升级 + 患者时序一致性约束）：
        Task 1 (LVEF回归) 与 Task 2 (GLS分类) 从底层主干特征到决策头全链路彻底隔离。
        """
        # =========================================================================
        # 1. 强力解包多任务全量 Batch 数据字典
        # =========================================================================
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)
        
        labels_gls = images['labels'].cuda(non_blocking=True).long()                         # GLS恶化二分类标签
        labels_lvef = images['lvef'].cuda(non_blocking=True).float().unsqueeze(-1)          # LVEF连续标签 (B, 1)
        # labels_biomarker = images['biomarker_elevated'].cuda(non_blocking=True).long()       # 标志物二分类标签

        B, N, T, C, H, W = a2c_global.shape
        seq_len = N * T  # 16帧

        # =========================================================================
        # 2. 教师网络特征抽取 (保持冻结，不受学生动态专家切换影响)
        # =========================================================================
        with torch.no_grad():
            a2c_flat_t = a2c_global.view(B * N * T, C, H, W)
            a4c_flat_t = a4c_global.view(B * N * T, C, H, W)
            
            teacher_a2c_feat = self.forward_features(a2c_flat_t, self.teacher)
            teacher_a4c_feat = self.forward_features(a4c_flat_t, self.teacher)
            
            teacher_all_feat = torch.cat([teacher_a2c_feat, teacher_a4c_feat], dim=0)
            teacher_feat_norm = F.normalize(teacher_all_feat, dim=-1, p=2)

        # =========================================================================
        # 3. 🌟【激活 GLS 专家通路】抽取微观特征并计算分类损失与特征蒸馏
        # =========================================================================
        self._activate_lora_expert(expert_type="gls")

        # 送入微观时序网络
        a2c_frames_micro_raw, a2c_view_micro = self._process_video_view(
            a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
        )
        a4c_frames_micro_raw, a4c_view_micro = self._process_video_view(
            a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
        )
        exam_features_micro = torch.cat([a2c_view_micro, a4c_view_micro], dim=-1) # (B, D * 2)

        # 计算特征对齐与时序差分蒸馏 (基于 GLS 专家特征进行概率拓扑约束)
        if teacher_temp is None:
            student_all_feat = torch.cat([a2c_frames_micro_raw, a4c_frames_micro_raw], dim=0)
            student_feat_norm = F.normalize(student_all_feat, dim=-1, p=2)
            loss_distill = F.mse_loss(student_feat_norm, teacher_feat_norm)
        else:
            student_all_feat = torch.cat([a2c_frames_micro_raw, a4c_frames_micro_raw], dim=0)
            student_feat_norm = F.normalize(student_all_feat, dim=-1, p=2)
            
            teacher_soft = F.softmax(teacher_feat_norm / teacher_temp, dim=-1)
            student_log_soft = F.log_softmax(student_feat_norm / teacher_temp, dim=-1)
            loss_kl = F.kl_div(student_log_soft, teacher_soft, reduction="batchmean") * (teacher_temp ** 2)

            # JAHA 运动速度场时序差分
            student_feat_seq = student_feat_norm.view(B * 2, seq_len, self.embed_dim)
            teacher_feat_seq = teacher_feat_norm.view(B * 2, seq_len, self.embed_dim)
            student_diff = student_feat_seq[:, 1:, :] - student_feat_seq[:, :-1, :]
            teacher_diff = teacher_feat_seq[:, 1:, :] - teacher_feat_seq[:, :-1, :]
            student_diff_norm = F.normalize(student_diff, dim=-1, p=2)
            teacher_diff_norm = F.normalize(teacher_diff, dim=-1, p=2)
            loss_speckle = F.mse_loss(student_diff_norm, teacher_diff_norm)

            loss_distill = loss_kl + 0.5 * loss_speckle

        # 计算 Task 2 (官方分类) 损失
        logits_gls = self.gls_classifier(exam_features_micro)
        loss_cls_gls = self.gls_focal_loss(logits_gls, labels_gls)

        # # 辅助 Biomarker 分类
        # logits_biomarker = self.biomarker_classifier(exam_features_micro)
        # loss_cls_biomarker = F.cross_entropy(logits_biomarker, labels_biomarker)

        # =========================================================================
        # 4. 🌟【一键切流：激活 LVEF 专家通路】纯净抽取宏观特征并计算连续回归损失
        # =========================================================================
        self._activate_lora_expert(expert_type="lvef")

        # 再次调用基础函数，此时由于底层线性层被动态拦截，提取出的全量帧特征完全隶属于 LVEF 专属空间
        a2c_frames_lvef_raw, _ = self._process_video_view(
            a2c_global, a2c_status, self.student, self.macro_time_transformer_a2c, self.a2c_pos_embed
        )
        a4c_frames_lvef_raw, _ = self._process_video_view(
            a4c_global, a4c_status, self.student, self.macro_time_transformer_a4c, self.a4c_pos_embed
        )

        # 注入宏观 Transformer 编码交互
        a2c_seq_macro = a2c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a2c_pos_embed[:, :seq_len, :]
        a4c_seq_macro = a4c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a4c_pos_embed[:, :seq_len, :]
        a2c_frames_macro_encoded = self.macro_time_transformer_a2c(a2c_seq_macro)
        a4c_frames_macro_encoded = self.macro_time_transformer_a4c(a4c_seq_macro)

        # JAHA 极限轮廓容积锚定 (Mean + Max + Min 强强拼接)
        anchor_macro_a2c = torch.cat([a2c_frames_macro_encoded.mean(dim=1), a2c_frames_macro_encoded.max(dim=1)[0], a2c_frames_macro_encoded.min(dim=1)[0]], dim=-1)
        anchor_macro_a4c = torch.cat([a4c_frames_macro_encoded.mean(dim=1), a4c_frames_macro_encoded.max(dim=1)[0], a4c_frames_macro_encoded.min(dim=1)[0]], dim=-1)
        exam_features_macro = torch.cat([anchor_macro_a2c, anchor_macro_a4c], dim=-1) # (B, D * 6)

        # 预测数值
        pred_lvef = self.lvef_regressor(exam_features_macro)

        # 基础的绝对值 Huber 损失
        loss_reg_lvef_base = F.smooth_l1_loss(pred_lvef, labels_lvef, beta=0.1)

        # =========================================================================
        # 🛠️ 【=== 极简自适应：方向二 Batch 内时序趋势一致性 Loss ===】
        # Because batch_size=2 and our custom sampler binds patient follow-ups, (different study time of the same patient)
        # index 0 and index 1 belong natively to the exact same tracking subject.
        # =========================================================================
        # loss_lvef_trend = torch.tensor(0.0, device=pred_lvef.device)
        
        # # Read the identifier array (arrives at the network layer as a tuple of strings)
        # patient_ids_list = images.get("patient_ids", [])
        
        # # Fixed: Tuple length query and strict multi-index equality check 
        # if len(patient_ids_list) == 2 and (patient_ids_list[0] == patient_ids_list[1]):
        #     # Directly compute the delta scalar shift between the two sequential visits
        #     delta_pred = pred_lvef[0] - pred_lvef[1]
        #     delta_label = labels_lvef[0] - labels_lvef[1]
            
        #     # Anchor the change vectors tightly to align the Pearson correlation slope
        #     loss_lvef_trend = F.mse_loss(delta_pred, delta_label)

        # # Merge regression components (Huber absolute error + 1.0 * trend consistency)
        # loss_reg_lvef = loss_reg_lvef_base + 1.0 * loss_lvef_trend
        loss_reg_lvef = loss_reg_lvef_base

        # =========================================================================
        # 5. 精准多任务实时状态监控 (Acc & MAE)
        # =========================================================================
        with torch.no_grad():
            # GLS 分类准确率
            predictions_gls = logits_gls.argmax(dim=-1)
            linear_acc_gls = (predictions_gls == labels_gls).float().mean()
            
            # # Biomarker 分类准确率
            # predictions_bio = logits_biomarker.argmax(dim=-1)
            # linear_acc_bio = (predictions_bio == labels_biomarker).float().mean()
            
            # LVEF 回归实时绝对误差 (MAE)
            lvef_mae_step = torch.abs(pred_lvef - labels_lvef).mean()

        # =========================================================================
        # 6. 返回核心监控字典给外部日志组件记录波形
        # =========================================================================
        return {
            "distill_loss": loss_distill,
            "cls_gls_loss": loss_cls_gls,
            "reg_lvef_loss": loss_reg_lvef,
            "linear_acc_gls": linear_acc_gls,
            "lvef_mae": lvef_mae_step,
            # "pred_lvef_feat": exam_features_macro.detach(),
            # "labels_lvef": labels_lvef.detach()
        }



    def forward(self, images):

        self._activate_lora_expert(expert_type="gls")
        
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)

        with torch.no_grad():
            _, a2c_view_feat_micro = self._process_video_view(
                a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
            )
            _, a4c_view_feat_micro = self._process_video_view(
                a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
            )
            exam_features_micro = torch.cat([a2c_view_feat_micro, a4c_view_feat_micro], dim=-1)
            
        return exam_features_micro

    @torch.no_grad()
    def predict_lvef_inference(self, images):

        self._activate_lora_expert(expert_type="lvef")
        
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)

        B, N, T, _, _, _ = a2c_global.shape
        seq_len = N * T

        a2c_frames_lvef_raw, _ = self._process_video_view(
            a2c_global, a2c_status, self.student, self.macro_time_transformer_a2c, self.a2c_pos_embed
        )
        a4c_frames_lvef_raw, _ = self._process_video_view(
            a4c_global, a4c_status, self.student, self.macro_time_transformer_a4c, self.a4c_pos_embed
        )

        a2c_seq_macro = a2c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a2c_pos_embed[:, :seq_len, :]
        a4c_seq_macro = a4c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a4c_pos_embed[:, :seq_len, :]
        a2c_frames_macro_encoded = self.macro_time_transformer_a2c(a2c_seq_macro)
        a4c_frames_macro_encoded = self.macro_time_transformer_a4c(a4c_seq_macro)

        anchor_macro_a2c = torch.cat([a2c_frames_macro_encoded.mean(dim=1), a2c_frames_macro_encoded.max(dim=1)[0], a2c_frames_macro_encoded.min(dim=1)[0]], dim=-1)
        anchor_macro_a4c = torch.cat([a4c_frames_macro_encoded.mean(dim=1), a4c_frames_macro_encoded.max(dim=1)[0], a4c_frames_macro_encoded.min(dim=1)[0]], dim=-1)
        exam_features_macro = torch.cat([anchor_macro_a2c, anchor_macro_a4c], dim=-1)
        
        return self.lvef_regressor(exam_features_macro).squeeze(-1)

    def update_teacher(self, momentum=0.996):
        pass

    @property
    def backbone(self):
        return self.student

