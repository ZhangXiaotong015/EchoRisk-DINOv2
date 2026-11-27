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

# =====================================================================
# 1. 修复后的 LoRALinear 模块 (引入 rsLoRA 缩放机制，支持 Rank=16 极其稳定)
# =====================================================================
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


class LoRAFeatureDistill_task3_new(nn.Module):
    def __init__(self, cfg, rank=4, alpha=1.0):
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

            # 专家 3：专供 tox 分类与特征蒸馏的微观运动 LoRA 旁路
            new_lora_tox = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, name_parts[-1] + "_tox", new_lora_tox)
            

            # 激活双专家分支的所有可训练梯度
            for p in new_lora_tox.lora_A.parameters(): p.requires_grad = True
            for p in new_lora_tox.lora_B.parameters(): p.requires_grad = True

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
        
        # Branch A: 负责捕捉连续斑点滑行轨迹的 [微观运动学时序编码器] (专供 Tox)
        self.micro_time_transformer_a2c = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.micro_time_transformer_a4c = nn.TransformerEncoder(encoder_layer, num_layers=2)


        # 激活时序网络所有梯度
        for t in [self.micro_time_transformer_a2c, self.micro_time_transformer_a4c]:
            for p in t.parameters(): 
                p.requires_grad = True

        # =========================================================================
        # Instantiate Focal Loss Once for Class Imbalance Defense
        # =========================================================================
        self.tox_focal_loss = FocalLoss(alpha=0.25, gamma=1.0, reduction='mean')

        # Task 3: Tox 二分类 Head (比赛核心主指标)
        self.tox_classifier = nn.Linear(embed_dim * 2, cfg.task_cls.num_classes)

        # 激活所有决策头梯度
        for h in [self.tox_classifier]:
            for p in h.parameters(): 
                p.requires_grad = True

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

    def _activate_lora_expert(self, expert_type="tox"):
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

    def forward_backward(self, images, teacher_temp=None):
        # =========================================================================
        # 1. 强力解包多任务全量 Batch 数据字典
        # =========================================================================
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)
        
        labels_tox = images['labels'].cuda(non_blocking=True).long()          # Tox毒性二分类标签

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
        self._activate_lora_expert(expert_type="tox")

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

        # 计算 Task 3 (官方分类) 损失
        logits_tox = self.tox_classifier(exam_features_micro)
        loss_cls_tox = self.tox_focal_loss(logits_tox, labels_tox)


        # =========================================================================
        # 5. 精准多任务实时状态监控 (Acc & MAE)
        # =========================================================================
        with torch.no_grad():
            # Tox 分类准确率
            predictions_tox = logits_tox.argmax(dim=-1)
            linear_acc_tox = (predictions_tox == labels_tox).float().mean()
            

        # =========================================================================
        # 6. 返回核心监控字典给外部日志组件记录波形
        # =========================================================================
        return {
            "distill_loss": loss_distill,
            "cls_tox_loss": loss_cls_tox,
            "linear_acc_tox": linear_acc_tox,
        }

    def forward(self, images):
        """
        专属微观 KNN 推理特征提取流。
        自动切入并锁死 Tox 专家通路，确保产出的近邻特征库纯净无拉扯噪声。
        """
        self._activate_lora_expert(expert_type="tox")
        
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

    def update_teacher(self, momentum=0.996):
        """保持官方生命周期闭环，不予改动"""
        pass

    @property
    def backbone(self):
        return self.student


class LoRAFeatureDistill_task3(nn.Module):
    def __init__(self, cfg, rank=4, alpha=1.0):
        """
        完全体多模态三任务版（无业务状态污染纯净版）：支持 6D 视频输入、A4C/A2C 双视角融合。
        已内置：
          1. 历史特征高动态自适应调节阀 (Task 1 & 2 Bottleneck Projections)
          2. 高维度残差防坍塌决策头 (Anti-collapse Late Fusion Classifier)
        """
        super().__init__()
        self.cfg = cfg

        # A. 从配置构建骨干网络 (需确保外部 build_model_from_cfg 函数可用)
        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)

        # B. 加载主干网最基础的预训练权重 (DINOv2 原始官方基座)
        chkpt = torch.load(cfg.student.pretrained_weights, map_location="cpu")
        state_dict = chkpt["model"] if "model" in chkpt else chkpt
        state_dict = interpolate_pos_embed(state_dict, student_backbone)
        student_backbone.load_state_dict(state_dict, strict=False)
        teacher_backbone.load_state_dict(state_dict, strict=False)

        # C. 声明双专家 + 毒性专家共三个 LoRA 旁路通路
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

            # 🌟 专家 1：专供 GLS 分类与特征蒸馏的微观运动 LoRA 旁路
            new_lora_gls = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, name_parts[-1] + "_gls", new_lora_gls)

            # 🌟 专家 2：专供 LVEF 连续回归的宏观极限轮廓容积 LoRA 旁路
            new_lora_lvef = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, name_parts[-1] + "_lvef", new_lora_lvef)

            # 🚀 专家 3：专供 Task 3 未来心脏毒性预测的超微观隐匿形变 LoRA 旁路
            new_lora_tox = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, name_parts[-1] + "_tox", new_lora_tox)

        self.teacher = teacher_backbone
        self.student = student_backbone
        self.embed_dim = embed_dim

        # ========================================================================= #
        # 1. 临床解剖提示词状态编码层 (多任务共享空间基座)
        # ========================================================================= #
        self.status_embedder = nn.Embedding(3, embed_dim)
        nn.init.normal_(self.status_embedder.weight, std=0.02)
        self.status_dropout = nn.Dropout(p=0.2)

        # ========================================================================= #
        # 2. 视角专属的可学习时序位置编码 (解决 Transformer 时间盲区)
        # ========================================================================= #
        self.max_frames = cfg.train.max_cycles * cfg.train.num_frames_per_cycle
        self.a2c_pos_embed = nn.Parameter(torch.zeros(1, self.max_frames, embed_dim))
        self.a4c_pos_embed = nn.Parameter(torch.zeros(1, self.max_frames, embed_dim))
        nn.init.normal_(self.a2c_pos_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.a4c_pos_embed, mean=0.0, std=0.02)

        # ========================================================================= #
        # 3. 时序编码器分裂解耦
        # ========================================================================= #
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=8, dim_feedforward=embed_dim * 2, batch_first=True
        )
        self.micro_time_transformer_a2c = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.micro_time_transformer_a4c = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.macro_time_transformer_a2c = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.macro_time_transformer_a4c = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # ========================================================================= #
        # ⚖️ Loss Engine & 4. 三位一体 + Task 3 独立决策 Head 阵列
        # ========================================================================= #
        self.gls_focal_loss = FocalLoss(alpha=0.25, gamma=1.0, reduction='mean')
        self.tox_focal_loss = nn.CrossEntropyLoss(reduction='mean')

        self.gls_classifier = nn.Linear(embed_dim * 2, cfg.task_cls.num_classes)
        self.lvef_regressor = nn.Sequential(
            nn.Linear(embed_dim * 6, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )
        self.biomarker_classifier = nn.Linear(embed_dim * 2, cfg.task_cls.num_classes)

        # ========================================================================= #
        # 🌟 核心新增：【历史特征空间自适应调节阀】 (Bottleneck Projections)
        # ========================================================================= #
        # 允许通过这些可训练的小 Linear 过滤、缩放、调整冻结的历史特征，彻底打破前向死锁
        # 假设拼进 Task 3 的 Task1 特征占 6 倍维度，Task2 特征占 2 倍维度（请根据您的 forward 实际拼接维度修改乘数）
        self.task1_feature_valve = nn.Sequential(
            nn.Linear(embed_dim * 6, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.ReLU()
        )
        self.task2_feature_valve = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )
        # 动态计算调节后的新总维度：Task3 自身视频占 2 倍维度 + 阀门 1 的 2 倍 + 阀门 2 的 1 倍 = 5 倍维度
        # 如果您还拼接了其他特征，直接按这个逻辑加减对应的维度
        adjusted_total_dim = embed_dim * 5 

        # ========================================================================= #
        # 🚀 核心优化：【防坍塌晚期融合决策头】(Anti-collapse Late Fusion Head)
        # ========================================================================= #
        # 1. 维度从原先无法喘息的 10 倍压缩到更加聚焦的 5 倍
        # 2. 将 Dropout 提升至满额的 0.5，强行阻断小样本死记硬背
        self.tox_classifier = nn.Sequential(
            nn.Linear(adjusted_total_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(p=0.5), # 💡 暴力对抗小样本瞬间过拟合
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5), # 💡 双层高强重阻，将概率分布逼回正常区间
            nn.Linear(embed_dim, cfg.task_cls.num_classes)
        )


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
        支持: "gls" (Task 1分类), "lvef" (Task 2回归), "tox" (Task 3心脏毒性早期预测)
        """
        for name, module in self.student.named_modules():
            name_parts = name.split(".")
            parent = self.student
            for p in name_parts[:-1]:
                parent = getattr(parent, p)
                
            # 🌟 动态重定向：传入 "tox" 时，expert_name 就会自动变成 "qkv_tox" 并无缝挂载
            expert_name = name_parts[-1] + f"_{expert_type}"
            if hasattr(parent, expert_name):
                target_expert = getattr(parent, expert_name)
                setattr(parent, name_parts[-1], target_expert)


    def forward_backward(self, images, teacher_temp=None):
        """
        🚀 专属 Task 3: 早期心脏毒性预测前向后向一体化最终提分打榜完全体。
        
        1. 锁死老专家通路（GLS, LVEF）作为纯净只读特征提取器。
        2. 激活并针对性蒸馏全新 TOX 专家分支（绑定微观时序网络）。
        3. 进行 10 倍特征维度晚期融合（Late Fusion），全力攻坚 280 例小样本筛查指标。
        """
        # =========================================================================
        # 1. 强力解包 Task 3 全量 Batch 数据字典
        # =========================================================================
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)
        labels_tox = images['cardiotoxicity_label'].cuda(non_blocking=True).long()

        B, N, T, C, H, W = a2c_global.shape
        seq_len = N * T  # 16 帧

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
        # 3. 🛡️【只读流 1：切流至 GLS 专家】抽取纯净微观应变特征
        # =========================================================================
        with torch.no_grad():
            self._activate_lora_expert(expert_type="gls")
            # 走微观时序编码器，完美复用 Task 1 练就的斑点滑行捕捉能力
            _, a2c_view_micro = self._process_video_view(
                a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
            )
            _, a4c_view_micro = self._process_video_view(
                a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
            )
            # 获得只读 GLS 物理特征先验
            exam_features_micro = torch.cat([a2c_view_micro, a4c_view_micro], dim=-1)  # (B, embed_dim * 2)

        # =========================================================================
        # 4. 🛡️【只读流 2：切流至 LVEF 专家】抽取纯净宏观极限容积特征
        # =========================================================================
        with torch.no_grad():
            self._activate_lora_expert(expert_type="lvef")
            a2c_frames_lvef_raw, _ = self._process_video_view(
                a2c_global, a2c_status, self.student, self.macro_time_transformer_a2c, self.a2c_pos_embed
            )
            a4c_frames_lvef_raw, _ = self._process_video_view(
                a4c_global, a4c_status, self.student, self.macro_time_transformer_a4c, self.a4c_pos_embed
            )
            
            # 注入宏观 Transformer 交互与 JAHA 极限轮廓容积锚定 (Mean + Max + Min 强拼接)
            a2c_seq_macro = a2c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a2c_pos_embed[:, :seq_len, :]
            a4c_seq_macro = a4c_frames_lvef_raw.view(B, seq_len, self.embed_dim) + self.a4c_pos_embed[:, :seq_len, :]
            
            a2c_frames_macro_encoded = self.macro_time_transformer_a2c(a2c_seq_macro)
            a4c_frames_macro_encoded = self.macro_time_transformer_a4c(a4c_seq_macro)
            
            # ✅ FIXED: 修正元组索引问题，通过 [0] 明确过滤出值张量，抛弃位置 index 张量
            anchor_macro_a2c = torch.cat([
                a2c_frames_macro_encoded.mean(dim=1), 
                a2c_frames_macro_encoded.max(dim=1)[0], 
                a2c_frames_macro_encoded.min(dim=1)[0]
            ], dim=-1)
            
            # ✅ FIXED: 修正复制粘贴代码导致的变量名引用错误，将 a2c 正确切换回 a4c
            anchor_macro_a4c = torch.cat([
                a4c_frames_macro_encoded.mean(dim=1), 
                a4c_frames_macro_encoded.max(dim=1)[0], 
                a4c_frames_macro_encoded.min(dim=1)[0]
            ], dim=-1)
            
            # 获得只读 LVEF 宏观几何先验 (B, embed_dim * 6)
            exam_features_macro = torch.cat([anchor_macro_a2c, anchor_macro_a4c], dim=-1)  

        # =========================================================================
        # 5. 🚀【可训练流 3：激活 TOX 专家】捕获毒性信号并运行【独立专家特征蒸馏】
        # =========================================================================
        # 此处不需要 with torch.no_grad()，这是新任务优化的梯度主战场
        self._activate_lora_expert(expert_type="tox")
        
        # 提取 TOX 分支的全量帧特征原始分布（用以对齐只读教师网络特征空间）
        a2c_frames_tox_raw, a2c_view_tox = self._process_video_view(
            a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
        )
        a4c_frames_tox_raw, a4c_view_tox = self._process_video_view(
            a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
        )
        # 获得可训练的 Task 3 专属形变空间表征
        exam_features_tox = torch.cat([a2c_view_tox, a4c_view_tox], dim=-1)  # (B, embed_dim * 2)

        # 🌟 计算 Task 3 专属 LoRA 空间的特征蒸馏损失，锁定网络不偏离基础语义拓扑
        if teacher_temp is None:
            student_all_feat = torch.cat([a2c_frames_tox_raw, a4c_frames_tox_raw], dim=0)
            student_feat_norm = F.normalize(student_all_feat, dim=-1, p=2)
            loss_distill = F.mse_loss(student_feat_norm, teacher_feat_norm)
        else:
            student_all_feat = torch.cat([a2c_frames_tox_raw, a4c_frames_tox_raw], dim=0)
            student_feat_norm = F.normalize(student_all_feat, dim=-1, p=2)
            teacher_soft = F.softmax(teacher_feat_norm / teacher_temp, dim=-1)
            student_log_soft = F.log_softmax(student_feat_norm / teacher_temp, dim=-1)
            loss_kl = F.kl_div(student_log_soft, teacher_soft, reduction="batchmean") * (teacher_temp ** 2)

            # JAHA 运动速度场时序差分约束（锁定新专家提取序列帧时的滑行姿态分布）
            student_feat_seq = student_feat_norm.view(B * 2, seq_len, self.embed_dim)
            teacher_feat_seq = teacher_feat_norm.view(B * 2, seq_len, self.embed_dim)
            student_diff = student_feat_seq[:, 1:, :] - student_feat_seq[:, :-1, :]
            teacher_diff = teacher_feat_seq[:, 1:, :] - teacher_feat_seq[:, :-1, :]
            student_diff_norm = F.normalize(student_diff, dim=-1, p=2)
            teacher_diff_norm = F.normalize(teacher_diff, dim=-1, p=2)
            loss_speckle = F.mse_loss(student_diff_norm, teacher_diff_norm)
            
            loss_distill = loss_kl + 0.5 * loss_speckle

        # =========================================================================
        # 6. 🔗 三方专家晚期融合 (Late Fusion) 维度跨越与分类决策
        # =========================================================================
        # 横向平滑强拼接：TOX(2倍) + GLS(2倍) + LVEF(6倍) = 10倍维度完全体
        # 1. 历史特征流通过阀门，转变为可训练、带自适应调节的特征
        calibrated_t1 = self.task1_feature_valve(exam_features_macro) # (B, embed_dim*6) -> (B, embed_dim*2)
        calibrated_t2 = self.task2_feature_valve(exam_features_micro) # (B, embed_dim*2) -> (B, embed_dim*1)

        fused_global_features = torch.cat([
            exam_features_tox,   # Task 3 自身的隐匿形变特征
            calibrated_t2,       # 经过调节的 Task 2 微观时序特征
            calibrated_t1        # 经过调节的 Task 1 宏观容积特征
        ], dim=-1)

        # 贯穿大宽层分类头，计算高敏感度不平衡 Focal Loss 损失
        logits_tox = self.tox_classifier(fused_global_features)
        loss_cls_tox = self.tox_focal_loss(logits_tox, labels_tox)

        # =========================================================================
        # 7. 精准实时状态监控 (Tox 准确率)
        # =========================================================================
        with torch.no_grad():
            predictions_tox = logits_tox.argmax(dim=-1)
            linear_acc_tox = (predictions_tox == labels_tox).float().mean()

        # =========================================================================
        # 8. 【终极绝对防御墙】：只返回纯粹的单元素标量指标，100% 免疫外层 .item() 轰炸
        # =========================================================================
        return {
            "distill_loss": loss_distill,        # 纯标量 Tensor (Size=1)，完美兼容 .item()
            "cls_tox_loss": loss_cls_tox,        # 纯标量 Tensor (Size=1)，完美兼容 .item()
            "linear_acc_tox": linear_acc_tox,    # 纯标量 Tensor (Size=1)，完美兼容 .item()
        }



    def forward(self, images):
        """
        🌟 完全體 Task 3 專屬驗證/推理特徵提取流。
        1. 完美復刻三專家（GLS/LVEF/TOX）切流前向路由。
        2. 輸出 (B, embed_dim * 10) 的完全體 Late Fusion 特徵矩陣。
        3. 完美餵飽外層 do_test 中的 model.tox_classifier(exam_features) 計算流！
        """
        a2c_global = images["collated_a2c_global"].cuda(non_blocking=True)
        a4c_global = images["collated_a4c_global"].cuda(non_blocking=True)
        a2c_status = images["collated_a2c_status"].cuda(non_blocking=True)
        a4c_status = images["collated_a4c_status"].cuda(non_blocking=True)

        B, N, T, C, H, W = a2c_global.shape
        seq_len = N * T  # 16 幀

        with torch.no_grad(): # 推理驗證，死锁計算圖，防顯存爆炸
            # =========================================================================
            # 🛡️ 路由 1：只讀提取已凍結的 GLS 微觀應变特徵 (2倍維度)
            # =========================================================================
            self._activate_lora_expert(expert_type="gls")
            _, a2c_view_micro = self._process_video_view(
                a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
            )
            _, a4c_view_micro = self._process_video_view(
                a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
            )
            exam_features_micro = torch.cat([a2c_view_micro, a4c_view_micro], dim=-1)  # (B, embed_dim * 2)

            # =========================================================================
            # 🛡️ 路由 2：只讀提取已凍結的 LVEF 宏觀幾何容積特徵 (6倍維度)
            # =========================================================================
            self._activate_lora_expert(expert_type="lvef")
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
            
            anchor_macro_a2c = torch.cat([
                a2c_frames_macro_encoded.mean(dim=1), 
                a2c_frames_macro_encoded.max(dim=1)[0], 
                a2c_frames_macro_encoded.min(dim=1)[0]
            ], dim=-1)
            
            anchor_macro_a4c = torch.cat([
                a4c_frames_macro_encoded.mean(dim=1), 
                a4c_frames_macro_encoded.max(dim=1)[0], 
                a4c_frames_macro_encoded.min(dim=1)[0]
            ], dim=-1)
            exam_features_macro = torch.cat([anchor_macro_a2c, anchor_macro_a4c], dim=-1)  # (B, embed_dim * 6)

            # =========================================================================
            # 🚀 路由 3：提取微調就緒的 TOX 專屬特徵 (2倍維度)
            # =========================================================================
            self._activate_lora_expert(expert_type="tox")
            _, a2c_view_tox = self._process_video_view(
                a2c_global, a2c_status, self.student, self.micro_time_transformer_a2c, self.a2c_pos_embed
            )
            _, a4c_view_tox = self._process_video_view(
                a4c_global, a4c_status, self.student, self.micro_time_transformer_a4c, self.a4c_pos_embed
            )
            exam_features_tox = torch.cat([a2c_view_tox, a4c_view_tox], dim=-1)  # (B, embed_dim * 2)

            # =========================================================================
            # 🔗 終極晚期融合：橫向拼接三方底牌 (總維度正好是 embed_dim * 10)
            # =========================================================================
            # 1. 历史特征流通过阀门，转变为可训练、带自适应调节的特征
            calibrated_t1 = self.task1_feature_valve(exam_features_macro) # (B, embed_dim*6) -> (B, embed_dim*2)
            calibrated_t2 = self.task2_feature_valve(exam_features_micro) # (B, embed_dim*2) -> (B, embed_dim*1)

            # 2. 🌟 正确拼接：用校准后的特征替换原始特征！
            # 此时拼接的是：Task3自身(2x) + 校准T1(2x) + 校准T2(1x) = 5倍总维度
            fused_global_features = torch.cat([
                exam_features_tox,   # Task 3 自身的隐匿形变特征
                calibrated_t2,       # 经过调节的 Task 2 微观时序特征
                calibrated_t1        # 经过调节的 Task 1 宏观容积特征
            ], dim=-1)

            # 完美塑形为 (B, embed_dim * 5) -> 如果 embed_dim 是 768，这里就是 3840 维！

        return fused_global_features  # 🚀 直接吐出 (B, 7680) 的全量特征矩阵！


    def update_teacher(self, momentum=0.996):
        """保持官方生命周期闭环，不予改动"""
        pass

    @property
    def backbone(self):
        return self.student


