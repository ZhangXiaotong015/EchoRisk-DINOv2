# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import torch
import random


def collate_data_and_cast_old(samples_list, mask_ratio_tuple, mask_probability, dtype, n_tokens=None, mask_generator=None):
    """
    为 EchoRisk 视频任务定制的 Collate 函数。
    支持 6D 视频张量合并，并兼容 DINOv2 的 Mask 生成机制。
    """
    # 1. 弹性处理：判断 samples_list 的结构
    # 兼容原版官方 tuple 包装格式，以及标准的 Dataset 字典格式
    first_item = samples_list[0]
    if isinstance(first_item, (tuple, list)):
        sample_dict_shortcut = lambda s: s[0]
    else:
        sample_dict_shortcut = lambda s: s

    # 2. 堆叠基础的视频张量（将整个 Batch 的病人数据拼在一起）
    # 堆叠后的形状均为: (B, N_cycles, T_frames, C, H, W)
    # =========================================================================
    # 【核心重构：第 2 步】动态对齐（Padding）并堆叠基础的视频张量
    # 彻底解决不同病人采集到的心动周期数量不一致（1 个 vs 2 个）导致的报错崩溃
    # =========================================================================

    # A. 首先找出当前这个 Batch 里面，所有病人的最大心动周期数量是多少
    max_batch_cycles = max([sample_dict_shortcut(s)["a2c_global"].shape[0] for s in samples_list])

    padded_a2c_globals = []
    padded_a4c_globals = []
    padded_a2c_locals = []
    padded_a4c_locals = []

    # 兼容 KNN 模式：KNN 模式下 local 可能是全零、空或者不存在
    has_local = "a2c_local" in sample_dict_shortcut(samples_list[0])

    # B. 遍历 Batch 里的每一个样本，少了周期的用 torch.cat 补全零张量
    for s in samples_list:
        item = sample_dict_shortcut(s)

        a2c_g = item["a2c_global"]  # 形状: (N_cycles, T, C, H, W)
        a4c_g = item["a4c_global"]

        current_cycles = a2c_g.shape[0]
        missing_cycles = max_batch_cycles - current_cycles

        if missing_cycles > 0:
            # 根据当前样本的帧数和尺寸，动态生成全零补齐张量。a2c_g.shape[1:] 拿到的就是 (T, C, H, W)
            zero_pad_g = torch.zeros((missing_cycles, *a2c_g.shape[1:]), dtype=a2c_g.dtype, device=a2c_g.device)
            a2c_g = torch.cat([a2c_g, zero_pad_g], dim=0)

            zero_pad_a4c_g = torch.zeros((missing_cycles, *a4c_g.shape[1:]), dtype=a4c_g.dtype, device=a4c_g.device)
            a4c_g = torch.cat([a4c_g, zero_pad_a4c_g], dim=0)

        padded_a2c_globals.append(a2c_g)
        padded_a4c_globals.append(a4c_g)

        # 同理，如果开启了多尺度自监督，对 local 局部裁剪也进行相同的全零补齐
        if has_local:
            a2c_l = item["a2c_local"]
            a4c_l = item["a4c_local"]

            if missing_cycles > 0:
                zero_pad_l = torch.zeros((missing_cycles, *a2c_l.shape[1:]), dtype=a2c_l.dtype, device=a2c_l.device)
                a2c_l = torch.cat([a2c_l, zero_pad_l], dim=0)

                zero_pad_a4c_l = torch.zeros((missing_cycles, *a4c_l.shape[1:]), dtype=a4c_l.dtype, device=a4c_l.device)
                a4c_l = torch.cat([a4c_l, zero_pad_a4c_l], dim=0)

            padded_a2c_locals.append(a2c_l)
            padded_a4c_locals.append(a4c_l)

    # C. 此时所有样本的第 0 维（N_cycles）都绝对相等了，可以安全地执行 torch.stack 堆叠
    # 堆叠后的形状完美统一为: (B, max_batch_cycles, T_frames, C, H, W)
    collated_a2c_global = torch.stack(padded_a2c_globals)
    collated_a4c_global = torch.stack(padded_a4c_globals)

    collated_a2c_local = torch.stack(padded_a2c_locals) if has_local else None
    collated_a4c_local = torch.stack(padded_a4c_locals) if has_local else None

    # 3. 收集非结构化的临床信息
    patient_ids = [sample_dict_shortcut(s)["patient_id"] for s in samples_list]
    timepoints = [sample_dict_shortcut(s)["timepoint"] for s in samples_list]

    # 4. 收集标签（兼容没有 label 的测试集）
    labels = None
    if "label" in sample_dict_shortcut(samples_list[0]):
        # 赛题的标签是 0 或 1，采用 float32 方便后续分类 Loss 或 蒸馏 Loss 计算
        labels = torch.stack([sample_dict_shortcut(s)["label"] for s in samples_list])

    # =========================================================================
    # 5. DINOv2 Mask 掩码机制适配
    # 核心难点：原版 Mask 是基于图像数量 B 生成的。
    # 在你的任务中，你是希望对【每一个病人的每一帧】单独做 Mask。
    # 因此，我们需要计算出整个 Batch 里“总共有多少张单帧图”参与主干网络的计算。
    # =========================================================================
    B, N_cycles, T_frames, C, H, W = collated_a2c_global.shape
    total_frames = B * N_cycles * T_frames  # 相当于把所有视频的帧全部展平来看待

    collated_masks = None
    mask_indices_list = None
    masks_weight = None
    upperbound = 0
    n_masked_patches = None

    # 只有当传入了 mask_generator 时，才激活自监督的遮罩机制
    if mask_generator is not None and n_tokens is not None:
        N = n_tokens
        n_samples_masked = int(total_frames * mask_probability)
        probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)

        masks_list = []
        for i in range(0, n_samples_masked):
            prob_min = probs[i]
            prob_max = probs[i + 1]
            masks_list.append(torch.BoolTensor(mask_generator(int(N * random.uniform(prob_min, prob_max)))))
            upperbound += int(N * prob_max)
        for i in range(n_samples_masked, total_frames):
            masks_list.append(torch.BoolTensor(mask_generator(0)))

        random.shuffle(masks_list)

        collated_masks = torch.stack(masks_list).flatten(1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()
        masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[
            collated_masks]
        n_masked_patches = torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long)

    # 6. 返回整齐美观的 Batch 字典
    output = {
        "collated_a2c_global": collated_a2c_global.to(dtype),
        "collated_a4c_global": collated_a4c_global.to(dtype),
        "patient_ids": patient_ids,
        "timepoints": timepoints,
    }

    if has_local:
        output["collated_a2c_local"] = collated_a2c_local.to(dtype)
        output["collated_a4c_local"] = collated_a4c_local.to(dtype)

    if labels is not None:
        output["labels"] = labels

    if collated_masks is not None:
        output.update({
            "collated_masks": collated_masks,
            "mask_indices_list": mask_indices_list,
            "masks_weight": masks_weight,
            "upperbound": upperbound,
            "n_masked_patches": n_masked_patches,
        })

    return output

def collate_data_and_cast_GLS(samples_list, mask_ratio_tuple, mask_probability, dtype, n_tokens=None, mask_generator=None):
    """
    为 EchoRisk 视频时序蒸馏定制的完全体 Collate 打包函数。
    1. 支持 6D 视频矩阵的多病人动态对齐（Padding）与堆叠。
    2. 新增：支持解剖学提示词状态向量（a2c_status / a4c_status）的动态零填充对齐。
    3. 100% 兼容 DINOv2 官方单帧级掩码（Mask）生成流。
    """
    # 1. 弹性处理：判断 samples_list 的结构，兼容原版官方 tuple 包装或纯字典格式
    first_item = samples_list[0]
    if isinstance(first_item, (tuple, list)):
        sample_dict_shortcut = lambda s: s[0]
    else:
        sample_dict_shortcut = lambda s: s

    # =========================================================================
    # 2. 核心重构：动态找出当前 Batch 里面所有病人的最大心动周期数量是多少
    # =========================================================================
    max_batch_cycles = max([sample_dict_shortcut(s)["a2c_global"].shape[0] for s in samples_list])

    padded_a2c_globals = []
    padded_a4c_globals = []
    padded_a2c_locals = []
    padded_a4c_locals = []
    
    # 新增：解剖状态标签补齐池
    padded_a2c_statuses = []
    padded_a4c_statuses = []

    # 兼容 KNN 模式：判断 local 局部小切片是否存在
    has_local = "a2c_local" in sample_dict_shortcut(samples_list[0])

    # 遍历整个 Batch，将周期数少于 max_batch_cycles 的样本进行全零 Padding 强行拉齐
    for s in samples_list:
        item = sample_dict_shortcut(s)

        a2c_g = item["a2c_global"]  # 形状: (N_cycles, T, C, H, W)
        a4c_g = item["a4c_global"]
        
        # 新增：捞出对应的长整型状态张量 形状: (N_cycles, T)
        a2c_s = item["a2c_status"]
        a4c_s = item["a4c_status"]

        current_cycles = a2c_g.shape[0]
        missing_cycles = max_batch_cycles - current_cycles

        if missing_cycles > 0:
            # A. 视频全局图像张量全零补齐 -> 动态生成 (missing_cycles, T, C, H, W)
            zero_pad_g = torch.zeros((missing_cycles, *a2c_g.shape[1:]), dtype=a2c_g.dtype, device=a2c_g.device)
            a2c_g = torch.cat([a2c_g, zero_pad_g], dim=0)

            zero_pad_a4c_g = torch.zeros((missing_cycles, *a4c_g.shape[1:]), dtype=a4c_g.dtype, device=a4c_g.device)
            a4c_g = torch.cat([a4c_g, zero_pad_a4c_g], dim=0)
            
            # B. 新增核心：解剖状态标签向量全零补齐 -> 动态生成 (missing_cycles, T) 的 0 填充
            # 这里的 0 恰好完美代表了“因为是无意义的补齐帧，所以归类为其余过渡帧”，完全符合临床逻辑
            zero_pad_s2 = torch.zeros((missing_cycles, a2c_s.shape[1]), dtype=a2c_s.dtype, device=a2c_s.device)
            a2c_s = torch.cat([a2c_s, zero_pad_s2], dim=0)
            
            zero_pad_s4 = torch.zeros((missing_cycles, a4c_s.shape[1]), dtype=a4c_s.dtype, device=a4c_s.device)
            a4c_s = torch.cat([a4c_s, zero_pad_s4], dim=0)

        padded_a2c_globals.append(a2c_g)
        padded_a4c_globals.append(a4c_g)
        
        # 新增：将完全拉齐长度的状态张量塞入队列
        padded_a2c_statuses.append(a2c_s)
        padded_a4c_statuses.append(a4c_s)

        # C. 对自监督多尺度 local 局部裁剪执行相同的拉齐动作
        if has_local:
            a2c_l = item["a2c_local"]
            a4c_l = item["a4c_local"]

            if missing_cycles > 0:
                zero_pad_l = torch.zeros((missing_cycles, *a2c_l.shape[1:]), dtype=a2c_l.dtype, device=a2c_l.device)
                a2c_l = torch.cat([a2c_l, zero_pad_l], dim=0)

                zero_pad_a4c_l = torch.zeros((missing_cycles, *a4c_l.shape[1:]), dtype=a4c_l.dtype, device=a4c_l.device)
                a4c_l = torch.cat([a4c_l, zero_pad_a4c_l], dim=0)

            padded_a2c_locals.append(a2c_l)
            padded_a4c_locals.append(a4c_l)

    # 最终安全堆叠：所有高维视频张量与状态张量的第 0 维在这一刻全部完美统一
    collated_a2c_global = torch.stack(padded_a2c_globals)  # 形状统一为: (B, max_batch_cycles, T, 3, 224, 224)
    collated_a4c_global = torch.stack(padded_a4c_globals)  # 形状统一为: (B, max_batch_cycles, T, 3, 224, 224)
    
    # 新增：状态标志的长整型堆叠
    collated_a2c_status = torch.stack(padded_a2c_statuses)  # 形状统一为: (B, max_batch_cycles, T)
    collated_a4c_status = torch.stack(padded_a4c_statuses)  # 形状统一为: (B, max_batch_cycles, T)

    collated_a2c_local = torch.stack(padded_a2c_locals) if has_local else None
    collated_a4c_local = torch.stack(padded_a4c_locals) if has_local else None

    # 3. 收集非结构化的患者临床身份信息
    patient_ids = [sample_dict_shortcut(s)["patient_id"] for s in samples_list]
    timepoints = [sample_dict_shortcut(s)["timepoint"] for s in samples_list]

    # 4. 收集标签（死守 torch.long，绝不给 Cross Entropy 分类损失报错的机会）
    labels = None
    if "label" in sample_dict_shortcut(samples_list[0]):
        labels = torch.stack([sample_dict_shortcut(s)["label"] for s in samples_list])

    # =========================================================================
    # 5. DINOv2 Mask 掩码机制适配（保持完全一致）
    # =========================================================================
    B, N_cycles, T_frames, C, H, W = collated_a2c_global.shape
    total_frames = B * N_cycles * T_frames  

    collated_masks = None
    mask_indices_list = None
    masks_weight = None
    upperbound = 0
    n_masked_patches = None

    if mask_generator is not None and n_tokens is not None:
        import random
        N = n_tokens
        n_samples_masked = int(total_frames * mask_probability)
        probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)

        masks_list = []
        for i in range(0, n_samples_masked):
            prob_min = probs[i]
            prob_max = probs[i + 1]
            masks_list.append(torch.BoolTensor(mask_generator(int(N * random.uniform(prob_min, prob_max)))))
            upperbound += int(N * prob_max)
        for i in range(n_samples_masked, total_frames):
            masks_list.append(torch.BoolTensor(mask_generator(0)))

        random.shuffle(masks_list)

        collated_masks = torch.stack(masks_list).flatten(1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()
        masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
        n_masked_patches = torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long)

    # =========================================================================
    # 6. 返回整齐美观、内容完备的完全体 Batch 字典
    # =========================================================================
    output = {
        "collated_a2c_global": collated_a2c_global.to(dtype),
        "collated_a4c_global": collated_a4c_global.to(dtype),
        "collated_a2c_status": collated_a2c_status,  # 新增返回：(B, max_batch_cycles, T)
        "collated_a4c_status": collated_a4c_status,  # 新增返回：(B, max_batch_cycles, T)
        "patient_ids": patient_ids,
        "timepoints": timepoints,
    }

    if has_local:
        output["collated_a2c_local"] = collated_a2c_local.to(dtype)
        output["collated_a4c_local"] = collated_a4c_local.to(dtype)

    if labels is not None:
        output["labels"] = labels

    if collated_masks is not None:
        output.update({
            "collated_masks": collated_masks,
            "mask_indices_list": mask_indices_list,
            "masks_weight": masks_weight,
            "upperbound": upperbound,
            "n_masked_patches": n_masked_patches,
        })

    return output


def collate_data_and_cast(samples_list, mask_ratio_tuple, mask_probability, dtype, n_tokens=None, mask_generator=None):
    """
    为 EchoRisk 视频时序蒸馏定制的完全体 Collate 打包函数。
    1. 支持 6D 视频矩阵的多病人动态对齐（Padding）与堆叠。
    2. 新增：支持解剖学提示词状态向量（a2c_status / a4c_status）的动态零填充对齐。
    3. 100% 兼容 DINOv2 官方单帧级掩码（Mask）生成流。
    """

    # =========================================================================
    # 🌟 【究极提分脱壳防线】：
    # 因为配合了 __getitem__ 的列表拦截，PyTorch 会在外面多套一层 [ [dict, dict] ]。
    # 我们在进入所有业务逻辑前，如果发现长度为 1 且里面是个列表，直接剥掉外壳，
    # 将其还原为最纯净、最标准的 [dict, dict]！
    # =========================================================================
    if len(samples_list) == 1 and isinstance(samples_list[0], list):
        samples_list = samples_list[0]

    # 1. 弹性处理：判断 samples_list 的结构，兼容原版官方 tuple 包装或纯字典格式
    first_item = samples_list[0]
    if isinstance(first_item, (tuple, list)):
        sample_dict_shortcut = lambda s: s[0]
    else:
        sample_dict_shortcut = lambda s: s

    # =========================================================================
    # 2. 核心重构：动态找出当前 Batch 里面所有病人的最大心动周期数量是多少
    # =========================================================================
    max_batch_cycles = max([sample_dict_shortcut(s)["a2c_global"].shape[0] for s in samples_list])

    padded_a2c_globals = []
    padded_a4c_globals = []
    padded_a2c_locals = []
    padded_a4c_locals = []
    
    # 新增：解剖状态标签补齐池
    padded_a2c_statuses = []
    padded_a4c_statuses = []

    # 兼容 KNN 模式：判断 local 局部小切片是否存在
    has_local = "a2c_local" in sample_dict_shortcut(samples_list[0])

    # 遍历整个 Batch，将周期数少于 max_batch_cycles 的样本进行全零 Padding 强行拉齐
    for s in samples_list:
        item = sample_dict_shortcut(s)

        a2c_g = item["a2c_global"]  # 形状: (N_cycles, T, C, H, W)
        a4c_g = item["a4c_global"]
        
        # 新增：捞出对应的长整型状态张量 形状: (N_cycles, T)
        a2c_s = item["a2c_status"]
        a4c_s = item["a4c_status"]

        current_cycles = a2c_g.shape[0]
        missing_cycles = max_batch_cycles - current_cycles

        if missing_cycles > 0:
            # A. 视频全局图像张量全零补齐 -> 动态生成 (missing_cycles, T, C, H, W)
            zero_pad_g = torch.zeros((missing_cycles, *a2c_g.shape[1:]), dtype=a2c_g.dtype, device=a2c_g.device)
            a2c_g = torch.cat([a2c_g, zero_pad_g], dim=0)

            zero_pad_a4c_g = torch.zeros((missing_cycles, *a4c_g.shape[1:]), dtype=a4c_g.dtype, device=a4c_g.device)
            a4c_g = torch.cat([a4c_g, zero_pad_a4c_g], dim=0)
            
            # B. 新增核心：解剖状态标签向量全零补齐 -> 动态生成 (missing_cycles, T) 的 0 填充
            # 这里的 0 恰好完美代表了“因为是无意义的补齐帧，所以归类为其余过渡帧”，完全符合临床逻辑
            zero_pad_s2 = torch.zeros((missing_cycles, a2c_s.shape[1]), dtype=a2c_s.dtype, device=a2c_s.device)
            a2c_s = torch.cat([a2c_s, zero_pad_s2], dim=0)
            
            zero_pad_s4 = torch.zeros((missing_cycles, a4c_s.shape[1]), dtype=a4c_s.dtype, device=a4c_s.device)
            a4c_s = torch.cat([a4c_s, zero_pad_s4], dim=0)

        padded_a2c_globals.append(a2c_g)
        padded_a4c_globals.append(a4c_g)
        
        # 新增：将完全拉齐长度的状态张量塞入队列
        padded_a2c_statuses.append(a2c_s)
        padded_a4c_statuses.append(a4c_s)

        # C. 对自监督多尺度 local 局部裁剪执行相同的拉齐动作
        if has_local:
            a2c_l = item["a2c_local"]
            a4c_l = item["a4c_local"]

            if missing_cycles > 0:
                zero_pad_l = torch.zeros((missing_cycles, *a2c_l.shape[1:]), dtype=a2c_l.dtype, device=a2c_l.device)
                a2c_l = torch.cat([a2c_l, zero_pad_l], dim=0)

                zero_pad_a4c_l = torch.zeros((missing_cycles, *a4c_l.shape[1:]), dtype=a4c_l.dtype, device=a4c_l.device)
                a4c_l = torch.cat([a4c_l, zero_pad_a4c_l], dim=0)

            padded_a2c_locals.append(a2c_l)
            padded_a4c_locals.append(a4c_l)

    # 最终安全堆叠：所有高维视频张量与状态张量的第 0 维在这一刻全部完美统一
    collated_a2c_global = torch.stack(padded_a2c_globals)  # 形状统一为: (B, max_batch_cycles, T, 3, 224, 224)
    collated_a4c_global = torch.stack(padded_a4c_globals)  # 形状统一为: (B, max_batch_cycles, T, 3, 224, 224)
    
    # 新增：状态标志的长整型堆叠
    collated_a2c_status = torch.stack(padded_a2c_statuses)  # 形状统一为: (B, max_batch_cycles, T)
    collated_a4c_status = torch.stack(padded_a4c_statuses)  # 形状统一为: (B, max_batch_cycles, T)

    collated_a2c_local = torch.stack(padded_a2c_locals) if has_local else None
    collated_a4c_local = torch.stack(padded_a4c_locals) if has_local else None

    # 3. 收集非结构化的患者临床身份信息
    patient_ids = [sample_dict_shortcut(s)["patient_id"] for s in samples_list]
    timepoints = [sample_dict_shortcut(s)["timepoint"] for s in samples_list]

    # 4. 收集标签（死守 torch.long，绝不给 Cross Entropy 分类损失报错的机会）
    # labels, lvef, biomarker_elevated = None, None, None
    labels, lvef = None, None
    if "labels" in sample_dict_shortcut(samples_list[0]):
        labels = torch.stack([sample_dict_shortcut(s)["labels"] for s in samples_list])
        lvef = torch.stack([sample_dict_shortcut(s)["lvef"] for s in samples_list])
        # biomarker_elevated = torch.stack([sample_dict_shortcut(s)["biomarker_elevated"] for s in samples_list])

    # =========================================================================
    # 5. DINOv2 Mask 掩码机制适配（保持完全一致）
    # =========================================================================
    B, N_cycles, T_frames, C, H, W = collated_a2c_global.shape
    total_frames = B * N_cycles * T_frames  

    collated_masks = None
    mask_indices_list = None
    masks_weight = None
    upperbound = 0
    n_masked_patches = None

    if mask_generator is not None and n_tokens is not None:
        import random
        N = n_tokens
        n_samples_masked = int(total_frames * mask_probability)
        probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)

        masks_list = []
        for i in range(0, n_samples_masked):
            prob_min = probs[i]
            prob_max = probs[i + 1]
            masks_list.append(torch.BoolTensor(mask_generator(int(N * random.uniform(prob_min, prob_max)))))
            upperbound += int(N * prob_max)
        for i in range(n_samples_masked, total_frames):
            masks_list.append(torch.BoolTensor(mask_generator(0)))

        random.shuffle(masks_list)

        collated_masks = torch.stack(masks_list).flatten(1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()
        masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
        n_masked_patches = torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long)

    # =========================================================================
    # 6. 返回整齐美观、内容完备的完全体 Batch 字典
    # =========================================================================
    output = {
        "collated_a2c_global": collated_a2c_global.to(dtype),
        "collated_a4c_global": collated_a4c_global.to(dtype),
        "collated_a2c_status": collated_a2c_status,  # 新增返回：(B, max_batch_cycles, T)
        "collated_a4c_status": collated_a4c_status,  # 新增返回：(B, max_batch_cycles, T)
        "patient_ids": patient_ids,
        "timepoints": timepoints,
    }

    if has_local:
        output["collated_a2c_local"] = collated_a2c_local.to(dtype)
        output["collated_a4c_local"] = collated_a4c_local.to(dtype)

    if labels is not None:
        output["labels"] = labels
        output["lvef"] = lvef
        # output["biomarker_elevated"] = biomarker_elevated

    if collated_masks is not None:
        output.update({
            "collated_masks": collated_masks,
            "mask_indices_list": mask_indices_list,
            "masks_weight": masks_weight,
            "upperbound": upperbound,
            "n_masked_patches": n_masked_patches,
        })

    return output


def collate_data_and_cast_task3(
    samples_list, 
    mask_ratio_tuple, 
    mask_probability, 
    dtype, 
    n_tokens=None, 
    mask_generator=None
):
    """
    Dedicated Task 3 Collate Processing Function.
    
    1. Handles variable cardiac cycle dimension padding across multi-view echo clips.
    2. Synchronously aligns anatomical status encoding arrays (a2c_status / a4c_status).
    3. Bundles task-specific screening labels explicitly under the 'cardiotoxicity_label' key.
    """
    # 🌟 Step 1: Peel away nested sequence layers if custom sampler list stacking occurs
    if len(samples_list) == 1 and isinstance(samples_list[0], list):
        samples_list = samples_list[0]

    # Quick lambda helper to support safe dict unpacking regardless of packaging tuple/list formats
    sample_shortcut = lambda s: s[0] if isinstance(s, (tuple, list)) else s

    # =========================================================================
    # 2. Locate Maximal Heart Cycle Count to Anchor Structural Grid Padding
    # =========================================================================
    max_batch_cycles = max([sample_shortcut(s)["a2c_global"].shape[0] for s in samples_list])
    
    padded_a2c_globals = []
    padded_a4c_globals = []
    padded_a2c_statuses = []
    padded_a4c_statuses = []
    padded_a2c_locals = []
    padded_a4c_locals = []

    # Check for local multi-scale patches presence (used for KNN or backbone compatibility)
    has_local = "a2c_local" in sample_shortcut(samples_list[0])

    # Run structural spatial-temporal padding to map variable cycles into uniform tensor grids
    for s in samples_list:
        item = sample_shortcut(s)
        a2c_g = item["a2c_global"]  # Shape: (N_cycles, T, C, H, W)
        a4c_g = item["a4c_global"]
        a2c_s = item["a2c_status"]  # Shape: (N_cycles, T)
        a4c_s = item["a4c_status"]
        
        current_cycles = a2c_g.shape[0]
        missing_cycles = max_batch_cycles - current_cycles

        if missing_cycles > 0:
            # A. Symmetrical video volume padding
            z_pad_g2 = torch.zeros((missing_cycles, *a2c_g.shape[1:]), dtype=a2c_g.dtype, device=a2c_g.device)
            a2c_g = torch.cat([a2c_g, z_pad_g2], dim=0)
            z_pad_g4 = torch.zeros((missing_cycles, *a4c_g.shape[1:]), dtype=a4c_g.dtype, device=a4c_g.device)
            a4c_g = torch.cat([a4c_g, z_pad_g4], dim=0)

            # B. Symmetrical alignment for phase state priority vectors (0 codes padding frames)
            z_pad_s2 = torch.zeros((missing_cycles, a2c_s.shape[1]), dtype=a2c_s.dtype, device=a2c_s.device)
            a2c_s = torch.cat([a2c_s, z_pad_s2], dim=0)
            z_pad_s4 = torch.zeros((missing_cycles, a4c_s.shape[1]), dtype=a4c_s.dtype, device=a4c_s.device)
            a4c_s = torch.cat([a4c_s, z_pad_s4], dim=0)

            # C. Symmetrical alignment for multi-scale local patches if configured
            if has_local:
                a2c_l = item["a2c_local"]
                a4c_l = item["a4c_local"]
                z_pad_l2 = torch.zeros((missing_cycles, *a2c_l.shape[1:]), dtype=a2c_l.dtype, device=a2c_l.device)
                a2c_l = torch.cat([a2c_l, z_pad_l2], dim=0)
                z_pad_l4 = torch.zeros((missing_cycles, *a4c_l.shape[1:]), dtype=a4c_l.dtype, device=a4c_l.device)
                a4c_l = torch.cat([a4c_l, z_pad_l4], dim=0)
                item["a2c_local"] = a2c_l
                item["a4c_local"] = a4c_l

        padded_a2c_globals.append(a2c_g)
        padded_a4c_globals.append(a4c_g)
        padded_a2c_statuses.append(a2c_s)
        padded_a4c_statuses.append(a4c_s)
        if has_local:
            padded_a2c_locals.append(item["a2c_local"])
            padded_a4c_locals.append(item["a4c_local"])

    # Stack batched arrays along the 0-th dimension
    collated_a2c_global = torch.stack(padded_a2c_globals)  # Final Shape: (B, max_batch_cycles, T, 3, 224, 224)
    collated_a4c_global = torch.stack(padded_a4c_globals)  # Final Shape: (B, max_batch_cycles, T, 3, 224, 224)
    collated_a2c_status = torch.stack(padded_a2c_statuses)  # Final Shape: (B, max_batch_cycles, T)
    collated_a4c_status = torch.stack(padded_a4c_statuses)  # Final Shape: (B, max_batch_cycles, T)
    collated_a2c_local = torch.stack(padded_a2c_locals) if has_local else None
    collated_a4c_local = torch.stack(padded_a4c_locals) if has_local else None

    # Gather baseline indexing strings for evaluation logging
    patient_ids = [sample_shortcut(s)["patient_id"] for s in samples_list]
    timepoints = [sample_shortcut(s)["timepoint"] for s in samples_list]

    # =========================================================================
    # 4. Task 3 Exclusive Ground-Truth Discrete Target Vector Packaging
    # =========================================================================
    cardiotoxicity_labels = None
    if "cardiotoxicity_label" in sample_shortcut(samples_list[0]):
        cardiotoxicity_labels = torch.stack([
            sample_shortcut(s)["cardiotoxicity_label"] for s in samples_list
        ])

    # =========================================================================
    # 5. Native DINOv2 Mask Grid-Shuffling Adapter (Kept for strict API Parity)
    # =========================================================================
    B, N_cycles, T_frames, C, H, W = collated_a2c_global.shape
    total_frames = B * N_cycles * T_frames
    collated_masks = None
    mask_indices_list = None
    masks_weight = None
    upperbound = 0
    n_masked_patches = None
    
    if mask_generator is not None and n_tokens is not None:
        n_samples_masked = int(total_frames * mask_probability)
        probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)
        masks_list = []
        for i in range(0, n_samples_masked):
            prob_min = probs[i]
            prob_max = probs[i + 1]
            masks_list.append(torch.BoolTensor(mask_generator(int(n_tokens * random.uniform(prob_min, prob_max)))))
            upperbound += int(n_tokens * prob_max)
        for i in range(n_samples_masked, total_frames):
            masks_list.append(torch.BoolTensor(mask_generator(0)))
        random.shuffle(masks_list)
        collated_masks = torch.stack(masks_list).flatten(1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()
        masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
        n_masked_patches = torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long)

    # =========================================================================
    # 6. Build and Return Clean Task 3 Runtime Dictionary 
    # =========================================================================
    output = {
        "collated_a2c_global": collated_a2c_global.to(dtype),
        "collated_a4c_global": collated_a4c_global.to(dtype),
        "collated_a2c_status": collated_a2c_status,
        "collated_a4c_status": collated_a4c_status,
        "patient_ids": patient_ids,
        "timepoints": timepoints,
    }

    if has_local:
        output["collated_a2c_local"] = collated_a2c_local.to(dtype)
        output["collated_a4c_local"] = collated_a4c_local.to(dtype)

    # 🚀 Key Target Swap: Map cleanly to your model's forward unpack requirements
    if cardiotoxicity_labels is not None:
        # output["labels"] = cardiotoxicity_labels
        output["cardiotoxicity_label"] = cardiotoxicity_labels

    if collated_masks is not None:
        output.update({
            "collated_masks": collated_masks,
            "mask_indices_list": mask_indices_list,
            "masks_weight": masks_weight,
            "upperbound": upperbound,
            "n_masked_patches": n_masked_patches,
        })

    return output