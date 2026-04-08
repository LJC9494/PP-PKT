import torch
from sklearn import metrics
import math
import torch.nn as nn
from tqdm import tqdm
import numpy as np


def RMSE(pred, y):
    """计算均方根误差（处理空输入）"""
    if len(pred) == 0 or len(y) == 0:
        return 0.0
    return math.sqrt(metrics.mean_squared_error(y, pred))


def F1_score(pred, y):
    """计算F1分数（处理空输入和单类别情况）"""
    if len(pred) == 0 or len(y) == 0:
        return 0.0
    # 处理所有标签相同的情况（避免f1_score警告）
    if len(np.unique(y)) < 2:
        return 0.0 if np.unique(y)[0] != np.round(pred[0]) else 1.0
    return metrics.f1_score(y, pred)


def auc(pred_score, true_y, label_value=1):
    """计算AUC值（处理空输入和单类别情况）"""
    if len(pred_score) == 0 or len(true_y) == 0:
        return 0.0
    # 处理所有标签相同的情况
    if len(np.unique(true_y)) < 2:
        return 0.5  # 随机猜测的AUC值
    f, t, _ = metrics.roc_curve(true_y, pred_score, pos_label=label_value)
    return metrics.auc(f, t)


def acc(pred, y):
    """计算准确率（处理空输入）"""
    if len(pred) == 0 or len(y) == 0:
        return 0.0
    return metrics.accuracy_score(y, pred)


def train_PST(net, optimizer, targets, e_cig, e_ctg, detail_is_acs, rates, exercises, logger, args, optimize_target,
              plagiarism, process_emb,  # 过程挖掘嵌入特征：(样本数, seq_len, process_emb_dim)
              main_criterion, rate_criterion, plag_criterion):
    """
    训练函数（适配过程挖掘嵌入）
    """
    net.to(args.device)
    net.train()
    total_batches = int(math.ceil(len(targets) / args.batch_size))  # 总批次数

    # 多任务损失函数（加权求和）。当 args.plagiarism_weight<=0 时，关闭抄袭检测任务。
    def loss_f(y, r, plag_pred, targets, rate_targets, plag_targets, args):
        loss1 = main_criterion(y, targets)  # 主任务损失（如AC预测）
        loss2 = rate_criterion(r, rate_targets)  # 难度预测损失
        if getattr(args, "plagiarism_weight", 0.0) and args.plagiarism_weight > 0:
            loss3 = plag_criterion(plag_pred, plag_targets)  # 抄袭检测损失
            return args.alpha * loss1 + args.beta * loss2 + args.plagiarism_weight * loss3
        return args.alpha * loss1 + args.beta * loss2

    # 存储所有批次的预测结果与标签
    pred_list = []
    target_list = []
    all_r = []
    all_rate = []
    all_plag_pred = []
    all_plag_label = []
    total_loss = 0.0
    valid_sample_count = 0  # 有效样本总数（排除填充数据）

    for i in tqdm(range(total_batches), desc='Training batches'):
        optimizer.zero_grad()  # 清空梯度

        # 提取当前批次数据
        batch_slice = slice(i * args.batch_size, (i + 1) * args.batch_size)
        target_batch = torch.from_numpy(targets[batch_slice]).float()
        rates_batch = torch.from_numpy(rates[batch_slice]).float()
        plag_batch = plagiarism[batch_slice].float().to(args.device)  # 抄袭特征
        process_emb_batch = process_emb[batch_slice].to(args.device)  # 过程嵌入特征（动态维度）

        # 模型输入特征
        e_cig_batch = e_cig[batch_slice].to(args.device)  # CIG嵌入
        e_ctg_batch = e_ctg[batch_slice].to(args.device)  # CTG嵌入
        exercises_batch = torch.from_numpy(exercises[batch_slice]).long().to(args.device)  # 题目ID
        detail_is_ac_batch = torch.from_numpy(detail_is_acs[batch_slice]).float().to(args.device)  # 历史AC记录

        # 模型前向传播（传入过程嵌入）
        y_batch, r_batch, plag_pred_batch = net(
            detail_is_ac_batch, exercises_batch, e_cig_batch, e_ctg_batch,
            plag_batch, process_emb_batch  # 过程嵌入特征参与计算
        )

        # 处理输出维度（移除第一个时间步的占位符）
        y_batch = y_batch[:, 1:].cpu()  # 主任务预测
        r_batch = r_batch[:, 1:].cpu()  # 难度预测
        plag_pred_batch = plag_pred_batch[:, 1:].cpu()  # 抄袭检测预测
        target_batch = target_batch[:, 1:].reshape(-1)  # 主任务标签展平
        rates_batch = rates_batch[:, 1:].reshape(-1)  # 难度标签展平
        plag_batch = plag_batch[:, 1:].cpu().reshape(-1)  # 抄袭标签展平

        # 掩码处理（过滤填充的无效数据，假设填充值为-1）
        mask = target_batch >= -.9
        mask_count = torch.sum(mask).item()
        valid_sample_count += mask_count

        # 跳过无有效样本的批次
        if mask_count == 0:
            continue

        # 应用掩码，仅保留有效样本
        y_mask = y_batch.reshape(-1)[mask].double()
        target_mask = target_batch[mask].double()
        r_mask = r_batch.reshape(-1)[mask].double()
        rate_mask = rates_batch[mask].double()
        plag_pred_mask = plag_pred_batch.reshape(-1)[mask].double()
        plag_label_mask = plag_batch[mask].double()

        # 计算批次损失
        loss = loss_f(
            y_mask, r_mask, plag_pred_mask,
            target_mask, rate_mask, plag_label_mask,
            args
        )

        # 累加损失（按有效样本数加权）
        if not torch.isnan(loss):
            total_loss += loss.item() * mask_count

        # 反向传播与参数更新
        loss.backward()
        optimizer.step()

        # 收集预测结果用于全局指标计算
        pred_list.append(y_mask.detach().numpy())
        target_list.append(target_mask.numpy())
        all_r.append(r_mask.detach().numpy())
        all_rate.append(rate_mask.numpy())
        all_plag_pred.append(plag_pred_mask.detach().numpy())
        all_plag_label.append(plag_label_mask.numpy())

    # 计算平均损失（避免除以零）
    avg_loss = total_loss / valid_sample_count if valid_sample_count > 0 else 0.0
    return avg_loss


def test_PST(net, targets, e_cig, e_ctg, detail_is_acs, rates, exercises, logger, args, optimize_target,
             plagiarism, process_emb,  # 过程挖掘嵌入特征：(样本数, seq_len, process_emb_dim)
             main_criterion, rate_criterion, plag_criterion):
    """
    测试函数（适配过程挖掘嵌入）
    """
    net.to(args.device)
    net.eval()  # 进入评估模式，禁用Dropout和BatchNorm
    total_batches = int(math.ceil(len(targets) / args.batch_size))  # 总批次数

    # 多任务损失函数（与训练保持一致）。当 args.plagiarism_weight<=0 时，关闭抄袭检测任务。
    def loss_f(y, r, plag_pred, targets, rate_targets, plag_targets, args):
        loss1 = main_criterion(y, targets)
        loss2 = rate_criterion(r, rate_targets)
        if getattr(args, "plagiarism_weight", 0.0) and args.plagiarism_weight > 0:
            loss3 = plag_criterion(plag_pred, plag_targets)
            return args.alpha * loss1 + args.beta * loss2 + args.plagiarism_weight * loss3
        return args.alpha * loss1 + args.beta * loss2

    # 存储所有批次的预测结果与标签
    pred_list = []
    target_list = []
    all_r = []
    all_rate = []
    all_plag_pred = []
    all_plag_label = []
    total_loss = 0.0
    valid_sample_count = 0  # 有效样本总数

    with torch.no_grad():  # 测试阶段禁用梯度计算
        for i in tqdm(range(total_batches), desc='Testing batches'):
            # 提取当前批次数据
            batch_slice = slice(i * args.batch_size, (i + 1) * args.batch_size)
            target_batch = torch.from_numpy(targets[batch_slice]).float()
            rates_batch = torch.from_numpy(rates[batch_slice]).float()
            plag_batch = plagiarism[batch_slice].float().to(args.device)
            process_emb_batch = process_emb[batch_slice].to(args.device)  # 过程嵌入特征

            # 模型输入特征
            e_cig_batch = e_cig[batch_slice].to(args.device)
            e_ctg_batch = e_ctg[batch_slice].to(args.device)
            exercises_batch = torch.from_numpy(exercises[batch_slice]).long().to(args.device)
            detail_is_ac_batch = torch.from_numpy(detail_is_acs[batch_slice]).float().to(args.device)

            # 模型前向传播（传入过程嵌入）
            y_batch, r_batch, plag_pred_batch = net(
                detail_is_ac_batch, exercises_batch, e_cig_batch, e_ctg_batch,
                plag_batch, process_emb_batch  # 过程嵌入特征参与计算
            )

            # 处理输出维度（移除第一个时间步）
            y_batch = y_batch[:, 1:].cpu()
            r_batch = r_batch[:, 1:].cpu()
            plag_pred_batch = plag_pred_batch[:, 1:].cpu()
            target_batch = target_batch[:, 1:].reshape(-1)
            rates_batch = rates_batch[:, 1:].reshape(-1)
            plag_batch = plag_batch[:, 1:].cpu().reshape(-1)

            # 掩码处理（过滤填充数据）
            mask = target_batch >= -.9
            mask_count = torch.sum(mask).item()
            valid_sample_count += mask_count

            # 跳过无有效样本的批次
            if mask_count == 0:
                continue

            # 应用掩码
            y_mask = y_batch.reshape(-1)[mask].double()
            target_mask = target_batch[mask].double()
            r_mask = r_batch.reshape(-1)[mask].double()
            rate_mask = rates_batch[mask].double()
            plag_pred_mask = plag_pred_batch.reshape(-1)[mask].double()
            plag_label_mask = plag_batch[mask].double()

            # 计算批次损失
            loss = loss_f(
                y_mask, r_mask, plag_pred_mask,
                target_mask, rate_mask, plag_label_mask,
                args
            )

            # 累加损失
            if not torch.isnan(loss):
                total_loss += loss.item() * mask_count

            # 收集预测结果
            pred_list.append(y_mask.detach().numpy())
            target_list.append(target_mask.numpy())
            all_r.append(r_mask.detach().numpy())
            all_rate.append(rate_mask.numpy())
            all_plag_pred.append(plag_pred_mask.detach().numpy())
            all_plag_label.append(plag_label_mask.numpy())

    # 计算平均损失
    avg_loss = total_loss / valid_sample_count if valid_sample_count > 0 else 0.0

    # 合并所有批次结果（处理空列表情况）
    all_pred = np.concatenate(pred_list, axis=0) if pred_list else np.array([])
    all_target = np.concatenate(target_list, axis=0) if target_list else np.array([])
    all_r = np.concatenate(all_r, axis=0) if all_r else np.array([])
    all_rate = np.concatenate(all_rate, axis=0) if all_rate else np.array([])
    all_plag_pred = np.concatenate(all_plag_pred, axis=0) if all_plag_pred else np.array([])
    all_plag_label = np.concatenate(all_plag_label, axis=0) if all_plag_label else np.array([])

    # 计算性能指标
    performance = {}
    # 主任务指标（区分分类/回归）
    if 'rate' in optimize_target:
        # 回归任务（如难度预测）
        performance['rmse_main'] = RMSE(all_pred, all_target)
    else:
        # 分类任务（如AC预测）
        performance['auc'] = auc(all_pred, all_target)
        performance['acc'] = acc(np.round(all_pred), all_target)
        performance['f1'] = F1_score(np.round(all_pred), all_target)
        performance['rmse_main'] = RMSE(all_pred, all_target)  # 辅助指标

    # 难度预测任务指标
    performance['rmse_rate'] = RMSE(all_r, all_rate)

    # 抄袭检测任务指标（仅当开启该任务时计算）
    if getattr(args, "plagiarism_weight", 0.0) and args.plagiarism_weight > 0:
        performance['rmse_plagiarism'] = RMSE(all_plag_pred, all_plag_label)
        # 计算相关系数（处理样本量不足情况）
        if len(all_plag_pred) >= 2 and len(all_plag_label) >= 2:
            performance['plagiarism_corr'] = np.corrcoef(all_plag_pred, all_plag_label)[0, 1]
        else:
            performance['plagiarism_corr'] = 0.0  # 样本不足时相关性为0

    # 打印并记录指标
    print(f"Performance metrics: {performance}")
    logger.info(f"Performance metrics: {performance}")

    return performance, avg_loss
