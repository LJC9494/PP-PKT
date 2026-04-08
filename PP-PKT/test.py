from data import PST_DATA
from PSTNet import PST
from run import test_PST as test  # 需确保 test_PST 已适配过程嵌入参数

import argparse
import torch
import numpy as np
import os
import pickle
import logging
from torch.nn import MSELoss, BCELoss

target_type = {
    'is_ac': 'main',
    'first_rate': 'downstream',
    'avg_rate': 'downstream',
    'last_rate': 'downstream'
}


def set_random_seed(args):
    if args.seed >= 0:
        np.random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)


def read_pkl(file_name):
    with open(file_name, 'rb') as f:
        data = pickle.load(f)
        return data


def test_one_dataset(test_data, logger, target, args):
    # 模型加载路径（先获取路径，用于读取checkpoint中的维度信息）
    model_path = os.path.join(
        args.model_path,
        args.dataset_name,
        f"{args.model_name}_{target}" if target_type[target] == 'downstream' else f"{args.model_name}_main"
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在：{model_path}，请先训练模型")

    # 先加载checkpoint获取过程嵌入维度（关键修改）
    checkpoint = torch.load(model_path)
    process_emb_dim = checkpoint.get('process_emb_dim', args.embedding_dim)  # 默认为模型特征维度
    print(f"从模型 checkpoint 加载过程嵌入维度：{process_emb_dim}")

    # 初始化模型（关键修改：使用从checkpoint获取的过程嵌入维度）
    model = PST(
        seq_len=args.seq_len,
        num_exercises=args.num_exercises,
        embedding_dim=args.embedding_dim,
        device=args.device,
        max_position=args.max_position,
        dropout=args.dropout if args.dropout > 0 else 0.2,
        process_emb_dim=process_emb_dim  # 传递实际过程嵌入维度
    ).to(args.device)
    logger.info(model)
    print(model)

    # 加载测试集CIG数据
    test_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, 'test-cig.pt'))

    # 数据加载（新增过程挖掘嵌入相关参数，标记 is_train=False）
    D = PST_DATA(
        args.seq_len,
        embedding_dim=args.embedding_dim,  # 模型特征维度（非过程嵌入维度）
        process_miner_path=os.path.join(args.model_path, f"process_miner_{args.dataset_name}.pkl")  # 加载训练好的过程模型
    )
    # 调用修改后的 load_data，接收6类特征（含过程挖掘嵌入）
    test_targets, test_pro_ids, test_detail_is_acs, test_rates, test_plagiarism, test_process_emb = D.load_data(
        test_data, target, test_cig, is_train=False  # 测试集无需拟合，标记 is_train=False
    )

    # 验证过程嵌入维度一致性（关键检查）
    if test_process_emb.shape[2] != process_emb_dim:
        raise ValueError(
            f"过程嵌入维度不匹配：测试数据维度为{test_process_emb.shape[2]}，"
            f"模型训练时维度为{process_emb_dim}"
        )

    # 转换特征为张量（新增过程嵌入张量转换）
    test_plagiarism = torch.tensor(test_plagiarism, dtype=torch.float32).to(args.device)
    test_process_emb = torch.tensor(test_process_emb, dtype=torch.float32).to(args.device)  # 过程嵌入转张量

    # 加载预训练嵌入（原有逻辑）
    test_e_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, 'test-cig.pt')).to(args.device)
    test_e_ctg = torch.load(os.path.join(args.embedding_path, args.dataset_name, 'test-ctg.pt')).to(args.device)

    # 加载模型权重并设置为评估模式
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 禁用 dropout 等训练特有层

    # 定义损失函数（包含主任务、难度预测、抄袭检测）
    main_criterion = BCELoss() if target == 'is_ac' else MSELoss()  # 主任务损失（二分类/回归）
    rate_criterion = MSELoss()  # 难度预测损失
    plag_criterion = MSELoss()  # 抄袭检测损失

    logger.info('test phase started')
    with torch.no_grad():  # 测试阶段禁用梯度计算
        # 调用测试函数，新增传递过程挖掘嵌入
        test_performance, test_loss = test(
            model,
            test_targets,
            test_e_cig,
            test_e_ctg,
            test_detail_is_acs,
            test_rates,
            test_pro_ids,
            logger,
            args,
            target,
            test_plagiarism,  # 原有：抄袭特征
            test_process_emb,  # 新增：过程挖掘嵌入
            main_criterion,  # 主任务损失
            rate_criterion,  # 难度预测损失
            plag_criterion  # 抄袭检测损失
        )

    # 打印并记录测试结果（含过程嵌入参与后的指标）
    print(f"Test performance for {target}: {test_performance}")
    logger.info(f"test performance: {test_performance}")
    logger.info(f"test loss: {test_loss}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 原有参数（保持不变）
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--epoch', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_exercises', type=int, default=1671)
    parser.add_argument('--embedding_dim', type=int, default=128)  # 模型内部特征维度
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--model_path', type=str, default='model')
    parser.add_argument('--embedding_path', type=str, default='embedding')
    parser.add_argument('--model_name', type=str, default='model')
    parser.add_argument('--dataset_name', type=str, default='atcoder_c')
    parser.add_argument('--alpha', type=float, default=0.5)  # 主任务权重
    parser.add_argument('--beta', type=float, default=0.3)  # 难度预测权重
    parser.add_argument('--plagiarism_weight', type=float, default=0.2)  # 抄袭检测权重
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--train_name', type=str, default='train.pkl')
    parser.add_argument('--val_name', type=str, default='val.pkl')
    parser.add_argument('--test_name', type=str, default='test.pkl')
    parser.add_argument('--log_dir', type=str, default='log')
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--max_position', type=int, default=10)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.2)

    args = parser.parse_args()
    print(args)
    # 自动适配设备（CPU/GPU）
    args.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_random_seed(args)

    # 加载测试数据
    test_data_dir = os.path.join(args.data_dir, args.dataset_name, args.test_name)
    print('getting test data...')
    test_data = read_pkl(test_data_dir)

    # 日志配置（确保测试结果可追溯）
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # 对每个目标任务执行测试（is_ac 主任务 + 3个下游任务）
    for target in ['is_ac', 'first_rate', 'last_rate', 'avg_rate']:
        log_path = os.path.join(args.log_dir, args.dataset_name, f"{args.model_name}_{target}_test.txt")
        # 移除旧日志（避免结果混淆）
        if os.path.exists(log_path):
            os.remove(log_path)
        handler = logging.FileHandler(log_path)
        logger.addHandler(handler)
        # 执行测试
        test_one_dataset(test_data, logger, target, args)
        # 释放日志句柄
        if handler:
            logger.removeHandler(handler)
