from data import PST_DATA
from PSTNet import PST  # 假设已修改PST类支持过程嵌入
from run import train_PST as train
from run import test_PST as test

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


def train_one_dataset(train_data, val_data, test_data, logger, target, args):
    # 初始化数据加载器（先获取过程嵌入维度）
    D = PST_DATA(
        args.seq_len,
        embedding_dim=args.embedding_dim,  # 初始期望维度（可能被模型动态调整）
        process_miner_path=os.path.join(args.model_path, f"process_miner_{args.dataset_name}.pkl")  # 过程模型路径
    )

    # 先加载训练数据获取过程嵌入维度（关键修改）
    train_targets, train_pro_ids, train_detail_is_acs, train_rates, train_plagiarism, train_process_emb = D.load_data(
        train_data, target,
        torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_train_embedding)),
        is_train=True  # 训练集需标记is_train=True
    )

    # 提取过程嵌入的实际维度（形状：[样本数, 序列长度, 嵌入维度]）
    process_emb_dim = train_process_emb.shape[2]
    print(f"检测到过程嵌入实际维度：{process_emb_dim}，将用于模型初始化")

    # 初始化模型（关键修改：传递实际过程嵌入维度）
    model = PST(
        seq_len=args.seq_len,
        num_exercises=args.num_exercises,
        embedding_dim=args.embedding_dim,
        device=args.device,
        max_position=args.max_position,
        dropout=args.dropout if args.dropout > 0 else 0.2,
        process_emb_dim=process_emb_dim  # 传递实际过程嵌入维度
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    logger.info(model)
    print(model)

    # 加载完整CIG数据
    train_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_train_embedding))
    val_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_val_embedding))
    test_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_test_embedding))

    # 加载验证集和测试集数据（含过程嵌入）
    val_targets, val_pro_ids, val_detail_is_acs, val_rates, val_plagiarism, val_process_emb = D.load_data(
        val_data, target, val_cig, is_train=False
    )
    test_targets, test_pro_ids, test_detail_is_acs, test_rates, test_plagiarism, test_process_emb = D.load_data(
        test_data, target, test_cig, is_train=False
    )

    # 转换为张量（含过程嵌入）
    train_plagiarism = torch.tensor(train_plagiarism, dtype=torch.float32).to(args.device)
    val_plagiarism = torch.tensor(val_plagiarism, dtype=torch.float32).to(args.device)
    test_plagiarism = torch.tensor(test_plagiarism, dtype=torch.float32).to(args.device)

    # 过程挖掘嵌入转换为张量
    train_process_emb = torch.tensor(train_process_emb, dtype=torch.float32).to(args.device)
    val_process_emb = torch.tensor(val_process_emb, dtype=torch.float32).to(args.device)
    test_process_emb = torch.tensor(test_process_emb, dtype=torch.float32).to(args.device)

    # 模型保存路径
    path = os.path.join(args.model_path, args.dataset_name,
                        args.model_name + '_' + target if target_type[
                                                              target] == 'downstream' else args.model_name + '_main')

    # 加载CIG/CTG嵌入（原有逻辑）
    train_e_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_train_embedding)).to(
        args.device)
    val_e_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_val_embedding)).to(args.device)
    test_e_cig = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.cig_test_embedding)).to(
        args.device)
    train_e_ctg = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.ctg_train_embedding)).to(
        args.device)
    val_e_ctg = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.ctg_val_embedding)).to(args.device)
    test_e_ctg = torch.load(os.path.join(args.embedding_path, args.dataset_name, args.ctg_test_embedding)).to(
        args.device)

    # 下游任务处理（冻结部分参数）
    if target_type[target] == 'downstream':
        args.alpha = 1
        args.beta = 0
        main_model_path = os.path.join(args.model_path, args.dataset_name, args.model_name + '_main')
        checkpoint = torch.load(main_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        for p in model.parameters():
            p.requires_grad_(False)
        # 解冻与预测相关的层（包含过程嵌入相关层）
        model.learning_fitting_encoder.W_10.requires_grad_(True)
        model.learning_fitting_encoder.W_11.requires_grad_(True)
        model.learning_fitting_encoder.W_12.requires_grad_(True)
        model.learning_fitting_encoder.W_13.requires_grad_(True)
        model.learning_fitting_encoder.W_plagiarism_out.requires_grad_(True)
        # 确保过程嵌入处理层可训练（如果需要微调）
        model.learning_fitting_encoder.W_process.requires_grad_(True)
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    # 损失函数
    main_criterion = BCELoss()  # 主任务：二分类损失（is_ac）
    rate_criterion = MSELoss()  # 难度预测损失
    plag_criterion = MSELoss()  # 抄袭检测损失

    best_loss = 10
    for idx in range(args.epoch):
        print(f'EPOCH {idx + 1} start:')
        logger.info(f'EPOCH {idx + 1} start:')
        logger.info('train pharse')

        # 训练（传递过程挖掘嵌入）
        train_loss = train(
            model, optimizer,
            train_targets, train_e_cig, train_e_ctg,
            train_detail_is_acs, train_rates, train_pro_ids,
            logger, args, target,
            train_plagiarism,
            train_process_emb,  # 传递过程嵌入
            main_criterion, rate_criterion, plag_criterion
        )

        # 验证
        logger.info('dev pharse')
        with torch.no_grad():
            val_performance, val_loss = test(
                model,
                val_targets, val_e_cig, val_e_ctg,
                val_detail_is_acs, val_rates, val_pro_ids,
                logger, args, target,
                val_plagiarism,
                val_process_emb,  # 传递过程嵌入
                main_criterion, rate_criterion, plag_criterion
            )

        # 打印验证性能
        print(f"val performance: {val_performance}")
        better_flag = val_loss < best_loss
        if better_flag:
            best_loss = val_loss
            torch.save({
                'epoch': idx,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
                'process_emb_dim': process_emb_dim,  # 保存过程嵌入维度
            }, path)

        logger.info(f'train loss: {train_loss}, val loss: {val_loss}, val performance: {val_performance}')
        print(f'train loss: {train_loss}, val loss: {val_loss}, val performance: {val_performance}')
        for h in logger.handlers:
            h.flush()

    logger.info(f'best loss: {best_loss}')
    print(f'best loss: {best_loss}')

    # 测试
    if args.do_test:
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint['model_state_dict'])
        with torch.no_grad():
            test_performance, test_loss = test(
                model,
                test_targets, test_e_cig, test_e_ctg,
                test_detail_is_acs, test_rates, test_pro_ids,
                logger, args, target,
                test_plagiarism,
                test_process_emb,  # 传递过程嵌入
                main_criterion, rate_criterion, plag_criterion
            )
        print(f'test performance: {test_performance}')
        logger.info(f'test performance: {test_performance}')
        for h in logger.handlers:
            h.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 原有参数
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
    parser.add_argument('--beta', type=float, default=0.5)  # 难度预测权重
    # 抄袭检测任务权重设为0即关闭该任务（不参与损失与指标）
    parser.add_argument('--plagiarism_weight', type=float, default=0.0)
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--train_name', type=str, default='train.pkl')
    parser.add_argument('--val_name', type=str, default='val.pkl')
    parser.add_argument('--test_name', type=str, default='test.pkl')
    parser.add_argument('--cig_train_embedding', type=str, default='train-cig.pt')
    parser.add_argument('--cig_val_embedding', type=str, default='val-cig.pt')
    parser.add_argument('--cig_test_embedding', type=str, default='test-cig.pt')  # 修正拼写错误
    parser.add_argument('--ctg_train_embedding', type=str, default='train-ctg.pt')
    parser.add_argument('--ctg_val_embedding', type=str, default='val-ctg.pt')
    parser.add_argument('--ctg_test_embedding', type=str, default='test-ctg.pt')
    parser.add_argument('--log_dir', type=str, default='log')
    parser.add_argument('--seed', type=int, default=-1)
    parser.add_argument('--max_position', type=int, default=10)
    parser.add_argument('--seq_len', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--do_test', type=bool, default=False)

    args = parser.parse_args()
    print(args)
    args.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_random_seed(args)

    # 加载数据
    train_data_dir = os.path.join(args.data_dir, args.dataset_name, args.train_name)
    val_data_dir = os.path.join(args.data_dir, args.dataset_name, args.val_name)
    test_data_dir = os.path.join(args.data_dir, args.dataset_name, args.test_name)

    print('getting train data...')
    train_data = read_pkl(train_data_dir)
    print('getting val data...')
    val_data = read_pkl(val_data_dir)
    print('getting test data...')
    test_data = read_pkl(test_data_dir)

    # 日志配置
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # 遍历所有目标任务
    for target in ['is_ac', 'first_rate', 'last_rate', 'avg_rate']:
        log_path = os.path.join(args.log_dir, args.dataset_name, f'{args.model_name}_{target}.txt')
        if os.path.exists(log_path):
            os.remove(log_path)
        handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
        handler.setLevel(logging.INFO)
        logger.addHandler(handler)
        train_one_dataset(train_data, val_data, test_data, logger, target, args)
        handler.flush()
        logger.removeHandler(handler)