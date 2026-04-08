import numpy as np
import os
import math
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from process_mining import ProcessMiningFeatureExtractor  # 导入过程挖掘模块


class PST_DATA():
    def __init__(self, seq_len, embedding_dim=128, process_miner_path="./process_miner_model.pkl"):
        """
        初始化数据加载器（新增过程挖掘相关参数）
        :param seq_len: 序列长度
        :param embedding_dim: 过程挖掘嵌入维度（初始期望，实际以模型为准）
        :param process_miner_path: 过程挖掘模型保存/加载路径
        """
        self.seq_len = seq_len
        self.embedding_dim = embedding_dim  # 初始期望维度（可能被模型动态调整）
        self.process_miner_path = process_miner_path  # 过程挖掘模型路径
        self.process_miner = None  # 过程挖掘实例
        # 原有属性
        self.problem_last_cig_map = {}  # {题目ID: [该题目所有学生最后一次提交的CIG向量列表]}
        self.student_last_submit = {}  # {学生ID: {题目ID: 最后一次提交索引}}

    def _init_process_miner(self, is_train):
        """
        初始化过程挖掘器（训练集拟合/保存，验证/测试集加载）
        :param is_train: 是否为训练集
        """
        if self.process_miner is not None:
            return

        if is_train:
            # 训练集：若模型已存在则加载，否则新建
            if os.path.exists(self.process_miner_path):
                print(f"加载已保存的过程挖掘模型：{self.process_miner_path}")
                self.process_miner = ProcessMiningFeatureExtractor.load(self.process_miner_path)
            else:
                print("初始化新的过程挖掘模型（训练集拟合）")
                self.process_miner = ProcessMiningFeatureExtractor(
                    embedding_dim=self.embedding_dim,
                    seq_len=self.seq_len
                )
        else:
            # 验证/测试集：必须加载已训练的模型
            if not os.path.exists(self.process_miner_path):
                raise FileNotFoundError(f"过程挖掘模型不存在：{self.process_miner_path}，请先训练并保存")
            print(f"加载过程挖掘模型：{self.process_miner_path}")
            self.process_miner = ProcessMiningFeatureExtractor.load(self.process_miner_path)

    def _calculate_cig_similarity(self, current_cig_np, problem_id):
        """原有逻辑：计算CIG向量相似度（抄袭特征）"""
        if problem_id not in self.problem_last_cig_map or len(self.problem_last_cig_map[problem_id]) <= 1:
            return 0.0  # 不足两个学生提交时，无法计算有效相似度

        # 批量计算当前CIG与同一题目所有其他学生最后一次提交CIG的相似度
        other_cigs_np = np.vstack(self.problem_last_cig_map[problem_id])
        current_cig_mat = current_cig_np.reshape(1, -1)

        # 计算余弦相似度矩阵
        similarities = cosine_similarity(current_cig_mat, other_cigs_np)[0]

        # 排除自身（如果当前CIG存在于列表中）
        self_indices = np.where(np.all(other_cigs_np == current_cig_mat, axis=1))[0]
        if len(self_indices) > 0:
            similarities = np.delete(similarities, self_indices)

        return similarities.max() if len(similarities) > 0 else 0.0

    def _align_process_embeddings(self, student_embeddings, student_split_counts):
        """
        将学生级过程嵌入对齐到样本级（按切割数量复制）
        :param student_embeddings: 学生级嵌入 (学生数, seq_len, actual_embedding_dim)
        :param student_split_counts: 每个学生被切割的样本数列表
        :return: 样本级嵌入 (总样本数, seq_len, actual_embedding_dim)
        """
        sample_embeddings = []
        for student_idx, split_cnt in enumerate(student_split_counts):
            # 一个学生的嵌入复制 split_cnt 次（对应其切割出的样本数）
            student_emb = student_embeddings[student_idx]  # (seq_len, actual_embedding_dim)
            sample_embeddings.extend([student_emb for _ in range(split_cnt)])
        return np.array(sample_embeddings, dtype=np.float32)

    def load_data(self, data, target, cig_data, is_train=False):
        """
        加载数据并提取特征（新增过程挖掘嵌入）
        :param data: 原始学生数据
        :param target: 目标特征（如'is_ac'）
        :param cig_data: CIG向量数据
        :param is_train: 是否为训练集（决定过程挖掘模型是否拟合）
        :return: 6类特征：(目标值, 题目ID, 答题结果, 得分率, 抄袭特征, 过程挖掘嵌入)
        """
        # 1. 初始化过程挖掘器（确保模型已加载/创建）
        self._init_process_miner(is_train)

        # 2. 原有逻辑：收集每个学生-题目的最后一次CIG向量
        cig_seq_len = cig_data.shape[1]
        self.problem_last_cig_map.clear()
        self.student_last_submit.clear()

        for student_idx, student_seq in enumerate(data):
            valid_seq_len = min(len(student_seq), cig_seq_len)
            truncated_seq = student_seq[:valid_seq_len]

            self.student_last_submit[student_idx] = {}
            problem_ids = set(item['pro_id'] for item in truncated_seq)

            for problem_id in problem_ids:
                submit_indices = [
                    idx for idx, item in enumerate(truncated_seq)
                    if item['pro_id'] == problem_id
                ]
                if not submit_indices:
                    continue

                last_idx = max(submit_indices)
                self.student_last_submit[student_idx][problem_id] = last_idx

                last_cig = cig_data[student_idx, last_idx]
                last_cig_np = last_cig.detach().cpu().numpy()

                if problem_id not in self.problem_last_cig_map:
                    self.problem_last_cig_map[problem_id] = []
                self.problem_last_cig_map[problem_id].append(last_cig_np)

        # 3. 原有逻辑：提取特征并切割序列（新增记录每个学生的切割样本数）
        pred_target = []
        pro_ids = []
        detail_is_ac = []
        rates = []
        plagiarism_features = []
        student_split_counts = []  # 记录每个学生被切割的样本数（用于嵌入对齐）

        for student_idx, learning_seq in tqdm(enumerate(data), desc='loading data with features...'):
            valid_seq_len = min(len(learning_seq), cig_seq_len)
            truncated_seq = learning_seq[:valid_seq_len]

            pred_target_arr = []
            pro_ids_arr = []
            detail_is_ac_arr = []
            rates_arr = []
            plagiarism_arr = []

            for item_idx, learning_item in enumerate(truncated_seq):
                problem_id = learning_item['pro_id']
                item_len = len(learning_item['is_ac_arr'])
                target_item = learning_item[target]

                # 提取原有特征
                pred_target_arr.extend([target_item] + [-1] * (item_len - 1))
                pro_ids_arr.extend([problem_id] * item_len)
                detail_is_ac_arr.extend(learning_item['is_ac_arr'])
                rates_arr.extend(learning_item['rate'])

                # 计算抄袭特征
                last_submit_idx = self.student_last_submit[student_idx].get(problem_id, -1)
                if item_idx == last_submit_idx:
                    current_cig = cig_data[student_idx, item_idx]
                    current_cig_np = current_cig.detach().cpu().numpy()
                    similarity = self._calculate_cig_similarity(current_cig_np, problem_id)
                    plagiarism_arr.extend([similarity] * item_len)
                else:
                    plagiarism_arr.extend([0.0] * item_len)

            # 切割序列并记录切割数量
            n_split = 1
            if len(pred_target_arr) > self.seq_len:
                n_split = math.floor(len(pred_target_arr) / self.seq_len)
                if len(pred_target_arr) % self.seq_len != 0:
                    n_split += 1
            student_split_counts.append(n_split)  # 记录当前学生的切割样本数

            # 切割特征
            for k in range(n_split):
                start_idx = k * self.seq_len
                end_idx = len(pred_target_arr) if k == n_split - 1 else (k + 1) * self.seq_len

                pred_target.append(pred_target_arr[start_idx:end_idx])
                pro_ids.append(pro_ids_arr[start_idx:end_idx])
                detail_is_ac.append(detail_is_ac_arr[start_idx:end_idx])
                rates.append(rates_arr[start_idx:end_idx])
                plagiarism_features.append(plagiarism_arr[start_idx:end_idx])

        # 4. 原有逻辑：转换为固定长度numpy数组
        num_samples = len(pred_target)
        pred_target_np = np.full((num_samples, self.seq_len), -1, dtype=np.float32)
        pro_ids_np = np.zeros((num_samples, self.seq_len), dtype=np.int32)
        detail_is_ac_np = np.zeros((num_samples, self.seq_len), dtype=np.int32)
        rates_np = np.full((num_samples, self.seq_len), -1, dtype=np.float32)
        plagiarism_np = np.zeros((num_samples, self.seq_len), dtype=np.float32)

        for i in tqdm(range(num_samples), desc='converting to numpy...'):
            seq_len_i = len(pred_target[i])
            pred_target_np[i, :seq_len_i] = pred_target[i]
            pro_ids_np[i, :seq_len_i] = pro_ids[i]
            detail_is_ac_np[i, :seq_len_i] = detail_is_ac[i]
            rates_np[i, :seq_len_i] = rates[i]
            plagiarism_np[i, :seq_len_i] = plagiarism_features[i]

        # 5. 新增：生成过程挖掘嵌入并对齐到样本级
        print(f"生成{'训练' if is_train else '验证/测试'}集过程挖掘嵌入...")
        if is_train:
            # 训练集：拟合并生成学生级嵌入，然后保存模型
            student_embeddings = self.process_miner.fit_transform(data, return_numpy=True)
            self.process_miner.save(self.process_miner_path)  # 保存拟合后的模型
        else:
            # 验证/测试集：使用已保存模型生成学生级嵌入
            student_embeddings = self.process_miner.transform(data, return_numpy=True)

        # 将学生级嵌入对齐到样本级（与切割后的样本数匹配）
        process_emb_np = self._align_process_embeddings(student_embeddings, student_split_counts)

        # 校验嵌入形状是否正确（核心修复：用模型实际维度替代固定期望维度）
        actual_emb_dim = self.process_miner.actual_embedding_dim  # 从过程挖掘模型获取实际维度
        assert process_emb_np.shape == (num_samples, self.seq_len, actual_emb_dim), \
            f"过程嵌入形状错误：实际{process_emb_np.shape}，预期({num_samples}, {self.seq_len}, {actual_emb_dim})"
        print(f"过程嵌入形状校验通过：(样本数={num_samples}, 序列长度={self.seq_len}, 嵌入维度={actual_emb_dim})")

        # 6. 返回包含过程挖掘嵌入的6类特征
        return (pred_target_np, pro_ids_np, detail_is_ac_np, rates_np,
                plagiarism_np, process_emb_np)