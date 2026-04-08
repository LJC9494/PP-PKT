import torch.nn as nn
import torch
import sys
from torch.autograd import Variable
import warnings

sys.path.append('../')
warnings.filterwarnings("ignore")


class LearningProcessModule(nn.Module):
    def __init__(self, seq_len, embedding_dim, device, max_position, dropout=0.2, process_emb_dim=12):
        """
        新增 process_emb_dim 参数：接收过程挖掘嵌入的实际维度（默认12，与数据匹配）
        :param process_emb_dim: 过程挖掘嵌入的实际维度（如12，从数据中获取）
        """
        super().__init__()
        self.seq_len = seq_len
        self.embedding_dim = embedding_dim
        self.device = device
        self.max_position = max_position
        self.process_emb_dim = process_emb_dim  # 保存过程嵌入维度，供后续使用

        # 调整输入维度以容纳过程挖掘嵌入 (4*embedding_dim → 5*embedding_dim) —— 原有逻辑不变
        self.W_1 = nn.Linear(5 * embedding_dim, embedding_dim)
        self.W_2 = nn.Linear(5 * embedding_dim, embedding_dim)
        self.W_3 = nn.Linear(5 * embedding_dim, embedding_dim)
        self.W_4 = nn.Linear(5 * embedding_dim, embedding_dim)
        self.W_5 = nn.Linear(5 * embedding_dim, embedding_dim)
        self.W_6 = nn.Linear(5 * embedding_dim, embedding_dim)
        self.W_7 = nn.Linear(2 * embedding_dim, embedding_dim)
        self.W_8 = nn.Linear(3 * embedding_dim, embedding_dim)
        self.W_9 = nn.Linear(2 * embedding_dim, embedding_dim)
        self.W_10 = nn.Linear(2 * embedding_dim, embedding_dim)
        self.W_11 = nn.Linear(2 * embedding_dim, embedding_dim)
        self.W_12 = nn.Linear(embedding_dim, 1)
        self.W_13 = nn.Linear(embedding_dim, 1)

        # 抄袭特征处理层 —— 原有逻辑不变
        self.W_plagiarism = nn.Linear(1, embedding_dim)
        # 核心修复：W_process 输入维度改为实际过程嵌入维度（process_emb_dim）
        self.W_process = nn.Linear(process_emb_dim, embedding_dim)
        # 抄袭检测输出层 —— 原有逻辑不变
        self.W_plagiarism_out = nn.Linear(embedding_dim, 1)

        self.position_encoder = nn.Embedding(self.max_position, self.embedding_dim)
        self.dropout = nn.Dropout(dropout)

        # 初始化所有权重 —— 原有逻辑不变
        torch.nn.init.xavier_uniform_(self.W_1.weight)
        torch.nn.init.xavier_uniform_(self.W_2.weight)
        torch.nn.init.xavier_uniform_(self.W_3.weight)
        torch.nn.init.xavier_uniform_(self.W_4.weight)
        torch.nn.init.xavier_uniform_(self.W_5.weight)
        torch.nn.init.xavier_uniform_(self.W_6.weight)
        torch.nn.init.xavier_uniform_(self.W_7.weight)
        torch.nn.init.xavier_uniform_(self.W_8.weight)
        torch.nn.init.xavier_uniform_(self.W_9.weight)
        torch.nn.init.xavier_uniform_(self.W_10.weight)
        torch.nn.init.xavier_uniform_(self.W_11.weight)
        torch.nn.init.xavier_uniform_(self.W_12.weight)
        torch.nn.init.xavier_uniform_(self.W_13.weight)
        torch.nn.init.xavier_uniform_(self.W_plagiarism.weight)
        torch.nn.init.xavier_uniform_(self.W_process.weight)  # W_process 权重初始化保留
        torch.nn.init.xavier_uniform_(self.W_plagiarism_out.weight)
        torch.nn.init.xavier_uniform_(self.position_encoder.weight)

        self.sig = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, coding_ability, programming_knowledge, exercises, feedbacks, detail_is_ac, CIGs, CTGs,
                exercise_id, plagiarism, process_emb):  # 新增process_emb参数 —— 原有逻辑不变
        # 获取实际批次大小（处理最后一个批次可能不足的情况）
        batch_size = exercises.shape[0]

        e_cig_last = torch.zeros((batch_size, self.embedding_dim)).to(self.device)
        e_f_last = torch.zeros((batch_size, self.embedding_dim)).to(self.device)
        e_id_last = torch.full((batch_size,), -1, device=self.device)
        e_process_last = torch.zeros((batch_size, self.embedding_dim)).to(self.device)  # 过程嵌入历史 —— 原有逻辑不变

        pred = torch.zeros((batch_size, self.seq_len), device=self.device)
        pred_r = torch.zeros((batch_size, self.seq_len), device=self.device)
        pred_plagiarism = torch.zeros((batch_size, self.seq_len), device=self.device)

        self.coding_ability = coding_ability[:batch_size]
        self.programming_knowledge = programming_knowledge[:batch_size]

        position = torch.zeros((batch_size, 1)).to(self.device)
        for i in range(0, self.seq_len - 1):
            # 确保所有特征的批次大小与当前批次一致 —— 原有逻辑不变
            current_exercises = exercises[:batch_size]
            current_feedbacks = feedbacks[:batch_size]
            current_CIGs = CIGs[:batch_size]
            current_CTGs = CTGs[:batch_size]
            current_exercise_id = exercise_id[:batch_size]
            current_plagiarism = plagiarism[:batch_size]
            current_process_emb = process_emb[:batch_size]  # 当前时间步的过程嵌入 —— 原有逻辑不变

            position += 1
            zero_p = torch.zeros(batch_size, 1).to(self.device)
            max_p = torch.full((batch_size, 1), self.max_position, device=self.device)
            max_gate = (position >= self.max_position).float().view(-1, 1)
            position = max_gate * max_p + (1 - max_gate) * position
            e_p = self.position_encoder(position.long() - 1).view(-1, self.embedding_dim)

            e_e = current_exercises[:, i]
            e_f = current_feedbacks[:, i]
            e_cig = current_CIGs[:, i]
            e_ctg = current_CTGs[:, i]
            e_id = current_exercise_id[:, i]
            plag_score = current_plagiarism[:, i].view(-1, 1)
            process_emb_i = current_process_emb[:, i]  # 提取当前时间步的过程嵌入 —— 形状：(batch_size, process_emb_dim)

            # 处理特征 —— 原有逻辑不变，但W_process现在维度匹配
            plag_emb = self.relu(self.W_plagiarism(plag_score))  # 抄袭特征嵌入：(batch_size, embedding_dim)
            # 核心修复后：process_emb_i (batch_size, 12) → W_process (12→128) → (batch_size, 128)
            process_emb_i = self.relu(self.W_process(process_emb_i))  # 过程嵌入处理后维度与其他特征一致

            e_similarity = e_id_last == e_id
            h = (e_similarity == 1).float().view(-1, 1)

            # 特征融合：加入过程嵌入（5特征融合）—— 原有逻辑不变（现在所有特征都是embedding_dim维）
            e_s = torch.cat((e_cig, e_e, e_f, plag_emb, process_emb_i), 1)  # 形状：(batch_size, 5*embedding_dim)
            e_c = torch.cat((e_cig_last, e_ctg, e_e, e_f_last, e_process_last), 1)  # 历史特征加入过程嵌入 —— 原有逻辑不变

            submission = self.dropout(self.tanh(self.W_1(e_s)))
            change = self.dropout(self.tanh(self.W_2(e_c)))
            zero_embedding = torch.zeros((batch_size, self.embedding_dim)).to(self.device)

            # 编码信息：融合所有特征（包括过程嵌入）—— 原有逻辑不变
            coding_info = torch.cat(
                (h * change + (1 - h) * zero_embedding,
                 (h * zero_embedding + (1 - h) * submission),
                 plag_emb,
                 process_emb_i), 1)  # 新增过程嵌入 —— 原有逻辑不变

            # 更新编码能力 —— 原有逻辑不变
            coding_ability_hat = self.tanh(self.W_3(torch.cat((self.coding_ability, coding_info), 1)))
            forget_gate_ca = self.sig(self.W_4(torch.cat((self.coding_ability, coding_info), dim=1)))
            input_gate_ca = self.sig(self.W_5(torch.cat((self.coding_ability, coding_info), dim=1)))
            self.coding_ability = forget_gate_ca * self.coding_ability + input_gate_ca * coding_ability_hat

            # 处理下一时间步特征（防止索引越界）—— 原有逻辑不变
            if i + 1 < self.seq_len:
                e_id_next = current_exercise_id[:, i + 1]
                e_e_next = current_exercises[:, i + 1]
            else:
                e_id_next = e_id  # 最后一步复用当前ID
                e_e_next = e_e  # 最后一步复用当前题目

            e_similarity_next = e_id_next == e_id
            h_next = (e_similarity_next == 1).float().view(-1, 1)
            final_solution = self.tanh(self.W_6(e_s))  # 基于包含过程嵌入的e_s计算 —— 原有逻辑不变
            forget_gate_pk = self.sig(self.W_7(torch.cat((self.programming_knowledge, final_solution), dim=1)))
            input_gate_pk = self.sig(self.W_8(torch.cat((self.programming_knowledge, final_solution, e_p), dim=1)))
            LG = self.tanh(self.W_9(torch.cat((self.programming_knowledge, final_solution), 1)))
            self.programming_knowledge = h_next * self.programming_knowledge + (1 - h_next) * (
                    forget_gate_pk * self.programming_knowledge + input_gate_pk * LG)

            # 计算主任务预测 —— 原有逻辑不变
            solution = self.relu(self.W_10(torch.cat((self.programming_knowledge, e_e_next), dim=1)))
            y = self.relu(self.W_11(torch.cat((self.coding_ability, solution), dim=1)))
            next_pred = self.sig(self.W_12(y))
            r = self.sig(self.W_13(y))
            pred[:, i + 1] = torch.squeeze(next_pred)
            pred_r[:, i + 1] = torch.squeeze(r)

            # 计算抄袭检测预测（融入过程嵌入信息）—— 原有逻辑不变
            pred_plagiarism[:, i] = torch.squeeze(self.sig(self.W_plagiarism_out(self.coding_ability)))

            # 更新历史状态（包含过程嵌入）—— 原有逻辑不变
            e_id_last = e_id
            e_f_last = e_f
            e_cig_last = h_next * e_cig + (1 - h_next) * zero_embedding
            e_process_last = h_next * process_emb_i + (1 - h_next) * zero_embedding  # 更新过程嵌入历史
            position = h_next * position + (1 - h_next) * zero_p

        return pred, pred_r, pred_plagiarism


class PST(nn.Module):
    def __init__(self, seq_len, num_exercises, embedding_dim, device, max_position, dropout=0.2, process_emb_dim=12):
        """
        新增 process_emb_dim 参数：传递给 LearningProcessModule
        :param process_emb_dim: 过程挖掘嵌入的实际维度（如12，从数据中获取）
        """
        super().__init__()
        self.seq_len = seq_len
        self.num_exercises = num_exercises
        self.embedding_dim = embedding_dim
        self.device = device
        self.max_position = max_position
        self.dropout = dropout
        self.W_1 = nn.Linear(2 * self.embedding_dim, self.embedding_dim)
        self.W_2 = nn.Linear(2 * self.embedding_dim, self.embedding_dim)

        torch.nn.init.xavier_uniform_(self.W_1.weight)
        torch.nn.init.xavier_uniform_(self.W_2.weight)

        # 核心修改：创建 LearningProcessModule 时传递 process_emb_dim
        self.learning_fitting_encoder = LearningProcessModule(
            seq_len=self.seq_len,
            embedding_dim=self.embedding_dim,
            device=self.device,
            max_position=self.max_position,
            dropout=self.dropout,
            process_emb_dim=process_emb_dim  # 传递实际过程嵌入维度
        )
        # 习题嵌入层：建议+1（避免题目ID从0开始导致索引越界，原有代码保留，仅提示）
        self.exercise_encoder = nn.Embedding(self.num_exercises, self.embedding_dim)
        self.tanh = nn.Tanh()

        torch.nn.init.xavier_uniform_(self.exercise_encoder.weight)

    def encode_feedback(self, answer):
        one = torch.ones((answer.shape[0], self.embedding_dim)).to(self.device)
        zero = torch.zeros((answer.shape[0], self.embedding_dim)).to(self.device)
        e_a = answer.long() * one + (1 - answer.long()) * zero
        return e_a

    def forward(self, detail_is_ac, exercises, e_cig, e_ctg, plagiarism, process_emb):  # 新增process_emb参数 —— 原有逻辑不变
        # 统一所有输入特征的批次大小 —— 原有逻辑不变
        batch_size = detail_is_ac.shape[0]
        e_cig = e_cig[:batch_size]
        e_ctg = e_ctg[:batch_size]
        plagiarism = plagiarism[:batch_size]
        exercises = exercises[:batch_size]
        detail_is_ac = detail_is_ac[:batch_size]
        process_emb = process_emb[:batch_size]  # 过程嵌入批次处理 —— 原有逻辑不变

        self.programming_knowledge = Variable(torch.zeros(batch_size, self.embedding_dim).to(self.device))
        self.coding_ability = Variable(torch.zeros(batch_size, self.embedding_dim).to(self.device))

        e_cig = self.W_1(e_cig)
        e_ctg = self.W_2(e_ctg)
        detail_is_ac = detail_is_ac.view(-1, 1)
        e_f = self.encode_feedback(detail_is_ac.long())
        e_f = e_f.view(-1, self.seq_len, self.embedding_dim)
        e_e = self.exercise_encoder(exercises)

        # 调用学习过程模块时传入过程嵌入 —— 原有逻辑不变
        pred, pred_r, pred_plagiarism = self.learning_fitting_encoder(
            self.coding_ability, self.programming_knowledge, e_e, e_f,
            detail_is_ac, e_cig, e_ctg, exercises, plagiarism, process_emb
        )

        return pred, pred_r, pred_plagiarism