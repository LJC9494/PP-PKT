import numpy as np
import pandas as pd
import pm4py
from pm4py.objects.log.obj import EventLog, Trace, Event
from pm4py.algo.discovery.heuristics import algorithm as heuristics_miner
from pm4py.algo.discovery.alpha import algorithm as alpha_miner
from pm4py.visualization.petri_net import visualizer as pn_visualizer
import torch
import pickle
import os
from collections import Counter, defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import cosine
import networkx as nx
from node2vec import Node2Vec  # 需要安装：pip install node2vec


class ProcessMiningFeatureExtractor:
    def __init__(self, embedding_dim=128, seq_len=64,
                 enable_process_model_visualization=False,
                 enable_wtg_visualization=True,
                 base_model_save_dir="group_process_models/",
                 use_heuristics_for_mining=True,
                 dot_path="/usr/bin/dot",
                 max_cluster_num=2,
                 wtg_min_support=5,
                 wtg_min_confidence=0.5,
                 # 新增：活动节点筛选参数
                 wtg_activity_min_participation=0.1,  # 活动节点筛选阈值：组内≥10%学生参与才保留
                 # 知识状态特征配置（移除固定阈值，改为四分位数自适应）
                 high_score_threshold=0.8,  # 高分定义阈值
                 # Node2Vec参数
                 node2vec_dim=64,
                 node2vec_walk_length=30,
                 node2vec_num_walks=100,
                 node2vec_workers=4):
        # 基础参数
        self.embedding_dim = embedding_dim
        self.seq_len = seq_len
        self.global_log = None
        self.is_fitted = False
        self.feature_dim = 7  # 核心特征维度为7维

        # 标准化器：适配7维特征
        self.cluster_scaler = StandardScaler()  # 仅用于5维知识状态特征聚类
        self.embedding_scaler = StandardScaler()  # 用于7维嵌入特征标准化
        self.pca = None
        self.actual_embedding_dim = None

        # 分组相关参数
        self.max_cluster_num = max_cluster_num
        self.cluster_model = None
        self.student_cluster_labels = None
        self.group_logs = {}
        self.group_patterns = {}
        self.group_process_models = {}
        self.group_wtg_models = {}

        # Node2Vec相关参数和存储
        self.node2vec_dim = node2vec_dim
        self.node2vec_walk_length = node2vec_walk_length
        self.node2vec_num_walks = node2vec_num_walks
        self.node2vec_workers = node2vec_workers
        self.group_node_embeddings = {}  # 存储各组的节点嵌入 {group_id: {node: embedding}}
        self.group_subgraph_centroids = {}  # 存储各组有效/难题子图中心向量 {group_id: {'valid': μ+, 'hard': μ-}}

        # 可视化参数
        self.enable_visualization = enable_process_model_visualization
        self.enable_wtg_visualization = enable_wtg_visualization
        self.base_model_save_dir = base_model_save_dir
        os.makedirs(base_model_save_dir, exist_ok=True)
        self.use_heuristics = use_heuristics_for_mining
        self.dot_path = dot_path
        self._check_dot_path()

        # WTG-Miner参数（PBTG底层结构）
        self.wtg_min_support = wtg_min_support
        self.wtg_min_confidence = wtg_min_confidence
        self.wtg_activity_min_participation = wtg_activity_min_participation

        # 知识状态特征配置（仅保留高分阈值，移除固定成功率阈值）
        self.high_score_threshold = high_score_threshold

        # 记录各组知识特征统计（用于验证分组合理性）
        self.group_knowledge_stats = {}

    def _check_dot_path(self):
        """检查 Graphviz dot 可执行文件路径有效性（兼容 Windows 与 Linux）"""
        if not os.path.exists(self.dot_path):
            raise FileNotFoundError(
                f"dot 路径不存在：{self.dot_path}\n"
                "Windows 示例：r'E:\\software\\Graphviz\\bin\\dot.exe'\n"
                "Linux 示例：'/usr/bin/dot'"
            )

        # Windows 下通常是 dot.exe，Linux 下通常是 dot，可分别放行
        if os.name == "nt" and not self.dot_path.lower().endswith("dot.exe"):
            raise ValueError(f"路径不是 dot.exe：{self.dot_path}\n需指向 Graphviz bin 目录下的 dot.exe")

        print(f"✅ Graphviz dot 路径验证通过：{self.dot_path}")

    def _validate_student_data(self, student_data):
        """校验输入的学生数据有效性"""
        if not isinstance(student_data, list):
            raise TypeError(f"学生数据必须是列表类型，当前类型：{type(student_data)}")
        if len(student_data) == 0:
            raise ValueError("学生数据为空！请检查输入数据是否正确加载")

        # 统计有效学生数（非空轨迹）
        valid_student_count = 0
        for idx, student_seq in enumerate(student_data):
            if isinstance(student_seq, list) and len(student_seq) > 0:
                valid_student_count += 1
            else:
                print(f"⚠️  学生{idx}的轨迹为空，将被过滤")

        if valid_student_count == 0:
            raise ValueError("所有学生轨迹均为空！无法生成事件日志和挖掘路径")
        print(f"✅ 学生数据校验通过：总学生数={len(student_data)}，有效学生数={valid_student_count}")
        return valid_student_count

    def convert_to_event_log(self, student_data):
        """将学生答题数据转换为PM4Py标准事件日志"""
        # 前置数据校验
        self._validate_student_data(student_data)

        log = EventLog()
        valid_trace_count = 0
        empty_trace_count = 0

        for student_idx, student_seq in enumerate(student_data):
            trace = Trace()
            trace.attributes["concept:name"] = f"student_{student_idx}"
            trace.attributes["student_idx"] = student_idx  # 记录学生索引

            # 过滤空轨迹
            if not isinstance(student_seq, list) or len(student_seq) == 0:
                empty_trace_count += 1
                continue

            # 生成事件
            event_count = 0
            for item in student_seq:
                # 校验item的必要字段
                required_fields = ['pro_id', 'pro_id_new', 'is_ac_arr', 'rate']
                if not all(k in item for k in required_fields):
                    print(f"⚠️  学生{student_idx}的题目数据缺失字段，跳过该题目")
                    continue

                pro_id = item['pro_id']
                pro_id_new = item['pro_id_new']
                is_ac_arr = item['is_ac_arr']
                rate_arr = item['rate']

                # 为每一次尝试生成事件
                for attempt_idx in range(len(is_ac_arr)):
                    event = Event()
                    event["concept:name"] = f"problem_{pro_id_new}"  # 活动名：题目新编号
                    event["problem_id"] = pro_id  # 原始题目ID
                    event["is_ac"] = is_ac_arr[attempt_idx]  # 该次尝试是否正确
                    event["rate"] = rate_arr[attempt_idx]  # 该次尝试得分
                    event["attempt"] = attempt_idx + 1  # 尝试次数（1开始）
                    event["lifecycle:transition"] = f"attempt_{attempt_idx + 1}"
                    trace.append(event)
                    event_count += 1

            # 仅添加包含事件的轨迹
            if event_count > 0:
                log.append(trace)
                valid_trace_count += 1
            else:
                empty_trace_count += 1

        self.global_log = log
        avg_attempts = np.mean([len(t) for t in log]) if log else 0.0
        print(f"✅ 全局事件日志生成完成："
              f"{valid_trace_count}条有效学生轨迹（过滤{empty_trace_count}条空轨迹），"
              f"平均每生{avg_attempts:.1f}次尝试")

        # 最终校验：确保日志非空
        if len(log) == 0:
            raise RuntimeError("事件日志生成失败：无有效学生轨迹")
        return log

    def _extract_knowledge_features(self, trace):
        """提取5维知识状态核心特征"""
        trace_length = len(trace)
        # 即使轨迹为空，也返回5维0数组
        if trace_length == 0:
            return np.zeros(5, dtype=np.float32)

        activities = [event["concept:name"] for event in trace]
        rates = [event["rate"] for event in trace]
        is_ac_list = [event["is_ac"] for event in trace]

        # 1. 整体成功率（知识掌握综合水平）
        overall_success = sum(is_ac_list) / trace_length if trace_length > 0 else 0.0

        # 2. 得分变化斜率（学习进步趋势）
        score_slope = np.polyfit(np.arange(len(rates)), rates, 1)[0] if len(rates) >= 2 else 0.0

        # 3. 首次尝试成功率（初始知识储备）
        first_attempts = {e["concept:name"]: e["is_ac"] for e in trace}
        first_attempt_success = sum(first_attempts.values()) / len(first_attempts) if first_attempts else 0.0

        # 4. 难题坚持度（先基于临时阈值，后续会替换为四分位数）
        hard_attempts = 0
        prob_attempts = Counter(activities)
        if prob_attempts:
            prob_success = {}
            for p in prob_attempts:
                prob_success[p] = sum(e["is_ac"] for e in trace if e["concept:name"] == p)
            # 临时阈值0.5，后续会被四分位数替换
            hard_attempts = sum(
                cnt for p, cnt in prob_attempts.items()
                if (prob_success[p] / cnt) < 0.5
            )
        hard_attempts_val = hard_attempts / trace_length if trace_length > 0 else 0.0

        # 5. 高分率（知识掌握深度）
        high_score_rate = sum(
            1 for r in rates if r >= self.high_score_threshold) / trace_length if trace_length > 0 else 0.0

        # 确保返回5维数组
        features = np.array([
            overall_success,
            score_slope,
            first_attempt_success,
            hard_attempts_val,
            high_score_rate
        ], dtype=np.float32)

        assert features.shape == (5,), f"知识特征维度错误：期望5维，实际{features.shape}"
        return features

    def _select_optimal_cluster_num(self, knowledge_features):
        """基于5维知识特征选择最优聚类数量"""
        print("\n🔍 基于知识状态特征选择最优学生分组数量...")
        wcss = []  # 簇内平方和
        silhouette_scores = []  # 轮廓系数
        # 确保聚类数量不超过样本数
        max_possible_k = min(self.max_cluster_num, len(knowledge_features), 5)
        cluster_nums = range(2, max_possible_k + 1) if max_possible_k >= 2 else [2]

        if len(cluster_nums) == 0:
            print(f"⚠️  样本数不足，强制设置聚类数为2")
            cluster_nums = [2]

        for k in cluster_nums:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(knowledge_features)
            wcss.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(knowledge_features, labels))

        # 保存聚类选择图
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(cluster_nums, wcss, 'bo-', linewidth=2)
        plt.xlabel("分组数量K")
        plt.ylabel("簇内平方和（WCSS）")
        plt.title("肘部法则选择最优K（知识状态特征）")
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(cluster_nums, silhouette_scores, 'ro-', linewidth=2)
        plt.xlabel("分组数量K")
        plt.ylabel("轮廓系数（越高分组质量越好）")
        plt.title("轮廓系数选择最优K（知识状态特征）")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        cluster_plot_path = os.path.join(self.base_model_save_dir, "knowledge_cluster_selection.png")
        os.makedirs(os.path.dirname(cluster_plot_path), exist_ok=True)
        plt.savefig(cluster_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ 知识特征聚类选择图保存至：{cluster_plot_path}")

        # 选择轮廓系数最大的K
        max_sil_score = max(silhouette_scores)
        optimal_k = cluster_nums[silhouette_scores.index(max_sil_score)]
        print(f"✅ 最优分组数量：K={optimal_k}（轮廓系数：{max_sil_score:.3f}）")
        return optimal_k

    def _cluster_students(self):
        """基于5维知识状态特征进行学生聚类分组"""
        if self.global_log is None:
            raise ValueError("请先调用convert_to_event_log生成全局日志")

        # 1. 提取5维知识状态特征
        print("\n📊 提取5维知识状态特征用于学生分组...")
        knowledge_features = [self._extract_knowledge_features(t) for t in self.global_log]
        knowledge_features = np.array(knowledge_features, dtype=np.float32)

        # 校验特征数组维度
        if len(knowledge_features) == 0:
            raise RuntimeError("知识特征提取失败：无有效特征数据")
        if len(knowledge_features.shape) != 2 or knowledge_features.shape[1] != 5:
            raise RuntimeError(f"知识特征维度错误：期望(n,5)，实际{knowledge_features.shape}")

        print(f"✅ 知识状态特征提取完成：{knowledge_features.shape[0]}个学生，{knowledge_features.shape[1]}维特征")

        # 2. 标准化5维知识特征
        scaled_knowledge_feat = self.cluster_scaler.fit_transform(knowledge_features)
        # 3. 自动选择最优K并聚类
        optimal_k = self._select_optimal_cluster_num(scaled_knowledge_feat)
        self.cluster_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        self.student_cluster_labels = self.cluster_model.fit_predict(scaled_knowledge_feat)

        # 4. 生成各组的事件日志并统计知识特征
        cluster_counts = Counter(self.student_cluster_labels)
        print(f"\n📈 学生分组结果（基于知识状态）：共{optimal_k}个组")
        for group_id in sorted(cluster_counts.keys()):
            student_count = cluster_counts[group_id]
            percentage = student_count / len(self.global_log) * 100
            print(f"   组{group_id}：{student_count}个学生（占比{percentage:.1f}%）")

            # 收集该组所有学生的轨迹
            group_log = EventLog()
            group_knowledge_feats = []
            for trace_idx, trace in enumerate(self.global_log):
                if self.student_cluster_labels[trace_idx] == group_id:
                    group_log.append(trace)
                    group_knowledge_feats.append(knowledge_features[trace_idx])
            self.group_logs[group_id] = group_log

            # 统计各组知识特征均值
            group_knowledge_mean = np.mean(group_knowledge_feats, axis=0)
            self.group_knowledge_stats[group_id] = {
                "overall_success": round(group_knowledge_mean[0], 3),
                "score_slope": round(group_knowledge_mean[1], 3),
                "first_attempt_success": round(group_knowledge_mean[2], 3),
                "hard_attempts_val": round(group_knowledge_mean[3], 3),
                "high_score_rate": round(group_knowledge_mean[4], 3)
            }

        # 打印各组知识特征对比
        print("\n📊 各组知识状态特征对比：")
        print(f"{'组ID':<5} {'整体成功率':<12} {'得分斜率':<10} {'首次成功率':<12} {'难题坚持度':<12} {'高分率':<10}")
        print("-" * 65)
        for group_id in sorted(self.group_knowledge_stats.keys()):
            stats = self.group_knowledge_stats[group_id]
            print(f"{group_id:<5} {stats['overall_success']:<12} {stats['score_slope']:<10} "
                  f"{stats['first_attempt_success']:<12} {stats['hard_attempts_val']:<12} {stats['high_score_rate']:<10}")

        # 生成分组知识特征雷达图
        self._plot_group_knowledge_radar()

        print(f"\n✅ 分组日志生成完成：{len(self.group_logs)}个组日志")

    def _plot_group_knowledge_radar(self):
        """绘制各组知识状态特征雷达图"""
        if not self.group_knowledge_stats:
            return

        # 特征名称与角度
        feature_names = ["整体成功率", "得分斜率", "首次成功率", "难题坚持度", "高分率"]
        num_features = len(feature_names)
        angles = np.linspace(0, 2 * np.pi, num_features, endpoint=False).tolist()
        angles += angles[:1]  # 闭合雷达图

        # 归一化数据（得分斜率可能为负，单独处理）
        all_stats = []
        slope_data = []
        for group_id in sorted(self.group_knowledge_stats.keys()):
            stats = self.group_knowledge_stats[group_id]
            data = [
                stats["overall_success"],
                stats["score_slope"],
                stats["first_attempt_success"],
                stats["hard_attempts_val"],
                stats["high_score_rate"]
            ]
            all_stats.append(data)
            slope_data.append(stats["score_slope"])

        # 得分斜率归一化到[0,1]
        min_slope = min(slope_data)
        max_slope = max(slope_data)
        if max_slope != min_slope:
            normalized_stats = []
            for data in all_stats:
                normalized = data.copy()
                normalized[1] = (normalized[1] - min_slope) / (max_slope - min_slope)
                normalized_stats.append(normalized + normalized[:1])
        else:
            normalized_stats = [data + data[:1] for data in all_stats]

        # 绘制雷达图
        plt.figure(figsize=(8, 8))
        ax = plt.subplot(111, polar=True)
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, (group_id, normalized_data) in enumerate(
                zip(sorted(self.group_knowledge_stats.keys()), normalized_stats)):
            ax.plot(angles, normalized_data, 'o-', linewidth=2, label=f'组{group_id}', color=colors[i % len(colors)])
            ax.fill(angles, normalized_data, alpha=0.1, color=colors[i % len(colors)])

        # 设置标签与图例
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feature_names)
        ax.set_ylim(0, 1)
        ax.set_title("各组知识状态特征雷达图", size=15, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
        ax.grid(True)

        # 保存图片
        radar_path = os.path.join(self.base_model_save_dir, "group_knowledge_radar.png")
        plt.savefig(radar_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ 各组知识特征雷达图保存至：{radar_path}")

    def _wtg_miner(self, log):
        """WTG-Miner算法：挖掘加权转移图（PBTG底层结构）"""
        if log is None or len(log) == 0:
            raise ValueError("事件日志为空，无法挖掘WTG图（PBTG底层结构）")

        num_students = len(log)  # 组内学生总数

        # 步骤1：统计活动参与度
        activity_participation = defaultdict(set)
        all_transitions = []
        all_activities = []
        for trace in log:
            student_id = trace.attributes["student_idx"]
            activities = [event["concept:name"] for event in trace]
            all_activities.extend(activities)

            # 记录学生参与的活动
            for act in set(activities):
                activity_participation[act].add(student_id)

            # 统计转移路径（修改：生成任意长度大于等于2的路径，限制最大长度为5）
            if len(activities) >= 2:
                max_path_length = min(4, len(activities))
                for path_length in range(2, max_path_length + 1):
                    for i in range(len(activities) - path_length + 1):
                        path = tuple(activities[i:i + path_length])
                        all_transitions.append(path)

        # 步骤2：活动节点筛选
        valid_activities = set()
        for act, student_ids in activity_participation.items():
            participation_rate = len(student_ids) / num_students
            if participation_rate >= self.wtg_activity_min_participation:
                valid_activities.add(act)
        print(
            f"🔍 活动节点筛选：原始活动数={len(activity_participation)}，保留有效活动数={len(valid_activities)}（参与度≥{self.wtg_activity_min_participation}）")

        # 容错：无有效活动时，降低阈值至0.05
        if not valid_activities:
            print(f"⚠️  无活动参与度≥{self.wtg_activity_min_participation}，尝试降低阈值至0.05")
            for act, student_ids in activity_participation.items():
                participation_rate = len(student_ids) / num_students
                if participation_rate >= 0.05:
                    valid_activities.add(act)
            if not valid_activities:
                raise RuntimeError(f"WTG-Miner（PBTG）：即使阈值=0.05也无有效活动，日志可能过于稀疏")

        # 步骤3：过滤转移路径
        filtered_transitions = []
        for path in all_transitions:
            # 检查路径中的所有活动是否都是有效活动
            if all(act in valid_activities for act in path):
                filtered_transitions.append(path)
        print(
            f"🔍 路径过滤：原始路径数={len(all_transitions)}，保留有效路径数={len(filtered_transitions)}（所有活动均为有效活动）"
        )

        # 步骤4：按最小支持度过滤路径
        trans_count = Counter(filtered_transitions)
        total_trans = len(filtered_transitions)
        filtered_trans = {t: cnt for t, cnt in trans_count.items() if cnt >= self.wtg_min_support}

        # 容错：无足够支持度路径时，逐步降低阈值至1
        if not filtered_trans:
            print(f"⚠️  WTG-Miner（PBTG）：无路径支持度≥{self.wtg_min_support}，尝试降低阈值至1")
            filtered_trans = {t: cnt for t, cnt in trans_count.items() if cnt >= 1}
            if not filtered_trans:
                raise RuntimeError(f"WTG-Miner（PBTG）：即使阈值=1也无有效路径，日志可能过于稀疏")

        # 步骤5：计算路径频率和置信度
        edge_info = {}
        for path, cnt in filtered_trans.items():
            freq = cnt / total_trans if total_trans > 0 else 0.0
            # 对于变长路径，计算反向路径的频率
            reverse_path = tuple(reversed(path))
            reverse_cnt = trans_count.get(reverse_path, 0)
            reverse_freq = reverse_cnt / total_trans if total_trans > 0 else 0.0
            confidence = 1.0 if reverse_freq == 0 else freq / (freq + reverse_freq)

            if confidence >= self.wtg_min_confidence:
                edge_info[path] = {
                    "frequency": round(freq, 4),
                    "count": cnt,
                    "confidence": round(confidence, 4)
                }

        # 二次容错：无高置信度路径时，降低置信度阈值至0.1
        if not edge_info:
            print(f"⚠️  WTG-Miner（PBTG）：无路径置信度≥{self.wtg_min_confidence}，尝试降低至0.1")
            for path, cnt in filtered_trans.items():
                freq = cnt / total_trans if total_trans > 0 else 0.0
                reverse_path = tuple(reversed(path))
                reverse_cnt = trans_count.get(reverse_path, 0)
                reverse_freq = reverse_cnt / total_trans if total_trans > 0 else 0.0
                confidence = 1.0 if reverse_freq == 0 else freq / (freq + reverse_freq)

                if confidence >= 0.1:
                    edge_info[path] = {
                        "frequency": round(freq, 4),
                        "count": cnt,
                        "confidence": round(confidence, 4)
                    }
            if not edge_info:
                raise RuntimeError(f"WTG-Miner（PBTG）：即使置信度=0.1也无有效路径")

        # 整理WTG图结构
        wtg = {
            "nodes": list(valid_activities),
            "edges": edge_info
        }
        print(f"🔍 WTG-Miner（PBTG）完成：{len(wtg['nodes'])}个有效节点，{len(wtg['edges'])}条有效边")
        return wtg

    def _build_graph_from_wtg(self, wtg):
        """从WTG构建networkx图用于node2vec训练"""
        G = nx.DiGraph()

        # 添加节点
        for node in wtg["nodes"]:
            G.add_node(node)

        # 添加带权重的边
        for path, info in wtg["edges"].items():
            if len(path) >= 2:
                # 对于变长路径，添加相邻节点的边（保留权重）
                for i in range(len(path) - 1):
                    u = path[i]
                    v = path[i + 1]
                    # 累加权重（频率）
                    if G.has_edge(u, v):
                        G[u][v]['weight'] += info['frequency']
                    else:
                        G.add_edge(u, v, weight=info['frequency'])

        # 转换为无向图（node2vec通常处理无向图）
        G_undir = G.to_undirected()
        return G_undir

    def _train_node2vec_for_group(self, group_id):
        """为指定组训练node2vec模型，生成节点嵌入"""
        if group_id not in self.group_wtg_models:
            raise RuntimeError(f"组{group_id}的WTG模型不存在")

        wtg = self.group_wtg_models[group_id]
        # 构建图
        G = self._build_graph_from_wtg(wtg)

        # 训练node2vec
        print(f"\n🔄 为组{group_id}训练Node2Vec模型...")
        node2vec = Node2Vec(
            G,
            dimensions=self.node2vec_dim,
            walk_length=self.node2vec_walk_length,
            num_walks=self.node2vec_num_walks,
            workers=self.node2vec_workers,
            weight_key='weight'  # 使用边权重
        )
        model = node2vec.fit(window=10, min_count=1, batch_words=4)

        # 提取节点嵌入
        node_embeddings = {}
        for node in wtg["nodes"]:
            try:
                node_embeddings[node] = model.wv[node]
            except KeyError:
                # 处理孤立节点（随机初始化）
                node_embeddings[node] = np.random.randn(self.node2vec_dim) * 0.01

        self.group_node_embeddings[group_id] = node_embeddings
        print(f"✅ 组{group_id} Node2Vec训练完成：{len(node_embeddings)}个节点，{self.node2vec_dim}维嵌入")
        return node_embeddings

    def _compute_subgraph_centroids(self, group_id):
        """
        计算有效/难题子图的中心向量
        优化方向1：加权子图中心
        μ+ = (1/Σw(p)) * Σ_{p∈P_valid} w(p) * (1/|p| * Σ_{v∈p} z(v))
        这样高频路径贡献更大，真正体现"群体结构主流"
        """
        if group_id not in self.group_patterns:
            raise RuntimeError(f"组{group_id}的模式未提取")
        if group_id not in self.group_node_embeddings:
            raise RuntimeError(f"组{group_id}的节点嵌入未生成")

        group_pattern = self.group_patterns[group_id]
        node_embeddings = self.group_node_embeddings[group_id]
        group_freq_dist = group_pattern["group_freq_dist"]

        # 计算有效子图中心向量 μ+（加权）
        mu_valid = np.zeros(self.node2vec_dim)
        valid_paths = group_pattern["P_valid"]
        if valid_paths:
            total_weight = 0.0
            for path in valid_paths:
                w_p = group_freq_dist.get(path, 0.0)
                if w_p > 0 and len(path) > 0:
                    path_embedding = np.zeros(self.node2vec_dim)
                    for node in path:
                        if node in node_embeddings:
                            path_embedding += node_embeddings[node]
                    path_embedding = path_embedding / len(path)
                    mu_valid += w_p * path_embedding
                    total_weight += w_p
            if total_weight > 0:
                mu_valid = mu_valid / total_weight

        # 计算难题子图中心向量 μ-（加权）
        mu_hard = np.zeros(self.node2vec_dim)
        hard_paths = group_pattern["P_hard"]
        if hard_paths:
            total_weight = 0.0
            for path in hard_paths:
                w_p = group_freq_dist.get(path, 0.0)
                if w_p > 0 and len(path) > 0:
                    path_embedding = np.zeros(self.node2vec_dim)
                    for node in path:
                        if node in node_embeddings:
                            path_embedding += node_embeddings[node]
                    path_embedding = path_embedding / len(path)
                    mu_hard += w_p * path_embedding
                    total_weight += w_p
            if total_weight > 0:
                mu_hard = mu_hard / total_weight

        self.group_subgraph_centroids[group_id] = {
            'valid': mu_valid,
            'hard': mu_hard
        }
        print(f"✅ 组{group_id}子图中心向量计算完成（加权）：有效子图={mu_valid.shape}，难题子图={mu_hard.shape}")
        return {'valid': mu_valid, 'hard': mu_hard}

    def _get_student_sequence_embedding(self, activities, group_id):
        """
        将学生轨迹序列映射到图嵌入空间
        优化：考虑路径结构，不仅仅是节点频次
        φ(σ) = Σ_{p∈P_student} w(p) * (1/|p| * Σ_{v∈p} z(v))
        """
        node_embeddings = self.group_node_embeddings[group_id]

        # 生成学生轨迹中的所有路径（长度>=2，<=2，即只考虑A->B的二跳路径）
        student_paths = []
        max_path_length = min(4, len(activities))
        for path_length in range(2, max_path_length + 1):
            for i in range(len(activities) - path_length + 1):
                path = tuple(activities[i:i + path_length])
                student_paths.append(path)

        # 统计路径频次
        path_counts = Counter(student_paths)
        total_path_count = sum(path_counts.values())

        # 计算加权路径嵌入
        seq_embedding = np.zeros(self.node2vec_dim)
        if total_path_count > 0:
            for path, count in path_counts.items():
                w_p = count / total_path_count
                if len(path) > 0:
                    path_embedding = np.zeros(self.node2vec_dim)
                    for node in path:
                        if node in node_embeddings:
                            path_embedding += node_embeddings[node]
                    path_embedding = path_embedding / len(path)
                    seq_embedding += w_p * path_embedding

        return seq_embedding

    def _cosine_similarity(self, vec1, vec2):
        """计算余弦相似度（处理零向量）"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return np.dot(vec1, vec2) / (norm1 * norm2)

    def visualize_wtg_model(self, wtg, group_id):
        """可视化WTG图"""
        wtg_dir = os.path.join(self.base_model_save_dir, f"group_{group_id}/wtg/")
        os.makedirs(wtg_dir, exist_ok=True)
        dot_path = os.path.join(wtg_dir, f"group_{group_id}_wtg.dot")

        try:
            # 生成DOT文件内容
            dot_lines = [
                "digraph WTG {",
                "    rankdir=LR;  # 从左到右布局",
                "    layout=dot;",
                "    nodesep=0.8;  # 节点间距",
                "    ranksep=1.2;  # 层级间距",
                "    fontname='Microsoft YaHei';  # 支持中文",
                "    fontsize=10;  # 全局字体大小",
                "    node [shape=ellipse, style=filled, fillcolor=lightblue, color=black, ",
                "          fontname='Microsoft YaHei', fontsize=11, width=1.5, height=0.8];",
                "    edge [fontname='Microsoft YaHei', fontsize=9, penwidth=1.2, arrowsize=0.8];"
            ]
            # 添加节点
            for node in wtg["nodes"]:
                node_label = node.replace("_", "\\n") if len(node) > 10 else node
                dot_lines.append(f'    "{node}" [label="{node_label}"];')
            # 添加边
            for path, info in wtg["edges"].items():
                if len(path) >= 2:
                    act1, act2 = path[0], path[-1]  # 取路径首尾节点
                    label = f'频率: {info["frequency"]}\\n置信度: {info["confidence"]}'
                    dot_lines.append(f'    "{act1}" -> "{act2}" [label="{label}"];')
            dot_lines.append("}")

            # 保存DOT文件
            with open(dot_path, "w", encoding="utf-8") as f:
                f.write("\n".join(dot_lines))
            print(f"✅ 组{group_id} WTG DOT保存至：{os.path.abspath(dot_path)}")

            # 额外生成PNG文件
            png_path = os.path.join(wtg_dir, f"group_{group_id}_wtg.png")
            import subprocess
            try:
                subprocess.run(
                    [self.dot_path, "-Tpng", "-Gdpi=300", "-o", png_path, dot_path],
                    check=True, capture_output=True, text=True
                )
                print(f"✅ 组{group_id} WTG PNG保存至：{os.path.abspath(png_path)}")
            except subprocess.CalledProcessError as e:
                print(f"⚠️  生成WTG PNG失败：{e.stderr}")

        except Exception as e:
            print(f"\n❌ 组{group_id} WTG可视化失败：{str(e)}\n")

        return dot_path

    def discover_process_model(self, log):
        """挖掘Petri网过程模型"""
        if log is None or len(log) == 0:
            raise ValueError("事件日志为空，无法挖掘Petri网")

        if self.use_heuristics:
            print(f"🔍 用启发式挖掘器为组生成Petri网")
            return heuristics_miner.apply(log)
        else:
            print(f"🔍 用Alpha算法为组生成Petri网")
            return alpha_miner.apply(log)

    def visualize_process_model(self, net, initial_marking, final_marking, group_id):
        """可视化Petri网"""
        petri_dir = os.path.join(self.base_model_save_dir, f"group_{group_id}/petri/")
        os.makedirs(petri_dir, exist_ok=True)
        dot_path = os.path.join(petri_dir, f"group_{group_id}_petri.dot")

        try:
            # 优化Petri网可视化参数
            vis_parameters = {
                pn_visualizer.Variants.WO_DECORATION.value.Parameters.FORMAT: "dot",
                pn_visualizer.Variants.WO_DECORATION.value.Parameters.FONT_SIZE: 11,
                pn_visualizer.Variants.WO_DECORATION.value.Parameters.NODE_SIZE: 800,
                pn_visualizer.Variants.WO_DECORATION.value.Parameters.EDGE_THICKNESS: 2,
                pn_visualizer.Variants.WO_DECORATION.value.Parameters.RANKDIR: "LR",
                pn_visualizer.Variants.WO_DECORATION.value.Parameters.FONT_NAME: "Microsoft YaHei"
            }

            gviz = pn_visualizer.apply(
                net, initial_marking, final_marking,
                parameters=vis_parameters
            )

            # 保存优化后的DOT文件
            optimized_dot_source = gviz.source
            optimized_dot_source = optimized_dot_source.replace(
                "digraph {",
                "digraph {\n"
                "    nodesep=0.8;\n"
                "    ranksep=1.2;\n"
                "    fontsize=10;\n"
                "    node [fontsize=11, width=1.2, height=0.6];\n"
                "    edge [fontsize=9, penwidth=1.2];\n"
            )

            with open(dot_path, "w", encoding="utf-8") as f:
                f.write(optimized_dot_source)
            print(f"✅ 组{group_id} Petri DOT保存至：{os.path.abspath(dot_path)}")

            # 额外生成高分辨率PNG文件
            png_path = os.path.join(petri_dir, f"group_{group_id}_petri.png")
            import subprocess
            try:
                subprocess.run(
                    [self.dot_path, "-Tpng", "-Gdpi=300", "-o", png_path, dot_path],
                    check=True, capture_output=True, text=True
                )
                print(f"✅ 组{group_id} Petri PNG保存至：{os.path.abspath(png_path)}")
            except subprocess.CalledProcessError as e:
                print(f"⚠️  生成Petri PNG失败：{e.stderr}")

        except Exception as e:
            print(f"\n❌ 组{group_id} Petri可视化失败：{str(e)}\n")

        return dot_path

    def _calculate_path_success_rate(self, path, prob_success_rate):
        """
        定义3：计算路径成功率 Succ(p) = 1/k * ΣSR(vi)
        :param path: 路径，如('problem_1', 'problem_2')
        :param prob_success_rate: 题目成功率字典 {题目: 群体平均成功率}
        :return: 路径成功率
        """
        k = len(path)  # 路径长度（节点数）
        if k == 0:
            return 0.0
        total_sr = sum(prob_success_rate.get(node, 0.0) for node in path)
        return total_sr / k

    def _calculate_path_frequency_dist(self, path_counts, all_paths):
        """
        计算路径频率分布 w_u(p) = count_u(p) / Σcount_u(p')
        :param path_counts: 路径计数字典 {路径: 计数}
        :param all_paths: 所有路径集合（PBTG）
        :return: 频率分布字典
        """
        total_count = sum(path_counts.values())
        if total_count == 0:
            return {path: 0.0 for path in all_paths}
        freq_dist = {path: 0.0 for path in all_paths}
        for path, count in path_counts.items():
            if path in freq_dist:
                freq_dist[path] = count / total_count
        return freq_dist

    def _calculate_jsd_similarity(self, vec1, vec2):
        """
        计算JSD（Jensen-Shannon Divergence）相似度
        1. 归一化为概率分布
        2. 计算JSD
        3. 转换为相似度形式：Sim = 1 - JSD
        """
        vec1 = np.array(vec1, dtype=np.float64)
        vec2 = np.array(vec2, dtype=np.float64)

        # 处理全零向量
        if np.sum(vec1) == 0 or np.sum(vec2) == 0:
            return 0.0

        # 步骤1：归一化为概率分布
        p_u = vec1 / np.sum(vec1)
        p_g = vec2 / np.sum(vec2)

        # 步骤2：计算M = 1/2 * (p_u + p_g)
        M = 0.5 * (p_u + p_g)

        # 避免log(0)导致的数值问题
        epsilon = 1e-10
        M = np.clip(M, epsilon, 1.0)
        p_u = np.clip(p_u, epsilon, 1.0)
        p_g = np.clip(p_g, epsilon, 1.0)

        # 步骤3：计算KL散度
        # KL(p_u || M) = Σ p_u * log(p_u / M)
        kl_u_m = np.sum(p_u * np.log(p_u / M))
        # KL(p_g || M) = Σ p_g * log(p_g / M)
        kl_g_m = np.sum(p_g * np.log(p_g / M))

        # 步骤4：计算JSD
        jsd = 0.5 * kl_u_m + 0.5 * kl_g_m

        # 步骤5：转换为相似度形式
        sim = 1.0 - jsd

        # 确保结果在[0, 1]范围内
        return np.clip(sim, 0.0, 1.0)

    def precompute_group_patterns(self, group_id):
        """
        核心修改：按定义3-7重新实现路径划分和相似度计算
        1. 计算所有路径的成功率 Succ(p)
        2. 用四分位数划分有效/难题路径
        3. 基于路径频率分布计算相似度
        4. 难题路径矩阵基于edges（PBTG）构建
        """
        if group_id not in self.group_logs:
            raise ValueError(f"组{group_id}不存在，可选组：{sorted(self.group_logs.keys())}")
        if group_id not in self.group_wtg_models:
            raise RuntimeError(f"组{group_id} WTG图未挖掘，请先调用discover_all_group_models")

        wtg = self.group_wtg_models[group_id]
        edges = wtg["edges"]  # PBTG全集
        nodes = wtg["nodes"]
        group_log = self.group_logs[group_id]

        # 步骤1：计算组内各题目的群体平均成功率 SR(vi)
        prob_success_rate = {}
        for prob in nodes:
            total_attempts = 0
            success_attempts = 0
            for trace in group_log:
                for event in trace:
                    if event["concept:name"] == prob:
                        total_attempts += 1
                        if event["is_ac"] == 1:
                            success_attempts += 1
            prob_success_rate[prob] = success_attempts / total_attempts if total_attempts > 0 else 0.0

        # 步骤2：计算所有PBTG路径的成功率 Succ(p)
        path_success_rates = {}
        all_paths = list(edges.keys())  # PBTG全集路径
        for path in all_paths:
            path_success_rates[path] = self._calculate_path_success_rate(path, prob_success_rate)

        # 步骤3：计算四分位数，自适应划分有效/难题路径
        all_succ_values = list(path_success_rates.values())
        Q25 = stats.scoreatpercentile(all_succ_values, 25)  # 下四分位数（难题路径阈值）
        Q75 = stats.scoreatpercentile(all_succ_values, 75)  # 上四分位数（有效路径阈值）

        # 步骤4：计算群体路径频率分布（定义5）
        # 群体路径计数：edges中的count字段
        group_path_counts = {path: edges[path]["count"] for path in all_paths}
        group_freq_dist = self._calculate_path_frequency_dist(group_path_counts, all_paths)

        # 步骤4.5：考虑路径频率的有效/难题路径划分
        # 加权成功率：Succ_weighted(p) = Succ(p) * log(1 + freq(p))
        # 这样高频路径的"有效"或"难题"属性会被强化，真正反映"群体结构主流"
        max_freq = max(group_freq_dist.values()) if group_freq_dist else 1.0
        weighted_path_scores = {}
        for path, succ in path_success_rates.items():
            freq = group_freq_dist.get(path, 0.0)
            # 频率归一化 + 对数平滑
            freq_weight = np.log(1 + freq) / np.log(1 + max_freq) if max_freq > 0 else 0
            # 加权评分：频率高的路径其成功率/难题属性更重要
            weighted_path_scores[path] = succ * (1 + freq_weight)

        # 基于加权评分重新计算四分位数
        all_weighted_scores = list(weighted_path_scores.values())
        Q25_weighted = stats.scoreatpercentile(all_weighted_scores, 25)
        Q75_weighted = stats.scoreatpercentile(all_weighted_scores, 75)

        # 定义4：有效路径集合 P_valid = {p | Succ_weighted(p) ≥ Q75_weighted}
        P_valid = [path for path, score in weighted_path_scores.items() if score >= Q75_weighted]
        # 定义6：难题路径集合 P_hard = {p | Succ_weighted(p) ≤ Q25_weighted}
        P_hard = [path for path, score in weighted_path_scores.items() if score <= Q25_weighted]

        print(f"🔍 组{group_id} 路径划分（考虑频率加权的自适应四分位数）：")
        print(f"   Q0.25={Q25_weighted:.3f}, Q0.75={Q75_weighted:.3f}")
        print(f"   有效路径数={len(P_valid)}, 难题路径数={len(P_hard)}, PBTG总路径数={len(all_paths)}")

        # 步骤5：构建有效路径频率（基于P_valid）
        valid_path_frequency = {path: group_freq_dist[path] for path in P_valid}

        # 步骤6：构建难题路径矩阵（核心修正：基于PBTG的edges，而非valid_path_frequency）
        hard_path_matrix = np.zeros((len(nodes), len(nodes)))
        activity_to_idx = {act: idx for idx, act in enumerate(nodes)}
        for path in P_hard:
            if path in edges:
                # 对于变长路径，我们只考虑路径的起始和结束节点
                # 这样可以保持与原始二维矩阵结构的兼容性
                if len(path) >= 2:
                    act1 = path[0]  # 路径的第一个节点
                    act2 = path[-1]  # 路径的最后一个节点
                    if act1 in activity_to_idx and act2 in activity_to_idx:
                        idx1 = activity_to_idx[act1]
                        idx2 = activity_to_idx[act2]
                        # 累加频率值，因为可能有多个路径对应同一个起始-结束节点对
                        hard_path_matrix[idx1, idx2] += group_freq_dist[path]

        # 步骤7：保存组模式 TEST MARKER
        self.group_patterns[group_id] = {
            # 基础信息
            "prob_success_rate": prob_success_rate,
            "path_success_rates": path_success_rates,
            "Q25": Q25,
            "Q75": Q75,
            # 路径集合
            "P_valid": P_valid,
            "P_hard": P_hard,
            "all_paths": all_paths,
            # 频率分布
            "valid_path_frequency": valid_path_frequency,
            "group_freq_dist": group_freq_dist,
            # 矩阵（核心修正：难题矩阵基于PBTG）
            "activity_to_idx": activity_to_idx,
            "hard_transition_matrix": hard_path_matrix,
            "hard_problems": [node for node in nodes if prob_success_rate[node] <= Q25],
            "all_activities": nodes
        }
        print(f"✅ 组{group_id}模式提取完成（自适应四分位数划分）")

    def precompute_all_group_patterns(self):
        """批量提取所有组的模式"""
        print("\n🔧 从WTG图提取所有组知识相关模式（自适应四分位数）...")
        missing_wtg_groups = [gid for gid in self.group_logs.keys() if gid not in self.group_wtg_models]
        if missing_wtg_groups:
            raise RuntimeError(f"以下组的WTG图未挖掘：{missing_wtg_groups}")

        for group_id in sorted(self.group_logs.keys()):
            self.precompute_group_patterns(group_id)

        # 为所有组训练node2vec并计算子图中心向量
        print("\n🔄 为所有组训练Node2Vec并计算子图中心向量...")
        for group_id in sorted(self.group_logs.keys()):
            self._train_node2vec_for_group(group_id)
            self._compute_subgraph_centroids(group_id)

        print("✅ 所有组模式提取完成（自适应路径划分 + 图嵌入）")

    def discover_all_group_models(self):
        """为所有组挖掘过程模型"""
        print("\n=== 开始为所有组挖掘过程模型（基于PBTG）===")
        if not self.group_logs:
            raise RuntimeError("未找到分组日志，请先调用_cluster_students")

        for group_id in sorted(self.group_logs.keys()):
            group_log = self.group_logs[group_id]
            print(f"\n--- 处理组{group_id}（{len(group_log)}个学生轨迹）---")

            # 1. 挖掘并可视化Petri网
            if self.enable_visualization:
                try:
                    net, initial_marking, final_marking = self.discover_process_model(group_log)
                    self.group_process_models[group_id] = (net, initial_marking, final_marking)
                    self.visualize_process_model(net, initial_marking, final_marking, group_id)
                except Exception as e:
                    print(f"⚠️  组{group_id} Petri网挖掘失败：{str(e)}")

            # 2. 挖掘并可视化WTG图
            if self.enable_wtg_visualization:
                try:
                    wtg = self._wtg_miner(group_log)
                    self.group_wtg_models[group_id] = wtg
                    self.visualize_wtg_model(wtg, group_id)
                except Exception as e:
                    print(f"⚠️  组{group_id} WTG图挖掘失败：{str(e)}")

        print("=== 所有组模型挖掘完成 ===")

    def extract_trace_features(self, trace, student_idx=None):
        """核心修改：基于图嵌入的余弦相似度计算有效/难题路径相似度"""
        # 步骤1：确定学生所属组
        if student_idx is not None:
            if student_idx < 0 or student_idx >= len(self.student_cluster_labels):
                raise ValueError(f"学生索引{student_idx}无效")
            group_id = self.student_cluster_labels[student_idx]
        else:
            # 推理阶段：用5维知识特征预测组标签
            knowledge_feat = self._extract_knowledge_features(trace).reshape(1, -1)
            scaled_feat = self.cluster_scaler.transform(knowledge_feat)
            group_id = self.cluster_model.predict(scaled_feat)[0]

        # 步骤2：获取组模式和图嵌入相关数据
        if group_id not in self.group_patterns:
            raise RuntimeError(f"组{group_id}模式未提取，请先调用precompute_all_group_patterns")
        if group_id not in self.group_subgraph_centroids:
            raise RuntimeError(f"组{group_id}子图中心向量未计算")

        group_pattern = self.group_patterns[group_id]
        subgraph_centroids = self.group_subgraph_centroids[group_id]

        # 提取组模式关键参数
        activity_to_idx = group_pattern["activity_to_idx"]
        hard_transition_matrix = group_pattern["hard_transition_matrix"]

        # 步骤3：初始化特征计算变量
        trace_length = len(trace)
        activities = [event["concept:name"] for event in trace] if trace_length > 0 else []
        rates = [event["rate"] for event in trace] if trace_length > 0 else []
        is_ac_list = [event["is_ac"] for event in trace] if trace_length > 0 else []

        # 3.1 个体知识核心特征（4维）
        # 1. 整体成功率
        overall_success = sum(is_ac_list) / trace_length if trace_length > 0 else 0.0
        # 2. 得分变化斜率
        score_slope = np.polyfit(np.arange(len(rates)), rates, 1)[0] if len(rates) >= 2 else 0.0
        # 3. 首次尝试成功率
        first_attempts = {e["concept:name"]: e["is_ac"] for e in trace} if trace_length > 0 else {}
        first_attempt_success = sum(first_attempts.values()) / len(first_attempts) if first_attempts else 0.0
        # 4. 高分率
        high_score_rate = sum(
            1 for r in rates if r >= self.high_score_threshold) / trace_length if trace_length > 0 else 0.0

        # 3.2 个体行为特征（1维）
        # 5. 难题坚持度（基于自适应划分的难题）
        hard_attempts = 0
        prob_attempts = Counter(activities)
        if prob_attempts and trace_length > 0:
            prob_success = {}
            for p in prob_attempts:
                prob_success[p] = sum(e["is_ac"] for e in trace if e["concept:name"] == p)
            # 难题定义：题目成功率 ≤ Q25
            hard_problems = group_pattern["hard_problems"]
            hard_attempts = sum(
                cnt for p, cnt in prob_attempts.items()
                if p in hard_problems and (prob_success[p] / cnt) < group_pattern["Q25"]
            )
        hard_attempts_val = hard_attempts / trace_length if trace_length > 0 else 0.0

        # 3.3 群体交互特征（2维，基于图嵌入的余弦相似度）
        # 6. 有效路径相似度：Sim+ = cos(ϕ(σs), μ+)
        sim_valid = 0.0
        # 7. 难题路径相似度：Sim- = cos(ϕ(σs), μ-)
        sim_hard = 0.0

        if len(activities) > 0:
            # 获取学生序列的图嵌入向量
            student_seq_emb = self._get_student_sequence_embedding(activities, group_id)

            # 计算有效路径相似度（余弦相似度）
            mu_valid = subgraph_centroids['valid']
            sim_valid = self._cosine_similarity(student_seq_emb, mu_valid)

            # 计算难题路径相似度（余弦相似度）
            mu_hard = subgraph_centroids['hard']
            sim_hard = self._cosine_similarity(student_seq_emb, mu_hard)

            # 确保相似度在[0,1]范围内
            sim_valid = np.clip(sim_valid, 0.0, 1.0)
            sim_hard = np.clip(sim_hard, 0.0, 1.0)

        # 3.4 构建7维核心特征
        features = [
            overall_success,  # 1. 整体成功率
            score_slope,  # 2. 得分变化斜率
            first_attempt_success,  # 3. 首次尝试成功率
            high_score_rate,  # 4. 高分率
            hard_attempts_val,  # 5. 难题坚持度
            sim_valid,  # 6. 有效路径相似度（基于图嵌入的余弦相似度）
            sim_hard  # 7. 难题路径相似度（基于图嵌入的余弦相似度）
        ]

        return np.array(features, dtype=np.float32)

    def fit(self, student_data):
        """拟合流程"""
        print("=== 开始基于自适应路径划分的过程模型拟合（7维核心特征 + 图嵌入）===")
        # 1. 前置数据校验
        self._validate_student_data(student_data)

        # 2. 生成全局事件日志
        print("\n📥 转换学生数据为标准事件日志...")
        self.convert_to_event_log(student_data)

        # 3. 基于5维知识特征聚类学生
        self._cluster_students()

        # 4. 为所有组挖掘过程模型
        self.discover_all_group_models()

        # 5. 提取所有组的知识相关模式（自适应四分位数 + 图嵌入）
        self.precompute_all_group_patterns()

        # 6. 提取7维核心特征
        print("\n📊 提取学生7维核心特征（含图嵌入路径相似度）...")
        all_features = []
        for i, t in enumerate(self.global_log):
            try:
                feat = self.extract_trace_features(t, i)
                all_features.append(feat)
            except Exception as e:
                raise RuntimeError(f"提取学生{i}轨迹特征失败：{str(e)}")
        all_features = np.array(all_features, dtype=np.float32)
        n_samples, n_features = all_features.shape
        assert n_features == self.feature_dim, f"特征维度错误：期望{self.feature_dim}维，实际{n_features}维"
        print(f"✅ 7维核心特征提取完成：{n_samples}个样本，{n_features}维特征")

        # 7. 标准化7维特征并训练PCA
        print("🔄 训练嵌入特征标准化器...")
        scaled_features = self.embedding_scaler.fit_transform(all_features)

        # 动态适配PCA维度
        max_pca_dim = min(n_samples, self.feature_dim, self.embedding_dim)
        self.actual_embedding_dim = max(max_pca_dim, 1)
        print(f"📉 PCA维度适配：期望{self.embedding_dim}维 → 实际{self.actual_embedding_dim}维")

        # 训练PCA
        print("🔄 训练PCA降维模型...")
        self.pca = PCA(n_components=self.actual_embedding_dim, svd_solver='covariance_eigh')
        self.pca.fit(scaled_features)

        self.is_fitted = True
        print("\n🎉 基于自适应路径划分 + 图嵌入的过程模型拟合完成")
        return self

    def transform(self, student_data, return_numpy=False):
        """转换新数据为过程挖掘嵌入"""
        if not self.is_fitted:
            raise RuntimeError("特征提取器未拟合，请先调用fit()或fit_transform()")
        if self.pca is None:
            raise RuntimeError("PCA模型未初始化，拟合过程异常")

        # 1. 前置数据校验
        self._validate_student_data(student_data)

        # 2. 生成推理数据的事件日志
        print(f"\n📥 转换推理数据为事件日志...")
        infer_log = EventLog()
        for student_idx, student_seq in enumerate(student_data):
            trace = Trace()
            # 过滤空轨迹
            if not isinstance(student_seq, list) or len(student_seq) == 0:
                continue

            for item in student_seq:
                # 校验必要字段
                required_fields = ['pro_id_new', 'is_ac_arr', 'rate']
                if not all(k in item for k in required_fields):
                    continue

                pro_id_new = item['pro_id_new']
                is_ac_arr = item['is_ac_arr']
                rate_arr = item['rate']
                for attempt_idx in range(len(is_ac_arr)):
                    event = Event()
                    event["concept:name"] = f"problem_{pro_id_new}"
                    event["is_ac"] = is_ac_arr[attempt_idx]
                    event["rate"] = rate_arr[attempt_idx]
                    trace.append(event)
            infer_log.append(trace)
        print(f"✅ 推理日志生成完成：{len(infer_log)}条学生轨迹")

        # 3. 提取7维特征→标准化→PCA降维
        print("📊 提取推理集7维特征并降维...")
        all_features = []
        for t in infer_log:
            try:
                feat = self.extract_trace_features(t)
                all_features.append(feat)
            except Exception as e:
                raise RuntimeError(f"提取推理轨迹特征失败：{str(e)}")
        all_features = np.array(all_features, dtype=np.float32)
        assert all_features.shape[1] == self.feature_dim, f"推理特征维度错误：期望{self.feature_dim}维"

        scaled_features = self.embedding_scaler.transform(all_features)
        embeddings = self.pca.transform(scaled_features)

        # 4. 适配序列格式
        num_students = len(embeddings)
        embedding_tensor = np.zeros(
            (num_students, self.seq_len, self.actual_embedding_dim),
            dtype=np.float32
        )
        for i in range(num_students):
            embedding_tensor[i] = np.tile(embeddings[i], (self.seq_len, 1))

        # 返回结果
        if return_numpy:
            return embedding_tensor
        else:
            return torch.tensor(embedding_tensor, dtype=torch.float32)

    def fit_transform(self, student_data, return_numpy=False):
        """拟合并转换"""
        self.fit(student_data)
        return self.transform(student_data, return_numpy=return_numpy)

    def save(self, save_path):
        """保存拟合后的模型（新增图嵌入相关数据）"""
        if not self.is_fitted:
            raise RuntimeError("模型未拟合，无法保存")

        # 保存的数据
        save_data = {
            # 基础配置参数
            "embedding_dim": self.embedding_dim,
            "actual_embedding_dim": self.actual_embedding_dim,
            "seq_len": self.seq_len,
            "feature_dim": self.feature_dim,
            "enable_visualization": self.enable_visualization,
            "enable_wtg_visualization": self.enable_wtg_visualization,
            "base_model_save_dir": self.base_model_save_dir,
            "use_heuristics": self.use_heuristics,
            "dot_path": self.dot_path,
            "max_cluster_num": self.max_cluster_num,
            # WTG-Miner参数
            "wtg_min_support": self.wtg_min_support,
            "wtg_min_confidence": self.wtg_min_confidence,
            "wtg_activity_min_participation": self.wtg_activity_min_participation,
            # 知识状态特征配置
            "high_score_threshold": self.high_score_threshold,
            # Node2Vec参数
            "node2vec_dim": self.node2vec_dim,
            "node2vec_walk_length": self.node2vec_walk_length,
            "node2vec_num_walks": self.node2vec_num_walks,
            "node2vec_workers": self.node2vec_workers,
            # 拟合结果
            "is_fitted": self.is_fitted,
            "cluster_scaler": self.cluster_scaler,
            "embedding_scaler": self.embedding_scaler,
            "pca": self.pca,
            "cluster_model": self.cluster_model,
            "student_cluster_labels": self.student_cluster_labels,
            "group_patterns": self.group_patterns,
            "group_wtg_models": self.group_wtg_models,
            "group_knowledge_stats": self.group_knowledge_stats,
            # 图嵌入相关数据
            "group_node_embeddings": self.group_node_embeddings,
            "group_subgraph_centroids": self.group_subgraph_centroids,
            # 分组日志元信息
            "group_student_indices": {
                group_id: [trace.attributes["student_idx"] for trace in self.group_logs[group_id]]
                for group_id in self.group_logs.keys()
            }
        }

        # 确保保存目录存在
        save_dir = os.path.dirname(save_path)
        if not os.path.exists(save_dir) and save_dir != "":
            os.makedirs(save_dir, exist_ok=True)

        try:
            with open(save_path, "wb") as f:
                pickle.dump(save_data, f)
            abs_save_path = os.path.abspath(save_path)
            print(f"\n💾 模型保存至：{abs_save_path}")
            print(
                f"📋 保存信息：{len(self.group_patterns)}个组模式，{self.feature_dim}维核心特征，{self.node2vec_dim}维图嵌入")
        except Exception as e:
            raise RuntimeError(f"模型保存失败：{str(e)}")

    @classmethod
    def load(cls, load_path, student_data=None):
        """加载模型（恢复图嵌入相关数据）"""
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"模型文件不存在：{load_path}")

        try:
            with open(load_path, "rb") as f:
                load_data = pickle.load(f)
        except Exception as e:
            raise RuntimeError(f"模型加载失败：{str(e)}")

        # 跨平台 dot_path：若 pkl 里保存的路径在当前机器不存在（如 Windows 模型在 Linux 加载），改用当前系统默认
        saved_dot = load_data.get("dot_path", "/usr/bin/dot")
        if os.path.exists(saved_dot):
            dot_path = saved_dot
        else:
            dot_path = "/usr/bin/dot" if os.name != "nt" else saved_dot

        # 重建实例
        extractor = cls(
            embedding_dim=load_data["embedding_dim"],
            seq_len=load_data["seq_len"],
            enable_process_model_visualization=load_data["enable_visualization"],
            enable_wtg_visualization=load_data.get("enable_wtg_visualization", True),
            base_model_save_dir=load_data["base_model_save_dir"],
            use_heuristics_for_mining=load_data["use_heuristics"],
            dot_path=dot_path,
            max_cluster_num=load_data["max_cluster_num"],
            wtg_min_support=load_data.get("wtg_min_support", 5),
            wtg_min_confidence=load_data.get("wtg_min_confidence", 0.5),
            wtg_activity_min_participation=load_data.get("wtg_activity_min_participation", 0.1),
            high_score_threshold=load_data.get("high_score_threshold", 0.8),
            # Node2Vec参数
            node2vec_dim=load_data.get("node2vec_dim", 64),
            node2vec_walk_length=load_data.get("node2vec_walk_length", 30),
            node2vec_num_walks=load_data.get("node2vec_num_walks", 100),
            node2vec_workers=load_data.get("node2vec_workers", 4)
        )

        # 恢复拟合后的核心参数
        extractor.is_fitted = load_data["is_fitted"]
        extractor.actual_embedding_dim = load_data["actual_embedding_dim"]
        extractor.feature_dim = load_data["feature_dim"]
        extractor.cluster_scaler = load_data["cluster_scaler"]
        extractor.embedding_scaler = load_data["embedding_scaler"]
        extractor.pca = load_data["pca"]
        extractor.cluster_model = load_data["cluster_model"]
        extractor.student_cluster_labels = load_data["student_cluster_labels"]
        extractor.group_patterns = load_data["group_patterns"]
        extractor.group_wtg_models = load_data["group_wtg_models"]
        extractor.group_knowledge_stats = load_data["group_knowledge_stats"]

        # 恢复图嵌入相关数据
        extractor.group_node_embeddings = load_data.get("group_node_embeddings", {})
        extractor.group_subgraph_centroids = load_data.get("group_subgraph_centroids", {})

        # 如果提供了学生数据，恢复分组日志
        if student_data is not None:
            try:
                extractor.convert_to_event_log(student_data)
                group_student_indices = load_data["group_student_indices"]
                extractor.group_logs = {}
                for group_id, indices in group_student_indices.items():
                    group_log = EventLog()
                    for idx in indices:
                        for trace in extractor.global_log:
                            if trace.attributes["student_idx"] == idx:
                                group_log.append(trace)
                                break
                    extractor.group_logs[group_id] = group_log
                print(f"✅ 分组日志恢复完成：{len(extractor.group_logs)}个组")
            except Exception as e:
                print(f"⚠️  分组日志恢复失败：{str(e)}")

        abs_load_path = os.path.abspath(load_path)
        print(f"\n✅ 模型加载完成：{abs_load_path}")
        print(f"📋 加载信息：{len(extractor.group_patterns)}个组模式，{extractor.feature_dim}维核心特征")
        return extractor