# 文件名：aggregation_weights_calculator.py
import torch
import numpy as np


def compute_aggregation_weights_from_scores(scores_list, args, device, k_selected_clients):
    """
    根据评分智能体的评分计算客户端聚合权重。

    参数：
        scores_list: 包含评分智能体评分的列表，[scores1, scores2, scores3]，每个评分是 torch.Tensor 或 None。
        args: 命令行参数，包含评分智能体的启用状态和权重系数。

    返回：
        aggregation_weights: 聚合权重列表（torch.Tensor），形状为 [n_selected_clients]。
    """
    # 获取评分智能体的数量
    n_selected_clients = k_selected_clients if scores_list and len(scores_list) > 0 else 0
    if n_selected_clients == 0:
        return torch.ones(0).to(device)  # 返回空权重

    # 初始化评分权重系数
    alpha = getattr(args, 'performance_weight', 1.0)  # 性能智能体权重
    beta = getattr(args, 'fairness_weight', 1.0)  # 公平智能体权重
    gamma = getattr(args, 'energy_weight', 1.0)  # 能耗智能体权重

    # 初始化评分矩阵
    scores = torch.zeros(n_selected_clients, device=device)

    # 累加各智能体的评分（若智能体启用）
    if args.performance_agent == 1 and len(scores_list) > 0 and scores_list[0] is not None:
        scores1 = scores_list[0].to(device) if isinstance(scores_list[0], torch.Tensor) else torch.FloatTensor(
            scores_list[0]).to(device)
        scores += alpha * scores1

    if args.fairness_agent == 1 and len(scores_list) > 1 and scores_list[1] is not None:
        scores2 = scores_list[1].to(device) if isinstance(scores_list[1], torch.Tensor) else torch.FloatTensor(
            scores_list[1]).to(device)
        scores += beta * scores2

    if args.energy_agent == 1 and len(scores_list) > 2 and scores_list[2] is not None:
        scores3 = scores_list[2].to(device) if isinstance(scores_list[2], torch.Tensor) else torch.FloatTensor(
            scores_list[2]).to(device)
        scores += gamma * scores3

    # 归一化权重
    total_score = torch.sum(scores)
    if total_score > 0:
        aggregation_weights = scores / total_score
    else:
        # 如果总评分为 0，分配均匀权重
        aggregation_weights = torch.ones(n_selected_clients, device=args.device) / n_selected_clients

    return aggregation_weights