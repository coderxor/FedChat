import numpy as np
from scipy.stats import pearsonr
from sympy.physics.units import current
import math


def performance_reward_multi(client_acc_update, global_acc, client_deta_loss_update, client_ids, client_selection_counts, dataset_sizes, scores, aggregation_weights, last_global_acc):
    """
    性能智能体奖励函数，结合本地准确率、全局性能、评分-权重相关性和全局准确率提升。
    参数：
        client_acc_update: 客户端当前轮本地准确率列表
        global_acc: 当前全局模型测试准确率
        client_deta_loss_update: 客户端损失变化列表
        client_ids: 选中的客户端ID列表
        client_selection_counts: 客户端选择次数数组（未使用）
        dataset_sizes: 客户端数据集大小列表（未使用）
        scores: 性能智能体评分向量
        aggregation_weights: 融合智能体权重向量
        last_global_acc: 上一轮全局准确率
    返回：
        奖励列表 [n_selected_clients]
    """
    # alpha, beta, gamma, delta = 0.4, 0.3, 0.2, 0.1
    alpha, beta, gamma, delta = 1.0, 1.0, 1.0, 1.0
    rewards = []
    total_deta_loss = sum(client_deta_loss_update) if sum(client_deta_loss_update) > 0 else 1e-8

    # 检查是否为CUDA张量，如果是则转换到CPU
    if scores.is_cuda:
        scores = scores.cpu()
    if aggregation_weights.is_cuda:
        aggregation_weights = aggregation_weights.cpu()
    # 计算评分与权重的皮尔逊相关系数
    corr, _ = pearsonr(scores, aggregation_weights) if len(scores) > 1 else (0.0, 0.0)

    # 计算全局准确率提升
    delta_global_acc = max(global_acc - last_global_acc, 0.0) if last_global_acc is not None else 0.0
    # 为每个客户端计算奖励
    for acc, deta_loss in zip(client_acc_update, client_deta_loss_update):
        r = (
             # alpha * corr * acc +
             alpha * global_acc
             # beta * corr * global_acc * (deta_loss / total_deta_loss)
             # gamma * corr * delta_global_acc +
             # delta * global_acc
             )
        rewards.append(r)
    return rewards

# 计算 Gini 系数
def gini_coefficient(values):
    n = len(values)
    if n == 0:
        return 0.0
    mu = np.mean(values)
    values = np.sort(values)
    gini = sum(abs(values[i] - values[j]) for i in range(n) for j in range(n))
    gini = gini / (2 * n ** 2 * mu) if mu > 0 else 0.0
    return gini

def fairness_reward_multi(client_acc_update, scores, aggregation_weights, prev_gini):
    # 检查是否为CUDA张量，如果是则转换到CPU
    if scores.is_cuda:
        scores = scores.cpu()
    if aggregation_weights.is_cuda:
        aggregation_weights = aggregation_weights.cpu()
    # 计算评分与权重的皮尔逊相关系数
    corr, _ = pearsonr(scores, aggregation_weights) if len(scores) > 1 else (0.0, 0.0)
    mu = np.mean(client_acc_update) if sum(client_acc_update) > 0 else 1e-8
    current_gini = gini_coefficient(client_acc_update)

    # 新增：处理初始轮次（无历史Gini时）
    if prev_gini is None:
        # 初始轮次仅基于当前Gini计算奖励
        base_reward = -np.log(current_gini + 1e-8)  # 加微小值避免log(0)
        rewards = [base_reward for _ in client_acc_update]
        return rewards, current_gini  # 返回当前Gini供下一轮使用

    # 计算Gini变化率（相对变化）
    # 避免除以0，当prev_gini极小时用绝对变化
    if prev_gini < 1e-6:
        gini_change_rate = prev_gini - current_gini  # 绝对改善量
    else:
        gini_change_rate = (prev_gini - current_gini) / prev_gini  # 相对改善率

    # 设计变化系数（始终为正，且对微小变化敏感）
    # 当Gini下降（改善），系数 > 1；当Gini上升（恶化），系数 < 1
    change_coefficient = 1 + gini_change_rate

    # 确保系数为正（即使Gini大幅上升，也保留正奖励但显著降低）
    change_coefficient = max(0.1, change_coefficient)  # 最低为0.1，避免奖励过接近0
    # 基础奖励（基于当前Gini的正值）
    base_reward = -np.log(current_gini + 1e-8)

    # 最终奖励 = 基础奖励 × 变化系数
    reward = base_reward * change_coefficient

    # 广播奖励
    rewards = [reward for _ in client_acc_update]
    return rewards, current_gini

def energy_reward_new(client_acc_update, global_acc, client_deta_loss_update, client_ids, N_a, dataset_sizes, global_acc_old):
    """
    能耗智能体奖励（新 ）
    :param client_acc_update:
    :param global_acc:
    :param client_deta_loss_update:
    :param client_ids:
    :param N_a:
    :param dataset_sizes:
    :return:
    """
    rewards = []
    # 计算全局准确率提升
    # accuracy_improvement = global_acc - global_acc_old
    accuracy_improvement = global_acc
    # 计算奖励基准值
    r_base = math.exp(accuracy_improvement)
    for acc, dataset_len in zip(client_acc_update, dataset_sizes):
        r = r_base
        rewards.append(r)
    return rewards