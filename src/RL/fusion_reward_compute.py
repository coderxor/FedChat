import numpy as np
from scipy.stats import pearsonr


def fusion_reward_single_0615(
        args, last_global_acc, last_gini,
        client_acc_update, global_acc, client_deta_loss_update, client_ids, client_selection_counts, dataset_sizes,
        aggregation_weights, performance_scores, fairness_scores, energy_scores
):
    """
    融合智能体奖励函数，综合全局性能、公平性、能效和与激活评分智能体的一致性。
    参数：
        client_acc_update: 客户端当前轮本地准确率列表
        global_acc: 当前全局模型测试准确率
        client_deta_loss_update: 客户端损失变化列表（未使用）
        client_ids: 选中的客户端ID列表（未使用）
        client_selection_counts: 客户端选择次数数组（未使用）
        dataset_sizes: 客户端数据集大小列表
        aggregation_weights: 融合智能体权重向量
        performance_scores: 性能智能体评分向量
        fairness_scores: 公平智能体评分向量
        energy_scores: 能耗智能体评分向量
        performance_active: 性能智能体是否激活
        fairness_active: 公平智能体是否激活
        energy_active: 能耗智能体是否激活
        last_global_acc: 上一轮全局准确率
    返回：
        奖励列表 [n_selected_clients]，广播单一奖励
        current_gini: 当前轮 Gini 系数，用于下一轮
    """
    alpha, beta, gamma, delta = 0.4, 0.3, 0.2, 0.1  # 全局性能、一致性、公平性、能效权重
    epsilon = 1e-8  # 平滑项

    # 评分智能体子权重（初始值）：如果有该智能体，才考虑
    omega_performance = 0.5 if args.performance_agent == 1 else 0.0
    omega_fairness = 0.3 if args.fairness_agent == 1 else 0.0
    omega_energy = 0.2 if args.energy_agent == 1 else 0.0

    # 归一化子权重
    total_omega = omega_performance + omega_fairness + omega_energy
    if total_omega > 0:
        omega_performance /= total_omega
        omega_fairness /= total_omega
        omega_energy /= total_omega
    else:
        omega_performance = omega_fairness = omega_energy = 0.0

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

    current_gini = gini_coefficient(client_acc_update)

    # 计算加权能效比
    energy_term = sum(
        w * (d / (a if a > 0 else 1e-5)) for w, d, a in zip(aggregation_weights, dataset_sizes, client_acc_update))
    energy_term = 1 / (energy_term + 1e-8)

    # 计算全局准确率变化
    delta_global_acc = max(global_acc - last_global_acc, 0.0) if last_global_acc is not None else 0.0
    # （本轮准确率-上轮准确率）/上轮准确率
    # delta_global_acc = delta_global_acc / last_global_acc if last_global_acc is not None else 0.0
    delta_global_acc = delta_global_acc / last_global_acc if last_global_acc is not None and last_global_acc != 0 else 0.0

    # 计算ln(Gini系数)变化
    delta_ln_gini = max(np.log(last_gini + epsilon) - np.log(current_gini + epsilon), 0.0) if last_gini is not None else 0.0

    # delta_ln_gini = delta_ln_gini / (-np.log(last_gini)) if last_gini is not None else 0.0
    delta_ln_gini = delta_ln_gini / (-np.log(last_gini)) if last_gini is not None and last_gini !=0 else 0.0

    # 计算与激活评分智能体的相关性
    corr_performance = pearsonr(aggregation_weights, performance_scores)[0] if args.performance_agent == 1 and len(
        aggregation_weights) > 1 else 0.0
    corr_fairness = pearsonr(aggregation_weights, fairness_scores)[0] if args.fairness_agent == 1 and len(
        aggregation_weights) > 1 else 0.0
    corr_energy = pearsonr(aggregation_weights, energy_scores)[0] if args.energy_agent == 1 and len(
        aggregation_weights) > 1 else 0.0

    # 计算一致性奖励
    consistency_reward = (
                          # 性能评分一致性*全局模型准确率变化值
                          omega_performance * corr_performance * delta_global_acc +
                          # 公平评分一致性*lnGini系数变化值
                          omega_fairness * corr_fairness * delta_ln_gini +
                          # 性能评分一致性*性能指标
                          omega_energy * corr_energy)

    # 计算公平性奖励（-ln(gini) 归一化）
    fairness_reward = (-np.log(current_gini + epsilon) / -np.log(epsilon)) if current_gini >= 0 else 0.0

    # 计算总奖励
    reward = (alpha * global_acc +
              beta * consistency_reward +
              gamma * delta_ln_gini)

    # 广播奖励
    rewards = [reward for _ in client_acc_update]
    return rewards, current_gini