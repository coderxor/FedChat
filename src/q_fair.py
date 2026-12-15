import numpy as np
import math

# 计算融合智能体奖励
def compute_fusion_reward(global_acc, client_losses):
    """
    根据 DQFFL 公式 (10) 计算奖励
    Args:
        global_acc (float): 全局模型测试准确率
        client_losses (list): 本轮被选中客户端的损失值
    Returns:
        reward (float): 单一奖励值
    """
    if not client_losses:
        return 0.0

    # 计算损失方差
    loss_variance = np.var(client_losses) if len(client_losses) > 1 else 0.0
    # 计算奖励：r = a^t * e^(-var(F_k))
    reward = global_acc * np.exp(-loss_variance)
    return reward