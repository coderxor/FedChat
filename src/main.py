import os
import copy
import time
import numpy as np
from tqdm import tqdm

import torch

from options import args_parser
from models import ResNet10Cifar, ResNet50Cifar, ResNet18Cifar, CNNEmnist, ResNet10Emnist, LSTM, TextClassificationModel
from utils import get_dataset, average_weights, exp_details, average_weights_avg, weighted_aggregate_fusion
from sampling import add_noise
import gym
from collections import Counter
from experience_io import ExperienceIO

# 选择智能体
from RL.SelectionAgent.select_agent import SelectAgent
# 评分智能体
from RL.ScoreAgents.score_agent import ScoreAgent
# 融合智能体
from RL.FusionAgent.fusion_agent import FusionAgent
# 根据评分直接计算融合权重
from RL.FusionAgent.aggregation_weights_calculator import compute_aggregation_weights_from_scores
# 聚合+本地训练
from model_update import LocalUpdate, test_inference, nlpLocalUpdate, nlp_test_inference

# 评分智能体奖励计算
from RL.score_rewards_compute import performance_reward_multi, fairness_reward_multi, energy_reward_new
# 融合智能体奖励计算（q值版）
from q_fair import compute_fusion_reward

from gym import spaces

np.set_printoptions(threshold=np.inf)

# 保存文件
from result_saver import ResultSaver

from sklearn.model_selection import train_test_split

def split_local_train_test(user_groups, test_size=0.25, seed=42):
    """
    将每个客户端的训练样本索引划分为本地训练集和本地测试集
    - user_groups: dict，{client_id: 样本索引集合}
    - test_size: 本地测试集比例
    - seed: 随机种子
    返回:
    - local_train_groups: {client_id: 本地训练索引集合}
    - local_test_groups:  {client_id: 本地测试索引集合}
    """
    local_train_groups = {}
    local_test_groups = {}
    for client_id, indices in user_groups.items():
        indices = list(indices)
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=seed
        )
        local_train_groups[client_id] = set(train_idx)
        local_test_groups[client_id] = set(test_idx)
    return local_train_groups, local_test_groups


# 联邦学习强化学习环境类
class fed_env(gym.Env):
    # 元数据：定义渲染模式和帧率
    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second': 50
    }

    # 初始化环境
    # 参数：clean_client_id（低噪声客户端 ID 列表）
    # 参数：num_users(所有客户端ID列表)
    def __init__(self, num_users):
        args = args_parser()
        self.num_users = len(num_users)                       # 客户端数量
        self.action_space = spaces.Discrete(self.num_users)   # 动作空间：选择一个客户端（0 到 num_users-1）
        low = np.zeros(self.num_users+1)                      # 状态下界（全 0）
        high = np.ones(self.num_users+1)                      # 状态上界（全 1）
        self.observation_space = spaces.Box(low, high, shape=(self.num_users+1,), dtype=np.float32)       # 状态空间：全局准确率 + 各客户端准确率
        self.target_acc = args.target_acc                     # 目标准确率
        self.state = np.ones(self.num_users + 1)              # 初始化状态为全 1

    # 环境步进函数：执行动作，更新状态，返回奖励
    # 参数：action_n（动作列表，客户端 ID），client_acc_update（客户端准确率更新），global_acc（全局准确率），client_deta_loss_update（客户端损失变化）
    def step(self, action_n, client_acc_update, global_acc, client_deta_loss_update):  
        self.state[0] = global_acc                               # 更新全局准确率
        reward_list = []
        for index, client_id in enumerate(action_n):
            self.state[client_id + 1] = client_acc_update[index] # 更新客户端准确率
            alpha  = 1     # 客户端准确率权重
            beta = 1       # 全局准确率与损失变化权重
            # 计算奖励
            r = alpha * client_acc_update[index] + beta * global_acc * client_deta_loss_update[index]/sum(client_deta_loss_update)
            reward_list.append(r)
        # 返回新状态、奖励、终止标志和附加信息
        return np.array(self.state), reward_list, done, {}

    # 重置环境：初始化状态和动作计数
    def reset(self):
        self.N_a = np.zeros(self.num_users)          # 重置动作计数
        self.state = np.zeros(self.num_users + 1)    # 重置状态为全 0
        return np.array(self.state)

# 主函数部分
if __name__ == '__main__':
    start_time = time.time() # 记录开始时间

    # 定义路径
    path_project = os.path.abspath('..') # 获取项目根目录
    args = args_parser()                 # 解析命令行参数
    exp_details(args)                    # 打印实验详情

    # 初始化结果保存器
    result_saver = ResultSaver(args)

    # 设置计算设备
    if args.gpu_id:
        torch.cuda.set_device(int(args.gpu_id)) # 设置 GPU 设备
    device = 'cuda' if args.gpu_id else 'cpu'   # 选择 GPU 或 CPU

    # 加载数据集和用户分组
    if args.dataset == 'imdb':
        # 加载 IMDB 数据集
        x_train, y_train, x_test, y_test, user_groups = get_dataset(args)
        # 为IMDB数据集进行本地训练/测试集划分
        local_train_groups, local_test_groups = split_local_train_test(user_groups, test_size=0.25)
    else:
        # 加载 CIFAR-10 等数据集
        train_dataset, test_dataset, user_groups = get_dataset(args)
        # 为其余数据集进行本地训练/测试集划分
        local_train_groups, local_test_groups = split_local_train_test(user_groups, test_size=0.25)
    
    #-------Add Noise to each client-----------#
    # 为每个客户端添加噪声，模拟 Non-IID 数据
    if args.dataset == 'imdb':
        target_train = np.array(y_train)
        y_train_noisy, noise_client_list, real_noise_level, sample_noise_idx = add_noise(args, target_train, user_groups)  #gamma_s是带噪的client列表
        y_train = y_train_noisy
    else:
        y_train = np.array(train_dataset.targets)  
        y_train_noisy, noise_client_list, real_noise_level, sample_noise_idx = add_noise(args, y_train, user_groups)  #gamma_s是带噪的client列表
        train_dataset.targets = y_train_noisy # 更新训练集标签

    # 保存每个客户端的数据集大小与标签分布
    for client_id in range(args.num_users):
        if args.dataset == 'imdb':
            idxs = user_groups[client_id]
            dataset_size = len(idxs)
            labels = [y_train[i] for i in idxs]
        else:
            local_indices = list(user_groups[client_id]) if isinstance(user_groups[client_id], set) else user_groups[client_id]
            dataset_size = len(local_indices)
            labels = [train_dataset.targets[i] for i in local_indices]
        label_distribution = dict(Counter(labels))
        result_saver.save_client_data_distribution(client_id, dataset_size, label_distribution)

    #----------- BUILD MODEL--------------------#
    # 构建全局模型
    if args.dataset == 'clothing1m':
        if args.model == 'resnet50':
            global_model = ResNet50Cifar(args=args)
        elif args.model == 'resnet18':
            global_model = ResNet18Cifar(args=args)
        elif args.model == 'resnet10':
            global_model = ResNet10Cifar(args=args)

    elif args.dataset == 'cifar10' or args.dataset == 'cifar100':
        if args.model == 'resnet50':
            global_model = ResNet50Cifar(args=args)
        elif args.model == 'resnet18':
            global_model = ResNet18Cifar(args=args)
        elif args.model == 'resnet10':
            global_model = ResNet10Cifar(args=args)
    
    elif args.dataset == 'emnist':
        if args.model == 'resnet10':
            global_model = ResNet10Emnist(args=args)
        elif args.model == 'cnn':
            global_model = CNNEmnist(args=args)
    
    elif args.dataset == 'imdb':
        if args.model == 'lstm':
            global_model = LSTM(args=args)
        elif args.model == 'dnn':
            global_model = TextClassificationModel(args=args)

    else:
        exit('没这样的模型！！！')

    # 设置模型为训练模式并发送到设备
    global_model.to(device)
    global_model.train()
    print(global_model) # 打印模型结构

    # 复制全局模型权重
    global_weights = global_model.state_dict()


    #-----------------------------pre training----------------------------------------#
    # 预训练：初始化客户端权重和准确率
    local_ini_dir_path = os.path.join(os.getcwd(), 'fedppo_acc_record_{}/ini'.format(args.dataset))
    if not os.path.exists(local_ini_dir_path):
        os.makedirs(local_ini_dir_path)

    file_ini_name = 'local_ini_2_{}_{}_{}.npz'.format(args.num_users, args.level_n_system, args.level_n_lowerb)
    file_ini_path = os.path.join(local_ini_dir_path, file_ini_name)
    if os.path.exists(file_ini_path):
        print("Pre-trained weights and precision already exist, load them!")
        local_ini_data = np.load(file_ini_path, allow_pickle=True)
        local_weights_ini = local_ini_data['weights']                        # 加载预训练权重
        global_client_acc = local_ini_data['acc']                            # 加载预训练准确率
        batch_loss = local_ini_data['loss']                                  # 加载批次损失
        client_acc_list = global_client_acc[1:]                              # 客户端准确率（去除全局准确率）
    else:
        local_weights_ini = []
        client_acc_list = []
        local_datatset_len_ini = []
        if args.dataset == "imdb":
            batch_loss = np.ones(int(len(x_train)))                          # 初始化批次损失为全 1
        else:
            batch_loss = np.ones(int(len(train_dataset)))                    # 初始化批次损失为全 1

        for client_id in range(args.num_users):
            global_model.train()
            if args.dataset == 'imdb':
                local_model = nlpLocalUpdate(args=args, x_train=x_train, y_train=y_train, idxs=local_train_groups[client_id])
                # 本地训练
                l_model, w, loss, batch_loss_update = local_model.update_weights(model=copy.deepcopy(global_model),global_round=0)
                # 测试本地模型（服务器测试集）
                accuracy_id_client, loss_id_client = nlp_test_inference(args, l_model, x_test=x_test, y_test=y_test)
            else:
                local_model = LocalUpdate(args=args, dataset=train_dataset,
                                        idxs=local_train_groups[client_id], batch_loss=batch_loss, global_round=0, client_id=client_id, sample_noise_id = sample_noise_idx, important_sample=False, batch_deta_loss=None) #对所有样本进行一次训练
                # 本地训练
                l_model, w, delta_w, output_delta, loss, batch_loss_update = local_model.update_weights(
                    model=copy.deepcopy(global_model), global_round=0)
                # 测试本地模型（服务器测试集）
                accuracy_id_client, loss_id_client = test_inference(args, l_model, test_dataset)
            client_acc_list.append(accuracy_id_client)                           # 记录客户端准确率
            local_weights_ini.append(copy.deepcopy(w))                           # 记录客户端权重
            local_datatset_len_ini.append(local_model.dataset_len)               # 记录数据集大小
            for key, value in batch_loss_update.items():
                    batch_loss[key] = value                                      # 更新批次损失
        # 聚合预训练轮次的全局模型权重
        global_weights = average_weights(local_weights_ini, local_datatset_len_ini)
        # 聚合预训练轮次的全局模型
        global_model.load_state_dict(global_weights)
        # 在每个训练轮次计算所有用户的平均训练准确率（使用服务器测试集）
        global_model.eval()
        if args.dataset == 'imdb':
            test_acc, test_loss = nlp_test_inference(args, global_model, x_test=x_test, y_test=y_test)
        else:
            test_acc, test_loss = test_inference(args, global_model, test_dataset)
        global_client_acc = copy.deepcopy(client_acc_list)
        global_client_acc.insert(0, test_acc)
        # 保存预训练权重和准确率
        np.savez(file_ini_path, weights=np.array(local_weights_ini), acc=np.array(global_client_acc), loss=batch_loss)
    

    #-------------------------------Create ppo environment----------------------------------------
    # 创建 PPO 环境：初始化强化学习环境（使用所有客户端）
    all_client_id = [i for i in range(args.num_users)]
    env = fed_env(all_client_id)

    # Experience IO setup
    env_key = ExperienceIO.build_env_key(args)
    SAVE_MODELS_EACH_UPDATE = False  # set True to checkpoint after each agent update

    # -------------------------------初始化选择智能体----------------------------------------
    selection_agent = None
    if args.selection_agent == 1:
        selection_agent = SelectAgent(
            args=args,                                 # 传入命令行参数
            state_dim=env.observation_space.shape[0],  # 设置状态维度（全局准确率 + 客户端准确率）
            action_dim=env.action_space.n,             # 设置动作维度（客户端数量）
            lr_actor=0.001,                            # 设置 Actor 网络学习率
            lr_critic=0.001,                           # 设置 Critic 网络学习率
            gamma=0.7,                                 # 设置折扣因子
            K_epochs=5,                                # 设置每次更新的迭代次数
            eps_clip=0.2,                              # 设置 PPO 裁剪参数
            has_continuous_action_space=False          # 设置为离散动作空间
        )


    # -------------------------------初始化评分智能体----------------------------------------
    # 计算每轮选择的客户端数量
    n_selected_clients = max(int(args.frac * args.num_users), 1)

    last_fairness_message = None  # 存储上一轮公平智能体通信内容
    last_energy_message = None    # 存储上一轮能耗智能体通信内容

    # 性能智能体状态维度：原始输入 + 上一轮公平评分（若启用） + 上一轮能耗评分（若启用）
    performance_state_dim = n_selected_clients
    if args.fairness_agent_message == 1:
        performance_state_dim += n_selected_clients * 2
    if args.energy_agent_message == 1:
        performance_state_dim += n_selected_clients * 2

    # 公平/能耗智能体状态维度：原始输入 + 本轮性能评分（若启用）
    fairness_energy_state_dim = n_selected_clients
    if args.performance_agent_message == 1:
        fairness_energy_state_dim += n_selected_clients

    # 性能评分智能体（准确率）
    score_agent1 = None
    if args.performance_agent == 1:
        score_agent1 = ScoreAgent(
            agent_id = 1,
            args = args,
            state_dim = performance_state_dim,  # 输入为选中的客户端准确率+通信动作
            action_dim = n_selected_clients,
            lr_actor = 0.001,
            lr_critic = 0.001,
            gamma = 0.7,
            K_epochs = 5,
            eps_clip = 0.2,
            action_std_init = 0.3
        )

    # 公平评分智能体（损失值）
    score_agent2 = None
    if args.fairness_agent == 1:
        score_agent2 = ScoreAgent(
            agent_id = 2,
            args = args,
            state_dim = fairness_energy_state_dim,  # 输入为选中的客户端准确率
            action_dim = n_selected_clients,
            lr_actor = 0.001,
            lr_critic = 0.001,
            gamma = 0.7,
            K_epochs = 5,
            eps_clip = 0.2,
            action_std_init = 0.3
        )

    # 能耗评分智能体（信誉值）
    score_agent3 = None
    if args.energy_agent == 1:
        score_agent3 = ScoreAgent(
            agent_id = 3,
            args = args,
            state_dim = fairness_energy_state_dim,  # 输入为选中的客户端能耗比
            action_dim = n_selected_clients,
            lr_actor = 0.001,
            lr_critic = 0.001,
            gamma = 0.7,
            K_epochs = 5,
            eps_clip = 0.2,
            action_std_init = 0.3
        )

    # -------------------------------初始化融合智能体----------------------------------------
    # 计算启用的评分智能体数量，用于动态调整融合智能体的状态维度
    num_active_score_agents = sum([args.performance_agent, args.fairness_agent, args.energy_agent])

    # 融合智能体
    fusion_agent = None
    if args.fusion_agent == 1:
        fusion_action_dim = n_selected_clients  # 动作维度为被选客户端数量，直接输出聚合权重
        # 计算融合智能体的状态维度
        if args.performance_agent == 0 and args.fairness_agent == 0 and args.energy_agent == 0:
            # 如果没有评分智能体，状态维度为客户端损失值
            fusion_state_dim = n_selected_clients
        else:
            # 如果有评分智能体，状态维度为客户端损失值 + 评分智能体输出
            fusion_state_dim = n_selected_clients + n_selected_clients * max(num_active_score_agents, 1)

        fusion_agent = FusionAgent(
            args=args,                           # 传入命令行参数
            state_dim=fusion_state_dim,          # 设置状态维度
            action_dim=fusion_action_dim,        # 设置动作维度（选中的客户端数量）
            lr_actor=0.001,                      # 设置 Actor 网络学习率
            lr_critic=0.001,                     # 设置 Critic 网络学习率
            gamma=0.7,                           # 设置折扣因子
            K_epochs=5,                          # 设置每次更新的迭代次数
            eps_clip=0.2,                        # 设置 PPO 裁剪参数
            action_std_init=0.3                  # 值越高，权重分布越随机
        )

    # PPO 训练：初始化记录变量
    total_rewards, avg_rewards, epsilon_history = [], [], []

    #------------------------------------- Training-----------------------------------------------
    # 训练循环：结合联邦学习和 PPO
    train_loss, train_accuracy = [], []
    val_acc_list, net_list = [], []
    cv_loss, cv_acc = [], []
    print_every = 2
    val_loss_pre, counter = 0, 0
    ppo_record_name = 'fedppo_acc_record_{}/ppo_record_noise_{}_lowerb_{}_user_{}_cluster_{}'.format(args.dataset, args.level_n_system, args.level_n_lowerb, args.num_users, args.cluster_method)
    with open(ppo_record_name, 'w') as f:
        f.write('Here is the record of the training of fedppo multi-agent system!\n')

    # 初始化批次损失变化
    if args.dataset == 'imdb':
        batch_deta_loss = np.ones(int(len(x_train))) * pow(10, -5)
    else:
        batch_deta_loss = np.ones(int(len(train_dataset))) * pow(10, -5)

    # 初始化声誉系统（A、B、reputation）
    total_clients = args.num_users
    client_A = [1 for _ in range(total_clients)]
    client_B = [1 for _ in range(total_clients)]
    client_reputation = [1.0 for _ in range(total_clients)]
    # 初始化全局准确率
    last_global_acc = 0.0
    # 初始化Gini系数
    last_gini = None

    #主训练循环
    for episode in range(args.max_episodes): # 遍历最大回合数
        filename = 'fedppo_acc_record_{}/ppo_acc_episode_{}_noise_{}_lowerb_{}_frac_{}_user_{}_p_{}_alpha_{}_cluster_{}.txt'.format(args.dataset, episode, args.level_n_system, args.level_n_lowerb, args.frac, args.num_users, args.non_iid_prob_class, args.alpha_dirichlet, args.cluster_method)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write('Here is the record of the training acc of fedppo multi-agent system!\n')
        
        # 设置全局模型为训练模式并发送到设备
        global_model.to(device)
        global_model.train()
        print(global_model)
        # 复制全局权重
        global_weights = global_model.state_dict()
        total_reward = 0    
        done = False
        # 重置环境
        observation = env.reset()
        # 初始化客户端选中次数
        client_selection_counts = np.zeros(total_clients)
        # 初始化客户端平均损失
        client_mean_loss_list = [0 for _ in range(args.num_users)]  #存放所有client对应的loss
       
        for epoch in tqdm(range(args.epochs)):
            
            local_weights, local_losses, local_dataset_len = [], [], []
            epoch_reward = 0
            
            print(f'\n | FL 训练轮次 : {epoch+1} |\n')

            global_model.train()

            # -------------------------------------第一阶段：选择客户端-----------------------------------------------

            # m = max(int(args.frac * args.num_users), 1)
            if args.selection_agent == 1 and selection_agent is not None:
                # 选择智能体选择
                action_list, action_logprob_list, state_val_list = selection_agent.select_n_actions(observation)
                action_return = [action.item() for action in action_list]
                selected_clients = action_return
            else:
                # 随机选择
                np.random.seed(1 + epoch)
                selected_clients = np.random.choice(args.num_users, size=n_selected_clients, replace=False).tolist()

            # 保存客户端选择结果
            print("噪声客户端ID:", noise_client_list)
            print("Selected clients:", selected_clients)

            # -------------------------------------第二阶段：本地训练-----------------------------------------------
            client_acc_update = []  
            client_deta_loss_update = []
            # 记录上一轮平均损失
            last_mean_loss_list = copy.deepcopy(client_mean_loss_list)
            # 记录在本地训练前，当前全局模型在各客户端本地测试集上的准确率与损失（供公平/分析使用）
            pre_local_test_acc_list = []
            pre_local_test_loss_list = []
            for idx in selected_clients:
                # 先计数
                client_selection_counts[idx] += 1
                # 先用当前全局模型在该客户端的本地测试集上做一次推理，得到“本地准确率”
                if args.dataset == 'imdb':
                    idxs_local_test = local_test_groups[idx]
                    x_local = [x_train[i] for i in idxs_local_test]
                    y_local = [y_train[i] for i in idxs_local_test]
                    pre_acc, pre_loss = nlp_test_inference(args, global_model, x_local, y_local)
                else:
                    local_test_indices = list(local_test_groups[idx]) if isinstance(local_test_groups[idx], set) else local_test_groups[idx]
                    local_test_dataset = torch.utils.data.Subset(train_dataset, local_test_indices)
                    pre_acc, pre_loss = test_inference(args, global_model, local_test_dataset)
                pre_local_test_acc_list.append(pre_acc)
                pre_local_test_loss_list.append(pre_loss)
                if args.dataset == 'imdb':
                    local_model = nlpLocalUpdate(args=args, x_train=x_train, y_train=y_train, idxs=local_train_groups[idx])
                    l_model, w, loss, batch_loss_update = local_model.update_weights(model=copy.deepcopy(global_model),global_round=epoch)
                    accuracy_id_client, loss_id_client = nlp_test_inference(args, l_model, x_test=x_test, y_test=y_test)
                else:
                    local_model = LocalUpdate(args=args, dataset=train_dataset,
                                      idxs=local_train_groups[idx],  batch_loss=batch_loss, global_round=epoch, client_id=idx, sample_noise_id = sample_noise_idx, important_sample=False, batch_deta_loss=batch_deta_loss) #在这里把目前的batch_loss传进去以进行重要性采样
                    l_model, w, delta_w, output_delta, loss, batch_loss_update = local_model.update_weights(
                        model=copy.deepcopy(global_model), global_round=epoch)
                    accuracy_id_client, loss_id_client = test_inference(args, l_model, test_dataset)
                
                local_weights.append(copy.deepcopy(w))
                local_losses.append(copy.deepcopy(loss)) 
                client_mean_loss_list[idx] = copy.deepcopy(loss)
                deta_loss = max(last_mean_loss_list[idx] - copy.deepcopy(loss), pow(10,-5))
                client_deta_loss_update.append(deta_loss)
                local_dataset_len.append(local_model.dataset_len)
                client_acc_update.append(accuracy_id_client)

                # 更新批次损失
                batch_loss_before = batch_loss.copy()
                for key, value in batch_loss_update.items():
                    batch_loss[key] = value
                    if(batch_loss_before[key] - batch_loss[key] > 0):
                        batch_deta_loss[key] = batch_loss_before[key] - batch_loss[key]

            # -------------------------------------第三阶段：客户端评分-----------------------------------------------
            # 性能评分智能体输入（k个客户端准确率）
            score_input_perf = client_acc_update
            # 公平评分智能体输入（本地训练前，用全局模型在各客户端本地测试集上得到的准确率）
            score_input_fair = pre_local_test_acc_list
            # 能耗评分智能体输入（k个客户端信誉值）
            score_input_energy = [client_reputation[idx] for idx in selected_clients]

            # 评分列表
            scores_list = []
            # # 本轮性能智能体评分
            current_performance_scores = None

            # 是否到达指定轮次启动评分智能体
            if args.fusion_agent_start_round <= epoch:
                # 性能评分智能体评分
                if args.performance_agent == 1 and score_agent1 is not None:
                    performance_input = score_input_perf
                    if args.fairness_agent_message == 1:
                        if last_fairness_message is not None:
                            # 增加公平智能体通信内容
                            fairness_comm_input = np.array(last_fairness_message["input"], dtype=np.float32)
                            fairness_comm_output = np.array(last_fairness_message["output"], dtype=np.float32)
                        else:
                            # 用零向量补齐相同维度
                            fairness_comm_input = np.zeros(n_selected_clients, dtype=np.float32)
                            fairness_comm_output = np.zeros(n_selected_clients, dtype=np.float32)
                        performance_input = np.concatenate(
                            [performance_input, fairness_comm_input, fairness_comm_output])

                    if args.energy_agent_message == 1:
                        if last_energy_message is not None:
                            # 增加能耗智能体通信内容
                            energy_comm_input = np.array(last_energy_message["input"], dtype=np.float32)
                            energy_comm_output = np.array(last_energy_message["output"], dtype=np.float32)
                        else:
                            energy_comm_input = np.zeros(n_selected_clients, dtype=np.float32)
                            energy_comm_output = np.zeros(n_selected_clients, dtype=np.float32)
                        performance_input = np.concatenate(
                            [performance_input, energy_comm_input, energy_comm_output])
                    scores1, logprobs1, vals1 = score_agent1.score_clients(performance_input)
                    scores_list.append(scores1)
                    # 直接将张量转换为 Python 列表
                    scores1_np = scores1.detach().cpu().tolist()
                    # 转换为张量并确保在正确设备上
                    scores1 = torch.FloatTensor(scores1).to(device) if not isinstance(scores1,torch.Tensor) else scores1.to(
                        device)

                    if args.performance_agent_message == 1:
                        current_performance_scores = scores1_np  # 保存本轮评分供公平/能耗智能体使用

                # 公平评分智能体评分
                if args.fairness_agent == 1 and score_agent2 is not None:
                    fairness_input = score_input_fair
                    if args.performance_agent_message == 1 and current_performance_scores is not None:
                        fairness_input = np.concatenate([score_input_fair, current_performance_scores])
                    fairness_input = np.array(fairness_input, dtype=np.float32)
                    scores2, logprobs2, vals2 = score_agent2.score_clients(fairness_input)
                    scores_list.append(scores2)
                    scores2_np = scores2.detach().cpu().tolist()
                    scores2 = torch.FloatTensor(scores2).to(device) if not isinstance(
                        scores2,torch.Tensor) else scores2.to(device)

                    # 保存公平智能体通信内容
                    if args.fairness_agent_message == 1:
                        last_fairness_message = {
                            "input": score_input_fair,
                            "output": scores2_np
                        }

                # 能耗评分智能体评分
                if args.energy_agent == 1 and score_agent3 is not None:
                    energy_input = score_input_energy
                    if args.performance_agent_message == 1 and current_performance_scores is not None:
                        energy_input = np.concatenate([energy_input, current_performance_scores])
                    energy_input = np.array(energy_input, dtype=np.float32)
                    scores3, logprobs3, vals3 = score_agent3.score_clients(energy_input)
                    scores_list.append(scores3)
                    scores3_np = scores3.detach().cpu().tolist()
                    scores3 = torch.FloatTensor(scores3).to(device) if not isinstance(
                        scores3,torch.Tensor) else scores3.to(device)

                    # 保存能耗智能体通信内容
                    if args.energy_agent_message == 1:
                        last_energy_message = {
                            "input": score_input_energy,
                            "output": scores3_np
                        }

            # -------------------------------------第四阶段：聚合新模型-----------------------------------------------
            # 是否到达指定轮次启动融合智能体
            if args.fusion_agent_start_round <= epoch:
                if args.fusion_agent == 1 and fusion_agent is not None:
                    # 融合智能体输入状态
                    if args.performance_agent == 0 and args.fairness_agent == 0 and args.energy_agent == 0:
                        # 如果没有评分智能体仅融合智能体，融合智能体的输入修改为被选择客户端的损失值
                        fusion_input_loss = np.array([client_mean_loss_list[idx] for idx in selected_clients])
                        fusion_input = pre_local_test_loss_list
                        fusion_state = torch.FloatTensor(fusion_input).to(device).unsqueeze(0)
                    else:
                        fusion_input_loss = np.array([client_mean_loss_list[idx] for idx in selected_clients])
                        client_losses = pre_local_test_loss_list
                        client_losses_tensor = torch.FloatTensor(client_losses).to(device)

                        # 获取评分智能体的评分
                        score_tensors = scores_list

                        # 将客户端损失值和评分智能体输出拼接作为融合智能体的输入
                        fusion_input_components = [client_losses_tensor] + score_tensors
                        fusion_state = torch.cat(fusion_input_components, dim=-1).unsqueeze(0)

                    aggregation_weights, action_logprobs, state_vals = fusion_agent.fusion_clients(fusion_state)  # 直接输出聚合权重
                    # 确保权重是正确形状的张量
                    if len(aggregation_weights.shape) > 1:
                        aggregation_weights = aggregation_weights.squeeze()
                    aggregation_weights_list = aggregation_weights.detach().cpu().tolist()

                    # 保存聚合权重
                    result_saver.save_aggregation_weights(epoch, selected_clients, aggregation_weights)
                    # 更新聚合权重（聚合全局模型）
                    global_weights = weighted_aggregate_fusion(local_weights, aggregation_weights_list)

                elif (args.performance_agent == 1 or args.fairness_agent == 1 or args.energy_agent == 1):
                    # 当存在评分智能体但没有融合智能体时，使用评分计算聚合权重
                    # 收集评分智能体的评分
                    scores_list_for_weights = [
                        scores1 if args.performance_agent == 1 and score_agent1 is not None else None,
                        scores2 if args.fairness_agent == 1 and score_agent2 is not None else None,
                        scores3 if args.energy_agent == 1 and score_agent3 is not None else None
                    ]
                    # 调用新方法计算聚合权重
                    aggregation_weights = compute_aggregation_weights_from_scores(scores_list_for_weights, args,
                                                                                  device, n_selected_clients)
                    aggregation_weights_list = aggregation_weights.detach().cpu().tolist()

                    # 保存聚合权重
                    result_saver.save_aggregation_weights(epoch, selected_clients, aggregation_weights)
                    # 更新聚合权重（聚合全局模型）
                    global_weights = weighted_aggregate_fusion(local_weights, aggregation_weights_list)

                else:
                    # FedAvg方式聚合全局模型
                    global_weights = average_weights_avg(local_weights, local_dataset_len)
            else:
                # 没有评分智能体和融合智能体，使用 FedAvg
                global_weights = average_weights_avg(local_weights, local_dataset_len)

            # 更新全局模型
            global_model.load_state_dict(global_weights)

            loss_avg = sum(local_losses) / len(local_losses)
            train_loss.append(loss_avg)

            # 计算全局模型的测试准确率和损失
            global_model.eval()
            if args.dataset == 'imdb':
                test_acc, test_loss = nlp_test_inference(args, global_model, x_test=x_test, y_test=y_test)
            else:
                test_acc, test_loss = test_inference(args, global_model, test_dataset)

            # -------------------------------------第五阶段：智能体奖励-----------------------------------------------
            observation_, reward_list, done, info = env.step(selected_clients, client_acc_update, global_acc=test_acc,
                                                             client_deta_loss_update=client_deta_loss_update)

            # 每轮保存全局模型在未加噪客户端本地测试集上的准确率及统计信息
            global_model_local_accuracies = [] # 新全局模型所有本地客户端的准确率
            global_model_local_losses = []     # 新全局模型所有本地客户端的损失值
            for client_id in all_client_id:
                global_model.eval()
                if args.dataset == 'imdb':
                    idxs = local_test_groups[client_id]
                    x_local = [x_train[i] for i in idxs]
                    y_local = [y_train[i] for i in idxs]
                    acc, loss = nlp_test_inference(args, global_model, x_local, y_local)
                else:
                    local_indices = list(local_test_groups[client_id]) if isinstance(local_test_groups[client_id], set) else \
                        local_test_groups[client_id]
                    local_dataset = torch.utils.data.Subset(train_dataset, local_indices)
                    acc, loss = test_inference(args, global_model, local_dataset)
                global_model_local_accuracies.append(acc)
                global_model_local_losses.append(loss)
            clean_client_ids = [cid for cid in all_client_id if cid not in noise_client_list]
            result_saver.save_round_clean_client_stats(epoch, global_model_local_accuracies, clean_client_ids)

            # 选择智能体
            if args.selection_agent == 1 and selection_agent is not None and args.selection_agent_end_round > epoch:
                for index in range(len(selected_clients)):
                    selection_agent.remember(observation, action_list[index], action_logprob_list[index],
                                       state_val_list[index], reward_list[index], done)
                    epoch_reward += reward_list[index]
                if (epoch + 1) % 5 == 0:
                    selection_agent.update()  # 每 5 轮更新选择智能体

            # 是否到达轮次启动评分、融合智能体
            if args.fusion_agent_start_round <= epoch:
                # 性能评分智能体
                if args.performance_agent == 1 and score_agent1 is not None:
                    performance_rewards = performance_reward_multi(
                        client_acc_update=client_acc_update,
                        global_acc=test_acc,
                        client_deta_loss_update=client_deta_loss_update,
                        client_ids=selected_clients,
                        client_selection_counts=client_selection_counts,
                        dataset_sizes=local_dataset_len,
                        scores=scores1,  # 性能智能体评分
                        aggregation_weights=aggregation_weights,  # 融合智能体权重
                        last_global_acc=last_global_acc  # 上一轮全局准确率
                    )
                    score_agent1.remember(performance_input, scores1, logprobs1, vals1, performance_rewards, done)
                    if (epoch + 1) % 5 == 0:
                        score_agent1.update()  # 每 5 轮更新性能评分智能体

                # 公平评分智能体
                if args.fairness_agent == 1 and score_agent2 is not None:
                    # 从 global_model_local_accuracies 中提取低噪声客户端的准确率
                    clean_client_accuracies = [global_model_local_accuracies[cid] for cid in clean_client_ids]
                    fairness_rewards,last_gini = fairness_reward_multi(
                        client_acc_update=clean_client_accuracies,
                        scores=scores2,  # 公平智能体评分
                        aggregation_weights=aggregation_weights,  # 融合智能体权重
                        prev_gini=last_gini
                    )
                    score_agent2.remember(fairness_input, scores2, logprobs2, vals2, fairness_rewards, done)
                    if (epoch + 1) % 5 == 0:
                        score_agent2.update() # 每 5 轮更新公平评分智能体

                # 能耗评分智能体
                if args.energy_agent == 1 and score_agent3 is not None:
                    energy_rewards = energy_reward_new(
                        client_acc_update, test_acc, client_deta_loss_update, selected_clients, client_selection_counts,
                        local_dataset_len, last_global_acc)
                    score_agent3.remember(energy_input, scores3, logprobs3, vals3, energy_rewards, done)
                    if (epoch + 1) % 5 == 0:
                        score_agent3.update()  # 每 5 轮更新能耗评分智能体

                # 融合智能体
                if args.fusion_agent == 1 and fusion_agent is not None:
                    # 确保张量都是一维的，便于索引
                    if isinstance(aggregation_weights, torch.Tensor) and len(aggregation_weights.shape) > 1:
                        aggregation_weights = aggregation_weights.squeeze()
                    
                    # 计算融合智能体奖励
                    fusion_rewards = []
                    fusion_reward = compute_fusion_reward(
                        global_acc=test_acc,
                        client_losses=[global_model_local_losses[idx] for idx in selected_clients]
                    )
                    
                    fusion_rewards = [fusion_reward] * len(selected_clients)  # 为兼容现有逻辑，复制为列表

                    fusion_agent.remember(
                        fusion_state,
                        aggregation_weights,  # 直接使用聚合权重作为动作
                        action_logprobs,
                        state_vals,
                        fusion_rewards,
                        done
                    )
                    if (epoch + 1) % 5 == 0:
                        fusion_agent.update()  # 每 5 轮更新融合智能体
            # -------------------------------------第六阶段：更新信誉表、保存内容-----------------------------------------------
            # 每轮聚合后，更新声誉系统
            # 仅对被选中并参与聚合的客户端更新A/B/reputation
            for idx in selected_clients:
                if test_acc > last_global_acc:
                    client_A[idx] += 1
                else:
                    client_B[idx] += 1
                client_reputation[idx] = client_A[idx] / (client_A[idx] + client_B[idx])
            last_global_acc = test_acc

            result_saver.save_training_metrics(
                epoch,
                test_acc,
                test_loss
            )

            observation = observation_

            print("epoch:",epoch,"epoch_reward:",epoch_reward)
            total_reward += epoch_reward
            with open(ppo_record_name, 'a') as f:
                f.write("\nepoch:"+str(epoch)+" epoch_reward:"+str(epoch_reward))

            # 每50轮保存一次客户端参与次数
            if (epoch + 1) % 50 == 0:
                result_saver.save_round_client_participation(epoch, client_selection_counts)

            # 打印全局训练统计信息
            print(f' \nAvg Training Stats after {epoch+1} global rounds:')
            print('Test Accuracy: {:.2f}% \n'.format(100*test_acc))
            print('Test loss: {:.2f} \n'.format(test_loss))
            with open(ppo_record_name, 'a') as f:
                f.write("\nepoch:"+str(epoch)+" epoch_acc:"+str(test_acc)+" epoch_loss:"+str(test_loss))
            
            with open(filename, 'a', encoding='utf-8') as f:
                f.write("\nepoch:"+str(epoch)+" epoch_acc:"+str(test_acc)+" epoch_reward:"+str(epoch_reward))
            if(test_acc>=args.target_acc):
                break

        # 训练完成后测试全局模型
        if args.dataset == 'imdb':
            test_acc, test_loss = nlp_test_inference(args, global_model, x_test=x_test, y_test=y_test)
        else:
            test_acc, test_loss = test_inference(args, global_model, test_dataset)

        # 保存最终结果
        result_saver.save_final_results(test_acc, test_loss, total_reward, client_acc_list)

        # Save final checkpoints for all active agents
        if selection_agent is not None:
            ExperienceIO.save_model(selection_agent, "SelectionAgent", env_key, tag=f"episode_{episode}_final")
        if score_agent1 is not None:
            # ExperienceIO.save_model(score_agent1, "PerformanceAgent", env_key, tag=f"episode_{episode}_final")
            print("本次FL训练不保存性能智能体模型！！！")
        if score_agent2 is not None:
            # ExperienceIO.save_model(score_agent2, "FairnessAgent", env_key, tag=f"episode_{episode}_final")
            print("本次FL训练不保存公平智能体模型！！！")
        if score_agent3 is not None:
            # ExperienceIO.save_model(score_agent3, "EnergyAgent", env_key, tag=f"episode_{episode}_final")
            print("本次FL训练不保存能耗智能体模型！！！")
        if fusion_agent is not None:
            # ExperienceIO.save_model(fusion_agent, "FusionAgent", env_key, tag=f"episode_{episode}_final")
            print("本次FL训练不保存融合智能体模型！！！")

        # 保存FL训练后所有客户端的本地测试集准确率，并计算Gini系数、方差、最佳/最差10%平均准确率
        post_fl_client_acc = []
        for client_id in all_client_id:
            global_model.eval()
            if args.dataset == 'imdb':
                # NLP任务，构造本地测试数据集
                idxs = local_test_groups[client_id]
                x_local = [x_train[i] for i in idxs]
                y_local = [y_train[i] for i in idxs]
                acc, _ = nlp_test_inference(args, global_model, x_local, y_local)
            else:
                # 图像任务，构造本地测试数据集
                local_indices = list(local_test_groups[client_id]) if isinstance(local_test_groups[client_id], set) else local_test_groups[client_id]
                local_dataset = torch.utils.data.Subset(train_dataset, local_indices)
                acc, _ = test_inference(args, global_model, local_dataset)
            post_fl_client_acc.append(acc)
        # 保存未被加噪客户端的准确率及统计信息
        # 先获取未被加噪的客户端ID列表
        clean_client_ids = [cid for cid in all_client_id if cid not in noise_client_list]
        result_saver.save_clean_client_accuracies_and_stats(post_fl_client_acc, clean_client_ids)

        print(f' \n Results after {episode} episode global rounds of training:')
        print("|---- Test Accuracy: {:.2f}%".format(100*test_acc))
        print("|---- Test loss: {:.2f}".format(test_loss))
        print("|---- total_reward: {:.2f}%".format(total_reward))



