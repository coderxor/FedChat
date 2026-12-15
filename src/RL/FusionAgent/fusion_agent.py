import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal

################################## set device ##################################
print("============================================================================================")
# set device to cpu or cuda
device = torch.device('cpu')
if (torch.cuda.is_available()):
    device = torch.device('cuda:0')
    torch.cuda.empty_cache()
    print("Device set to : " + str(torch.cuda.get_device_name(device)))
else:
    print("Device set to : cpu")
print("============================================================================================")


################################## FusionAgent Policy ##################################
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]


class ActorCritic(nn.Module):
    def __init__(self, args, state_dim, action_dim, action_std_init=0.6):
        """
        初始化评分智能体网络
        :param args: 配置参数
        :param state_dim: 状态空间维度（k * 3，k个客户端，每个客户端3维特征）
        :param action_dim: 动作空间维度（k，输出k个权重）
        :param action_std_init: 初始动作标准差
        """
        super(ActorCritic, self).__init__()
        self.args = args
        self.action_dim = action_dim
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)

        # Actor网络：输出k维权重均值（要改，权重和只能为1）
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
            # nn.Tanh() # 新增2025_0612（PPO中原有)
            # nn.Sigmoid()  # 映射到[0, 1]
            # No sigmoid; softmax applied in select_action to ensure weights sum to 1
        )
        # Critic网络：输出状态值
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(device)

    def forward(self):
        raise NotImplementedError

    def act(self, state):
        # 当前策略网络对每个客户端每个生成一个评分的“均值”预测
        action_mean = self.actor(state)  # 输出k维权重均值

        # 构造一个协方差矩阵
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0)

        # 创建多变量正态分布（k个1D）
        dist = MultivariateNormal(action_mean, cov_mat)

        # 采样k维权重
        # action = dist.sample()
        # action_logprob = dist.log_prob(action)

        weights = action_mean
        action_logprob = dist.log_prob(weights)

        state_val = self.critic(state)

        # return action.detach(), action_logprob.detach(), state_val.detach()
        return weights.detach(), action_logprob.detach(), state_val.detach()

    def n_act(self, state):
        action_mean = self.actor(state) # 输出 shape [1, k]
        action_mean = action_mean.squeeze(0)  # -> [k]

        action_raw_list = []
        action_logprob_list = []
        state_val_list = []
        action_n = set()

        for i in range(action_mean.shape[0]):
            mean = action_mean[i]
            std = self.action_var[i]  # 每个维度可以有不同方差
            dist = torch.distributions.Normal(mean, std)

            a = dist.sample()
            action_raw_list.append(a.detach())
            action_logprob_list.append(dist.log_prob(a).detach())
            state_val_list.append(self.critic(state).detach())  # 同一个状态值复制

            # action = dist.sample()  # 采样标量动作
            # action_raw_list.append(action)
            # action_logprob_list.append(dist.log_prob(action))
            # state_val_list.append(self.critic(state))  # 状态值对所有动作相同

        # 拼接动作并归一化成权重（和为1）
        action_tensor = torch.stack(action_raw_list)  # shape: [k]
        action_tensor = torch.relu(action_tensor)  # 避免负数（可选）
        action_detach_list = action_tensor / torch.sum(action_tensor)

        return action_detach_list, action_logprob_list, state_val_list

    def n_evaluate(self, state, action):
        action_mean = self.actor(state)  # [batch_size, action_dim]
        action_var = self.action_var.expand_as(action_mean)  # [batch_size, action_dim]
        logprobs = []
        for i in range(action_mean.shape[-1]):
            dist = torch.distributions.Normal(action_mean[:, i], action_var[:, i].sqrt())
            logprobs.append(dist.log_prob(action))  # action: [batch_size]
        action_logprobs = torch.stack(logprobs, dim=1).sum(dim=1)  # [batch_size]
        dist_entropy = torch.stack(logprobs, dim=1).mean(dim=1)  # 近似熵
        state_values = self.critic(state)  # [batch_size, 1]
        return action_logprobs, state_values, dist_entropy



    def evaluate(self, state, action):
        action_mean = self.actor(state)
        action_var = self.action_var.expand_as(action_mean)
        cov_mat = torch.diag_embed(action_var).to(device)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy


class FusionAgent:
    def __init__(self, args, state_dim, action_dim, lr_actor=0.001, lr_critic=0.001, gamma=0.7, K_epochs=5,
                 eps_clip=0.2,
                 action_std_init=0.6):
        """
        初始化权重智能体
        :param args: 配置参数
        :param state_dim: 状态维度（k * 3）
        :param lr_actor: Actor学习率
        :param lr_critic: Critic学习率
        :param gamma: 折扣因子
        :param K_epochs: 更新迭代次数
        :param eps_clip: PPO裁剪参数
        :param action_std_init: 初始动作标准差
        """
        self.args = args
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.action_std = action_std_init

        self.buffer = RolloutBuffer()

        # 创建当前策略网络
        self.policy = ActorCritic(args, state_dim, action_dim, action_std_init).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])
        # 创建旧策略网络
        self.policy_old = ActorCritic(args, state_dim, action_dim, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.policy_old.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        # 衰减action_std（稳定后期评分）
        self.action_std = self.action_std - action_std_decay_rate
        self.action_std = round(self.action_std, 4)
        if (self.action_std <= min_action_std):
            self.action_std = min_action_std
            print("融合智能体的action_std已到达最小值: ", self.action_std)
        else:
            print("融合智能体的action_std衰减至: ", self.action_std)
        self.set_action_std(self.action_std)

    def fusion_clients(self, client_scores):
        """
        为k个客户端生成权重
        :param clients_score: k个客户端的评分列表，形状为[k, 3]
        :return: k个权重、动作对数概率、状态值
        """
        with torch.no_grad():
            action, action_logprob, state_val = self.policy_old.act(client_scores)
        
        # 直接输出聚合权重，使用softmax确保权重和为1
        weights = torch.softmax(action, dim=-1)

        return weights, action_logprob, state_val

    def fusion_n_clients(self, state):
        """
        为k个客户端生成权重（仿照选择智能体，单独生成）
        :param state:
        :return:
        """
        with torch.no_grad():
            # state = torch.FloatTensor(state).to(device)
            action_list, action_logprob_list, state_val_list = self.policy_old.n_act(state)

        # action_list = torch.softmax(action_list, dim=-1)

        return action_list, action_logprob_list, state_val_list

    def remember(self, client_scores, actions, logprobs, state_vals, rewards, done):
        """
        Store experience in buffer
        :param client_scores: State tensor [1, k*3]
        :param actions: Action tensor (aggregation weights)
        :param logprobs: Log probability of action
        :param state_vals: State value
        :param rewards: List of rewards
        :param done: Termination flag
        """
        self.buffer.states.append(client_scores)
        # 确保 actions 是正确的形状
        if isinstance(actions, torch.Tensor) and actions.dim() == 0:
            actions = actions.unsqueeze(0)
        elif isinstance(actions, torch.Tensor) and actions.dim() == 1:
            actions = actions.unsqueeze(0)  # [1, k]
        self.buffer.actions.append(actions)
        self.buffer.logprobs.append(logprobs)
        self.buffer.state_values.append(state_vals)
        # 聚合奖励为标量（取平均值）
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        self.buffer.rewards.append(avg_reward)
        self.buffer.is_terminals.append(done)
        print(
            f"FusionPPO remember: buffer sizes - states: {len(self.buffer.states)},"
            f" actions: {len(self.buffer.actions)},"
            f" rewards: {len(self.buffer.rewards)}"
        )

    def update(self):
        print(f"FusionPPO update: buffer sizes - states: {len(self.buffer.states)},"
              f" actions: {len(self.buffer.actions)},"
              f" logprobs: {len(self.buffer.logprobs)},"
              f" state_values: {len(self.buffer.state_values)},"
              f" rewards: {len(self.buffer.rewards)},"
              f" is_terminals: {len(self.buffer.is_terminals)}"
        )
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            print(f"FusionPPO update: reward type: {type(reward)}, value: {reward}")
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        print(f"FusionPPO update: rewards shape: {rewards.shape}")

        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(device)
        # 确保 old_actions 的形状正确 [batch_size, action_dim]
        if old_actions.dim() == 1:
            old_actions = old_actions.unsqueeze(-1)  # [batch_size, 1]
        elif old_actions.dim() == 2 and old_actions.shape[1] != self.policy.action_dim:
            old_actions = old_actions.view(-1, self.policy.action_dim)
        print(f"[update] old_actions shape after fix: {old_actions.shape}")
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(device)
        print(
            f"FusionPPO update: old_states shape: {old_states.shape},"
            f" old_actions shape: {old_actions.shape},"
            f" old_logprobs shape: {old_logprobs.shape},"
            f" old_state_values shape: {old_state_values.shape}"
        )

        advantages = rewards.detach() - old_state_values.detach()
        print(f"FusionPPO update: advantages shape: {advantages.shape}")

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            # logprobs, state_values, dist_entropy = self.policy.n_evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)

            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        print(f"融合智能体更新完成！")
        self.policy_old.load_state_dict(self.policy.state_dict())
        print(f"融合智能体已更新目标网络!")
        self.buffer.clear()
        print(f"融合智能体已清空缓存区!")

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))