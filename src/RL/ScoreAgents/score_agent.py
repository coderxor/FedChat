import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal

################################## set device ##################################
print("============================================================================================")
# set device to cpu or cuda
device = torch.device('cpu')
if(torch.cuda.is_available()): 
    device = torch.device('cuda:0') 
    torch.cuda.empty_cache()
    print("Device set to : " + str(torch.cuda.get_device_name(device)))
else:
    print("Device set to : cpu")
print("============================================================================================")


################################## ScoreAgent Policy ##################################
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
        :param state_dim: 状态空间维度（k * 2，k个客户端，每个客户端2维特征）
        :param action_dim: 动作空间维度（k，输出k个评分）
        :param action_std_init: 初始动作标准差
        """
        super(ActorCritic, self).__init__()
        self.args = args
        self.action_dim = action_dim
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)

        # Actor网络：输出k维评分均值
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1) # 变成非0且和为1.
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

    def act(self, state):
        action_mean = self.actor(state)  # 输出k维评分均值

        # 确保 action_mean 是一维的
        if action_mean.dim() > 1:
            action_mean = action_mean.squeeze()
        # 调试：检查 action_mean
        # print(f"ActorCritic act: action_mean shape: {action_mean.shape}, values: {action_mean.tolist()}")

        cov_mat = torch.diag(self.action_var).to(device)  # [k, k]
        dist = MultivariateNormal(action_mean, cov_mat)

        scores = action_mean
        action_logprob = dist.log_prob(scores)

        # action = dist.sample()  # 采样k维评分
        # action_logprob = dist.log_prob(action)
        state_val = self.critic(state)

        # return action.detach(), action_logprob.detach(), state_val.detach()
        return scores.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state, action):
        action_mean = self.actor(state)
        action_var = self.action_var.expand_as(action_mean)
        cov_mat = torch.diag_embed(action_var).to(device)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy


class ScoreAgent:
    def __init__(self, agent_id, args, state_dim, action_dim, lr_actor=0.001, lr_critic=0.001, gamma=0.7, K_epochs=5, eps_clip=0.2,
                 action_std_init=0.6):
        """
        初始化评分智能体
        :param agent_id: 智能体ID
        :param args: 配置参数
        :param state_dim: 状态维度（k * 2）
        :param lr_actor: Actor学习率
        :param lr_critic: Critic学习率
        :param gamma: 折扣因子
        :param K_epochs: 更新迭代次数
        :param eps_clip: PPO裁剪参数
        :param action_std_init: 初始动作标准差(原来是0.6)
        """
        self.agent_id = agent_id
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
            print("评分智能体的action_std已到达最小值: ", self.action_std)
        else:
            print("评分智能体的action_std衰减至: ", self.action_std)
        self.set_action_std(self.action_std)

    def score_clients(self, client_features):
        """
        为k个客户端打分
        :param client_features: k个客户端的特征列表
        :return: k个评分、动作对数概率、状态值
        """
        state = torch.FloatTensor(client_features).flatten().to(device)  # 展平为[k*2]维
        with torch.no_grad():
            action, action_logprob, state_val = self.policy_old.act(state)

        return action, action_logprob, state_val

    def remember(self, client_features, actions, logprobs, state_vals, rewards, done):
        state = torch.FloatTensor(client_features).flatten().to(device)
        self.buffer.states.append(state)
        self.buffer.actions.append(actions)
        self.buffer.logprobs.append(logprobs)
        self.buffer.state_values.append(state_vals)
        # self.buffer.rewards.append(rewards)
        # 聚合奖励为标量（取平均值）
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        self.buffer.rewards.append(avg_reward)
        self.buffer.is_terminals.append(done)

    def update(self):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(device)

        advantages = rewards.detach() - old_state_values.detach()

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)

            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        print(f"评分智能体{self.agent_id}更新完成！")
        self.policy_old.load_state_dict(self.policy.state_dict())
        print(f"评分智能体{self.agent_id}已更新目标网络!")
        self.buffer.clear()
        print(f"评分智能体{self.agent_id}已清空缓存区!")

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))