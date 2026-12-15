#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import argparse


def args_parser():
    parser = argparse.ArgumentParser()

    # federated arguments (Notation for the arguments followed from paper)
    parser.add_argument('--epochs', type=int, default=10,
                        help="number of rounds of training")
    parser.add_argument('--num_users', type=int, default=50,
                        help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.2,
                        help='the fraction of clients: C')
    parser.add_argument('--local_ep', type=int, default=10,
                        help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=10,
                        help="local batch size: B")
    parser.add_argument('--lr', type=float, default=0.01,
                        help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.5,
                        help='SGD momentum (default: 0.5)')

    # model arguments
    parser.add_argument('--model', type=str, default='mlp', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9,
                        help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to \
                        use for convolution')
    parser.add_argument('--num_channels', type=int, default=1, help="number \
                        of channels of imgs")
    parser.add_argument('--norm', type=str, default='batch_norm',
                        help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32,
                        help="number of filters for conv nets -- 32 for \
                        mini-imagenet, 64 for omiglot.")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than \
                        strided convolutions")

    # other arguments
    parser.add_argument('--dataset', type=str, default='cifar-10', help="name \
                        of dataset")
    parser.add_argument('--num_classes', type=int, default=10, help="number \
                        of classes")
    parser.add_argument('--gpu_id', default=None, help="To use cuda, set \
                        to a specific GPU ID. Default set to use CPU.")
    parser.add_argument('--optimizer', type=str, default='sgd', help="type \
                        of optimizer")
    parser.add_argument('--iid', type=int, default=1,
                        help='Default set to IID. Set to 0 for non-IID.')
    parser.add_argument('--unequal', type=int, default=0,
                        help='whether to use unequal data splits for  \
                        non-i.i.d setting (use 0 for equal splits)')
    parser.add_argument('--stopping_rounds', type=int, default=10,
                        help='rounds of early stopping')
    parser.add_argument('--verbose', type=int, default=1, help='verbose')
    parser.add_argument('--seed', type=int, default=1, help='random seed')

    #add arguments
    parser.add_argument('--non_iid_prob_class', type=float, default=0.7, help="non iid sampling prob for class")
    parser.add_argument('--alpha_dirichlet', type=float, default=10)
    parser.add_argument('--level_n_system', type=float, default=0.0, help="fraction of noisy clients")
    parser.add_argument('--level_n_lowerb', type=float, default=0.0, help="lower bound of noise level")
    parser.add_argument('--noise_type', type=str, default='symmetric', help='noise type of dataset')
    parser.add_argument('--train_mode', type=str, default='true', help='train mode of d3qn') #设置训练模式为True
    parser.add_argument('--max_episodes', type=int, default=1, help='training episodes of d3qn')
    parser.add_argument('--target_acc', type=float, default=0.8, help='target accuracy of cifar')
    parser.add_argument('--mu', type=float, default=0.01, help='heterogeneity of the system')
    parser.add_argument('--cluster_step', type=int, default=5, help='num of cluster frequency')
    parser.add_argument('--cred_num', type=int, default=3, help='cred of noise client')
    parser.add_argument('--cluster_method', type=str, default='hier', help='method of cluster')
    parser.add_argument('--max_words', type=int, default=10000, help='max words of imdb dataset')
    parser.add_argument('--RL_name', type=str, default='ddqn', help='only for favor')

    # 选择智能体/随机选择（默认随机选择）
    parser.add_argument('--selection_agent', type=int, default=0,
                        help='0 for random selection, 1 for PPO selection agent')
    # 是否使用性能评分智能体（默认不使用）
    parser.add_argument('--performance_agent', type=int, default=0,
                        help='0 for without scoring, 1 for PPO performance_agent')
    # 是否使用公平评分智能体（默认不使用）
    parser.add_argument('--fairness_agent', type=int, default=0,
                        help='0 for without scoring, 1 for PPO fairness agent')
    # 是否使用能耗评分智能体（默认不使用）
    parser.add_argument('--energy_agent', type=int, default=0,
                        help='0 for without scoring, 1 for PPO energy agent')
    # 融合智能体/按客户端大小分配聚合权重（默认按客户端大小）
    parser.add_argument('--fusion_agent', type=int, default=0,
                        help='0 for weights by dataset size, 1 for PPO fusion agent')

    # 性能评分智能体发送消息（默认不使用）
    parser.add_argument('--performance_agent_message', type=int, default=0,
                        help='0 for without message send, 1 for performance agent send')

    # 上一轮公平评分智能体发送消息（默认不使用）
    parser.add_argument('--fairness_agent_message', type=int, default=0,
                        help='0 for without message send, 1 for fairness agent send')

    # 上一轮能耗评分智能体发送消息（默认不使用）
    parser.add_argument('--energy_agent_message', type=int, default=0,
                        help='0 for without message send, 1 for energy agent send')

    # 新增参数：控制数据集划分模式
    parser.add_argument('--split_mode', type=int, default=0,
                        help='0 for single split, 1 for double split (first: num_users*frac without noise, second: num_users with noise)')

    # 性能评分智能体输入为声誉值（默认不使用）
    parser.add_argument('--performance_agent_reputation_input', type=int, default=0,
                        help='0 for default input, 1 for reputation value as input for performance agent')
    # 公平评分智能体输入为参与次数（默认不使用）
    parser.add_argument('--fairness_agent_participation_input', type=int, default=0,
                        help='0 for default input, 1 for participation count as input for fairness agent')

    parser.add_argument('--num_shards_per_client', type=int, default=2,
                        help='number of data shards (classes) assigned to each client in fair non-iid partition')

    parser.add_argument('--fair_partition', type=int, default=0,
                        help='0 for default non-iid, 1 for fair non-iid partition (each client gets n class shards)')

    # 保存指令运行的是哪个文件
    parser.add_argument('--run_file', type=str, default='fedchat_test02',
                        help='run file path:fedchat_test02')

    # 融合智能体的输入（客户端的损失值）
    parser.add_argument('--loss_input', type=int, default=0,
                        help='0 for default input, 1 for loss input')

    # 融合智能体输出为单一连续动作q值
    parser.add_argument('--q_fair', type=int, default=0,
                        help='0 for default weights, 1 for q value')

    # 选择智能体结束轮次（默认0表示立即结束）
    parser.add_argument('--selection_agent_end_round', type=int, default=2000,
                        help='round to end selection agent (0 means end immediately)')
    
    # 融合智能体启动轮次（默认0表示立即启动）
    parser.add_argument('--fusion_agent_start_round', type=int, default=0,
                        help='round to start fusion agent (0 means start immediately)')

    # 在 options.py 的 args_parser 函数中添加
    parser.add_argument('--performance_weight', type=float, default=1.0, help='Weight for performance agent scores')
    parser.add_argument('--fairness_weight', type=float, default=1.0, help='Weight for fairness agent scores')
    parser.add_argument('--energy_weight', type=float, default=1.0, help='Weight for energy agent scores')

    # q-FFL 相关参数
    parser.add_argument('--use_qffl', type=int, default=1, help='0 for default aggregation, 1 for q-FFL aggregation')
    parser.add_argument('--qffl_q', type=float, default=1.0, help='q-FFL fairness parameter (q >= 0, larger q means more fairness)')
    parser.add_argument('--qffl_epsilon', type=float, default=1e-8, help='q-FFL numerical stability parameter')

    args = parser.parse_args()
    return args
