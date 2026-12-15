# FedChat: Hierarchical Communication Framework for Multi-Objective Federated Learning

[![Python](https://img.shields.io/badge/Python-3.6+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.0+-orange.svg)](https://pytorch.org/)

## 📋 目录

- [项目简介](#-项目简介)
- [主要特性](#-主要特性)
- [系统架构](#️-系统架构)
- [环境要求](#-环境要求)
- [安装指南](#-安装指南)
- [使用方法](#-使用方法)
- [实验配置](#-实验配置)
- [项目结构](#-项目结构)
- [实验结果](#-实验结果)
- [引用](#-引用)
- [贡献](#-贡献)

## 🎯 项目简介

FedChat 是一个基于多智能体强化学习的联邦学习框架，通过引入多个专门的强化学习智能体来优化联邦学习过程中的客户端选择与模型聚合策略。本项目的核心功能包括：

- **智能客户端选择**：使用强化学习智能体动态选择参与训练的客户端。
- **多维度评分系统**：从性能、公平性、能耗三个维度对客户端进行评分。
- **自适应模型聚合**：由融合智能体动态调整客户端聚合权重，并支持 q-FFL 公平聚合。
- **噪声鲁棒性**：模拟带标签噪声的客户端，评估系统在脏标签场景下的鲁棒性。

## ✨ 主要特性

### 多智能体系统

- **选择智能体（Selection Agent）**：选择参与训练的客户端。
- **性能评分智能体（Performance Agent）**：评估客户端的模型性能。
- **公平性评分智能体（Fairness Agent）**：评估客户端间的公平性。
- **能耗评分智能体（Energy Agent）**：评估客户端的能耗效率。
- **融合智能体（Fusion Agent）**：动态调整客户端聚合权重。

### 数据集支持

论文实验中使用的数据集如下：

| 数据集 | `--dataset` 取值 | 任务 |
| --- | --- | --- |
| CIFAR-10 | `cifar10` | 图像分类（10 类） |
| CIFAR-100 | `cifar100` | 图像分类（100 类） |
| IMDB | `imdb` | 电影评论情感分析 |

### 模型支持

论文实验中使用的模型如下：

| `--model` 取值 | 适配数据集 |
| --- | --- |
| `resnet100` | cifar10 / cifar100 |
| `resnet50` | cifar10 / cifar100 |
| `resnet10` | cifar10 / cifar100 |
| `lstm` | imdb |

### 数据分布

- **IID 分布**：独立同分布。
- **Non-IID 分布**：基于 Dirichlet 分布的非独立同分布。
- **标签噪声模拟**：`add_noise()` 支持 `symmetric`（对称）与 `pairflip`（成对翻转）两种类型。

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                   联邦学习服务器                          │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │  选择智能体   │  │  评分智能体   │  │  融合智能体   │    │
│  │ (Selection)  │  │  (Scoring)   │  │  (Fusion)    │    │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘    │
│         └─────────────────┼─────────────────┘           │
│                    ┌──────▼──────┐                      │
│                    │  全局模型    │                      │
│                    └──────┬──────┘                      │
└───────────────────────────┼─────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
   ┌────▼────┐         ┌────▼────┐        ┌────▼────┐
   │客户端 1  │         │客户端 2  │   ...  │客户端 N  │
   │本地训练  │         │本地训练  │        │本地训练  │
   └─────────┘         └─────────┘        └─────────┘
```

## 🔧 环境要求

- Python 3.6+
- PyTorch 1.0+（含 `torchvision`）
- NumPy
- scikit-learn
- tqdm
- gym
- matplotlib
- Keras（仅用于加载 IMDB 数据集）

## 📦 安装指南

### 1. 克隆仓库

```bash
git clone ssh://git@nas.bingoxia.cn:62375/xor/researchcoding/fedchat.git
cd fedchat
```

> 若克隆时提示权限不足，请确认已在该 NAS 服务器（端口 62375）上配置好 SSH 公钥。

### 2. 安装依赖

```bash
pip install torch torchvision numpy scikit-learn tqdm gym keras matplotlib
```

### 3. 准备数据集

数据集会在首次运行时自动下载到 `../data/` 目录（代码中 `data_dir` 写死为运行目录**父级**下的 `data/...`）。请确保：

1. 运行目录的相对层级与 `../data/` 匹配；
2. 磁盘空间与网络充足。

## 🚀 使用方法

> 以下示例均在源码所在目录运行。若仓库采用 `src/` 子目录布局，请先 `cd src`；若为平铺结构，则在仓库根目录直接运行 `python main.py ...`。**由于 `--dataset`、`--model` 默认值不可用，所有命令都必须显式指定这两项。**

### 基本运行

```bash
python main.py --dataset cifar10 --model resnet10 --num_users 50 --epochs 100 --frac 0.2
```

### 启用多智能体系统

```bash
python main.py \
    --dataset cifar10 \
    --model resnet10 \
    --num_users 50 \
    --epochs 100 \
    --frac 0.2 \
    --selection_agent 1 \
    --performance_agent 1 \
    --fairness_agent 1 \
    --energy_agent 1 \
    --fusion_agent 1
```

### 配置 Non-IID 数据分布

```bash
python main.py \
    --dataset cifar100 \
    --model resnet50 \
    --num_users 50 \
    --num_classes 100 \
    --iid 0 \
    --non_iid_prob_class 0.7 \
    --alpha_dirichlet 10.0
```

### 添加噪声客户端

```bash
python main.py \
    --dataset cifar10 \
    --model resnet10 \
    --num_users 50 \
    --level_n_system 0.3 \
    --level_n_lowerb 0.1 \
    --noise_type symmetric
```

### 文本分类任务（IMDB）

```bash
python main.py \
    --dataset imdb \
    --model lstm \
    --num_users 50 \
    --max_words 10000 \
    --selection_agent 1 \
    --fusion_agent 1
```

## ⚙️ 实验配置

下表参数名与默认值均与 `options.py` 一一对齐。

### 联邦学习参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--epochs` | 全局训练轮数 | 10 |
| `--num_users` | 客户端总数 K | 50 |
| `--frac` | 每轮选择客户端比例 C | 0.2 |
| `--local_ep` | 本地训练轮数 E | 10 |
| `--local_bs` | 本地批次大小 B | 10 |
| `--lr` | 学习率 | 0.01 |
| `--momentum` | SGD 动量 | 0.5 |
| `--optimizer` | 优化器类型 | sgd |

### 模型与数据参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--model` | 模型名称；默认 `mlp` 在 `main.py` 中**未实现**，请显式指定 `resnet100` / `resnet50` / `resnet10` / `lstm` | mlp |
| `--dataset` | 数据集；默认 `cifar-10` 带连字符**无法被识别**，请显式指定 `cifar10` / `cifar100` / `imdb` | cifar-10 |
| `--num_classes` | 类别数（cifar10 为 10，cifar100 为 100） | 10 |
| `--iid` | 是否 IID（0/1） | 1 |
| `--unequal` | Non-IID 下是否使用不等量划分（0/1） | 0 |
| `--non_iid_prob_class` | Non-IID 类别采样概率 p | 0.7 |
| `--alpha_dirichlet` | Dirichlet 浓度参数 | 10 |
| `--split_mode` | 数据划分模式（0 单一划分 / 1 双划分） | 0 |
| `--fair_partition` | 公平 Non-IID 划分开关（0/1） | 0 |
| `--num_shards_per_client` | 公平划分下每客户端类别分片数 | 2 |
| `--max_words` | IMDB 词表上限 | 10000 |

### 噪声参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--level_n_system` | 噪声客户端比例 | 0.0 |
| `--level_n_lowerb` | 噪声水平下界 | 0.0 |
| `--noise_type` | 噪声类型，仅支持 `symmetric` / `pairflip` | symmetric |
| `--cred_num` | 噪声客户端声誉初值 | 3 |

### 智能体参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--selection_agent` | 启用选择智能体（0/1） | 0 |
| `--performance_agent` | 启用性能评分智能体（0/1） | 0 |
| `--fairness_agent` | 启用公平性评分智能体（0/1） | 0 |
| `--energy_agent` | 启用能耗评分智能体（0/1） | 0 |
| `--fusion_agent` | 启用融合智能体（0/1） | 0 |
| `--fusion_agent_start_round` | 融合智能体启动轮次（0 立即启动） | 0 |
| `--selection_agent_end_round` | 选择智能体结束轮次 | 2000 |
| `--performance_weight` | 性能维度融合权重 | 1.0 |
| `--fairness_weight` | 公平维度融合权重 | 1.0 |
| `--energy_weight` | 能耗维度融合权重 | 1.0 |

### 智能体通信与输入参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--performance_agent_message` | 性能智能体是否发送消息（0/1） | 0 |
| `--fairness_agent_message` | 公平智能体是否发送消息（0/1） | 0 |
| `--energy_agent_message` | 能耗智能体是否发送消息（0/1） | 0 |
| `--performance_agent_reputation_input` | 性能智能体以声誉值为输入（0/1） | 0 |
| `--fairness_agent_participation_input` | 公平智能体以参与次数为输入（0/1） | 0 |
| `--loss_input` | 融合智能体以损失值为输入（0/1） | 0 |
| `--q_fair` | 融合智能体输出单一连续动作 q 值（0/1） | 0 |

### q-FFL 聚合参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--use_qffl` | 是否使用 q-FFL 公平聚合（0/1） | 1 |
| `--qffl_q` | q-FFL 公平参数（q≥0，越大越偏公平） | 1.0 |
| `--qffl_epsilon` | q-FFL 数值稳定项 | 1e-8 |

### 强化学习与聚类相关参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--train_mode` | 训练模式 | true |
| `--max_episodes` | 训练 episodes | 1 |
| `--target_acc` | 早停目标准确率 | 0.8 |
| `--stopping_rounds` | 早停轮数 | 10 |
| `--mu` | 系统异构程度 | 0.01 |
| `--cluster_method` | 聚类方法 | hier |
| `--cluster_step` | 聚类频率 | 5 |
| `--run_file` | 记录本次运行对应的脚本名 | fedchat_test02 |

### 设备与随机性参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--gpu_id` | GPU 编号（None 表示使用 CPU） | None |
| `--seed` | 随机种子 | 1 |
| `--verbose` | 是否打印详细信息（0/1） | 1 |

### 完整示例

```bash
python main.py \
    --dataset cifar10 \
    --model resnet10 \
    --num_users 50 \
    --epochs 200 \
    --frac 0.2 \
    --local_ep 10 \
    --local_bs 32 \
    --lr 0.01 \
    --iid 0 \
    --non_iid_prob_class 0.7 \
    --alpha_dirichlet 10.0 \
    --level_n_system 0.2 \
    --level_n_lowerb 0.1 \
    --noise_type symmetric \
    --selection_agent 1 \
    --performance_agent 1 \
    --fairness_agent 1 \
    --energy_agent 1 \
    --fusion_agent 1 \
    --fusion_agent_start_round 10 \
    --performance_agent_message 1 \
    --fairness_agent_message 1 \
    --use_qffl 1 \
    --qffl_q 1.0 \
    --gpu_id 0 \
    --seed 42
```

## 📁 项目结构

```
fedchat/
├── src/                                   # 源代码目录（若为平铺结构则在根目录运行）
│   ├── main.py                            # 主程序入口（含模型分支、记录文件命名、融合奖励调用）
│   ├── options.py                         # 命令行参数解析
│   ├── models.py                          # 模型定义（ResNet / LSTM 等）
│   ├── utils.py                           # 数据集加载与聚合工具函数
│   ├── sampling.py                        # 数据采样与标签噪声注入
│   ├── model_update.py                    # 模型更新逻辑
│   ├── result_saver.py                    # 结果保存（生成 Result/<时间戳>/ 下的 CSV/JSON）
│   ├── experience_io.py                   # 经验回放 IO
│   ├── q_fair.py                          # 融合奖励计算（compute_fusion_reward，由 main.py 顶层导入）
│   └── RL/                                # 强化学习模块
│       ├── SelectionAgent/
│       │   └── select_agent.py            # 选择智能体
│       ├── ScoreAgents/
│       │   └── score_agent.py             # 评分智能体
│       ├── FusionAgent/
│       │   ├── fusion_agent.py            # 融合智能体
│       │   └── aggregation_weights_calculator.py  # 由评分计算聚合权重
│       └── score_rewards_compute.py       # 性能/公平/能耗奖励计算
├── fedppo_acc_record_<dataset>/           # main.py 训练过程记录（奖励 / 准确率）
│   ├── ini/                               # 预训练权重 .npz
│   ├── ppo_record_...                     # 训练过程记录（注意：无 .txt 后缀）
│   └── ppo_acc_episode_*.txt              # 每轮准确率记录（带 .txt 后缀）
├── Result/<时间戳>/                        # result_saver.py 生成的结构化结果
└── README.md
```

> 说明：融合奖励函数 `compute_fusion_reward` 由 `main.py` 从**顶层 `q_fair.py`** 导入，仓库中不存在 `RL/fusion_reward_compute.py`；`RL/` 目录的实际文件以 `main.py` 的 import 路径（`RL.score_rewards_compute`、`RL.SelectionAgent.select_agent`、`RL.ScoreAgents.score_agent`、`RL.FusionAgent.fusion_agent`、`RL.FusionAgent.aggregation_weights_calculator`）为准。

## 📊 实验结果

运行后会生成**两套**输出目录：

### 1. `fedppo_acc_record_<dataset>/`（由 `main.py` 写出）

- `ini/local_ini_2_<num_users>_<level_n_system>_<level_n_lowerb>.npz`：预训练权重与准确率。
- `ppo_record_noise_<...>_cluster_<...>`：多智能体训练过程记录（每轮奖励等）；**该文件名不带 `.txt` 后缀**。
- `ppo_acc_episode_<episode>_..._cluster_<...>.txt`：每轮准确率记录。

### 2. `Result/<时间戳>/`（由 `result_saver.py` 写出）

- `config.json`：本次实验的全部命令行配置。
- `weights/aggregation_weights.csv`：每轮各客户端聚合权重。
- `metrics/training_metrics.csv`：每轮准确率、损失及四类智能体奖励。
- `metrics/history.json`：训练指标历史（供绘图）。
- `client_data/client_data_distribution.csv`：客户端数据量与标签分布。
- `client_data/clean_client_accuracies.csv`：未加噪客户端准确率及统计（均值、标准差、Gini、Top/Bottom 10%）。
- `client_data/round_clean_client_stats.csv`：每轮未加噪客户端准确率统计。
- `round_client_participation.csv`：每轮各客户端被选中的次数。
- `final_results.json`：最终准确率 / 损失 / 累计奖励 / 公平性指标（均值、标准差、Gini 系数、最低准确率）。

## 📖 引用

如果本项目对你的研究有所帮助，请引用：

```bibtex
@article{xia2025fedchat,
  title   = {FedChat: Hierarchical Communication Framework for Multi-Objective Federated Learning},
  author  = {Xia, Bin and Fang, Nan and Cao, Junmin and Huang, Yue and Meng, Weizhi and Sun, Guozi},
  journal = {Tsinghua Science and Technology},
  year    = {2025}
}
```

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**注意**：本项目为学术研究代码，仅供学习和研究使用。
