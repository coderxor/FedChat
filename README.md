# FedChat: Hierarchical Communication Framework for Multi-Objective Federated Learning

[![Python](https://img.shields.io/badge/Python-3.6+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.0+-orange.svg)](https://pytorch.org/)

## 📋 Table of Contents

- [Introduction](#-introduction)
- [Key Features](#-key-features)
- [System Architecture](#️-system-architecture)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Usage](#-usage)
- [Experiment Configuration](#-experiment-configuration)
- [Project Structure](#-project-structure)
- [Experimental Results](#-experimental-results)
- [Citation](#-citation)
- [Contributing](#-contributing)

## 🎯 Introduction

FedChat is a federated learning framework built on multi-agent reinforcement learning. It introduces multiple specialized reinforcement learning agents to optimize client selection and model aggregation strategies during the federated learning process. The core capabilities of this project include:

- **Intelligent Client Selection**: Uses a reinforcement learning agent to dynamically select participating clients for training.
- **Multi-Dimensional Scoring System**: Evaluates clients along three dimensions—performance, fairness, and energy consumption.
- **Adaptive Model Aggregation**: A fusion agent dynamically adjusts client aggregation weights and supports q-FFL fair aggregation.
- **Noise Robustness**: Simulates clients with label noise to evaluate system robustness under dirty-label scenarios.

## ✨ Key Features

### Multi-Agent System

- **Selection Agent**: Chooses clients that participate in training.
- **Performance Agent**: Evaluates the model performance of each client.
- **Fairness Agent**: Assesses fairness across clients.
- **Energy Agent**: Evaluates the energy efficiency of clients.
- **Fusion Agent**: Dynamically adjusts client aggregation weights.

### Supported Datasets

The datasets used in the paper experiments are as follows:

| Dataset | `--dataset` Value | Task |
| --- | --- | --- |
| CIFAR-10 | `cifar10` | Image classification (10 classes) |
| CIFAR-100 | `cifar100` | Image classification (100 classes) |
| IMDB | `imdb` | Movie review sentiment analysis |

### Supported Models

The models used in the paper experiments are as follows:

| `--model` Value | Compatible Datasets |
| --- | --- |
| `resnet100` | cifar10 / cifar100 |
| `resnet50` | cifar10 / cifar100 |
| `resnet10` | cifar10 / cifar100 |
| `lstm` | imdb |

### Data Distribution

- **IID Distribution**: Independent and identically distributed.
- **Non-IID Distribution**: Non-independent and non-identically distributed based on the Dirichlet distribution.
- **Label Noise Simulation**: `add_noise()` supports two types: `symmetric` and `pairflip`.

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│               Federated Learning Server                  │
├─────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │   Selection  │  │   Scoring    │  │    Fusion    │    │
│  │    Agent     │  │    Agents    │  │    Agent     │    │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘    │
│         └─────────────────┼─────────────────┘           │
│                    ┌──────▼──────┐                      │
│                    │Global Model  │                      │
│                    └──────┬──────┘                      │
└───────────────────────────┼─────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
   ┌────▼────┐         ┌────▼────┐        ┌────▼────┐
   │Client 1 │         │Client 2 │   ...  │Client N │
   │ Local   │         │ Local   │        │ Local   │
   │Training │         │Training │        │Training │
   └─────────┘         └─────────┘        └─────────┘
```

## 🔧 Requirements

- Python 3.6+
- PyTorch 1.0+ (with `torchvision`)
- NumPy
- scikit-learn
- tqdm
- gym
- matplotlib
- Keras (used only for loading the IMDB dataset)

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/coderxor/FedChat.git
cd fedchat
```

### 2. Install Dependencies

```bash
pip install torch torchvision numpy scikit-learn tqdm gym keras matplotlib
```

### 3. Prepare Datasets

Datasets are automatically downloaded to the `../data/` directory on the first run (the `data_dir` in the code is hardcoded as a path under the **parent** directory of the working directory). Please ensure that:

1. The relative path structure of the working directory is compatible with `../data/`;
2. Sufficient disk space and network connectivity are available.

## 🚀 Usage

> All examples below are run from the source code directory. If the repository uses a `src/` subdirectory layout, run `cd src` first; for a flat structure, run `python main.py ...` directly from the repository root. **Since the default values for `--dataset` and `--model` are not usable, all commands must explicitly specify both.**

### Basic Run

```bash
python main.py --dataset cifar10 --model resnet10 --num_users 50 --epochs 100 --frac 0.2
```

### Enable Multi-Agent System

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

### Configure Non-IID Data Distribution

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

### Add Noisy Clients

```bash
python main.py \
    --dataset cifar10 \
    --model resnet10 \
    --num_users 50 \
    --level_n_system 0.3 \
    --level_n_lowerb 0.1 \
    --noise_type symmetric
```

### Text Classification (IMDB)

```bash
python main.py \
    --dataset imdb \
    --model lstm \
    --num_users 50 \
    --max_words 10000 \
    --selection_agent 1 \
    --fusion_agent 1
```

## ⚙️ Experiment Configuration

All parameter names and default values in the tables below are aligned with `options.py`.

### Federated Learning Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--epochs` | Number of global training rounds | 10 |
| `--num_users` | Total number of clients K | 50 |
| `--frac` | Fraction of clients selected per round C | 0.2 |
| `--local_ep` | Number of local training epochs E | 10 |
| `--local_bs` | Local batch size B | 10 |
| `--lr` | Learning rate | 0.01 |
| `--momentum` | SGD momentum | 0.5 |
| `--optimizer` | Optimizer type | sgd |

### Model and Data Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--model` | Model name; the default `mlp` is **not implemented** in `main.py`. Please explicitly specify `resnet100` / `resnet50` / `resnet10` / `lstm` | mlp |
| `--dataset` | Dataset; the default `cifar-10` (with hyphen) **cannot be recognized**. Please explicitly specify `cifar10` / `cifar100` / `imdb` | cifar-10 |
| `--num_classes` | Number of classes (10 for cifar10, 100 for cifar100) | 10 |
| `--iid` | Whether to use IID (0/1) | 1 |
| `--unequal` | Whether to use unequal partitioning under Non-IID (0/1) | 0 |
| `--non_iid_prob_class` | Class sampling probability p for Non-IID | 0.7 |
| `--alpha_dirichlet` | Dirichlet concentration parameter | 10 |
| `--split_mode` | Data split mode (0 single split / 1 dual split) | 0 |
| `--fair_partition` | Fair Non-IID partitioning toggle (0/1) | 0 |
| `--num_shards_per_client` | Number of class shards per client under fair partitioning | 2 |
| `--max_words` | Vocabulary size limit for IMDB | 10000 |

### Noise Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--level_n_system` | Proportion of noisy clients | 0.0 |
| `--level_n_lowerb` | Lower bound of noise level | 0.0 |
| `--noise_type` | Noise type; only `symmetric` / `pairflip` are supported | symmetric |
| `--cred_num` | Initial reputation value for noisy clients | 3 |

### Agent Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--selection_agent` | Enable selection agent (0/1) | 0 |
| `--performance_agent` | Enable performance scoring agent (0/1) | 0 |
| `--fairness_agent` | Enable fairness scoring agent (0/1) | 0 |
| `--energy_agent` | Enable energy scoring agent (0/1) | 0 |
| `--fusion_agent` | Enable fusion agent (0/1) | 0 |
| `--fusion_agent_start_round` | Round at which the fusion agent starts (0 for immediate) | 0 |
| `--selection_agent_end_round` | Round at which the selection agent stops | 2000 |
| `--performance_weight` | Fusion weight for the performance dimension | 1.0 |
| `--fairness_weight` | Fusion weight for the fairness dimension | 1.0 |
| `--energy_weight` | Fusion weight for the energy dimension | 1.0 |

### Agent Communication and Input Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--performance_agent_message` | Whether the performance agent sends messages (0/1) | 0 |
| `--fairness_agent_message` | Whether the fairness agent sends messages (0/1) | 0 |
| `--energy_agent_message` | Whether the energy agent sends messages (0/1) | 0 |
| `--performance_agent_reputation_input` | Use reputation value as input for the performance agent (0/1) | 0 |
| `--fairness_agent_participation_input` | Use participation count as input for the fairness agent (0/1) | 0 |
| `--loss_input` | Use loss value as input for the fusion agent (0/1) | 0 |
| `--q_fair` | Fusion agent outputs a single continuous action q value (0/1) | 0 |

### q-FFL Aggregation Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--use_qffl` | Whether to use q-FFL fair aggregation (0/1) | 1 |
| `--qffl_q` | q-FFL fairness parameter (q≥0; larger values prioritize fairness more) | 1.0 |
| `--qffl_epsilon` | q-FFL numerical stability term | 1e-8 |

### Reinforcement Learning and Clustering Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--train_mode` | Training mode | true |
| `--max_episodes` | Number of training episodes | 1 |
| `--target_acc` | Target accuracy for early stopping | 0.8 |
| `--stopping_rounds` | Number of rounds for early stopping | 10 |
| `--mu` | System heterogeneity degree | 0.01 |
| `--cluster_method` | Clustering method | hier |
| `--cluster_step` | Clustering frequency | 5 |
| `--run_file` | Script name for recording the current run | fedchat_test02 |

### Device and Randomness Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `--gpu_id` | GPU ID (None to use CPU) | None |
| `--seed` | Random seed | 1 |
| `--verbose` | Whether to print detailed information (0/1) | 1 |

### Full Example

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

## 📁 Project Structure

```
fedchat/
├── src/                                   # Source code directory (if flat layout, run from root)
│   ├── main.py                            # Main entry point (model dispatch, record file naming, fusion reward invocation)
│   ├── options.py                         # Command-line argument parser
│   ├── models.py                          # Model definitions (ResNet / LSTM, etc.)
│   ├── utils.py                           # Dataset loading and aggregation utilities
│   ├── sampling.py                        # Data sampling and label noise injection
│   ├── model_update.py                    # Model update logic
│   ├── result_saver.py                    # Result saving (generates CSV/JSON under Result/<timestamp>/)
│   ├── experience_io.py                   # Experience replay I/O
│   ├── q_fair.py                          # Fusion reward computation (compute_fusion_reward, imported at top level by main.py)
│   └── RL/                                # Reinforcement learning module
│       ├── SelectionAgent/
│       │   └── select_agent.py            # Selection agent
│       ├── ScoreAgents/
│       │   └── score_agent.py             # Scoring agents
│       ├── FusionAgent/
│       │   ├── fusion_agent.py            # Fusion agent
│       │   └── aggregation_weights_calculator.py  # Compute aggregation weights from scores
│       └── score_rewards_compute.py       # Performance / fairness / energy reward computation
├── fedppo_acc_record_<dataset>/           # Training process records from main.py (rewards / accuracy)
│   ├── ini/                               # Pre-trained weight .npz files
│   ├── ppo_record_...                     # Training process records (Note: no .txt extension)
│   └── ppo_acc_episode_*.txt              # Per-episode accuracy records (.txt extension)
├── Result/<timestamp>/                    # Structured results generated by result_saver.py
└── README.md
```

## 📊 Experimental Results

After each run, **two sets** of output directories are generated:

### 1. `fedppo_acc_record_<dataset>/` (written by `main.py`)

- `ini/local_ini_2_<num_users>_<level_n_system>_<level_n_lowerb>.npz`: Pre-trained weights and accuracy.
- `ppo_record_noise_<...>_cluster_<...>`: Multi-agent training process records (per-round rewards, etc.); **this filename does not carry a `.txt` extension**.
- `ppo_acc_episode_<episode>_..._cluster_<...>.txt`: Per-episode accuracy records.

### 2. `Result/<timestamp>/` (written by `result_saver.py`)

- `config.json`: All command-line configurations for the current experiment.
- `weights/aggregation_weights.csv`: Aggregation weights for each client per round.
- `metrics/training_metrics.csv`: Per-round accuracy, loss, and four agent reward values.
- `metrics/history.json`: Training metric history (for plotting).
- `client_data/client_data_distribution.csv`: Client data sizes and label distributions.
- `client_data/clean_client_accuracies.csv`: Accuracies of non-noisy clients with summary statistics (mean, std, Gini, Top/Bottom 10%).
- `client_data/round_clean_client_stats.csv`: Per-round accuracy statistics for non-noisy clients.
- `round_client_participation.csv`: Number of times each client was selected per round.
- `final_results.json`: Final accuracy / loss / cumulative reward / fairness metrics (mean, std, Gini coefficient, minimum accuracy).

## 📖 Citation

If this project is useful for your research, please cite:

```bibtex
@article{xia2025fedchat,
  title   = {FedChat: Hierarchical Communication Framework for Multi-Objective Federated Learning},
  author  = {Xia, Bin and Fang, Nan and Cao, Junmin and Huang, Yue and Meng, Weizhi and Sun, Guozi},
  journal = {Tsinghua Science and Technology},
  year    = {2025}
}
```

## 🤝 Contributing

Issues and Pull Requests are welcome!

---

**Note**: This project is academic research code, intended for learning and research purposes only.
