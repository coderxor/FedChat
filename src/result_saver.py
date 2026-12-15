import os
import datetime
import numpy as np
import json
import torch
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from collections import Counter
# import pandas as pd

class ResultSaver:
    def __init__(self, args):
        """
        使用给定参数初始化ResultSaver
        
        参数:
        -----------
        args : argparse.Namespace
            实验使用的参数
        """
        self.args = args
        
        # 为实验文件夹创建时间戳
        current_time = datetime.datetime.now()
        self.timestamp = current_time.strftime("%Y_%m%d_%H%M")
        
        # 创建结果目录结构
        self.result_dir = os.path.join("Result", self.timestamp)
        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)
            
        # 创建不同结果类型的子目录
        self.weights_dir = os.path.join(self.result_dir, "weights")
        self.metrics_dir = os.path.join(self.result_dir, "metrics")
        self.client_data_dir = os.path.join(self.result_dir, "client_data")
        self.plot = False
        
        for directory in [self.weights_dir, self.metrics_dir, self.client_data_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)
                
        # 保存实验配置
        self._save_config()
        
        # 初始化CSV文件
        self._init_csv_files()
        
    def _init_csv_files(self):
        """初始化CSV文件并写入表头"""
            
        # 权重CSV文件
        self.weights_csv_path = os.path.join(self.weights_dir, "aggregation_weights.csv")
        with open(self.weights_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'selected_clients', 'aggregation_weights'])

        # 训练指标CSV文件
        self.metrics_csv_path = os.path.join(self.metrics_dir, "training_metrics.csv")
        with open(self.metrics_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'epoch', 'accuracy', 'loss',
                'selection_reward', 'score_agent1_reward',
                'score_agent2_reward', 'score_agent3_reward',
                'fusion_reward'
            ])

        # 客户端数据分布CSV文件
        self.client_data_csv_path = os.path.join(self.client_data_dir, "client_data_distribution.csv")
        with open(self.client_data_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['client_id', 'dataset_size', 'label_distribution'])
        
    def _save_config(self):
        """将实验配置保存到JSON文件"""
        config = vars(self.args)
        config_path = os.path.join(self.result_dir, "config.json")
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
            
    def save_client_selection(self, epoch, selected_clients):
        """
        保存当前轮次的客户端选择情况
        
        参数:
        -----------
        epoch : int
            当前轮次号
        selected_clients : list
            被选中的客户端索引列表
        """
        # 将客户端选择追加到CSV文件
        with open(self.selection_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, str(selected_clients)])

    def save_client_data_distribution(self, client_id, dataset_size, label_distribution):
        """
        保存客户端的数据分布情况（数据集大小和标签分布）

        参数:
        -----------
        client_id : int
            客户端索引
        dataset_size : int
            客户端数据集大小
        label_distribution : dict
            标签分布，键为标签，值为样本数量
        """
        with open(self.client_data_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([client_id, dataset_size, str(label_distribution)])

        # 可视化标签分布
        # self._plot_label_distribution(client_id, label_distribution)
            
    def save_aggregation_weights(self, epoch, selected_clients, weights):
        """
        保存融合智能体为当前轮次分配的聚合权重
        
        参数:
        -----------
        epoch : int
            当前轮次号
        selected_clients : list
            被选中的客户端索引列表
        weights : list or tensor
            每个被选中客户端的聚合权重
        """
        # 转换张量为列表（如果需要）
        if isinstance(weights, torch.Tensor):
            weights = weights.detach().cpu().numpy().tolist()
            
        # 将权重追加到CSV文件
        with open(self.weights_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, str(selected_clients), str(weights)])
            
        # 创建可视化
        # self._plot_aggregation_weights(epoch, selected_clients, weights)

    def save_training_metrics(self, epoch, accuracy, loss):
        """
        保存当前轮次的训练指标

        参数:
        -----------
        epoch : int
            当前轮次号
        accuracy : float
            当前轮次后的测试准确率
        loss : float
            当前轮次后的测试损失
        """

        # 将指标追加到CSV文件
        with open(self.metrics_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, accuracy, loss
            ])

        # 更新和保存指标历史，用于绘图
        self._update_metrics_history(epoch, accuracy, loss)

    def save_final_client_accuracies(self, global_accuracy, client_accuracies):
        """
        保存最终的全局准确率和每个客户端的本地准确率

        参数:
        -----------
        global_accuracy : float
            最终全局模型的测试准确率
        client_accuracies : list
            每个客户端的最终本地准确率列表
        """
        with open(self.final_acc_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([global_accuracy, str(client_accuracies)])

        # 可视化最终准确率
        self._plot_final_accuracies(global_accuracy, client_accuracies)

    def _plot_label_distribution(self, client_id, label_distribution):
        """为客户端的标签分布创建条形图"""
        plt.figure(figsize=(8, 5))
        labels = list(label_distribution.keys())
        counts = list(label_distribution.values())
        plt.bar(labels, counts, color='lightgreen')

        plt.xlabel('标签')
        plt.ylabel('样本数量')
        plt.title(f'客户端 {client_id} 的标签分布')
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.savefig(os.path.join(self.client_data_dir, f"client_{client_id}_label_distribution.png"))
        plt.close()

    def _plot_pretrain_accuracies(self, global_accuracy, client_accuracies):
        """为预训练准确率创建条形图"""
        plt.figure(figsize=(10, 6))
        x = range(len(client_accuracies))
        plt.bar(x, client_accuracies, color='skyblue', label='客户端本地准确率')
        plt.axhline(y=global_accuracy, color='r', linestyle='--', label=f'全局准确率 ({global_accuracy:.4f})')

        plt.xlabel('客户端索引')
        plt.ylabel('准确率')
        plt.title('预训练后的全局和客户端准确率')
        plt.xticks(x)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.savefig(os.path.join(self.client_data_dir, "pretrain_accuracies.png"))
        plt.close()

    def _plot_final_accuracies(self, global_accuracy, client_accuracies):
        """为最终准确率创建条形图"""
        plt.figure(figsize=(10, 6))
        x = range(len(client_accuracies))
        plt.bar(x, client_accuracies, color='lightcoral', label='客户端本地准确率')
        plt.axhline(y=global_accuracy, color='b', linestyle='--', label=f'全局准确率 ({global_accuracy:.4f})')

        plt.xlabel('客户端索引')
        plt.ylabel('准确率')
        plt.title('最终全局和客户端准确率')
        plt.xticks(x)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.savefig(os.path.join(self.client_data_dir, "final_accuracies.png"))
        plt.close()

    def _update_metrics_history(self, epoch, accuracy, loss):
        """更新并保存指标历史，以便跟踪各轮次的进展"""
        history_path = os.path.join(self.metrics_dir, "history.json")
        
        # 初始化或加载现有历史
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
        else:
            history = {
                "epochs": [],
                "accuracy": [],
                "loss": [],
                "selection_reward": [],
                "score_agent1_reward": [],
                "score_agent2_reward": [],
                "score_agent3_reward": [],
                "fusion_reward": []
            }
            
        # 更新历史
        history["epochs"].append(epoch)
        history["accuracy"].append(accuracy)
        history["loss"].append(loss)
        
        # 保存更新后的历史，仅用于绘图
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=4)
            
        # 创建可视化
        # self._plot_metrics_history(history)
        
    def save_final_results(self, final_accuracy, final_loss, total_reward, client_accuracies):
        """
        保存实验的最终结果
        
        参数:
        -----------
        final_accuracy : float
            最终测试准确率
        final_loss : float
            最终测试损失
        total_reward : float
            所有轮次累积的总奖励
        """
        final_results_path = os.path.join(self.result_dir, "final_results.json")

        # 计算公平性指标
        fairness_metrics = self.calculate_fairness_metrics(client_accuracies)
        
        final_results = {
            "dataset": self.args.dataset,
            "model": self.args.model,
            "num_users": self.args.num_users,
            "epochs": self.args.epochs,
            "final_accuracy": final_accuracy,
            "final_loss": final_loss,
            "total_reward": total_reward,
            "timestamp": self.timestamp,
            "fairness_metrics": fairness_metrics
        }
        
        with open(final_results_path, 'w') as f:
            json.dump(final_results, f, indent=4)

    # 添加一个用于计算公平性指标的方法
    def calculate_fairness_metrics(self, client_accuracies):
        """
        计算客户端准确率的平均值、标准差、Gini 系数和最小准确率。

        参数:
        -----------
        client_accuracies : list
            客户端准确率的列表

        返回值:
        --------
        dict : 包含平均值、标准差、Gini 系数和最小准确率的字典
        """
        client_accuracies = np.array(client_accuracies)

        # 平均值
        mean_accuracy = np.mean(client_accuracies)

        # 标准差
        std_accuracy = np.std(client_accuracies)

        # Gini 系数
        def gini_coefficient(x):
            x = np.sort(x)              # 将准确率从小到大排序
            n = len(x)                  # 客户端数量
            cumulative = np.cumsum(x)   # 准确率的累积和（其实后续没用上）
            return (2 * np.sum((np.arange(1, n + 1) * x)) / (n * np.sum(x))) - (n + 1) / n

        # Gini 系数（想用的）
        def gini_coefficient_new(x, mu):
            x = np.sort(x)
            n = len(x)
            gini = 0
            for i in range(n):
                for j in range(n):
                    gini += abs(x[i] - x[j])
            gini = gini / (2 * n ** 2 * mu)
            return gini

        # gini = gini_coefficient(client_accuracies)
        gini = gini_coefficient_new(client_accuracies, mean_accuracy)

        # 最小准确率
        min_accuracy = np.min(client_accuracies)

        return {
            "mean_accuracy": float(mean_accuracy),  # 平均准确率
            "std_accuracy": float(std_accuracy),  # 准确率标准差
            "gini_coefficient": float(gini),  # Gini 系数，用于衡量分布的不均衡程度
            "min_accuracy": float(min_accuracy)  # 最低客户端准确率
        }

    def save_round_client_participation(self, epoch, client_selection_counts,
                                        save_name="round_client_participation.csv"):
        """
        保存每轮中每个客户端的参与次数到CSV文件。

        参数:
        -----------
        epoch : int
            当前轮次号
        client_selection_counts : list or np.ndarray
            每个客户端被选中的次数
        save_name : str
            保存的文件名，默认为 round_client_participation.csv
        """
        save_path = os.path.join(self.result_dir, save_name)
        file_exists = os.path.exists(save_path)

        with open(save_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                # 写入表头
                writer.writerow(['epoch'] + [f'client_{i}' for i in range(len(client_selection_counts))])
            # 写入当前轮次和每个客户端的参与次数
            writer.writerow([epoch] + [int(count) for count in client_selection_counts])


    def save_clean_client_accuracies_and_stats(self, client_accuracies, clean_client_ids, save_name="clean_client_accuracies.csv"):
        """
        保存未被加噪客户端的准确率，并计算Gini系数、最优/最差10%平均准确率。
        参数：
            client_accuracies (list): 所有客户端的准确率（顺序与client_id一致）
            clean_client_ids (list): 未被加噪的客户端ID列表
            save_name (str): 保存的文件名
        """
        import numpy as np
        import csv
        # 只保留未加噪客户端的准确率
        clean_accuracies = [client_accuracies[i] for i in clean_client_ids]
        clean_accuracies = np.array(clean_accuracies)
        mean_acc = float(np.mean(clean_accuracies))
        std_acc = float(np.std(clean_accuracies))
        n = len(clean_accuracies)
        # Gini系数
        def gini_coefficient(x):
            x = np.sort(x)
            n = len(x)
            mu = np.mean(x)
            gini = 0
            for i in range(n):
                for j in range(n):
                    gini += abs(x[i] - x[j])
            gini = gini / (2 * n ** 2 * mu) if mu > 0 else 0.0
            return gini
        gini = float(gini_coefficient(clean_accuracies))
        # 最优/最差10%
        top_n = max(1, int(n * 0.1))
        avg_top10 = float(np.mean(np.sort(clean_accuracies)[-top_n:]))
        avg_bottom10 = float(np.mean(np.sort(clean_accuracies)[:top_n]))
        # 保存
        save_path = os.path.join(self.client_data_dir, save_name)
        with open(save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['client_id', 'accuracy'])
            for idx, cid in enumerate(clean_client_ids):
                writer.writerow([cid, clean_accuracies[idx]])
            writer.writerow([])
            writer.writerow(['mean_accuracy', mean_acc])
            writer.writerow(['std_accuracy', std_acc])
            writer.writerow(['gini_coefficient', gini])
            writer.writerow(['avg_top10_percent_accuracy', avg_top10])
            writer.writerow(['avg_bottom10_percent_accuracy', avg_bottom10])

    def save_round_clean_client_stats(self, epoch, global_model_local_accuracies, clean_client_ids, save_name="round_clean_client_stats.csv"):
        """
        保存每轮全局模型在未加噪客户端本地数据集上的准确率及统计信息。
        参数：
            epoch (int): 当前轮次号
            global_model_local_accuracies (list): 全部客户端的全局模型本地准确率（顺序与client_id一致）
            clean_client_ids (list): 未被加噪的客户端ID列表
            save_name (str): 保存的文件名
        """
        import numpy as np
        import csv
        # 只保留未加噪客户端的准确率
        clean_accuracies = [global_model_local_accuracies[i] for i in clean_client_ids]
        clean_accuracies = np.array(clean_accuracies)
        mean_acc = float(np.mean(clean_accuracies))
        std_acc = float(np.std(clean_accuracies))
        n = len(clean_accuracies)
        # Gini系数
        def gini_coefficient(x):
            x = np.sort(x)
            n = len(x)
            mu = np.mean(x)
            gini = 0
            for i in range(n):
                for j in range(n):
                    gini += abs(x[i] - x[j])
            gini = gini / (2 * n ** 2 * mu) if mu > 0 else 0.0
            return gini
        gini = float(gini_coefficient(clean_accuracies))
        # 最优/最差10
        top_n = min(10, n)
        avg_top10 = float(np.mean(np.sort(clean_accuracies)[-top_n:]))
        avg_bottom10 = float(np.mean(np.sort(clean_accuracies)[:top_n]))
        # 保存
        save_path = os.path.join(self.client_data_dir, save_name)
        file_exists = os.path.exists(save_path)
        with open(save_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['epoch', 'client_id', 'accuracy', 'mean_accuracy', 'std_accuracy', 'gini_coefficient', 'avg_top10', 'avg_bottom10'])
            for idx, cid in enumerate(clean_client_ids):
                writer.writerow([epoch, cid, clean_accuracies[idx], mean_acc, std_acc, gini, avg_top10, avg_bottom10])

