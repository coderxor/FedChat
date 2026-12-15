#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
import torch
from torchvision import datasets, transforms
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal
from sampling import cifar_iid, cifar_noniid, iid_sampling, non_iid_dirichlet_sampling
import numpy as np
from PIL import Image
import os
# 暂时不用（2025_0506）
from keras.datasets import imdb
from keras.preprocessing.sequence import pad_sequences
# from torch.utils.data import TensorDataset, RandomSampler, DataLoader, SequentialSampler

# 获取数据集：返回训练集、测试集和用户分组
def get_dataset(args):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """
    
    if args.dataset == 'cifar10':
        data_dir = '../data/cifar10' # 数据目录：父目录下的 data/cifar10
        args.num_classes = 10        # 设置类别数为 10
        # 训练集变换：随机裁剪、水平翻转、归一化
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])],
        )
        # 测试集变换：仅归一化
        trans_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])],
        )
        # 加载 CIFAR-10 训练集和测试集
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=trans_train)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=trans_val)
        n_train = len(train_dataset)              # 训练集样本数
        y_train = np.array(train_dataset.targets) # 训练集标签
        # sample training data amongst users
        # 根据 IID 或 Non-IID 分配数据
        if args.iid:
            #sample IID user data from cifar
            # IID 分配：均匀随机分配
            user_groups = iid_sampling(n_train, args.num_users, args.seed)
        else:
            # Non-IID 分配：基于 Dirichlet 分布
            user_groups = non_iid_dirichlet_sampling(y_train, args.num_classes, args.non_iid_prob_class, args.num_users, args.seed, args.alpha_dirichlet)
        
    elif args.dataset == 'cifar100':
        data_dir = '../data/cifar100'
        # print("data_dir:",data_dir)
        args.num_classes = 100
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                 std=[0.267, 0.256, 0.276])],
        )
        trans_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                 std=[0.267, 0.256, 0.276])],
        )
        train_dataset = datasets.CIFAR100(data_dir, train=True, download=True, transform=trans_train)
        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True, transform=trans_val)
        n_train = len(train_dataset)
        y_train = np.array(train_dataset.targets)
        # sample training data amongst users
        if args.iid:
            #sample IID user data from cifar
            user_groups = iid_sampling(n_train, args.num_users, args.seed)
        else:
            user_groups = non_iid_dirichlet_sampling(y_train, args.num_classes, args.non_iid_prob_class, args.num_users, args.seed, args.alpha_dirichlet)


    elif args.dataset == 'clothing1m':
        # data_dir = '../data/clothing1m/'
        data_dir = '../data/clothing1m/'
        args.num_classes = 14
        args.model = 'resnet50'
        #对图像进行标准化处理
        trans_train = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        trans_val = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 9.406], std=[0.229, 0.224, 0.225])
        ])
        #这里下午是否可以做修改，直接噪声率直接混合数据集
        train_dataset = Clothing(data_dir, trans_train, "train", args.level_n_system)
        test_dataset = Clothing(data_dir, trans_val, "test", args.level_n_system)
        n_train = len(train_dataset)
        y_train = np.array(train_dataset.targets)
        if args.iid:
            #sample IID user data from cifar
            user_groups = iid_sampling(n_train, args.num_users, args.seed)
        else:
            user_groups = non_iid_dirichlet_sampling(y_train, args.num_classes, args.non_iid_prob_class, args.num_users, args.seed, args.alpha_dirichlet)
    
    #尝试导入emnist数据集
    elif args.dataset == 'emnist':
        data_dir = '../data/emnist'
        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
        train_dataset = datasets.EMNIST(data_dir, split="byclass", download=True, 
                                        train=True, transform=apply_transform)
        test_dataset = datasets.EMNIST(data_dir, split="byclass", download=True,
                                        train=False, transform=apply_transform)
        n_train = len(train_dataset)
        y_train = np.array(train_dataset.targets)
     # sample training data amongst users
        if args.iid:
            #sample IID user data from cifar
            user_groups = iid_sampling(n_train, args.num_users, args.seed)
        else:
            user_groups = non_iid_dirichlet_sampling(y_train, args.num_classes, args.non_iid_prob_class, args.num_users, args.seed, args.alpha_dirichlet)


    elif args.dataset == 'mnist' or args.dataset ==  'fmnist':
        if args.dataset == 'mnist':
            data_dir = '../data/mnist/'
        else:
            data_dir = '../data/fmnist/'

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        train_dataset = datasets.MNIST(data_dir, train=True, download=True,
                                       transform=apply_transform)

        test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                      transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                user_groups = mnist_noniid_unequal(train_dataset, args.num_users)
            else:
                # Chose euqal splits for every user
                user_groups = mnist_noniid(train_dataset, args.num_users)
    
    elif args.dataset == 'imdb':
        print("!!!!!!!!数据集是imdb")
        # 暂时不处理
        MAX_WORDS = 10000 
        MAX_LEN = 200 
        (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=MAX_WORDS)
        x_train = pad_sequences(x_train, maxlen=MAX_LEN, padding="post", truncating="post")
        x_test = pad_sequences(x_test, maxlen=MAX_LEN, padding="post", truncating="post")
        n_train = x_train.shape
        target_train = np.array(y_train)
        args.num_classes = 2
        # sample training data amongst users
        if args.iid:
            #sample IID user data from cifar
            user_groups = iid_sampling(n_train, args.num_users, args.seed)
        else:
            user_groups = non_iid_dirichlet_sampling(target_train, args.num_classes, args.non_iid_prob_class, args.num_users, args.seed, args.alpha_dirichlet)
        return x_train, y_train, x_test, y_test, user_groups
    
    else:
        exit('Error:unrecognized dataset')

    return train_dataset, test_dataset, user_groups


def average_weights(w, client_lens):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        w_avg[key] = w_avg[key] * client_lens[0]
        for i in range(1, len(w)):
            w_avg[key] = w_avg[key] + w[i][key] * client_lens[i]
        w_avg[key] = w_avg[key] / sum(client_lens)
    return w_avg

def weighted_aggregate(w, weights):
    """
    使用给定的权重聚合模型参数
    
    Args:
        w: 客户端模型参数列表
        weights: 客户端权重，和为1
        
    Returns:
        聚合后的模型参数
    """

    # 确保weights是数值列表
    if isinstance(weights, torch.Tensor):
        # 如果是张量，先确保它是一维的
        if len(weights.shape) > 1:
            weights = weights.squeeze()
        weights = weights.detach().cpu().numpy().tolist()
    
    # 确保weights是浮点数列表
    try:
        weights = [float(wt) for wt in weights]
    except (TypeError, ValueError) as e:
        print(f"Error converting weights: {weights}")
        print(f"Type: {type(weights)}")
        raise e
    
    # 检查weights和w的长度是否匹配
    if len(weights) != len(w):
        raise ValueError(f"权重数量 ({len(weights)}) 与客户端数量 ({len(w)}) 不匹配")
    
    # 初始化聚合模型
    w_avg = copy.deepcopy(w[0])
    
    # 应用权重聚合
    for key in w_avg.keys():
        w_avg[key] = w_avg[key] * weights[0]
        for i in range(1, len(w)):
            w_avg[key] = w_avg[key] + w[i][key] * weights[i]
    
    return w_avg


def weighted_aggregate_fusion(w, weights):
    """
    使用给定的权重聚合模型参数（安全版本）

    Args:
        w: 客户端模型参数列表
        weights: 客户端权重，和为1

    Returns:
        聚合后的模型参数
    """

    # 确保weights是数值列表
    if isinstance(weights, torch.Tensor):
        if len(weights.shape) > 1:
            weights = weights.squeeze()
        weights = weights.detach().cpu().numpy().tolist()

    try:
        weights = [float(wt) for wt in weights]
    except (TypeError, ValueError) as e:
        print(f"Error converting weights: {weights}")
        print(f"Type: {type(weights)}")
        raise e

    if len(weights) != len(w):
        raise ValueError(f"权重数量 ({len(weights)}) 与客户端数量 ({len(w)}) 不匹配")

    # 初始化结构模板
    w_avg = copy.deepcopy(w[0])

    # 安全聚合：先创建全0张量，逐个累加
    for key in w_avg.keys():
        weight_sum_key = torch.zeros_like(w_avg[key], dtype=torch.float)
        for i in range(len(w)):
            weight_sum_key += w[i][key] * weights[i]
        w_avg[key] = weight_sum_key

    return w_avg


def average_weights_avg(w, dataset_list):   #dataset_list中一次存储了每个参与训练的client的数据集大小
    """
    Returns the average of the weights.
    """
    #计算每个client对应的权重 dk/D
    w_dataset = np.array(dataset_list)/np.sum(np.array(dataset_list))

    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        weight_sum_key = torch.zeros_like(w_avg[key], dtype=torch.float)
        for i in range(0, len(w)):
            # weight_sum_key += w[i][key] * w_dataset[i]
            weight_sum_key += torch.mul(w[i][key], w_dataset[i])
        w_avg[key] = weight_sum_key
    return w_avg

# 新增的聚合函数，使用均匀权重
def average_weights_uniform(w, dataset_list):
    """
    使用均匀权重（1/客户端总数）聚合模型参数
    """
    num_clients = len(w)
    uniform_weight = 1 / num_clients
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        weight_sum_key = torch.zeros_like(w_avg[key], dtype=torch.float)
        for i in range(0, len(w)):
            weight_sum_key += torch.mul(w[i][key], uniform_weight)
        w_avg[key] = weight_sum_key
    return w_avg

def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model     : {args.model}')
    print(f'    dataset   : {args.dataset}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds   : {args.epochs}\n')

    print('    Federated parameters:')
    if args.iid:
        print('    IID')
    else:
        print('    Non-IID')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.local_ep}\n')
    return

def calculate_client_contributions(args, global_model, local_weights, test_dataset, device, selected_clients=None):
    """
    计算每个客户端的贡献值，即其本地更新对全局模型性能的影响
    
    参数:
    -----------
    args : argparse.Namespace
        实验参数
    global_model : nn.Module
        当前全局模型
    local_weights : list
        客户端本地模型权重列表
    test_dataset : torch.utils.data.Dataset
        用于评估模型性能的测试数据集
    device : str
        计算设备 ('cuda' 或 'cpu')
    selected_clients : list, optional
        被选中的客户端索引列表，默认为None（表示所有客户端）
    
    返回:
    --------
    contributions : list
        每个客户端的贡献值列表（性能提升）
    """
    # 导入测试函数
    from RL.SelectionAgent import test_inference, nlp_test_inference
    
    # 保存当前全局模型状态
    global_weights = copy.deepcopy(global_model.state_dict())
    
    # 在测试集上评估当前全局模型性能
    global_model.eval()
    if args.dataset == 'imdb':
        # 假设x_test和y_test在调用函数前已定义
        # 这里需要在调用此函数时传入x_test和y_test
        raise NotImplementedError("IMDB数据集的贡献值计算尚未实现")
    else:
        test_acc_pre, _ = test_inference(args, global_model, test_dataset)
    
    # 计算每个客户端的贡献值
    contributions = []
    
    # 如果没有指定选中的客户端，则评估所有客户端
    if selected_clients is None:
        selected_clients = list(range(len(local_weights)))
    
    for i, client_idx in enumerate(selected_clients):
        # 创建一个临时模型来应用客户端的更新
        temp_model = copy.deepcopy(global_model)
        temp_model.load_state_dict(local_weights[i])
        
        # 评估更新后的模型性能
        temp_model.eval()
        if args.dataset == 'imdb':
            # 同上，需要x_test和y_test
            pass
        else:
            test_acc_post, _ = test_inference(args, temp_model, test_dataset)
        
        # 计算贡献值（性能提升）
        contribution = test_acc_post - test_acc_pre
        contributions.append(contribution)
    
    # 恢复全局模型状态
    global_model.load_state_dict(global_weights)
    
    return contributions

def compute_clean_clients_gini(global_model_local_accuracies, clean_client_ids):
    """
    计算"干净客户端"的Gini系数
    :param global_model_local_accuracies:
    :param clean_client_ids:
    :return:
    """
    clean_accuracies = [global_model_local_accuracies[i] for i in clean_client_ids]
    clean_accuracies = np.array(clean_accuracies)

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

    return gini


def qffl_aggregate_weights(client_losses, client_dataset_sizes, q=1.0, epsilon=1e-8):
    """
    计算q-FFL算法的聚合权重
    
    Args:
        client_losses: 客户端损失值列表
        client_dataset_sizes: 客户端数据集大小列表
        q: q-FFL的公平性参数，q越大对公平性要求越严格
        epsilon: 数值稳定性参数，防止除零错误
    
    Returns:
        aggregation_weights: 聚合权重列表，和为1
    """
    import numpy as np
    
    # 转换为numpy数组
    client_losses = np.array(client_losses)
    client_dataset_sizes = np.array(client_dataset_sizes)
    
    # 计算数据量权重 p_i = |D_i| / |D|
    total_dataset_size = np.sum(client_dataset_sizes)
    data_weights = client_dataset_sizes / total_dataset_size
    
    # 计算 q-FFL 权重: w_i = p_i * f_i^q / sum(p_j * f_j^q)
    # 添加epsilon防止损失为0的情况
    adjusted_losses = np.maximum(client_losses, epsilon)
    
    # 计算 p_i * f_i^q
    weighted_losses = data_weights * np.power(adjusted_losses, q)
    
    # 归一化得到最终权重
    total_weighted_loss = np.sum(weighted_losses)
    aggregation_weights = weighted_losses / total_weighted_loss
    
    # 确保权重和为1（数值稳定性）
    aggregation_weights = aggregation_weights / np.sum(aggregation_weights)
    
    return aggregation_weights.tolist()


def qffl_aggregate_models(local_weights, client_losses, client_dataset_sizes, q=1.0, epsilon=1e-8):
    """
    使用q-FFL算法聚合客户端模型
    
    Args:
        local_weights: 客户端模型权重列表
        client_losses: 客户端损失值列表
        client_dataset_sizes: 客户端数据集大小列表
        q: q-FFL的公平性参数
        epsilon: 数值稳定性参数
    
    Returns:
        aggregated_weights: 聚合后的模型权重
    """
    # 计算q-FFL聚合权重
    aggregation_weights = qffl_aggregate_weights(
        client_losses, client_dataset_sizes, q, epsilon
    )
    
    # 使用计算得到的权重进行模型聚合
    aggregated_weights = weighted_aggregate_fusion(local_weights, aggregation_weights)
    
    return aggregated_weights

class Clothing(torch.utils.data.Dataset):
    def __init__(self, root, transform, mode, noise_rate):
        self.root = root
        self.transform = transform
        self.mode = mode
        self.noise_rate = noise_rate
        self.noisy_labels = {}  #将图像路径和噪声标签存储到根目录路径
        self.clean_labels = {}
        self.data = []  #用来存放图像数据
        self.targets = []


        with open(self.root + 'noisy_label_kv.txt', 'r') as f:
            lines = f.read().splitlines()
        for l in lines:
            entry = l.split()
            img_path = self.root + entry[0]
            self.noisy_labels[img_path] = int(entry[1])
        
        with open(self.root + 'clean_label_kv.txt', 'r') as f:
            lines = f.read().splitlines()
        for l in lines:
            entry = l.split()
            img_path = self.root + entry[0]
            self.clean_labels[img_path] = int(entry[1])
        
        if self.mode == 'train':    #此时加载的数据集本身就是混合了噪声的，所以理论上所有客户端都是噪声客户端
            with open(self.root + 'clean_train_key_list.txt', 'r') as f:
                lines_clean = f.read().splitlines()
            n_clean = len(lines_clean)
            for l in lines_clean:
                img_path = self.root + l
                self.data.append(img_path)
                target = self.clean_labels[img_path]
                self.targets.append(target)
            n_noise_need = 100000 - n_clean  #认为总样本数是100000
            with open(self.root + 'noisy_train_key_list.txt', 'r') as f:
                lines_noise = f.read().splitlines()
            n_noise = len(lines_noise)
            np.random.seed(13)
            subset_idx = np.random.choice(n_noise, n_noise_need, replace=False)
            for i in subset_idx:
                l = lines_noise[i]
                img_path = self.root + l
                self.data.append(img_path)
                target = self.noisy_labels[img_path]
                self.targets.append(target)   

        elif self.mode == 'minitrain':
            with open(self.root + 'noisy_train_key_list.txt', 'r') as f:
                lines = f.read().splitlines()
            n = len(lines)
            np.random.seed(13)
            subset_idx = np.random.choice(n, int(n/10), replace=False)
            for i in subset_idx:
                l = lines[i]
                img_path = self.root + l
                self.data.append(img_path)
                target = self.noisy_labels[img_path]
                self.targets.append(target)
        elif self.mode == 'test':
            with open(self.root + 'clean_test_key_list.txt', 'r') as f:
                lines = f.read().splitlines()
            for l in lines:
                img_path = self.root + l
                self.data.append(img_path)
                target = self.clean_labels[img_path]
                self.targets.append(target)
    
    def __getitem__(self, index):
        img_path = self.data[index]
        target = self.targets[index]
        image = Image.open(img_path).convert('RGB')
        img = self.transform(image)
        return img, target
    
    def __len__(self):
        return len(self.data)
            

            

