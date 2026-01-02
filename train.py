"""Training script for multimodal CNN -> patient graph -> GNN."""

import argparse
import json
import os
import random
import string
from datetime import datetime
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import build_modal_tensors, kfold_split, load_csv_data, load_modal_feature_dict, train_val_test_split
from graph import build_knn_graph
from models import MultiModalGraphModel


@dataclass
class TrainConfig:
    """训练配置参数"""
    dataset: str = 'TADPOLE'
    task: str = 'AD_CN_SMCI'
    seed: int = 42
    epochs: int = 100
    lr: float = 0.01
    lr_min: float = 1e-4
    weight_decay: float = 1e-4
    hidden_dim: int = 64
    gnn_hidden_dim: int = 64
    gnn_layers: int = 2
    dropout: float = 0.3
    k_neighbors: int = 10
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    kfold: int = 10
    use_scheduler: bool = True
    grad_clip: float = 1.8
    save_model: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    """设置随机种子以保证可复现性"""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset_paths(dataset: str, task: str, root_path: str) -> Tuple[str, str]:
    """根据数据集和任务获取数据文件路径"""
    dataset_config = {
        'TADPOLE': {
            'csv': 'DATASET/TADPOLE/{}_ADNI_processed_standard_data.csv',
            'dict': 'DATASET/TADPOLE/{}_ADNI_modal_feat_dict.npy'
        },
        'ADNI': {
            'csv': 'DATASET/ADNI/Select_NEW_{}__ADNI_data.csv',
            'dict': 'DATASET/ADNI/Select_NEW_{}__ADNI_modal_feat_dict.npy'
        },
        'ABIDE': {
            'csv': 'DATASET/ABIDE/ABIDE_processed_data_modal.csv',
            'dict': 'DATASET/ABIDE/ABIDE_modal_feat_dict.npy'
        },
        'ABIDE-5': {
            'csv': 'DATASET/ABIDE-5/ABIDE_processed_data_modal.csv',
            'dict': 'DATASET/ABIDE-5/ABIDE_modal_feat_dict.npy'
        }
    }
    
    if dataset not in dataset_config:
        raise ValueError(f"未知数据集: {dataset}, 支持的数据集: {list(dataset_config.keys())}")
    
    config = dataset_config[dataset]
    
    if dataset in ['ABIDE', 'ABIDE-5']:
        csv_path = os.path.join(root_path, config['csv'])
        dict_path = os.path.join(root_path, config['dict'])
    else:
        csv_path = os.path.join(root_path, config['csv'].format(task))
        dict_path = os.path.join(root_path, config['dict'].format(task))
    
    return csv_path, dict_path


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def f1_macro_from_cm(cm: np.ndarray) -> float:
    num_classes = cm.shape[0]
    f1s = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = (2 * tp + fp + fn)
        f1 = (2 * tp) / denom if denom > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = pos.sum()
    n_neg = neg.sum()
    if n_pos == 0 or n_neg == 0:
        return 0.0
    # Rank-based AUC (Mann-Whitney U)
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos_ranks = ranks[pos]
    auc = (pos_ranks.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def auc_ovr(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    aucs = []
    for c in range(num_classes):
        y_c = (y_true == c).astype(np.int64)
        auc = auc_binary(y_c, y_prob[:, c])
        if auc > 0:
            aucs.append(auc)
    return float(np.mean(aucs)) if aucs else 0.0


def eval_metrics(logits: torch.Tensor, y: torch.Tensor, num_classes: int) -> Dict[str, float]:
    """计算评估指标：准确率、F1、AUC"""
    probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
    y_true = y.detach().cpu().numpy()
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, num_classes)
    f1 = f1_macro_from_cm(cm)
    if num_classes == 2:
        auc = auc_binary(y_true, probs[:, 1])
    else:
        auc = auc_ovr(y_true, probs, num_classes)
    return {
        "acc": float((y_pred == y_true).mean()),
        "f1": f1,
        "auc": auc,
    }


@dataclass
class TrainResult:
    """单次训练的结果"""
    best_acc: float = 0.0
    best_auc: float = 0.0
    best_f1: float = 0.0
    best_model_state: Optional[Dict] = None


def run_one_split(
    x_by_modal: Dict[str, torch.Tensor],
    y: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    config: TrainConfig,
    modal_dims: Dict[str, int],
    num_classes: int,
    split_num: int = 0,
) -> TrainResult:
    """运行单次训练（单个fold）"""
    
    model = MultiModalGraphModel(
        modal_dims=modal_dims,
        hidden_dim=config.hidden_dim,
        gnn_hidden=config.gnn_hidden_dim,
        num_classes=num_classes,
        layers=config.gnn_layers,
        dropout=config.dropout,
    ).to(config.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    
    # 学习率调度器
    scheduler = None
    if config.use_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100, eta_min=config.lr_min
        )

    train_idx_t = torch.from_numpy(train_idx).to(config.device)
    val_idx_t = torch.from_numpy(val_idx).to(config.device)

    result = TrainResult()

    with tqdm(
        range(1, config.epochs + 1),
        total=config.epochs,
        desc=f'Split {split_num}',
        file=sys.stdout,
        dynamic_ncols=True,
    ) as pbar:
        for epoch in pbar:
            # ===== 训练阶段 =====
            model.train()
            
            # 构建患者图
            with torch.no_grad():
                embeddings = model.encode(x_by_modal)
                adj = build_knn_graph(embeddings, k=config.k_neighbors)

            logits = model(x_by_modal, adj)
            
            # 检查 NaN
            if torch.isnan(logits).any() or torch.isnan(adj).any():
                tqdm.write(f"Warning: NaN detected at epoch {epoch}, stopping training")
                break
            
            loss = loss_fn(logits[train_idx_t], y[train_idx_t])

            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, norm_type=2)
            
            optimizer.step()
            
            if scheduler:
                scheduler.step()

            # ===== 评估阶段 =====
            model.eval()
            with torch.no_grad():
                val_logits = model(x_by_modal, adj)
                val_metrics = eval_metrics(val_logits[val_idx_t], y[val_idx_t], num_classes)
                train_metrics = eval_metrics(logits[train_idx_t], y[train_idx_t], num_classes)

            # 更新最佳结果
            if val_metrics['acc'] > result.best_acc:
                result.best_acc = val_metrics['acc']
                result.best_auc = val_metrics['auc']
                result.best_f1 = val_metrics['f1']
                
                if config.save_model:
                    result.best_model_state = model.state_dict().copy()

            # 更新进度条
            pbar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Train_ACC': f"{train_metrics['acc']:.4f}",
                'Val_ACC': f"{val_metrics['acc']:.4f}",
                'Best_ACC': f"{result.best_acc:.4f}"
            })

    return result


def save_results(results: Dict, dataset: str, task: str, root_path: str) -> str:
    """保存训练结果到 JSON 文件"""
    # 使用当前时间生成文件名，方便查找
    rand_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    save_dir = os.path.join(root_path, f'RESULT/{dataset}/{task}')
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, f'{rand_str}.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return save_path


def main(config: TrainConfig) -> None:
    """主训练函数"""
    
    print(f"{'='*60}", flush=True)
    print(f"Dataset: {config.dataset} | Task: {config.task} | KNN: {config.k_neighbors}", flush=True)
    print(f"Device: {config.device} | Epochs: {config.epochs} | KFold: {config.kfold}", flush=True)
    print(f"{'='*60}", flush=True)
    
    set_seed(config.seed)
    
    # 获取数据路径
    root_path = os.path.dirname(os.path.abspath(__file__))
    csv_path, dict_path = get_dataset_paths(config.dataset, config.task, root_path)
    
    print(f"Loading data from: {csv_path}", flush=True)
    
    # 加载数据
    df = load_csv_data(csv_path)
    modal_dict = load_modal_feature_dict(dict_path)
    data = build_modal_tensors(df, modal_dict)

    n = data.y.shape[0]
    modal_dims: Dict[str, int] = {m: x.shape[1] for m, x in data.x_by_modal.items()}
    num_classes = int(data.y.max().item() + 1)
    
    print(f"Samples: {n} | Classes: {num_classes} | Modalities: {list(modal_dims.keys())}", flush=True)

    x_by_modal = {m: x.to(config.device) for m, x in data.x_by_modal.items()}
    y = data.y.to(config.device)
    
    # K-Fold 交叉验证
    if config.kfold and config.kfold >= 2:
        splits = kfold_split(n, config.kfold, config.seed)
        all_results: List[TrainResult] = []
        
        for i, (train_idx, val_idx) in enumerate(splits, start=1):
            print(f"\n{'='*40}", flush=True)
            print(f"Fold {i}/{config.kfold}", flush=True)
            print(f"{'='*40}", flush=True)
            
            result = run_one_split(
                x_by_modal, y, train_idx, val_idx, 
                config, modal_dims, num_classes, split_num=i
            )
            all_results.append(result)
            
            print(
                f"Fold {i} Best | ACC: {result.best_acc:.4f} | F1: {result.best_f1:.4f} | AUC: {result.best_auc:.4f}",
                flush=True,
            )
        
        # 计算统计量
        acc_list = [r.best_acc for r in all_results]
        auc_list = [r.best_auc for r in all_results]
        f1_list = [r.best_f1 for r in all_results]
        
        final_results = {
            'ACC': {'Mean': float(np.mean(acc_list)), 'Std': float(np.std(acc_list))},
            'AUC': {'Mean': float(np.mean(auc_list)), 'Std': float(np.std(auc_list))},
            'F1': {'Mean': float(np.mean(f1_list)), 'Std': float(np.std(f1_list))},
        }
        
        print(f"\n{'='*60}", flush=True)
        print("Final Results (KFold):", flush=True)
        print(f"ACC: {final_results['ACC']['Mean']:.4f} ± {final_results['ACC']['Std']:.4f}", flush=True)
        print(f"AUC: {final_results['AUC']['Mean']:.4f} ± {final_results['AUC']['Std']:.4f}", flush=True)
        print(f"F1:  {final_results['F1']['Mean']:.4f} ± {final_results['F1']['Std']:.4f}", flush=True)
        print(f"{'='*60}", flush=True)
        
    else:
        # 单次划分
        train_idx, val_idx, _ = train_val_test_split(n, config.train_ratio, config.val_ratio, config.seed)
        print("Single split training", flush=True)
        
        result = run_one_split(
            x_by_modal, y, train_idx, val_idx,
            config, modal_dims, num_classes, split_num=1
        )
        
        final_results = {
            'ACC': {'Mean': result.best_acc, 'Std': 0.0},
            'AUC': {'Mean': result.best_auc, 'Std': 0.0},
            'F1': {'Mean': result.best_f1, 'Std': 0.0},
        }
        
        print(f"\nFinal | ACC: {result.best_acc:.4f} | F1: {result.best_f1:.4f} | AUC: {result.best_auc:.4f}", flush=True)
    
    # 保存结果
    save_path = save_results(final_results, config.dataset, config.task, root_path)
    print(f"Results saved to: {save_path}", flush=True)


def parse_args() -> TrainConfig:
    """解析命令行参数并返回配置对象"""
    parser = argparse.ArgumentParser(description='Multimodal Graph Neural Network Training')
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='TADPOLE', 
                        choices=['TADPOLE', 'ADNI', 'ABIDE', 'ABIDE-5'],
                        help='Dataset to use')
    parser.add_argument('--task', type=str, default='AD_CN_SMCI', 
                        help='Task: AD_CN_SMCI, SMCI_PMCI, AD_CN, NC_ASD, etc.')
    
    # 训练参数
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lr-min", type=float, default=1e-4, help="Minimum LR for scheduler")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.8, help="Gradient clipping norm")
    
    # 模型参数
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--k-neighbors", type=int, default=10, help="kNN neighbors for patient graph")
    
    # 数据划分参数
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--kfold", type=int, default=10, help="k-fold cross validation (0 for single split)")
    
    # 其他参数
    parser.add_argument("--use-scheduler", action="store_true", default=True, 
                        help="Use CosineAnnealing LR scheduler")
    parser.add_argument("--no-scheduler", dest="use_scheduler", action="store_false")
    parser.add_argument("--save-model", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    # 转换为配置对象
    return TrainConfig(
        dataset=args.dataset,
        task=args.task,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_layers=args.gnn_layers,
        dropout=args.dropout,
        k_neighbors=args.k_neighbors,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        kfold=args.kfold,
        use_scheduler=args.use_scheduler,
        grad_clip=args.grad_clip,
        save_model=args.save_model,
        device=args.device,
    )


if __name__ == "__main__":
    config = parse_args()
    main(config)
