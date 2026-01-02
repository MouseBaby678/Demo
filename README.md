# Multimodal CNN -> Patient Graph -> GNN (AD Diagnosis Demo)

本项目是一个用于阿尔茨海默病（AD）诊断的多模态学习实验脚手架，流程为：

1) 多模态 CNN 编码（每个 modality 一个 1D CNN encoder）
2) 基于患者嵌入构建患者图（kNN + cosine 相似度）
3) 在图上做 GNN 分类（GraphConv）

该 demo 适配当前 `data/` 中的表格特征数据（CSV + modality 词典），用于快速搭建与验证流程；你可以在此基础上替换更复杂的 CNN / 图构建 / GNN。

## 数据与格式

仓库已包含多个数据集，默认使用：

- `DATASET/ADNI/Select_NEW_AD_CN__ADNI_data.csv`
- `DATASET/ADNI/Select_NEW_AD_CN__ADNI_modal_feat_dict.npy`

`.npy` 文件保存 `modal_name -> 特征列名列表` 的映射，用于从 CSV 中切分出不同模态的输入。
当前数据属于表格特征，因此 CNN 使用 1D Conv 作为演示；若你有 3D MRI/PET 体素数据，可替换为 3D CNN。

## 环境与依赖

建议使用 Python 3.9+，依赖见 `requirements.txt`：

```
numpy
pandas
torch
```

如需 GPU，请安装对应 CUDA 版本的 PyTorch。

## 运行

单次划分训练：

```bash
python train.py --epochs 30 --k-neighbors 10
```

K 折交叉验证（5 折/10 折）：

```bash
python train.py --kfold 5
python train.py --kfold 10
```

默认设备会自动选择 CUDA（如果可用），也可以手动指定：

```bash
python train.py --device cuda
python train.py --device cpu
```

## 配置与超参

默认配置位于 `train.py`（`Paths` 与 `TrainConfig`）：

- `dataset_csv` / `modal_dict_npy`：数据路径
- `epochs` / `lr` / `weight_decay`
- `hidden_dim` / `gnn_hidden_dim` / `gnn_layers`
- `k_neighbors`：患者图 kNN 的 k
- `seed`：随机种子（用于打乱和可复现）

## 评估指标

训练过程中会输出：

- Accuracy
- Macro-F1
- AUC（二分类直接 AUC，多分类使用 OVR macro 平均）

## 代码结构

- `data.py`：数据加载、按模态切分、随机打乱、单次划分和 K 折
- `models.py`：多模态 CNN 编码器 + GNN 分类器
- `graph.py`：患者图构建（kNN + cosine）
- `train.py`：训练与评估入口
- `train.py`：默认超参与路径

## 设计说明

- 每个 epoch 用当前 CNN embedding 重建患者图（动态图）
- GraphConv 使用行归一化的稠密邻接矩阵（演示用途）

## 可扩展方向（建议）

- 替换 CNN 为 3D CNN 或预训练 MRI/PET 特征提取器
- 使用稀疏图与 PyG/DGL 提升效率
- 添加早停、学习率调度、模型保存与日志
- 加入更严格的分层划分与统计检验

该 demo 仅用于流程演示，欢迎按实验需求替换具体模块。
