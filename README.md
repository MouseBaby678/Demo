# Multimodal CNN -> Patient Graph -> GNN (AD Diagnosis Demo)

本项目是一个用于阿尔茨海默病（AD）诊断的多模态学习实验脚手架，核心流程为：

1) 多模态 CNN 编码（每个 modality 一个 1D CNN encoder）
2) 基于患者嵌入构建患者图（kNN + cosine 相似度）
3) 在图上做 GNN 分类（GraphConv）

该 demo 适配当前 `DATASET/` 中的表格特征数据（CSV + modality 词典），用于快速搭建与验证流程；你可以在此基础上替换更复杂的 CNN / 图构建 / GNN。

## 数据与格式（输入）

仓库已包含多个数据集，默认使用（ADNI）：

- `DATASET/ADNI/Select_NEW_AD_CN__ADNI_data.csv`
- `DATASET/ADNI/Select_NEW_AD_CN__ADNI_modal_feat_dict.npy`

`.npy` 文件保存 `modal_name -> 特征列名列表` 的映射，用于从 CSV 中切分出不同模态的输入。
当前数据属于表格特征，因此 CNN 使用 1D Conv 作为演示；若你有 3D MRI/PET 体素数据，可替换为 3D CNN。

数据要求：
- CSV 中必须包含 `LABEL` 列（整数标签，0 ~ num_classes-1）
- `.npy` 中的每个模态名都对应 CSV 里的列名列表

模态定义说明：
- 实际使用了哪些模态，完全由 `.npy` 里的键决定。
- 你可以用下面命令查看当前任务的模态列表：

```bash
python - <<'PY'
import numpy as np
path = "DATASET/ADNI/Select_NEW_AD_CN__ADNI_modal_feat_dict.npy"
modal_dict = np.load(path, allow_pickle=True).item()
print("modalities:", list(modal_dict.keys()))
PY
```

### 读取了哪些列？

本项目不会硬编码列名，而是从模态字典中读取列名列表：
- 每个模态对应一组特征列名（来自 `.npy`）。
- 读取 CSV 时，会按这些列名逐模态取子集。

你可以用下面命令查看“每个模态读了哪些列”（只示例前 10 个列名）：  

```bash
python - <<'PY'
import numpy as np
path = "DATASET/ADNI/Select_NEW_AD_CN__ADNI_modal_feat_dict.npy"
modal_dict = np.load(path, allow_pickle=True).item()
for m, cols in modal_dict.items():
    print(m, "num_cols=", len(cols), "cols_sample=", cols[:10])
PY
```

### 数据是多少维度？

维度说明：
- 每个样本在某个模态上的输入维度为该模态列数 `F_m`。
- 整体样本数为 `N`（CSV 行数）。

你可以用下面命令直接查看 `N` 和每个模态的 `F_m`：  

```bash
python - <<'PY'
import numpy as np
import pandas as pd
csv_path = "DATASET/ADNI/Select_NEW_AD_CN__ADNI_data.csv"
dict_path = "DATASET/ADNI/Select_NEW_AD_CN__ADNI_modal_feat_dict.npy"
df = pd.read_csv(csv_path)
modal_dict = np.load(dict_path, allow_pickle=True).item()
print("N =", len(df))
for m, cols in modal_dict.items():
    print(m, "F_m =", len(cols))
PY
```

## 数据视角的完整说明

### 1) 数据源与字段约定

- CSV 每一行代表一个样本（患者或受试者）。
- `LABEL` 列是分类标签，必须是整数且从 0 开始连续编码。
- 其余列为特征列，按模态分组。分组规则由 `.npy` 中的模态字典决定。

模态字典格式：
- `.npy` 保存的是一个 Python dict：`{modal_name: [feature_name_1, feature_name_2, ...]}`。
- 每个模态对应一组特征列名，模型会把它们作为一个输入模态。

### 2) 数据读取与校验

读取流程：
- `load_csv_data()` 读取 CSV。
- `load_modal_feature_dict()` 读取模态字典。

基础校验：
- CSV 中必须包含 `LABEL`。
- 模态字典中的每个特征列名必须在 CSV 里存在。
- 若有缺失列，会直接抛错，避免默默用错数据。

### 3) 按模态构建张量（核心输入）

构建逻辑：
- 对每个模态，从 CSV 中按列名取出特征子表。
- 转为 `float32` 的 `Tensor[N, F_m]`。
- 所有模态组成 `x_by_modal: Dict[str, Tensor]`。
- 标签列转为 `int64` 的 `Tensor[N]`。

输出数据结构：
- `x_by_modal["modal_A"]` 形状为 `[N, F_A]`
- `x_by_modal["modal_B"]` 形状为 `[N, F_B]`
- `y` 形状为 `[N]`

### 4) 数据划分（索引层面）

单次划分：
- `train_val_test_split()` 先打乱索引，再按比例切分。
- 输出 `train_idx / val_idx / test_idx`，均为索引数组。

K 折：
- `kfold_split()` 先打乱索引，再切成 k 份。
- 每次选择 1 份做验证，其余做训练。

注意事项：
- 如果 `k > n` 或比例导致空集会报错。
- 你可以通过 `seed` 控制划分可复现。

### 5) 数据进入模型的顺序

训练时的数据流顺序：
1) 用 `x_by_modal` 生成每个样本的模态编码（CNN）。
2) 将所有模态编码拼接成一个样本向量。
3) 计算所有样本的相似度并构建患者图。
4) 图上做 GNN 分类，输出每个样本的 logits。

这意味着：图是“样本级别”的，节点是样本，不是特征。

### 6) 常见数据问题与建议

数据问题：
- 标签不是从 0 开始连续编码会导致类别数计算错误。
- 模态字典与 CSV 列名不一致会直接报错。
- 缺失值会保留为 `NaN`，可能造成训练不稳定。

建议做法：
- 训练前先统一缺失值处理与数值缩放（当前代码未内置）。
- 如果某些模态特征量纲差异大，建议先做标准化。
- 如果标签类不平衡，建议记录类别分布做额外分析。

## 环境与依赖

建议使用 Python 3.9+，依赖见 `requirements.txt`：

```
numpy
pandas
torch
```

如需 GPU，请安装对应 CUDA 版本的 PyTorch。

## 运行（入口）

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

## 配置与超参（TrainConfig）

默认配置位于 `train.py`（`TrainConfig`）：

- `dataset` / `task`：数据集与任务名称（影响数据路径）
- `epochs` / `lr` / `lr_min` / `weight_decay`
- `hidden_dim` / `gnn_hidden_dim` / `gnn_layers` / `dropout`
- `k_neighbors`：患者图 kNN 的 k
- `train_ratio` / `val_ratio` / `kfold`
- `seed`：随机种子（用于打乱和可复现）
- `device`：计算设备（cuda/cpu）

## 评估指标（输出）

训练过程中会输出：

- Accuracy
- Macro-F1
- AUC（二分类直接 AUC，多分类使用 OVR macro 平均）

## 代码结构

- `data.py`：数据加载、按模态切分、随机打乱、单次划分和 K 折
- `models.py`：多模态 CNN 编码器 + GNN 分类器
- `graph.py`：患者图构建（kNN + cosine）
- `train.py`：训练与评估入口与默认超参

## 设计说明

- 每个 epoch 用当前 CNN embedding 重建患者图（动态图）
- GraphConv 使用行归一化的稠密邻接矩阵（演示用途）

## 详细流程（逐步输入/输出）

以下为一次训练（或一个 KFold 折）的完整数据流：

1) 读取数据与模态字典  
输入：`CSV` 文件路径 + `.npy` 模态字典路径  
输出：`pandas.DataFrame` + `modal_name -> feature_names`  
对应代码：`load_csv_data()` / `load_modal_feature_dict()`  

2) 构建多模态特征张量  
输入：`DataFrame` + `modal_dict`  
输出：  
- `x_by_modal`：`Dict[str, Tensor]`，每个模态一个 `Tensor[N, F_m]`  
- `y`：`Tensor[N]` 标签  
对应代码：`build_modal_tensors()`  

3) 划分训练/验证（单次）或 K 折  
输入：样本数 `n`，比例或 `kfold`  
输出：索引数组 `train_idx` / `val_idx`  
对应代码：`train_val_test_split()` 或 `kfold_split()`  

4) 多模态 CNN 编码  
输入：`x_by_modal`  
输出：`embeddings`，形状为 `Tensor[N, hidden_dim * num_modalities]`  
对应代码：`MultiModalCNN` / `ModalCNNEncoder`  

5) 构建患者图（kNN + 余弦相似度）  
输入：`embeddings`  
输出：`adj`（行归一化、对称、含自环的稠密邻接矩阵 `Tensor[N, N]`）  
对应代码：`build_knn_graph()`  

6) 图神经网络分类  
输入：`embeddings` + `adj`  
输出：`logits`（`Tensor[N, num_classes]`）  
对应代码：`GNNClassifier` / `MultiModalGraphModel`  

7) 计算训练与验证指标  
输入：`logits` + `y`  
输出：`ACC / Macro-F1 / AUC`  
对应代码：`eval_metrics()`  

8) 保存结果  
输入：最终统计结果  
输出：`RESULT/{dataset}/{task}/YYYYMMDD_HHMMSS.json`  
对应代码：`save_results()`  

## 结果文件说明

训练结束后会在 `RESULT/{dataset}/{task}/` 下保存一个 JSON：
- 文件名为当前时间：`YYYYMMDD_HHMMSS.json`
- 内容为 ACC/F1/AUC 的均值与标准差（单次划分时 Std 为 0）

## 常见问题

- 只有表格数据也能用吗？  
  可以。当前实现假设模态是“特征列集合”，并用 1D CNN 进行编码。

- 模态数量变化会影响模型吗？  
  会。模型输入维度为 `num_modalities * hidden_dim`，模态变多会线性增加输入维度。

## 可扩展方向（建议）

- 替换 CNN 为 3D CNN 或预训练 MRI/PET 特征提取器
- 使用稀疏图与 PyG/DGL 提升效率
- 添加早停、学习率调度、模型保存与日志
- 加入更严格的分层划分与统计检验

该 demo 仅用于流程演示，欢迎按实验需求替换具体模块。
