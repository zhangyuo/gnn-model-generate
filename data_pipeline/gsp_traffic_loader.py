#!/usr/bin/env python
# coding:utf-8
"""
GSP-Traffic Dataset Loader and Analysis

数据集来源: https://github.com/rukumagai/GSP-Traffic-Dataset
格式: .npz 文件，每个城市一个文件
图结构: 节点=交叉口, 边=道路, 信号=车辆流量时间序列
"""
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

try:
    import torch
    from torch_geometric.data import Data, InMemoryDataset
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("Warning: torch_geometric not installed. PyG features disabled.")


# ============================================================
# 1. 下载数据集
# ============================================================
def download_gsp_traffic(save_dir: str = "data_pipeline/gsp_traffic"):
    """
    从 GitHub Releases 下载 GSP-Traffic 数据集。

    手动下载步骤:
      1. 访问 https://github.com/rukumagai/GSP-Traffic-Dataset/releases
      2. 下载 .zip 压缩包
      3. 解压到 save_dir 目录

    也可以使用以下命令自动克隆:
    """
    os.makedirs(save_dir, exist_ok=True)

    # 检查是否已有数据
    existing = glob.glob(os.path.join(save_dir, "**/*.npz"), recursive=True)
    if existing:
        print(f"已找到 {len(existing)} 个 .npz 文件，跳过下载。")
        return save_dir

    print("正在从 GitHub 克隆 GSP-Traffic 数据集...")
    clone_cmd = f"git clone https://github.com/rukumagai/GSP-Traffic-Dataset.git {save_dir}/repo"
    ret = os.system(clone_cmd)
    if ret != 0:
        print("自动克隆失败。请手动下载:")
        print("  1. https://github.com/rukumagai/GSP-Traffic-Dataset/releases")
        print(f"  2. 解压到 {save_dir}/")
    return save_dir


# ============================================================
# 2. 加载单个城市的 .npz 文件
# ============================================================
def load_city_graph(npz_path: str) -> Dict:
    """
    加载单个城市的图数据。

    返回字典包含:
      - W: 加权邻接矩阵 (N x N)
      - L: 图拉普拉斯矩阵 (N x N)
      - N: 节点数
      - T: 时间步数
      - data: 时变图信号 (N x T)，表示各交叉口车辆流量
      - pos: 节点坐标 (N x 2)，经纬度
    """
    npz = np.load(npz_path, allow_pickle=True)
    result = {}
    for key in npz.files:
        result[key] = npz[key]

    city_name = os.path.basename(npz_path).replace(".npz", "")
    result["city_name"] = city_name
    return result


# ============================================================
# 3. 加载所有城市并汇总
# ============================================================
def load_all_cities(data_dir: str) -> List[Dict]:
    """加载指定目录下所有 .npz 文件。"""
    npz_files = sorted(glob.glob(os.path.join(data_dir, "**/*.npz"), recursive=True))
    if not npz_files:
        raise FileNotFoundError(f"在 {data_dir} 中未找到 .npz 文件。请先下载数据集。")

    cities = []
    for f in npz_files:
        try:
            city = load_city_graph(f)
            cities.append(city)
        except Exception as e:
            print(f"加载 {f} 失败: {e}")
    print(f"共加载 {len(cities)} 个城市图数据。")
    return cities


# ============================================================
# 4. 转换为 PyTorch Geometric Data 对象
# ============================================================
def city_to_pyg_data(city: Dict, label: Optional[int] = None) -> "Data":
    """
    将单个城市图数据转换为 PyG Data 对象。

    节点特征: 使用时变流量信号 (N x T) 作为节点特征矩阵
    边: 从邻接矩阵 W 提取
    """
    if not HAS_PYG:
        raise ImportError("需要安装 torch_geometric")

    W = city["W"]
    if hasattr(W, "toarray"):  # 处理稀疏矩阵
        W = W.toarray() if hasattr(W, "toarray") else np.array(W)
    W = np.array(W, dtype=np.float32)

    # 提取边索引和边权重
    rows, cols = np.nonzero(W)
    edge_index = torch.tensor(np.array([rows, cols]), dtype=torch.long)
    edge_weight = torch.tensor(W[rows, cols], dtype=torch.float)

    # 节点特征: 时变交通流量信号 (N x T)
    signal_data = np.array(city["data"], dtype=np.float32)
    if signal_data.ndim == 1:
        signal_data = signal_data.reshape(-1, 1)
    x = torch.tensor(signal_data, dtype=torch.float)

    # 节点坐标
    pos = torch.tensor(np.array(city["pos"], dtype=np.float32))

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_weight.unsqueeze(-1),
        pos=pos,
        num_nodes=x.size(0),
    )

    if label is not None:
        data.y = torch.tensor([label], dtype=torch.long)

    return data


# ============================================================
# 5. 为 Graph Classification 构建标签
# ============================================================
def assign_traffic_labels(cities: List[Dict], n_classes: int = 3) -> List[int]:
    """
    基于城市平均交通流量，将城市分为 n_classes 类。

    策略: 计算每个城市的平均流量，用分位数划分等级
    这是一种合理的 graph-level label 构建方式。
    """
    avg_flows = []
    for city in cities:
        signal = np.array(city["data"], dtype=np.float64)
        avg_flows.append(np.mean(signal))

    avg_flows = np.array(avg_flows)
    quantiles = np.linspace(0, 100, n_classes + 1)
    thresholds = np.percentile(avg_flows, quantiles)

    labels = np.digitize(avg_flows, thresholds[1:-1])
    return labels.tolist()


# ============================================================
# 6. 数据集统计分析
# ============================================================
def analyze_dataset(cities: List[Dict]):
    """打印数据集的关键统计信息。"""
    print("=" * 60)
    print("GSP-Traffic Dataset 统计分析")
    print("=" * 60)
    print(f"城市总数: {len(cities)}")

    num_nodes = [int(np.array(c["N"]).item()) if np.array(c["N"]).ndim == 0
                 else int(c["N"]) for c in cities]
    print(f"\n节点数统计:")
    print(f"  最小: {min(num_nodes)}")
    print(f"  最大: {max(num_nodes)}")
    print(f"  平均: {np.mean(num_nodes):.1f}")
    print(f"  中位数: {np.median(num_nodes):.1f}")

    num_edges = []
    for c in cities:
        W = c["W"]
        if hasattr(W, "toarray"):
            W = W.toarray()
        W = np.array(W)
        num_edges.append(int(np.count_nonzero(W)))

    print(f"\n边数统计:")
    print(f"  最小: {min(num_edges)}")
    print(f"  最大: {max(num_edges)}")
    print(f"  平均: {np.mean(num_edges):.1f}")

    avg_flows = [np.mean(np.array(c["data"], dtype=np.float64)) for c in cities]
    print(f"\n平均交通流量统计:")
    print(f"  最小: {min(avg_flows):.2f}")
    print(f"  最大: {max(avg_flows):.2f}")
    print(f"  平均: {np.mean(avg_flows):.2f}")
    print("=" * 60)


# ============================================================
# 7. 可视化
# ============================================================
def visualize_city_graph(city: Dict, title: Optional[str] = None):
    """可视化单个城市的路网图。"""
    pos = np.array(city["pos"])
    W = city["W"]
    if hasattr(W, "toarray"):
        W = W.toarray()
    W = np.array(W)

    signal = np.array(city["data"], dtype=np.float64)
    avg_signal = np.mean(signal, axis=1) if signal.ndim == 2 else signal

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 左: 路网拓扑 + 流量热力图
    ax = axes[0]
    rows, cols = np.nonzero(W)
    for r, c in zip(rows, cols):
        ax.plot([pos[r, 0], pos[c, 0]], [pos[r, 1], pos[c, 1]],
                'k-', alpha=0.2, linewidth=0.5)
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=avg_signal, cmap='YlOrRd',
                    s=15, zorder=5)
    plt.colorbar(sc, ax=ax, label="Avg Traffic Flow")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title or city.get("city_name", "City"))

    # 右: 时变信号（随机选几个节点）
    ax = axes[1]
    if signal.ndim == 2:
        n_show = min(5, signal.shape[0])
        indices = np.random.choice(signal.shape[0], n_show, replace=False)
        for idx in indices:
            ax.plot(signal[idx, :], label=f"Node {idx}", alpha=0.7)
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Traffic Flow")
        ax.set_title("Time-Varying Signals (Sample Nodes)")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f"data_pipeline/gsp_traffic_{city.get('city_name', 'city')}.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图已保存: data_pipeline/gsp_traffic_{city.get('city_name', 'city')}.png")


# ============================================================
# 8. 完整 Pipeline: 加载 -> 分析 -> 转 PyG -> 分类数据集
# ============================================================
def build_classification_dataset(
    data_dir: str,
    n_classes: int = 3
) -> Tuple[List, List[int]]:
    """
    完整构建 graph classification 数据集。

    返回:
      - pyg_list: PyG Data 对象列表
      - labels: 对应的分类标签
    """
    cities = load_all_cities(data_dir)
    analyze_dataset(cities)

    labels = assign_traffic_labels(cities, n_classes=n_classes)
    print(f"\n标签分布 ({n_classes} 类):")
    for i in range(n_classes):
        count = labels.count(i)
        print(f"  Class {i}: {count} 个城市 ({100*count/len(labels):.1f}%)")

    if HAS_PYG:
        pyg_list = []
        for city, label in zip(cities, labels):
            data = city_to_pyg_data(city, label=label)
            pyg_list.append(data)
        print(f"\n已构建 {len(pyg_list)} 个 PyG Data 对象。")
        print(f"示例: {pyg_list[0]}")
        return pyg_list, labels
    else:
        print("torch_geometric 未安装，返回原始数据。")
        return cities, labels


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    DATA_DIR = "dataset/gsp_traffic"

    # Step 1: 下载（或检查已有数据）
    download_gsp_traffic(DATA_DIR)

    # Step 2: 构建分类数据集
    try:
        pyg_list, labels = build_classification_dataset(DATA_DIR, n_classes=3)

        # Step 3: 可视化前几个城市
        cities = load_all_cities(DATA_DIR)
        for city in cities[:3]:
            visualize_city_graph(city)
    except FileNotFoundError as e:
        print(f"\n{e}")
        print("请先下载数据集到指定目录。")
