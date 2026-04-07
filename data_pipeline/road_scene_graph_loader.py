#!/usr/bin/env python
# coding:utf-8
"""
Road Scene Graph Dataset Loader and Analysis

场景图: 节点=检测到的对象(车辆/行人/交通信号), 边=语义关系(跟随/等待/通过)
数据源:
  - roadscene2vec: https://github.com/AICPS/roadscene2vec
  - nuScenes Knowledge Graph: https://github.com/boschresearch/nuScenes_Knowledge_Graph
  - 也可基于 nuScenes/CARLA 自行构建

本文件提供:
  1. 从 roadscene2vec 项目加载现成场景图
  2. 从 nuScenes 原始数据自行构建简单场景图的 pipeline
  3. 合成数据生成（用于快速测试 pipeline）
"""
import os
import json
import pickle
import numpy as np
from typing import List, Dict, Optional, Tuple

try:
    import torch
    from torch_geometric.data import Data
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("Warning: torch_geometric not installed.")


# ============================================================
# Part A: 从 roadscene2vec 加载数据
# ============================================================

def download_roadscene2vec(save_dir: str = "data_pipeline/road_scene_graph"):
    """
    克隆 roadscene2vec 项目，其中包含场景图提取工具和示例数据。

    项目地址: https://github.com/AICPS/roadscene2vec
    """
    os.makedirs(save_dir, exist_ok=True)
    repo_dir = os.path.join(save_dir, "roadscene2vec")

    if os.path.exists(repo_dir):
        print("roadscene2vec 仓库已存在，跳过克隆。")
        return repo_dir

    print("正在克隆 roadscene2vec...")
    ret = os.system(f"git clone https://github.com/AICPS/roadscene2vec.git {repo_dir}")
    if ret != 0:
        print("克隆失败。请手动下载:")
        print("  git clone https://github.com/AICPS/roadscene2vec.git")
    return repo_dir


def load_roadscene2vec_graphs(
    data_dir: str,
    max_samples: Optional[int] = None
) -> List[Dict]:
    """
    加载 roadscene2vec 生成的场景图 pickle 文件。

    每个场景图包含:
      - nodes: 检测到的对象列表 (类型 + 属性)
      - edges: 对象间关系 (source, target, relation_type)
    """
    pkl_files = []
    for root, dirs, files in os.walk(data_dir):
        for f in sorted(files):
            if f.endswith((".pkl", ".pickle")):
                pkl_files.append(os.path.join(root, f))

    if not pkl_files:
        print(f"在 {data_dir} 中未找到 .pkl 文件。")
        return []

    if max_samples:
        pkl_files = pkl_files[:max_samples]

    graphs = []
    for f in pkl_files:
        try:
            with open(f, "rb") as fp:
                data = pickle.load(fp)
            graphs.append(data)
        except Exception as e:
            print(f"加载 {f} 失败: {e}")

    print(f"已加载 {len(graphs)} 个场景图。")
    return graphs


# ============================================================
# Part B: 从 nuScenes 数据自行构建场景图
# ============================================================

# 对象类型和关系类型的定义
OBJECT_TYPES = [
    "car", "truck", "bus", "trailer", "motorcycle",
    "bicycle", "pedestrian", "traffic_cone", "barrier"
]
OBJECT_TYPE_TO_ID = {t: i for i, t in enumerate(OBJECT_TYPES)}

RELATION_TYPES = [
    "near",           # 距离 < 阈值
    "following",      # 同车道、同方向、前方
    "approaching",    # 距离在减小
    "oncoming",       # 同车道、相反方向
    "crossing",       # 路径交叉
    "stationary",     # 相对静止
]
RELATION_TYPE_TO_ID = {r: i for i, r in enumerate(RELATION_TYPES)}


def build_scene_graph_from_annotations(
    objects: List[Dict],
    distance_threshold: float = 15.0,
) -> Dict:
    """
    从对象标注列表构建场景图。

    每个 object 需要包含:
      - type: str (如 "car", "pedestrian")
      - position: [x, y] 或 [x, y, z]
      - velocity: [vx, vy] (可选)
      - heading: float (可选, 弧度)

    返回场景图字典:
      - node_types: 节点类型 ID 列表
      - node_features: 节点特征矩阵 (N x D)
      - edges: 边列表 [(src, dst, relation_type_id), ...]
    """
    n = len(objects)
    node_types = []
    node_features = []

    for obj in objects:
        # 类型编码
        obj_type = obj.get("type", "car").lower()
        type_id = OBJECT_TYPE_TO_ID.get(obj_type, 0)
        node_types.append(type_id)

        # 特征: [x, y, vx, vy, heading, type_one_hot...]
        pos = obj.get("position", [0, 0])
        vel = obj.get("velocity", [0, 0])
        heading = obj.get("heading", 0.0)

        feat = list(pos[:2]) + list(vel[:2]) + [heading]
        # one-hot 类型编码
        type_onehot = [0.0] * len(OBJECT_TYPES)
        type_onehot[type_id] = 1.0
        feat.extend(type_onehot)
        node_features.append(feat)

    node_features = np.array(node_features, dtype=np.float32)

    # 构建边: 基于距离和简单规则
    edges = []
    positions = np.array([obj.get("position", [0, 0])[:2] for obj in objects],
                         dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(positions[i] - positions[j])
            if dist > distance_threshold:
                continue

            # 确定关系类型
            relation = determine_relation(objects[i], objects[j], dist)
            rel_id = RELATION_TYPE_TO_ID.get(relation, 0)
            edges.append((i, j, rel_id))
            edges.append((j, i, rel_id))  # 双向

    return {
        "node_types": node_types,
        "node_features": node_features,
        "edges": edges,
        "num_nodes": n,
    }


def determine_relation(obj_a: Dict, obj_b: Dict, dist: float) -> str:
    """基于简单规则确定两个对象间的关系。"""
    vel_a = np.array(obj_a.get("velocity", [0, 0])[:2])
    vel_b = np.array(obj_b.get("velocity", [0, 0])[:2])

    speed_a = np.linalg.norm(vel_a)
    speed_b = np.linalg.norm(vel_b)

    # 双方都静止
    if speed_a < 0.5 and speed_b < 0.5:
        return "stationary"

    # 速度方向相似 -> following
    if speed_a > 0.5 and speed_b > 0.5:
        cos_sim = np.dot(vel_a, vel_b) / (speed_a * speed_b + 1e-6)
        if cos_sim > 0.8:
            return "following"
        elif cos_sim < -0.5:
            return "oncoming"
        else:
            return "crossing"

    # 一方在移动，接近对方 -> approaching
    pos_a = np.array(obj_a.get("position", [0, 0])[:2])
    pos_b = np.array(obj_b.get("position", [0, 0])[:2])
    direction = pos_b - pos_a
    if speed_a > 0.5 and np.dot(vel_a, direction) > 0:
        return "approaching"

    return "near"


# ============================================================
# Part C: 合成场景图数据（用于测试 pipeline）
# ============================================================

def generate_synthetic_scene_graphs(
    n_graphs: int = 200,
    n_classes: int = 3,
    seed: int = 42,
) -> Tuple[List[Dict], List[int]]:
    """
    生成合成场景图数据，模拟不同交通场景类型。

    场景类型:
      - Class 0: 稀疏场景 (少量车辆，较少交互)
      - Class 1: 中等场景 (适中密度)
      - Class 2: 密集场景 (多车辆，复杂交互)

    适合用于:
      - 验证 graph classification pipeline
      - 测试 GNN 模型是否能学到区分不同场景的特征
    """
    rng = np.random.RandomState(seed)
    graphs = []
    labels = []

    for i in range(n_graphs):
        cls = i % n_classes
        labels.append(cls)

        # 不同类别的场景参数
        if cls == 0:  # 稀疏
            n_objects = rng.randint(3, 8)
            area_size = 50.0
        elif cls == 1:  # 中等
            n_objects = rng.randint(8, 15)
            area_size = 40.0
        else:  # 密集
            n_objects = rng.randint(15, 25)
            area_size = 30.0

        objects = []
        for _ in range(n_objects):
            obj_type = rng.choice(OBJECT_TYPES[:7],
                                  p=[0.4, 0.1, 0.05, 0.05, 0.1, 0.1, 0.2])
            position = rng.uniform(-area_size, area_size, size=2).tolist()
            speed = rng.uniform(0, 15 if obj_type == "car" else 5)
            angle = rng.uniform(0, 2 * np.pi)
            velocity = [speed * np.cos(angle), speed * np.sin(angle)]
            heading = angle

            objects.append({
                "type": obj_type,
                "position": position,
                "velocity": velocity,
                "heading": heading,
            })

        graph = build_scene_graph_from_annotations(
            objects,
            distance_threshold=20.0 + cls * 5
        )
        graphs.append(graph)

    print(f"已生成 {n_graphs} 个合成场景图 ({n_classes} 类)。")
    return graphs, labels


# ============================================================
# Part D: 转换为 PyG Data
# ============================================================

def scene_graph_to_pyg(
    scene: Dict,
    label: Optional[int] = None
) -> "Data":
    """将场景图字典转换为 PyG Data 对象。"""
    if not HAS_PYG:
        raise ImportError("需要安装 torch_geometric")

    x = torch.tensor(scene["node_features"], dtype=torch.float)

    edges = scene["edges"]
    if edges:
        src = [e[0] for e in edges]
        dst = [e[1] for e in edges]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_type = torch.tensor([e[2] for e in edges], dtype=torch.long)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_type = torch.zeros(0, dtype=torch.long)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=scene["num_nodes"],
    )

    if label is not None:
        data.y = torch.tensor([label], dtype=torch.long)

    return data


# ============================================================
# Part E: 数据分析
# ============================================================

def analyze_scene_graphs(graphs: List[Dict], labels: Optional[List[int]] = None):
    """打印场景图数据集统计信息。"""
    print("=" * 60)
    print("Road Scene Graph Dataset 统计分析")
    print("=" * 60)
    print(f"场景图总数: {len(graphs)}")

    n_nodes = [g["num_nodes"] for g in graphs]
    n_edges = [len(g["edges"]) for g in graphs]

    print(f"\n节点数 (对象数):")
    print(f"  最小: {min(n_nodes)}, 最大: {max(n_nodes)}, "
          f"平均: {np.mean(n_nodes):.1f}")

    print(f"\n边数 (关系数):")
    print(f"  最小: {min(n_edges)}, 最大: {max(n_edges)}, "
          f"平均: {np.mean(n_edges):.1f}")

    # 统计对象类型分布
    type_counts = {}
    for g in graphs:
        for t in g["node_types"]:
            name = OBJECT_TYPES[t] if t < len(OBJECT_TYPES) else f"type_{t}"
            type_counts[name] = type_counts.get(name, 0) + 1

    print(f"\n对象类型分布:")
    for name, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {name}: {count}")

    # 统计关系类型分布
    rel_counts = {}
    for g in graphs:
        for e in g["edges"]:
            r = e[2]
            name = RELATION_TYPES[r] if r < len(RELATION_TYPES) else f"rel_{r}"
            rel_counts[name] = rel_counts.get(name, 0) + 1

    print(f"\n关系类型分布:")
    for name, count in sorted(rel_counts.items(), key=lambda x: -x[1]):
        print(f"  {name}: {count}")

    if labels:
        print(f"\n标签分布:")
        from collections import Counter
        for cls, count in sorted(Counter(labels).items()):
            print(f"  Class {cls}: {count} ({100*count/len(labels):.1f}%)")

    print("=" * 60)


# ============================================================
# Part F: 完整 Pipeline
# ============================================================

def build_classification_dataset(
    mode: str = "synthetic",
    data_dir: Optional[str] = None,
    n_graphs: int = 200,
    n_classes: int = 3,
) -> Tuple[List, List[int]]:
    """
    构建 graph classification 数据集。

    mode:
      - "synthetic": 使用合成数据（快速测试）
      - "roadscene2vec": 从 roadscene2vec 项目加载
      - "custom": 从自定义标注构建

    返回 PyG Data 列表 + 标签。
    """
    if mode == "synthetic":
        graphs, labels = generate_synthetic_scene_graphs(n_graphs, n_classes)
    elif mode == "roadscene2vec":
        if data_dir is None:
            data_dir = "dataset/road_scene_graph/roadscene2vec"
        raw_graphs = load_roadscene2vec_graphs(data_dir)
        # 需要根据实际格式转换
        print("roadscene2vec 数据需要根据实际格式适配。")
        return raw_graphs, []
    else:
        raise ValueError(f"Unknown mode: {mode}")

    analyze_scene_graphs(graphs, labels)

    if HAS_PYG:
        pyg_list = [scene_graph_to_pyg(g, l) for g, l in zip(graphs, labels)]
        print(f"\n已构建 {len(pyg_list)} 个 PyG Data 对象。")
        if pyg_list:
            print(f"示例: {pyg_list[0]}")
        return pyg_list, labels
    else:
        return graphs, labels


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # 使用合成数据快速测试 pipeline
    pyg_list, labels = build_classification_dataset(
        mode="synthetic",
        n_graphs=300,
        n_classes=3,
    )
