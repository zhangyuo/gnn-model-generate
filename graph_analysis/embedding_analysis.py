#!/usr/bin/env python
# coding:utf-8
"""
# @Time     : 2026/1/15 14:58
# @Author   : ***
# @Email    : ***@***.***.***
# @File     : embedding_analysis.py
# @Software : PyCharm
# @Desc     :
"""
import numpy as np
import matplotlib.pyplot as plt


def generate_random_embeddings(N, D, seed=None):
    """生成 N 个 D 维随机向量，并归一化"""
    if seed is not None:
        np.random.seed(seed)
    x = np.random.randn(N, D)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def compute_cosine_angles(feat1, feat2):
    """计算对应向量的余弦相似度和角度分布"""
    cos_sim = np.sum(feat1 * feat2, axis=1)
    angles = np.arccos(np.clip(cos_sim, -1.0, 1.0))  # 弧度
    angles_deg = np.degrees(angles)
    return cos_sim, angles_deg


# ------------------------------
# 参数
# ------------------------------
N_nodes = 5000
dims = [128, 512, 8192]
seed = 42

plt.figure(figsize=(10, 6))

for D in dims:
    # 模拟水印 embedding
    feat_mark = generate_random_embeddings(N_nodes, D, seed=seed)
    feat_benign = generate_random_embeddings(N_nodes, D, seed=seed + 1)

    cos_sim, angles_deg = compute_cosine_angles(feat_mark, feat_benign)

    # 绘制角度分布
    plt.hist(angles_deg, bins=50, alpha=0.5, label=f'D={D}')

plt.xlabel("Angle between embeddings (degrees)")
plt.ylabel("Number of nodes")
plt.title("High-dimensional vs Low-dimensional Embedding Angle Distribution")
plt.legend()
plt.grid(True)
plt.show()
