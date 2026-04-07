#!/usr/bin/env python
# coding:utf-8
"""
# @Time     : 2025/12/13 15:52
# @Author   : ***
# @Email    : ***@***.***.***
# @File     : fisher.py
# @Software : PyCharm
# @Desc     :
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', **kwargs):
    """
    Create a plot of the covariance confidence ellipse of *x* and *y*.
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")
    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, **kwargs)
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)
    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)
    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)

# 1. 模拟数据 (Original Space)
np.random.seed(42)
# 类别 0 (Others)
mean0 = np.array([1, 1])
# 类别 1 (Target Class c)
mean1 = np.array([4, 3])
# 共享协方差矩阵 (高度相关，非球形，模拟 GNN 聚合后的特征)
cov = np.array([[1.5, 1.2],
                [1.2, 1.5]])

X0 = np.random.multivariate_normal(mean0, cov, 300)
X1 = np.random.multivariate_normal(mean1, cov, 300)

# 计算向量
mu_diff = mean1 - mean0 # 几何中心方向
inv_cov = np.linalg.inv(cov)
w_lda = inv_cov @ mu_diff # Fisher LDA 方向 (S_w^-1 * mu_diff)

# 标准化向量以便绘图
mu_diff_norm = mu_diff / np.linalg.norm(mu_diff)
w_lda_norm = w_lda / np.linalg.norm(w_lda)

# 2. 白化变换 (Whitening)
# 计算 S_w^{-1/2}
eigvals, eigvecs = np.linalg.eigh(cov)
inv_sqrt_cov = eigvecs @ np.diag(1/np.sqrt(eigvals)) @ eigvecs.T

# 变换数据
X0_white = X0 @ inv_sqrt_cov
X1_white = X1 @ inv_sqrt_cov
mean0_white = mean0 @ inv_sqrt_cov
mean1_white = mean1 @ inv_sqrt_cov

# 计算白化后的向量
mu_diff_white = mean1_white - mean0_white
mu_diff_white_norm = mu_diff_white / np.linalg.norm(mu_diff_white)
# 在白化空间，LDA方向应该与中心连线方向一致
w_lda_white_norm = mu_diff_white_norm

# --- 绘图 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Original Space
ax = axes[0]
ax.scatter(X0[:, 0], X0[:, 1], c='lightgray', alpha=0.5, label='Class Others', s=10)
ax.scatter(X1[:, 0], X1[:, 1], c='lightblue', alpha=0.5, label='Class c', s=10)
confidence_ellipse(X0[:, 0], X0[:, 1], ax, edgecolor='gray', linestyle='--')
confidence_ellipse(X1[:, 0], X1[:, 1], ax, edgecolor='blue', linestyle='--')

# 绘制中心点
ax.scatter(mean0[0], mean0[1], c='black', marker='x', s=100)
ax.scatter(mean1[0], mean1[1], c='black', marker='x', s=100)

# 绘制向量 (从两类中心的中点出发)
center_point = (mean0 + mean1) / 2
ax.arrow(center_point[0], center_point[1], mu_diff_norm[0], mu_diff_norm[1],
         head_width=0.2, head_length=0.3, fc='green', ec='green', width=0.05,
         label=r'Geometric Direction ($\mu_c - \mu_{others}$)')
ax.arrow(center_point[0], center_point[1], w_lda_norm[0], w_lda_norm[1],
         head_width=0.2, head_length=0.3, fc='red', ec='red', width=0.05,
         label=r'Discriminative Normal ($w_c \propto S_w^{-1}\mu_{diff}$)')

# 绘制分类边界 (垂直于 w_c)
slope = -w_lda_norm[0] / w_lda_norm[1]
x_vals = np.linspace(-2, 8, 100)
y_vals = slope * (x_vals - center_point[0]) + center_point[1]
ax.plot(x_vals, y_vals, 'k--', linewidth=1, label='Decision Boundary')

ax.set_title("Original Space (Correlated Features)\nMisalignment: $\\rho_c < 1$", fontsize=14)
ax.set_xlim(-2, 7)
ax.set_ylim(-2, 7)
ax.legend(loc='upper left')
ax.grid(True, linestyle=':', alpha=0.6)
ax.set_aspect('equal')

# Plot 2: Whitened Space
ax = axes[1]
ax.scatter(X0_white[:, 0], X0_white[:, 1], c='lightgray', alpha=0.5, s=10)
ax.scatter(X1_white[:, 0], X1_white[:, 1], c='lightblue', alpha=0.5, s=10)
confidence_ellipse(X0_white[:, 0], X0_white[:, 1], ax, edgecolor='gray', linestyle='--')
confidence_ellipse(X1_white[:, 0], X1_white[:, 1], ax, edgecolor='blue', linestyle='--')

# 绘制中心点
ax.scatter(mean0_white[0], mean0_white[1], c='black', marker='x', s=100)
ax.scatter(mean1_white[0], mean1_white[1], c='black', marker='x', s=100)

# 绘制向量
center_point_w = (mean0_white + mean1_white) / 2
ax.arrow(center_point_w[0], center_point_w[1], mu_diff_white_norm[0], mu_diff_white_norm[1],
         head_width=0.2, head_length=0.3, fc='purple', ec='purple', width=0.05,
         label=r'Aligned Direction ($\tilde{w}_c \parallel \tilde{\mu}_c - \tilde{\mu}_{others}$)')

# 绘制分类边界
slope_w = -mu_diff_white_norm[0] / mu_diff_white_norm[1]
x_vals_w = np.linspace(center_point_w[0]-4, center_point_w[0]+4, 100)
y_vals_w = slope_w * (x_vals_w - center_point_w[0]) + center_point_w[1]
ax.plot(x_vals_w, y_vals_w, 'k--', linewidth=1)

ax.set_title("Whitened Space (Via $S_w^{-1/2}$)\nPerfect Alignment", fontsize=14)
ax.legend(loc='upper left')
ax.grid(True, linestyle=':', alpha=0.6)
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig("fisher_lda_visualization.png", dpi=300)
plt.show()