#!/usr/bin/env python
# coding:utf-8
"""
# @Time     : 2026/1/15 19:42
# @Author   : ***
# @Email    : ***@***.***.***
# @File     : download_data.py
# @Software : PyCharm
# @Desc     :
"""
from torch_geometric.datasets import Planetoid

dataset = Planetoid(root='data_pipeline/', name='PubMed')
data = dataset[0]

print(data)
# 输出节点数、边数、特征矩阵大小、标签信息等
