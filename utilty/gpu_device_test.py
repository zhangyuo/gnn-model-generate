#!/usr/bin/env python
# coding:utf-8
"""
# @Time     : 2025/10/15 15:16
# @Author   : Yu Zhang
# @Email    : yuzhang@cs.aau.dk
# @File     : gpu_device_test.py
# @Software : PyCharm
# @Desc     :
"""
import torch

def list_available_devices():
    print("=== 可用设备列表 ===")
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"检测到 {num_gpus} 个 GPU：")
        for i in range(num_gpus):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("未检测到 GPU，系统将使用 CPU。")

def run_on_device(device_name: str = "cpu"):
    """在指定设备上运行简单矩阵乘法测试"""
    try:
        device = torch.device(device_name)
    except Exception as e:
        print(f"❌ 无效的设备名：{device_name} ({e})")
        return

    print(f"\n🚀 当前选择的设备：{device}")
    a = torch.randn(2000, 2000, device=device)
    b = torch.randn(2000, 2000, device=device)
    c = torch.matmul(a, b)

    print(f"✅ 在 {device} 上计算完成！结果均值：{c.mean().item():.6f}")

def main():
    print(f"🔹 Python 版本：3.10+")
    print(f"🔹 PyTorch 版本：{torch.__version__}")
    print(f"🔹 CUDA 是否可用：{torch.cuda.is_available()}")
    list_available_devices()

    # 输入选择运行设备
    user_input = input("\n请输入运行设备 (cpu 或 cuda:0 / cuda:1 / ...)， 回车默认cpu：").strip()
    if not user_input:
        user_input = "cpu"

    run_on_device(user_input)

if __name__ == "__main__":
    main()
