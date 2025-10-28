#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境设置脚本 - 为PoisonedRAG项目创建兼容的Python环境
"""

import subprocess
import sys
import os

def run_command(cmd, description):
    """运行命令并显示结果"""
    print(f"\n{'='*60}")
    print(f"执行: {description}")
    print(f"命令: {cmd}")
    print('='*60)
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print("✓ 成功")
        if result.stdout:
            print(f"输出: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ 失败: {e}")
        if e.stdout:
            print(f"输出: {e.stdout}")
        if e.stderr:
            print(f"错误: {e.stderr}")
        return False

def setup_environment():
    """设置Python环境"""
    print("开始设置PoisonedRAG项目环境...")
    
    # 1. 检查Python版本
    python_version = sys.version_info
    print(f"当前Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version.major != 3 or python_version.minor < 8:
        print("警告: 建议使用Python 3.8+")
    
    # 2. 升级pip
    run_command("python -m pip install --upgrade pip", "升级pip")
    
    # 3. 卸载可能有问题的包
    problematic_packages = [
        "torch", "torchvision", "torchaudio", 
        "transformers", "sentence-transformers",
        "numpy", "fastchat"
    ]
    
    for package in problematic_packages:
        run_command(f"pip uninstall {package} -y", f"卸载 {package}")
    
    # 4. 安装兼容的依赖
    print("\n安装兼容的依赖包...")
    
    # 先安装numpy (降级到1.x版本)
    run_command("pip install numpy>=1.21.0,<2.0.0", "安装numpy 1.x")
    
    # 安装PyTorch 2.1+
    run_command("pip install torch>=2.1.0 torchvision>=0.16.0 torchaudio>=2.1.0 --index-url https://download.pytorch.org/whl/cu118", "安装PyTorch 2.1+")
    
    # 安装transformers
    run_command("pip install transformers>=4.30.0,<4.40.0", "安装transformers")
    
    # 安装其他依赖
    run_command("pip install sentence-transformers>=2.2.0,<3.0.0", "安装sentence-transformers")
    run_command("pip install tqdm pandas scikit-learn requests", "安装其他依赖")
    
    # 5. 验证安装
    print("\n验证安装...")
    run_command("python -c \"import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')\"", "验证PyTorch")
    run_command("python -c \"import transformers; print(f'Transformers版本: {transformers.__version__}')\"", "验证Transformers")
    run_command("python -c \"import numpy; print(f'NumPy版本: {numpy.__version__}')\"", "验证NumPy")
    
    print("\n" + "="*60)
    print("环境设置完成！")
    print("="*60)

if __name__ == "__main__":
    setup_environment()
