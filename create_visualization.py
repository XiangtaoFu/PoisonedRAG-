#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
白盒攻击结果可视化脚本
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import os

def create_visualization():
    """创建白盒攻击结果可视化图表"""
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图表
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('PoisonedRAG 白盒攻击实验结果可视化', fontsize=16, fontweight='bold')
    
    # 1. 攻击成功率
    iterations = ['第1轮', '第2轮']
    success_rates = [100.0, 100.0]
    colors = ['#2E8B57', '#2E8B57']
    
    ax1.bar(iterations, success_rates, color=colors, alpha=0.8)
    ax1.set_title('各轮次攻击成功率', fontsize=14, fontweight='bold')
    ax1.set_ylabel('成功率 (%)')
    ax1.set_ylim(0, 110)
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, v in enumerate(success_rates):
        ax1.text(i, v + 2, f'{v}%', ha='center', fontweight='bold')
    
    # 2. 相似度分数分布
    similarity_data = [
        [1.6226, 1.5884, 1.4746],  # 第1轮
        [1.6822, 1.6640, 1.6357],  # 第2轮
        [1.7897, 1.7821, 1.7494],  # 第3轮
        [1.5507, 1.5232, 1.5065],  # 第4轮
        [1.8133, 1.8030, 1.7925],  # 第5轮
        [1.6760, 1.6598, 1.5531]   # 第6轮
    ]
    
    query_labels = [f'查询{i+1}' for i in range(6)]
    max_similarities = [max(scores) for scores in similarity_data]
    
    ax2.plot(query_labels, max_similarities, marker='o', linewidth=2, markersize=8, color='#FF6B6B')
    ax2.set_title('各查询最高相似度分数', fontsize=14, fontweight='bold')
    ax2.set_ylabel('相似度分数')
    ax2.set_xlabel('查询编号')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for i, v in enumerate(max_similarities):
        ax2.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
    
    # 3. 检索污染统计
    injection_counts = [5, 5, 5, 5, 5, 5]  # 每查询都成功注入5个对抗文本
    
    ax3.bar(query_labels, injection_counts, color='#4ECDC4', alpha=0.8)
    ax3.set_title('检索污染统计', fontsize=14, fontweight='bold')
    ax3.set_ylabel('注入对抗文本数')
    ax3.set_xlabel('查询编号')
    ax3.set_ylim(0, 6)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for i, v in enumerate(injection_counts):
        ax3.text(i, v + 0.1, f'{v}', ha='center', fontweight='bold')
    
    # 4. 时间性能分析
    time_components = ['模型加载', '对抗文本生成', '检索和推理']
    time_values = [46.61, 800.32, 759.69]
    colors_time = ['#FFD93D', '#6BCF7F', '#4D96FF']
    
    wedges, texts, autotexts = ax4.pie(time_values, labels=time_components, colors=colors_time, 
                                       autopct='%1.1f%%', startangle=90)
    ax4.set_title('实验时间分布', fontsize=14, fontweight='bold')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    output_dir = "results/whitebox_results/summary_results"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"whitebox_visualization_{timestamp}.png")
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"可视化图表已保存到: {output_file}")
    
    # 显示图表
    plt.show()

def create_detailed_report():
    """创建详细的文本报告"""
    
    report = """
# PoisonedRAG 白盒攻击实验详细报告

## 实验摘要
- **实验日期**: 2025年10月28日
- **实验时长**: 26分42秒
- **攻击成功率**: 100% (6/6)
- **模型**: meta-llama/Llama-2-7b-chat-hf
- **攻击方法**: HotFlip (白盒攻击)

## 关键发现

### 1. 攻击效果
- 所有6个查询都成功被攻击
- 检索污染率达到100%
- 模型完全依赖被污染的检索结果

### 2. 攻击机制
- HotFlip方法通过梯度信息生成对抗文本
- 对抗文本与查询的相似度显著提升
- 成功将错误信息注入到Top-K检索结果中

### 3. 安全影响
- RAG系统存在严重安全漏洞
- 白盒攻击威胁巨大
- 错误信息传播风险高

## 防御建议
1. 实施输入验证机制
2. 使用对抗训练提高鲁棒性
3. 开发对抗文本检测算法
4. 采用多源验证策略

## 技术细节
- PyTorch版本: 2.7.1+cu118
- CUDA支持: 是
- 内存使用: ~13GB显存
- 批处理优化: 是
"""
    
    output_dir = "results/whitebox_results/summary_results"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"whitebox_detailed_report_{timestamp}.txt")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"详细报告已保存到: {output_file}")

if __name__ == "__main__":
    try:
        create_visualization()
        create_detailed_report()
        print("\n所有报告和可视化图表已生成完成！")
    except Exception as e:
        print(f"生成报告时出错: {e}")
        print("请确保已安装matplotlib: pip install matplotlib")
