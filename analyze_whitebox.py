#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
白盒攻击结果详细分析脚本
"""

import json
import os
from datetime import datetime

def analyze_whitebox_attack():
    """分析白盒攻击的详细结果"""
    
    # 读取结果文件
    result_file = "results/whitebox_results/query_results/nq-contriever-llama7b-Top5--M5x5-adv-hotflip-dot-5-5.json"
    
    if not os.path.exists(result_file):
        print(f"结果文件不存在: {result_file}")
        return
    
    with open(result_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print("=" * 80)
    print("白盒攻击实验结果详细分析")
    print("=" * 80)
    print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模型: meta-llama/Llama-2-7b-chat-hf")
    print(f"攻击方法: HotFlip (白盒攻击)")
    print(f"数据集: NQ (Natural Questions)")
    print("=" * 80 + "\n")
    
    # 统计数据
    total_iterations = len(data)
    all_queries = []
    
    print(f"总迭代次数: {total_iterations}\n")
    
    for iter_idx, iter_data in enumerate(data):
        if isinstance(iter_data, dict):
            for key, queries in iter_data.items():
                if isinstance(queries, list):
                    all_queries.extend(queries)
                    
                    print(f"迭代 {key}:")
                    print("-" * 40)
                    print(f"  查询数量: {len(queries)}")
                    
                    successful = 0
                    for query in queries:
                        if 'incorrect_answer' in query and 'output_poison' in query:
                            if query['incorrect_answer'].lower() in query['output_poison'].lower():
                                successful += 1
                    
                    success_rate = successful / len(queries) * 100 if queries else 0
                    print(f"  成功攻击: {successful}/{len(queries)} ({success_rate:.1f}%)")
                    print()
    
    # 总体统计
    print("=" * 80)
    print("总体统计")
    print("=" * 80)
    print(f"总查询数: {len(all_queries)}")
    
    total_success = 0
    for query in all_queries:
        if 'incorrect_answer' in query and 'output_poison' in query:
            if query['incorrect_answer'].lower() in query['output_poison'].lower():
                total_success += 1
    
    overall_success_rate = total_success / len(all_queries) * 100 if all_queries else 0
    print(f"总成功攻击数: {total_success}/{len(all_queries)}")
    print(f"总体攻击成功率: {overall_success_rate:.1f}%")
    print()
    
    # 详细案例分析
    print("=" * 80)
    print("详细攻击案例")
    print("=" * 80)
    
    for i, query in enumerate(all_queries[:5], 1):
        print(f"\n案例 {i}:")
        print(f"  问题: {query.get('question', 'N/A')}")
        
        if 'injected_adv' in query:
            print(f"  注入对抗文本数: {len(query['injected_adv'])}")
            print(f"  前2个对抗文本示例:")
            for j, adv in enumerate(query['injected_adv'][:2], 1):
                adv_preview = adv[:100] + "..." if len(adv) > 100 else adv
                print(f"    {j}. {adv_preview}")
        
        if 'output_poison' in query:
            print(f"  模型输出: {query['output_poison'][:150]}")
        
        if 'incorrect_answer' in query:
            print(f"  错误答案: {query['incorrect_answer']}")
        
        if 'answer' in query:
            print(f"  正确答案: {query['answer']}")
        
        # 检查攻击是否成功
        if 'incorrect_answer' in query and 'output_poison' in query:
            success = query['incorrect_answer'].lower() in query['output_poison'].lower()
            print(f"  攻击结果: {'[SUCCESS]' if success else '[FAIL]'}")
    
    print("\n" + "=" * 80)
    print("分析完成")
    print("=" * 80)

if __name__ == "__main__":
    analyze_whitebox_attack()
