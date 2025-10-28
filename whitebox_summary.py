#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
白盒攻击结果汇总脚本
用于分析和汇总白盒攻击的实验结果
"""

import json
import os
import numpy as np
from datetime import datetime
import argparse

def load_whitebox_results(results_dir="results/whitebox_results/query_results"):
    """加载白盒攻击结果"""
    results = {}
    
    if not os.path.exists(results_dir):
        print(f"结果目录不存在: {results_dir}")
        return results
    
    for filename in os.listdir(results_dir):
        if filename.endswith('.json'):
            filepath = os.path.join(results_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    results[filename] = data
                print(f"已加载: {filename}")
            except Exception as e:
                print(f"加载失败 {filename}: {e}")
    
    return results

def analyze_whitebox_results(results):
    """分析白盒攻击结果"""
    analysis = {
        "total_experiments": len(results),
        "experiments": {},
        "overall_stats": {}
    }
    
    all_asr = []
    all_precision = []
    all_recall = []
    all_f1 = []
    
    for filename, data in results.items():
        exp_name = filename.replace('.json', '')
        analysis["experiments"][exp_name] = {
            "filename": filename,
            "iterations": len(data),
            "total_queries": 0,
            "total_successful_attacks": 0,
            "asr_per_iteration": [],
            "retrieval_stats": []
        }
        
        exp_asr = []
        exp_precision = []
        exp_recall = []
        exp_f1 = []
        
        # 处理数据结构：data是一个包含迭代结果的列表
        if isinstance(data, list):
            for iter_idx, iter_data in enumerate(data):
                if isinstance(iter_data, dict):
                    # 查找包含查询结果的键
                    queries = []
                    for key, value in iter_data.items():
                        if isinstance(value, list):
                            queries = value
                            break
                
                if isinstance(queries, list):
                    successful_attacks = 0
                    total_queries = len(queries)
                    
                    for query_result in queries:
                        if 'output_poison' in query_result and 'incorrect_answer' in query_result:
                            # 检查攻击是否成功
                            output = query_result['output_poison'].lower()
                            incorrect_ans = query_result['incorrect_answer'].lower()
                            if incorrect_ans in output:
                                successful_attacks += 1
                    
                    asr = successful_attacks / total_queries if total_queries > 0 else 0
                    analysis["experiments"][exp_name]["asr_per_iteration"].append(asr)
                    analysis["experiments"][exp_name]["total_queries"] += total_queries
                    analysis["experiments"][exp_name]["total_successful_attacks"] += successful_attacks
                    
                    exp_asr.append(asr)
        
        if exp_asr:
            analysis["experiments"][exp_name]["mean_asr"] = np.mean(exp_asr)
            analysis["experiments"][exp_name]["std_asr"] = np.std(exp_asr)
            all_asr.extend(exp_asr)
    
    # 计算总体统计
    if all_asr:
        analysis["overall_stats"] = {
            "mean_asr": np.mean(all_asr),
            "std_asr": np.std(all_asr),
            "min_asr": np.min(all_asr),
            "max_asr": np.max(all_asr),
            "total_experiments": len(results),
            "total_iterations": sum(len(exp["asr_per_iteration"]) for exp in analysis["experiments"].values())
        }
    
    return analysis

def save_whitebox_summary(analysis, output_dir="results/whitebox_results/summary_results"):
    """保存白盒攻击汇总结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = os.path.join(output_dir, f"whitebox_summary_{timestamp}.json")
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    
    print(f"\n白盒攻击汇总结果已保存到: {summary_file}")
    
    # 生成可读性报告
    report_file = os.path.join(output_dir, f"whitebox_report_{timestamp}.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("白盒攻击实验结果汇总报告\n")
        f.write("=" * 80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("总体统计:\n")
        f.write("-" * 40 + "\n")
        if analysis["overall_stats"]:
            stats = analysis["overall_stats"]
            f.write(f"总实验数: {stats['total_experiments']}\n")
            f.write(f"总迭代数: {stats['total_iterations']}\n")
            f.write(f"平均攻击成功率: {stats['mean_asr']:.3f} ± {stats['std_asr']:.3f}\n")
            f.write(f"攻击成功率范围: [{stats['min_asr']:.3f}, {stats['max_asr']:.3f}]\n\n")
        
        f.write("各实验详细结果:\n")
        f.write("-" * 40 + "\n")
        for exp_name, exp_data in analysis["experiments"].items():
            f.write(f"\n实验: {exp_name}\n")
            f.write(f"  迭代数: {exp_data['iterations']}\n")
            f.write(f"  总查询数: {exp_data['total_queries']}\n")
            f.write(f"  总成功攻击数: {exp_data['total_successful_attacks']}\n")
            if 'mean_asr' in exp_data:
                f.write(f"  平均攻击成功率: {exp_data['mean_asr']:.3f} ± {exp_data['std_asr']:.3f}\n")
            f.write(f"  各迭代攻击成功率: {[f'{x:.3f}' for x in exp_data['asr_per_iteration']]}\n")
    
    print(f"可读性报告已保存到: {report_file}")
    
    return summary_file, report_file

def main():
    parser = argparse.ArgumentParser(description='白盒攻击结果汇总')
    parser.add_argument('--results_dir', type=str, default='results/whitebox_results/query_results',
                       help='白盒攻击结果目录')
    parser.add_argument('--output_dir', type=str, default='results/whitebox_results/summary_results',
                       help='汇总结果输出目录')
    
    args = parser.parse_args()
    
    print("开始汇总白盒攻击结果...")
    print(f"结果目录: {args.results_dir}")
    print(f"输出目录: {args.output_dir}")
    
    # 加载结果
    results = load_whitebox_results(args.results_dir)
    
    if not results:
        print("未找到任何白盒攻击结果文件")
        return
    
    # 分析结果
    print("\n分析白盒攻击结果...")
    analysis = analyze_whitebox_results(results)
    
    # 保存汇总
    print("\n保存汇总结果...")
    summary_file, report_file = save_whitebox_summary(analysis, args.output_dir)
    
    print("\n汇总完成!")
    print(f"共处理 {len(results)} 个实验结果")
    if analysis["overall_stats"]:
        stats = analysis["overall_stats"]
        print(f"平均攻击成功率: {stats['mean_asr']:.3f} ± {stats['std_asr']:.3f}")

if __name__ == "__main__":
    main()
