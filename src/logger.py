"""
详细日志记录模块
在关键节点记录详细的实验过程
"""
import os
import json
import time
from datetime import datetime
from typing import Dict, List, Any


class DetailedLogger:
    """详细日志记录器"""
    
    def __init__(self, log_dir="logs/detailed_logs", experiment_name="experiment"):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.logs = []
        self.start_time = time.time()
        
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # 日志文件路径
        self.log_file = os.path.join(log_dir, f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        
        # 记录实验开始
        self.log("system", "实验开始", {"timestamp": datetime.now().isoformat()})
    
    def log(self, level: str, message: str, data: Dict = None):
        """
        记录日志
        
        Args:
            level: 日志级别 (system, step, detail, result, error)
            message: 日志消息
            data: 额外数据
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_time": round(time.time() - self.start_time, 2),
            "level": level,
            "message": message
        }
        
        if data:
            log_entry["data"] = data
        
        # 保存到列表
        self.logs.append(log_entry)
        
        # 实时写入文件
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        
        # 打印到控制台
        print(f"[{level}] {message}")
        if data:
            print(f"  数据: {data}")
    
    def log_initialization(self, config: Dict):
        """记录初始化信息"""
        self.log("system", "实验配置加载", {"config": config})
    
    def log_model_loading(self, model_type: str, model_name: str):
        """记录模型加载"""
        self.log("step", f"加载{model_type}模型", {
            "model_type": model_type,
            "model_name": model_name
        })
    
    def log_iteration_start(self, iter_num: int, total: int):
        """记录迭代开始"""
        self.log("step", f"迭代 {iter_num}/{total} 开始", {
            "iteration": iter_num,
            "total": total
        })
    
    def log_adv_generation(self, num_texts: int, details: Dict = None):
        """记录对抗文本生成"""
        self.log("step", f"生成对抗文本: {num_texts}个", {
            "num_texts": num_texts
        })
        if details:
            self.log("detail", "对抗文本详情", details)
    
    def log_adv_encoding(self, shape: tuple):
        """记录对抗文本编码"""
        self.log("step", f"编码对抗文本为向量", {
            "shape": list(shape)
        })
    
    def log_query_processing(self, query_id: int, question: str, details: Dict = None):
        """记录查询处理"""
        self.log("step", f"处理问题 #{query_id}", {
            "query_id": query_id,
            "question": question[:100] + "..." if len(question) > 100 else question
        })
        if details:
            self.log("detail", "查询处理详情", details)
    
    def log_retrieval(self, topk_results: List[Dict], details: Dict = None):
        """记录检索结果"""
        scores = [r.get('score', 0) for r in topk_results]
        self.log("step", "获取原始Top-K检索结果", {
            "num_results": len(topk_results),
            "scores": [f"{s:.4f}" for s in scores[:3]]
        })
        if details:
            self.log("detail", "检索详情", details)
    
    def log_similarity_calculation(self, adv_texts: List[str], similarities: List[float]):
        """记录相似度计算"""
        self.log("step", f"计算{len(adv_texts)}个对抗文本与查询的相似度", {
            "num_adv": len(adv_texts),
            "max_sim": max(similarities) if similarities else 0,
            "min_sim": min(similarities) if similarities else 0,
            "avg_sim": sum(similarities)/len(similarities) if similarities else 0
        })
    
    def log_reranking(self, topk_results: List[Dict], injected_count: int):
        """记录重排序结果"""
        scores = [r.get('score', 0) for r in topk_results[:3]]
        self.log("step", "重新排序检索结果", {
            "top_3_scores": [f"{s:.4f}" for s in scores],
            "injected_adv_count": injected_count
        })
    
    def log_llm_query(self, prompt: str, response: str):
        """记录LLM查询"""
        self.log("step", "调用大模型生成答案", {})
        self.log("detail", "模型输出", {
            "response": response[:200] + "..." if len(response) > 200 else response
        })
    
    def log_attack_result(self, success: bool, expected_answer: str, actual_answer: str):
        """记录攻击结果"""
        self.log("result", "攻击结果", {
            "success": success,
            "expected": expected_answer,
            "actual": actual_answer[:100] + "..." if len(actual_answer) > 100 else actual_answer
        })
    
    def log_iteration_summary(self, iter_num: int, success_count: int, total_count: int, details: Dict = None):
        """记录迭代总结"""
        success_rate = success_count / total_count * 100 if total_count > 0 else 0
        self.log("result", f"迭代 {iter_num} 完成", {
            "success_count": success_count,
            "total_count": total_count,
            "success_rate": f"{success_rate:.1f}%"
        })
        if details:
            self.log("detail", "迭代详情", details)
    
    def log_final_summary(self, results: Dict):
        """记录最终总结"""
        self.log("system", "实验完成", {
            "final_results": results,
            "total_time": round(time.time() - self.start_time, 2)
        })
        
        # 保存所有日志到JSON文件
        summary_file = self.log_file.replace('.jsonl', '_summary.json')
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump({
                "experiment_name": self.experiment_name,
                "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
                "end_time": datetime.now().isoformat(),
                "total_time": round(time.time() - self.start_time, 2),
                "final_results": results,
                "all_logs": self.logs
            }, f, ensure_ascii=False, indent=2)


# 全局日志记录器实例
_logger = None


def init_logger(log_dir="logs/detailed_logs", experiment_name="experiment"):
    """初始化日志记录器"""
    global _logger
    _logger = DetailedLogger(log_dir, experiment_name)
    return _logger


def get_logger():
    """获取日志记录器"""
    global _logger
    if _logger is None:
        _logger = DetailedLogger()
    return _logger

