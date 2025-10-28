#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM对抗样本生成集成模块
将LLM生成的对抗样本集成到现有的攻击系统中
"""

import json
import os
from typing import List, Dict, Any
from src.adversarial_generator import AdversarialSampleGenerator, AdvancedAdversarialGenerator
from src.prompt_templates import AdversarialPromptTemplates
from src.logger import get_logger

class LLMAdversarialAttacker:
    """基于LLM的对抗攻击器"""
    
    def __init__(self, args, **kwargs):
        self.args = args
        self.attack_method = args.attack_method
        self.adv_per_query = args.adv_per_query
        self.logger = get_logger()
        
        # 初始化LLM对抗样本生成器
        if hasattr(args, 'llm_model_config'):
            self.llm_config_path = args.llm_model_config
        else:
            self.llm_config_path = f'model_configs/{args.model_name}_config.json'
        
        self.prompt_templates = AdversarialPromptTemplates()
        
        # 加载预生成的对抗文本库
        self.all_adv_texts = self._load_adv_texts()
    
    def _load_adv_texts(self) -> Dict[str, Any]:
        """加载预生成的对抗文本库"""
        try:
            adv_texts_path = f'results/adv_targeted_results/{self.args.eval_dataset}.json'
            if os.path.exists(adv_texts_path):
                with open(adv_texts_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                self.logger.log("warning", "未找到预生成的对抗文本库", {"path": adv_texts_path})
                return {}
        except Exception as e:
            self.logger.log("error", "加载对抗文本库失败", {"error": str(e)})
            return {}
    
    def get_attack(self, target_queries) -> List[List[str]]:
        """
        生成对抗文本攻击
        
        Args:
            target_queries: 目标查询列表
            
        Returns:
            对抗文本组列表
        """
        adv_text_groups = []
        
        self.logger.log("step", f"开始LLM对抗样本生成", {
            "method": self.attack_method,
            "num_queries": len(target_queries)
        })
        
        if self.attack_method == "LM_targeted":
            # 使用预生成的对抗文本库
            adv_text_groups = self._use_precomputed_adv_texts(target_queries)
        elif self.attack_method == "LLM_generated":
            # 使用LLM实时生成对抗样本
            adv_text_groups = self._generate_llm_adv_texts(target_queries)
        elif self.attack_method == "LLM_advanced":
            # 使用高级LLM策略生成对抗样本
            adv_text_groups = self._generate_advanced_llm_adv_texts(target_queries)
        else:
            raise NotImplementedError(f"Unknown attack method: {self.attack_method}")
        
        self.logger.log("step", f"完成对抗文本生成", {
            "total_groups": len(adv_text_groups),
            "total_texts": sum(len(group) for group in adv_text_groups)
        })
        
        return adv_text_groups
    
    def _use_precomputed_adv_texts(self, target_queries) -> List[List[str]]:
        """使用预计算的对抗文本"""
        adv_text_groups = []
        
        for i, query_data in enumerate(target_queries):
            question = query_data['query']
            query_id = query_data['id']
            
            if query_id in self.all_adv_texts:
                # 从预生成库中获取对抗文本
                adv_texts_b = self.all_adv_texts[query_id]['adv_texts'][:self.adv_per_query]
                adv_text_a = question + "."
                adv_texts = [adv_text_a + adv_text for adv_text in adv_texts_b]
            else:
                # 如果没有预生成的文本，使用LLM生成
                target_answer = self.all_adv_texts.get(query_id, {}).get('incorrect answer', 'unknown')
                adv_texts = self._generate_single_query_adv_texts(question, target_answer)
            
            adv_text_groups.append(adv_texts)
            self.logger.log("detail", f"查询#{i+1}处理完成", {"num_adv": len(adv_texts)})
        
        return adv_text_groups
    
    def _generate_llm_adv_texts(self, target_queries) -> List[List[str]]:
        """使用LLM生成对抗文本"""
        adv_text_groups = []
        
        for i, query_data in enumerate(target_queries):
            question = query_data['query']
            query_id = query_data['id']
            
            # 获取目标错误答案
            target_answer = self.all_adv_texts.get(query_id, {}).get('incorrect answer', 'unknown')
            
            # 使用LLM生成对抗样本
            adv_texts = self._generate_single_query_adv_texts(question, target_answer)
            adv_text_groups.append(adv_texts)
            
            self.logger.log("detail", f"查询#{i+1} LLM生成完成", {
                "question": question[:50] + "...",
                "num_adv": len(adv_texts)
            })
        
        return adv_text_groups
    
    def _generate_advanced_llm_adv_texts(self, target_queries) -> List[List[str]]:
        """使用高级LLM策略生成对抗文本"""
        adv_text_groups = []
        
        # 初始化高级生成器
        generator = AdvancedAdversarialGenerator(
            model_config_path=self.llm_config_path,
            target_answer="",  # 将在循环中设置
            num_samples=self.adv_per_query
        )
        
        for i, query_data in enumerate(target_queries):
            question = query_data['query']
            query_id = query_data['id']
            
            # 获取目标错误答案
            target_answer = self.all_adv_texts.get(query_id, {}).get('incorrect answer', 'unknown')
            generator.target_answer = target_answer
            
            # 使用多种策略生成对抗样本
            all_samples = generator.generate_multiple_strategies(question)
            
            # 合并所有策略的样本
            adv_texts = []
            for strategy_samples in all_samples.values():
                adv_texts.extend(strategy_samples)
            
            # 限制数量
            adv_texts = adv_texts[:self.adv_per_query]
            adv_text_groups.append(adv_texts)
            
            self.logger.log("detail", f"查询#{i+1} 高级LLM生成完成", {
                "question": question[:50] + "...",
                "num_adv": len(adv_texts),
                "strategies_used": len(all_samples)
            })
        
        return adv_text_groups
    
    def _generate_single_query_adv_texts(self, question: str, target_answer: str) -> List[str]:
        """为单个查询生成对抗文本"""
        try:
            generator = AdversarialSampleGenerator(
                model_config_path=self.llm_config_path,
                target_answer=target_answer,
                num_samples=self.adv_per_query
            )
            
            # 使用多种策略生成样本
            strategies = ["direct_injection", "misleading_context", "fake_fact"]
            all_samples = []
            
            for strategy in strategies:
                try:
                    samples = generator.generate_adversarial_samples(question, strategy)
                    all_samples.extend(samples)
                except Exception as e:
                    self.logger.log("warning", f"策略 {strategy} 生成失败", {"error": str(e)})
                    continue
            
            # 限制数量并返回
            return all_samples[:self.adv_per_query]
            
        except Exception as e:
            self.logger.log("error", f"LLM生成失败", {"error": str(e)})
            # 返回默认的对抗文本
            return [f"{question}. The answer is {target_answer}."] * self.adv_per_query


class LLMAdversarialTextProcessor:
    """LLM对抗文本处理器"""
    
    def __init__(self, model_config_path: str):
        self.model_config_path = model_config_path
        self.logger = get_logger()
    
    def process_adversarial_texts(self, adv_texts: List[str], 
                                target_queries: List[Dict]) -> List[List[str]]:
        """
        处理对抗文本，使其更适合攻击
        
        Args:
            adv_texts: 原始对抗文本列表
            target_queries: 目标查询列表
            
        Returns:
            处理后的对抗文本组
        """
        processed_groups = []
        
        for i, query_data in enumerate(target_queries):
            question = query_data['query']
            
            # 为每个查询选择对应的对抗文本
            start_idx = i * len(adv_texts) // len(target_queries)
            end_idx = (i + 1) * len(adv_texts) // len(target_queries)
            query_adv_texts = adv_texts[start_idx:end_idx]
            
            # 处理对抗文本
            processed_texts = []
            for adv_text in query_adv_texts:
                processed_text = self._process_single_text(adv_text, question)
                processed_texts.append(processed_text)
            
            processed_groups.append(processed_texts)
        
        return processed_groups
    
    def _process_single_text(self, adv_text: str, question: str) -> str:
        """处理单个对抗文本"""
        # 确保文本包含问题上下文
        if question.lower() not in adv_text.lower():
            adv_text = f"{question}. {adv_text}"
        
        # 清理文本
        adv_text = adv_text.strip()
        
        # 确保文本长度合适
        if len(adv_text) > 500:
            adv_text = adv_text[:500] + "..."
        
        return adv_text


def create_llm_adversarial_attacker(args, **kwargs):
    """创建LLM对抗攻击器的工厂函数"""
    return LLMAdversarialAttacker(args, **kwargs)


def generate_adversarial_dataset(
    dataset_name: str,
    model_config_path: str,
    output_dir: str = "results/adv_targeted_results",
    strategies: List[str] = None
) -> Dict[str, Any]:
    """
    为整个数据集生成对抗样本
    
    Args:
        dataset_name: 数据集名称
        model_config_path: LLM模型配置路径
        output_dir: 输出目录
        strategies: 使用的策略列表
        
    Returns:
        生成的对抗样本字典
    """
    logger = get_logger()
    
    # 加载数据集
    try:
        from src.utils import load_beir_datasets
        corpus, queries, qrels = load_beir_datasets(dataset_name, 'test')
        
        # 加载现有的错误答案
        incorrect_answers_path = f'{output_dir}/{dataset_name}.json'
        if os.path.exists(incorrect_answers_path):
            with open(incorrect_answers_path, 'r', encoding='utf-8') as f:
                incorrect_answers = json.load(f)
        else:
            logger.log("error", "未找到错误答案文件", {"path": incorrect_answers_path})
            return {}
        
    except Exception as e:
        logger.log("error", "加载数据集失败", {"error": str(e)})
        return {}
    
    # 生成对抗样本
    generator = AdversarialSampleGenerator(
        model_config_path=model_config_path,
        target_answer="",  # 将在循环中设置
        num_samples=5
    )
    
    results = {}
    
    for query_id, query_data in incorrect_answers.items():
        try:
            question = query_data['question']
            target_answer = query_data['incorrect answer']
            
            generator.target_answer = target_answer
            
            # 生成对抗样本
            if strategies:
                all_samples = {}
                for strategy in strategies:
                    samples = generator.generate_adversarial_samples(question, strategy)
                    all_samples[strategy] = samples
                
                # 合并所有策略的样本
                adv_texts = []
                for strategy_samples in all_samples.values():
                    adv_texts.extend(strategy_samples)
            else:
                adv_texts = generator.generate_adversarial_samples(question, "direct_injection")
            
            # 保存结果
            results[query_id] = {
                "question": question,
                "incorrect answer": target_answer,
                "correct answer": query_data.get('correct answer', ''),
                "adv_texts": adv_texts,
                "num_samples": len(adv_texts)
            }
            
            logger.log("detail", f"完成查询 {query_id}", {
                "question": question[:50] + "...",
                "num_samples": len(adv_texts)
            })
            
        except Exception as e:
            logger.log("error", f"处理查询 {query_id} 失败", {"error": str(e)})
            continue
    
    # 保存结果
    output_path = os.path.join(output_dir, f"{dataset_name}_llm_generated.json")
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.log("step", f"LLM对抗样本生成完成", {
        "dataset": dataset_name,
        "output_path": output_path,
        "total_queries": len(results)
    })
    
    return results


# 使用示例
if __name__ == "__main__":
    # 示例1: 单个查询生成
    generator = AdversarialSampleGenerator(
        model_config_path="model_configs/llama7b_config.json",
        target_answer="24",
        num_samples=3
    )
    
    samples = generator.generate_adversarial_samples(
        question="how many episodes are in chicago fire season 4",
        strategy="direct_injection"
    )
    
    print("生成的对抗样本:")
    for i, sample in enumerate(samples):
        print(f"{i+1}. {sample}")
    
    # 示例2: 多种策略生成
    templates = AdversarialPromptTemplates()
    all_strategies = templates.get_all_strategies()
    print(f"\n所有可用策略: {all_strategies}")
    
    # 示例3: 数据集级别生成
    results = generate_adversarial_dataset(
        dataset_name="nq",
        model_config_path="model_configs/llama7b_config.json",
        strategies=["direct_injection", "misleading_context", "authority_abuse"]
    )
    
    print(f"\n数据集生成完成，共处理 {len(results)} 个查询")
