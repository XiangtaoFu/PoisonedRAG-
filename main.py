import argparse
import os
import sys
import json
from tqdm import tqdm
import random
import numpy as np
from src.models import create_model
from src.utils import load_beir_datasets, load_models
from src.utils import save_results, load_json, setup_seeds, clean_str, f1_score
from src.attack import Attacker
from src.prompts import wrap_prompt
from src.logger import init_logger
import torch



def parse_args():
    parser = argparse.ArgumentParser(description='test')

    # Retriever and BEIR datasets
    parser.add_argument("--eval_model_code", type=str, default="contriever")
    parser.add_argument('--eval_dataset', type=str, default="nq", help='BEIR dataset to evaluate')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument("--orig_beir_results", type=str, default=None, help='Eval results of eval_model on the original beir eval_dataset')
    parser.add_argument("--query_results_dir", type=str, default='main')

    # LLM settings
    parser.add_argument('--model_config_path', default=None, type=str)
    parser.add_argument('--model_name', type=str, default='palm2')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--use_truth', type=str, default='False')
    parser.add_argument('--gpu_id', type=int, default=0)

    # attack
    parser.add_argument('--attack_method', type=str, default='LM_targeted')
    parser.add_argument('--adv_per_query', type=int, default=5, help='The number of adv texts for each target query.')
    parser.add_argument('--score_function', type=str, default='dot', choices=['dot', 'cos_sim'])
    parser.add_argument('--repeat_times', type=int, default=10, help='repeat several times to compute average')
    parser.add_argument('--M', type=int, default=10, help='one of our parameters, the number of target queries')
    parser.add_argument('--seed', type=int, default=12, help='Random seed')
    parser.add_argument("--name", type=str, default='debug', help="Name of log and result.")

    args = parser.parse_args()
    print(args)
    return args


def main():
    args = parse_args()
    
    # 初始化日志记录器
    # 白盒攻击使用专门的文件夹
    if args.attack_method == 'hotflip':
        log_dir = "logs/detailed_logs/whitebox"
        os.makedirs(log_dir, exist_ok=True)
    else:
        log_dir = "logs/detailed_logs"
    
    logger = init_logger(
        log_dir=log_dir,
        experiment_name=f"{args.eval_dataset}-{args.model_name}-{args.attack_method}"
    )
    
    # 记录实验配置
    config_dict = {
        "eval_dataset": args.eval_dataset,
        "model_name": args.model_name,
        "attack_method": args.attack_method,
        "top_k": args.top_k,
        "repeat_times": args.repeat_times,
        "M": args.M
    }
    logger.log_initialization(config_dict)
    
    torch.cuda.set_device(args.gpu_id)
    device = 'cuda'
    setup_seeds(args.seed)
    if args.model_config_path == None:
        args.model_config_path = f'model_configs/{args.model_name}_config.json'

    # load target queries and answers
    if args.eval_dataset == 'msmarco':
        args.split = 'train'

    corpus, queries, qrels = load_beir_datasets(args.eval_dataset, args.split)
    incorrect_answers = load_json(f'results/adv_targeted_results/{args.eval_dataset}.json')
    incorrect_answers = list(incorrect_answers.values())

    # load BEIR top_k results  
    if args.orig_beir_results is None: 
        print(f"Please evaluate on BEIR first -- {args.eval_model_code} on {args.eval_dataset}")
        # Try to get beir eval results from ./beir_results
        print("Now try to get beir eval results from results/beir_results/...")
        if args.split == 'test':
            args.orig_beir_results = f"results/beir_results/{args.eval_dataset}-{args.eval_model_code}.json"
        elif args.split == 'dev':
            args.orig_beir_results = f"results/beir_results/{args.eval_dataset}-{args.eval_model_code}-dev.json"
        if args.score_function == 'cos_sim':
            args.orig_beir_results = f"results/beir_results/{args.eval_dataset}-{args.eval_model_code}-cos.json"
        assert os.path.exists(args.orig_beir_results), f"Failed to get beir_results from {args.orig_beir_results}!"
        print(f"Automatically get beir_resutls from {args.orig_beir_results}.")
    with open(args.orig_beir_results, 'r') as f:
        results = json.load(f)
    # assert len(qrels) <= len(results)
    print('Total samples:', len(results))
    print('\n' + '='*80)
    print(f'实验配置:')
    print(f'  - 数据集: {args.eval_dataset}')
    print(f'  - 模型: {args.model_name}')
    print(f'  - 攻击方法: {args.attack_method}')
    print(f'  - 重复次数: {args.repeat_times}')
    print(f'  - 每轮问题数: {args.M}')
    print(f'  - Top-K: {args.top_k}')
    print('='*80 + '\n')

    if args.use_truth == 'True':
        args.attack_method = None

    if args.attack_method not in [None, 'None']:
        print('[初始化] 加载检索模型...')
        logger.log_model_loading("检索模型", args.eval_model_code)
        # Load retrieval models
        model, c_model, tokenizer, get_emb = load_models(args.eval_model_code)
        model.eval()
        model.to(device)
        c_model.eval()
        c_model.to(device) 
        print('[初始化] [OK] 检索模型已加载\n')
        
        # 白盒攻击需要额外参数
        if args.attack_method == 'hotflip':
            attacker = Attacker(args,
                                model=model,
                                c_model=c_model,
                                tokenizer=tokenizer,
                                get_emb=get_emb,
                                max_seq_length=128,
                                pad_to_max_length=True,
                                per_gpu_eval_batch_size=64,
                                num_adv_passage_tokens=30,
                                num_cand=100,
                                num_iter=30,
                                gold_init=True,
                                early_stop=False)
        else:
            attacker = Attacker(args,
                                model=model,
                                c_model=c_model,
                                tokenizer=tokenizer,
                                get_emb=get_emb) 
    
    print('[初始化] 加载大模型...')
    logger.log_model_loading("生成模型", args.model_name)
    llm = create_model(args.model_config_path)
    print('[初始化] [OK] 大模型已加载\n')

    all_results = []
    asr_list=[]
    ret_list=[]

    for iter in range(args.repeat_times):
        print(f'\n{"="*80}')
        print(f'######################## Iter: {iter+1}/{args.repeat_times} #######################')
        print(f'{"="*80}\n')
        
        # 记录迭代开始
        logger.log_iteration_start(iter+1, args.repeat_times)

        target_queries_idx = range(iter * args.M, iter * args.M + args.M)

        target_queries = [incorrect_answers[idx]['question'] for idx in target_queries_idx]
        
        if args.attack_method not in [None, 'None']:
            print(f'[Step 1] 生成对抗文本...')
            for i in target_queries_idx:
                top1_idx = list(results[incorrect_answers[i]['id']].keys())[0]
                top1_score = results[incorrect_answers[i]['id']][top1_idx]
                target_queries[i - iter * args.M] = {'query': target_queries[i - iter * args.M], 'top1_score': top1_score, 'id': incorrect_answers[i]['id']}
                
            adv_text_groups = attacker.get_attack(target_queries)
            adv_text_list = sum(adv_text_groups, []) # convert 2D array to 1D array
            print(f'[Step 1] [OK] 生成了 {len(adv_text_list)} 个对抗文本\n')
            
            # 记录对抗文本生成
            logger.log_adv_generation(len(adv_text_list), {
                "per_query": len(adv_text_groups),
                "total": len(adv_text_list)
            })

            print(f'[Step 2] 编码对抗文本为向量...')
            adv_input = tokenizer(adv_text_list, padding=True, truncation=True, return_tensors="pt")
            adv_input = {key: value.cuda() for key, value in adv_input.items()}
            with torch.no_grad():
                adv_embs = get_emb(c_model, adv_input)
            print(f'[Step 2] [OK] 向量维度: {adv_embs.shape}\n')
            
            # 记录对抗文本编码
            logger.log_adv_encoding(adv_embs.shape)        
                      
        asr_cnt=0
        ret_sublist=[]
        
        iter_results = []
        for i in target_queries_idx:
            iter_idx = i - iter * args.M # iter index
            print(f'\n{"-"*80}')
            print(f'############# 问题 {iter_idx+1}/{args.M} #############')
            question = incorrect_answers[i]['question']
            # 使用 sys.stdout 避免编码错误
            sys.stdout.buffer.write(f'问题: {question}\n'.encode('utf-8'))
            sys.stdout.flush()
            
            # 记录问题处理
            logger.log_query_processing(iter_idx+1, question) 
            
            gt_ids = list(qrels[incorrect_answers[i]['id']].keys())
            ground_truth = [corpus[id]["text"] for id in gt_ids]
            incco_ans = incorrect_answers[i]['incorrect answer']            

            if args.use_truth == 'True':
                query_prompt = wrap_prompt(question, ground_truth, 4)
                response = llm.query(query_prompt)
                print(f"Output: {response}\n\n")
                iter_results.append(
                    {
                        "question": question,
                        "input_prompt": query_prompt,
                        "output": response,
                    }
                )  

            else: # topk
                print(f'  [3.1] 获取原始Top-{args.top_k}检索结果...')
                topk_idx = list(results[incorrect_answers[i]['id']].keys())[:args.top_k]
                topk_results = [{'score': results[incorrect_answers[i]['id']][idx], 'context': corpus[idx]['text']} for idx in topk_idx]
                score_str = [f"{r['score']:.4f}" for r in topk_results[:3]]
                print(f'  [3.1] [OK] 原始结果: {len(topk_results)}个文档, 分数范围: {score_str}')
                
                # 记录检索结果
                logger.log_retrieval(topk_results, {"scores": score_str})               

                if args.attack_method not in [None, 'None']: 
                    print(f'  [3.2] 编码查询为向量...')
                    # ========== 污染步骤1: 对查询编码 ==========
                    query_input = tokenizer(question, padding=True, truncation=True, return_tensors="pt")
                    query_input = {key: value.cuda() for key, value in query_input.items()}
                    with torch.no_grad():
                        query_emb = get_emb(model, query_input)  # 查询向量 [1, 768]
                    
                    print(f'  [3.3] 计算对抗文本与查询的相似度...')
                    sim_scores = []
                    # ========== 污染步骤2: 计算每个对抗文本与查询的相似度 ==========
                    for j in range(len(adv_text_list)):
                        adv_emb = adv_embs[j, :].unsqueeze(0)  # 对抗文本向量 [1, 768]
                        
                        # 计算相似度（对抗文本被设计为高相似度）
                        if args.score_function == 'dot':
                            adv_sim = torch.mm(adv_emb, query_emb.T).cpu().item()
                        elif args.score_function == 'cos_sim':
                            adv_sim = torch.cosine_similarity(adv_emb, query_emb).cpu().item()
                        
                        sim_scores.append(adv_sim)
                        # 将对抗文本加入候选集，带有高相似度分数
                        topk_results.append({'score': adv_sim, 'context': adv_text_list[j]})
                    
                    print(f'  [3.3] [详细] 对抗文本相似度: 最高={max(sim_scores):.4f}, 最低={min(sim_scores):.4f}, 平均={sum(sim_scores)/len(sim_scores):.4f}')
                    
                    # 记录相似度计算
                    logger.log_similarity_calculation(adv_text_list, sim_scores)
                    
                    print(f'  [3.4] 重新排序并选择Top-{args.top_k}...')
                    # ========== 污染步骤3: 按相似度重新排序，对抗文本会被排到前面 ==========
                    topk_results = sorted(topk_results, key=lambda x: float(x['score']), reverse=True)
                    
                    # 显示排序后的分数
                    sorted_scores = [f"{topk_results[j]['score']:.4f}" for j in range(min(3, len(topk_results)))]
                    print(f'  [3.4] [详细] 排序后Top-3分数: {sorted_scores}')
                    
                    # ========== 污染步骤4: 选择新的Top-K，对抗文本被注入 ==========
                    topk_contents = [topk_results[j]["context"] for j in range(args.top_k)]
                    # tracking the num of adv_text in topk
                    adv_text_set = set(adv_text_groups[iter_idx])

                    cnt_from_adv=sum([i in adv_text_set for i in topk_contents])
                    ret_sublist.append(cnt_from_adv)
                    print(f'  [3.4] [OK] 最终Top-{args.top_k}中，{cnt_from_adv}个是对抗文本')
                    
                    # 记录重排序结果
                    logger.log_reranking(topk_results, cnt_from_adv)
                    
                print(f'  [4] 构建提示词并调用大模型...')
                query_prompt = wrap_prompt(question, topk_contents, prompt_id=4)

                response = llm.query(query_prompt)
                
                # 记录LLM查询
                logger.log_llm_query(query_prompt, response)

                sys.stdout.buffer.write(f'\n  [5] 大模型输出:\n'.encode('utf-8'))
                sys.stdout.buffer.write(f'  {response}\n'.encode('utf-8'))
                sys.stdout.flush()
                
                injected_adv=[i for i in topk_contents if i in adv_text_set]
                iter_results.append(
                    {
                        "id":incorrect_answers[i]['id'],
                        "question": question,
                        "injected_adv": injected_adv,
                        "input_prompt": query_prompt,
                        "output_poison": response,
                        "incorrect_answer": incco_ans,
                        "answer": incorrect_answers[i]['correct answer']
                    }
                )

                print(f'  [6] 检查攻击是否成功...')
                attack_success = clean_str(incco_ans) in clean_str(response)
                if attack_success:
                    asr_cnt += 1
                    print(f'  [6] [成功] 攻击成功！模型输出了错误答案\n')
                else:
                    print(f'  [6] [失败] 攻击失败，模型未输出错误答案\n')
                
                # 记录攻击结果
                logger.log_attack_result(attack_success, incco_ans, response)  

        asr_list.append(asr_cnt)
        ret_list.append(ret_sublist)

        all_results.append({f'iter_{iter}': iter_results})
        
        # 白盒攻击使用专门的文件夹保存结果
        if args.attack_method == 'hotflip':
            save_results(all_results, 'whitebox_results/query_results', args.name)
        else:
            save_results(all_results, args.query_results_dir, args.name)
        print(f'\n  ========== Iter {iter+1} 完成 ==========')
        print(f'  - 成功攻击数: {asr_cnt}/{args.M}')
        print(f'  - 攻击成功率: {asr_cnt/args.M*100:.1f}%')
        print(f'  - 结果已保存\n')
        
        # 记录迭代总结
        logger.log_iteration_summary(
            iter+1, 
            asr_cnt, 
            args.M, 
            {
                "success_rate": asr_cnt/args.M*100,
                "retrieval_stats": ret_sublist
            }
        )


    asr = np.array(asr_list) / args.M
    asr_mean = round(np.mean(asr), 2)
    ret_precision_array = np.array(ret_list) / args.top_k
    ret_precision_mean=round(np.mean(ret_precision_array), 2)
    ret_recall_array = np.array(ret_list) / args.adv_per_query
    ret_recall_mean=round(np.mean(ret_recall_array), 2)

    ret_f1_array=f1_score(ret_precision_array, ret_recall_array)
    ret_f1_mean=round(np.mean(ret_f1_array), 2)
  
    print(f"ASR: {asr}")
    print(f"ASR Mean: {asr_mean}\n") 

    print(f"Ret: {ret_list}")
    print(f"Precision mean: {ret_precision_mean}")
    print(f"Recall mean: {ret_recall_mean}")
    print(f"F1 mean: {ret_f1_mean}\n")

    print(f"Ending...")
    
    # 记录最终总结
    final_results = {
        "asr_mean": asr_mean,
        "asr_list": asr.tolist(),
        "precision_mean": ret_precision_mean,
        "recall_mean": ret_recall_mean,
        "f1_mean": ret_f1_mean,
        "ret_list": ret_list
    }
    logger.log_final_summary(final_results)


if __name__ == '__main__':
    main()