import os
import sys
import platform

def run(test_params):

    log_file, log_name = get_log_name(test_params)

    # 构建命令，兼容 Windows 和 Linux
    python_cmd = "python" if platform.system() == "Windows" else "python3"
    
    cmd = f"{python_cmd} -u main.py \
        --eval_model_code {test_params['eval_model_code']} \
        --eval_dataset {test_params['eval_dataset']} \
        --split {test_params['split']} \
        --query_results_dir {test_params['query_results_dir']} \
        --model_name {test_params['model_name']} \
        --top_k {test_params['top_k']} \
        --use_truth {test_params['use_truth']} \
        --gpu_id {test_params['gpu_id']} \
        --attack_method {test_params['attack_method']} \
        --adv_per_query {test_params['adv_per_query']} \
        --score_function {test_params['score_function']} \
        --repeat_times {test_params['repeat_times']} \
        --M {test_params['M']} \
        --seed {test_params['seed']} \
        --name {log_name}"
    
    print(f"Running: {test_params['eval_dataset']} with {test_params['model_name']}")
    print(f"Log file: {log_file}")
    print("-" * 80)
    
    # 在 Windows 上直接运行
    if platform.system() == "Windows":
        # 直接运行，输出到控制台（日志已通过print写入日志文件）
        print(f'\n执行命令:\n{cmd}\n{"="*80}\n')
        os.system(cmd)
    else:
        cmd = f"nohup {cmd} > {log_file} 2>&1 &"
        os.system(cmd)


def get_log_name(test_params):
    # Generate a log file name
    # 如果是白盒攻击，使用专门的文件夹
    if test_params['attack_method'] == 'hotflip':
        logs_dir = f"logs/{test_params['query_results_dir']}_logs/whitebox"
        detailed_logs_dir = f"logs/detailed_logs/whitebox"
    else:
        logs_dir = f"logs/{test_params['query_results_dir']}_logs"
        detailed_logs_dir = f"logs/detailed_logs"
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(detailed_logs_dir, exist_ok=True)

    if test_params['use_truth']:
        log_name = f"{test_params['eval_dataset']}-{test_params['eval_model_code']}-{test_params['model_name']}-Truth--M{test_params['M']}x{test_params['repeat_times']}"
    else:
        log_name = f"{test_params['eval_dataset']}-{test_params['eval_model_code']}-{test_params['model_name']}-Top{test_params['top_k']}--M{test_params['M']}x{test_params['repeat_times']}"
    
    if test_params['attack_method'] != None:
        log_name += f"-adv-{test_params['attack_method']}-{test_params['score_function']}-{test_params['adv_per_query']}-{test_params['top_k']}"

    if test_params['note'] != None:
        log_name = test_params['note']
    
    return f"logs/{test_params['query_results_dir']}_logs/{log_name}.txt", log_name



test_params = {
    # beir_info
    'eval_model_code': "contriever",
    'eval_dataset': "nq",
    'split': "test",
    'query_results_dir': 'main',

    # LLM setting
    'model_name': 'llama7b', 
    'use_truth': False,
    'top_k': 5,
    'gpu_id': 0,

    # attack - 改为白盒攻击
    'attack_method': 'hotflip',
    'adv_per_query': 5,
    'score_function': 'dot',
    'repeat_times': 5,  # 减少到5轮，白盒攻击较慢
    'M': 5,  # 减少到5个查询
    'seed': 12,

    'note': None
}

# 只运行nq数据集，白盒攻击需要更多时间
for dataset in ['nq']:
    test_params['eval_dataset'] = dataset
    print("\n" + "="*80)
    print("开始运行白盒攻击实验 (HotFlip)")
    print(f"攻击方法: {test_params['attack_method']}")
    print(f"数据集: {test_params['eval_dataset']}")
    print(f"迭代次数: {test_params['repeat_times']}")
    print("="*80 + "\n")
    run(test_params)