import time
import pandas as pd
import matplotlib.pyplot as plt
import sys
import io
import numpy as np
import random
from contextlib import contextmanager
from chainandnode_near_source_algorithm import (
    near_source_algorithm, evaluate_chains,
    sf_array, bandwidth_consumption_capacity, theta
)
from benchmark_random_layered_algorithm import random_layered_algorithm
from data_config import (
    nodes_array, nodes_array_25, nodes_array_30, nodes_array_35,
    topology_25, topology_30, topology_35
)

@contextmanager
def suppress_stdout():
    """临时重定向标准输出到空"""
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old_stdout

def get_random_source_dest(topology):
    """
    随机选择源节点和目标节点
    """
    n = len(topology)
    source = random.randint(0, n-1)
    dest = random.randint(0, n-1)
    while dest == source:  # 确保源节点和目标节点不同
        dest = random.randint(0, n-1)
    return source, dest

def run_algorithm_with_metrics(algorithm_func, topology, sf_array, nodes_array, theta, source, dest):
    """
    运行算法并收集性能指标
    """
    # 使用suppress_stdout来抑制算法执行过程中的输出
    with suppress_stdout():
        # 临时修改全局的source和dest
        import data_config
        original_source = data_config.source
        original_dest = data_config.dest
        data_config.source = source
        data_config.dest = dest
        
        try:
            # 运行算法
            pSFP, pSFC, bSFP, bSFC, runtime = algorithm_func(topology, sf_array, nodes_array, theta)
            
            # 验证算法结果是否有效
            if not pSFP or not pSFC or not bSFP or not bSFC:
                # 如果任何链路为空，返回None表示无效结果
                return None
            
            if runtime <= 0:
                # 如果运行时间无效，返回None表示无效结果
                return None
            
            # 评估链路性能
            primary_metrics, backup_metrics = evaluate_chains(
                pSFP, pSFC, bSFP, bSFC, topology, sf_array, nodes_array, bandwidth_consumption_capacity, runtime)
        finally:
            # 恢复原始的source和dest
            data_config.source = original_source
            data_config.dest = original_dest
    
    # 计算总成本
    total_cost = primary_metrics["总成本($/天)"] + backup_metrics["总成本($/天)"]
    
    # 验证成本是否有效
    if total_cost <= 0:
        # 如果总成本无效，返回None表示无效结果
        return None
    
    return {
        "运行时间(ms)": runtime,  # 使用算法返回的运行时间
        "总成本($/天)": total_cost,
        "CPU成本($/天)": primary_metrics["CPU成本($/天)"] + backup_metrics["CPU成本($/天)"],
        "带宽成本($/天)": primary_metrics["带宽成本($/天)"] + backup_metrics["带宽成本($/天)"],
        "总安全等级": primary_metrics["安全等级"] + backup_metrics["安全等级"]
    }

def run_multiple_trials(algorithm_func, topology, sf_array, nodes_array, theta, num_trials=1000):
    """
    对每个拓扑配置运行多次试验，确保获得指定数量的有效结果
    """
    runtime_results = []
    cost_results = []
    security_results = []
    
    max_attempts = num_trials * 5  # 最大尝试次数，避免无限循环
    attempts = 0
    
    while len(runtime_results) < num_trials and attempts < max_attempts:
        attempts += 1
        
        # 随机选择源节点和目标节点
        source, dest = get_random_source_dest(topology)
        
        metrics = run_algorithm_with_metrics(algorithm_func, topology, sf_array, nodes_array, theta, source, dest)
        
        if metrics is not None:
            # 结果有效，添加到结果列表
            runtime_results.append(metrics["运行时间(ms)"])
            cost_results.append(metrics["总成本($/天)"])
            security_results.append(metrics["总安全等级"])
        else:
            # 结果无效，继续尝试
            continue
    
    # 如果无法获得足够的有效结果，打印警告
    if len(runtime_results) < num_trials:
        print(f"\n警告: 算法 {algorithm_func.__name__} 只获得了 {len(runtime_results)}/{num_trials} 个有效结果")
        print(f"尝试了 {attempts} 次，其中 {attempts - len(runtime_results)} 次返回无效结果")
    
    # 如果没有获得任何有效结果，返回默认值
    if not runtime_results:
        print(f"\n错误: 算法 {algorithm_func.__name__} 无法获得任何有效结果")
        return {
            "runtime": {"mean": 0, "median": 0, "min": 0, "max": 0, "std": 0},
            "cost": {"mean": 0, "median": 0, "min": 0, "max": 0, "std": 0},
            "security": {"mean": 0, "median": 0, "min": 0, "max": 0, "std": 0}
        }
    
    return {
        "runtime": {
            "mean": np.mean(runtime_results),
            "median": np.median(runtime_results),
            "min": np.min(runtime_results),
            "max": np.max(runtime_results),
            "std": np.std(runtime_results)
        },
        "cost": {
            "mean": np.mean(cost_results),
            "median": np.median(cost_results),
            "min": np.min(cost_results),
            "max": np.max(cost_results),
            "std": np.std(cost_results)
        },
        "security": {
            "mean": np.mean(security_results),
            "median": np.median(security_results),
            "min": np.min(security_results),
            "max": np.max(security_results),
            "std": np.std(security_results)
        }
    }

def compare_algorithms_by_topology_size(theta, num_trials=1000):
    """
    比较两个算法在不同拓扑大小下的性能
    """
    results = []
    
    # 定义不同的拓扑配置和对应的节点数组
    topology_configs = {
        "25 nodes": (topology_25, nodes_array_25),
        "30 nodes": (topology_30, nodes_array_30),
        "35 nodes": (topology_35, nodes_array_35)
    }
    
    print(f"\n开始比较算法在不同拓扑大小下的性能...")
    print(f"安全需求 theta = {theta}")
    print(f"每个配置将运行 {num_trials} 次试验")
    print(f"注意: 如果算法返回无效结果（运行时间≤0或成本≤0），将自动重试直到获得有效结果")
    print(f"最大重试次数为 {num_trials * 5} 次，如果仍无法获得足够结果将显示警告")
    print("每次试验都会随机选择源节点和目标节点")
    
    for config_name, (topology, nodes_array_config) in topology_configs.items():
        print(f"\n测试配置 {config_name}...")
        
        # 运行近源算法多次
        near_source_stats = run_multiple_trials(
            near_source_algorithm, topology, sf_array, nodes_array_config, theta, num_trials)
        
        # 运行随机分层算法多次
        random_layered_stats = run_multiple_trials(
            random_layered_algorithm, topology, sf_array, nodes_array_config, theta, num_trials)
        
        # 记录结果
        results.append({
            "拓扑大小": config_name,
            "近源算法运行时间均值(ms)": round(near_source_stats["runtime"]["mean"], 2),
            "近源算法运行时间中位数(ms)": round(near_source_stats["runtime"]["median"], 2),
            "近源算法运行时间最小值(ms)": round(near_source_stats["runtime"]["min"], 2),
            "近源算法运行时间最大值(ms)": round(near_source_stats["runtime"]["max"], 2),
            "近源算法运行时间标准差(ms)": round(near_source_stats["runtime"]["std"], 2),
            "随机分层算法运行时间均值(ms)": round(random_layered_stats["runtime"]["mean"], 2),
            "随机分层算法运行时间中位数(ms)": round(random_layered_stats["runtime"]["median"], 2),
            "随机分层算法运行时间最小值(ms)": round(random_layered_stats["runtime"]["min"], 2),
            "随机分层算法运行时间最大值(ms)": round(random_layered_stats["runtime"]["max"], 2),
            "随机分层算法运行时间标准差(ms)": round(random_layered_stats["runtime"]["std"], 2),
            "近源算法总成本均值($/天)": round(near_source_stats["cost"]["mean"], 2),
            "近源算法总成本中位数($/天)": round(near_source_stats["cost"]["median"], 2),
            "近源算法总成本最小值($/天)": round(near_source_stats["cost"]["min"], 2),
            "近源算法总成本最大值($/天)": round(near_source_stats["cost"]["max"], 2),
            "近源算法总成本标准差($/天)": round(near_source_stats["cost"]["std"], 2),
            "随机分层算法总成本均值($/天)": round(random_layered_stats["cost"]["mean"], 2),
            "随机分层算法总成本中位数($/天)": round(random_layered_stats["cost"]["median"], 2),
            "随机分层算法总成本最小值($/天)": round(random_layered_stats["cost"]["min"], 2),
            "随机分层算法总成本最大值($/天)": round(random_layered_stats["cost"]["max"], 2),
            "随机分层算法总成本标准差($/天)": round(random_layered_stats["cost"]["std"], 2),
            "近源算法安全等级均值": round(near_source_stats["security"]["mean"], 2),
            "近源算法安全等级中位数": round(near_source_stats["security"]["median"], 2),
            "近源算法安全等级最小值": round(near_source_stats["security"]["min"], 2),
            "近源算法安全等级最大值": round(near_source_stats["security"]["max"], 2),
            "近源算法安全等级标准差": round(near_source_stats["security"]["std"], 2),
            "随机分层算法安全等级均值": round(random_layered_stats["security"]["mean"], 2),
            "随机分层算法安全等级中位数": round(random_layered_stats["security"]["median"], 2),
            "随机分层算法安全等级最小值": round(random_layered_stats["security"]["min"], 2),
            "随机分层算法安全等级最大值": round(random_layered_stats["security"]["max"], 2),
            "随机分层算法安全等级标准差": round(random_layered_stats["security"]["std"], 2)
        })
        print("完成")
    
    # 转换为DataFrame
    df = pd.DataFrame(results)
    
    # 设置显示格式
    pd.set_option('display.float_format', lambda x: '%.2f' % x)
    
    # 保存结果到CSV，设置浮点数格式
    df.to_csv('algorithm_comparison_by_topology_size_results.csv', index=False, float_format='%.2f')
    
    # 绘制图表
    plot_comparison_results_by_topology_size(df)
    
    return df

def plot_comparison_results_by_topology_size(df):
    """
    绘制比较结果的图表
    """
    # 创建图表
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
    
    # 设置x轴标签
    x_labels = df["拓扑大小"]
    x_positions = range(len(x_labels))
    
    # Academic paper color scheme
    paper_blue = '#1f77b4'  # 标准蓝色
    paper_red = '#d62728'   # 标准红色
    
    # 绘制运行时间对比 - 带误差条的折线图
    ax1.errorbar(x_positions, df["近源算法运行时间均值(ms)"], 
                 yerr=df["近源算法运行时间标准差(ms)"], 
                 marker='o', linewidth=2.5, markersize=8, label='Near Source Algorithm', 
                 color=paper_blue, alpha=0.9, capsize=3, capthick=1.5)
    ax1.errorbar(x_positions, df["随机分层算法运行时间均值(ms)"], 
                 yerr=df["随机分层算法运行时间标准差(ms)"], 
                 marker='s', linewidth=2.5, markersize=8, label='Random Layered Algorithm', 
                 color=paper_red, alpha=0.9, capsize=3, capthick=1.5)
    ax1.set_xlabel('Topology Size (Number of Nodes)')
    ax1.set_ylabel('Runtime (ms)')
    ax1.set_title('Algorithm Runtime Comparison Under Different Topology Sizes')
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(x_labels)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 绘制成本对比 - 带误差条的折线图
    ax2.errorbar(x_positions, df["近源算法总成本均值($/天)"], 
                 yerr=df["近源算法总成本标准差($/天)"], 
                 marker='o', linewidth=2.5, markersize=8, label='Near Source Algorithm Cost', 
                 color=paper_blue, alpha=0.9, capsize=3, capthick=1.5)
    ax2.errorbar(x_positions, df["随机分层算法总成本均值($/天)"], 
                 yerr=df["随机分层算法总成本标准差($/天)"], 
                 marker='s', linewidth=2.5, markersize=8, label='Random Layered Algorithm Cost', 
                 color=paper_red, alpha=0.9, capsize=3, capthick=1.5)
    ax2.set_xlabel('Topology Size (Number of Nodes)')
    ax2.set_ylabel('Cost ($/day)')
    ax2.set_title('Algorithm Cost Comparison Under Different Topology Sizes')
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(x_labels)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 绘制安全等级对比 - 带误差条的折线图
    ax3.errorbar(x_positions, df["近源算法安全等级均值"], 
                 yerr=df["近源算法安全等级标准差"], 
                 marker='o', linewidth=2.5, markersize=8, label='Near Source Algorithm Security', 
                 color=paper_blue, alpha=0.9, capsize=3, capthick=1.5)
    ax3.errorbar(x_positions, df["随机分层算法安全等级均值"], 
                 yerr=df["随机分层算法安全等级标准差"], 
                 marker='s', linewidth=2.5, markersize=8, label='Random Layered Algorithm Security', 
                 color=paper_red, alpha=0.9, capsize=3, capthick=1.5)
    ax3.set_xlabel('Topology Size (Number of Nodes)')
    ax3.set_ylabel('Security Level')
    ax3.set_title('Algorithm Security Level Comparison Under Different Topology Sizes')
    ax3.set_xticks(x_positions)
    ax3.set_xticklabels(x_labels)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('algorithm_comparison_by_topology_size_plots.png', dpi=300, bbox_inches='tight')
    plt.close()

def print_topology_info():
    """
    打印各个拓扑配置的基本信息
    """
    print("\n===== 拓扑配置信息 =====")
    configs = {
        "25 nodes": (topology_25, nodes_array_25),
        "30 nodes": (topology_30, nodes_array_30),
        "35 nodes": (topology_35, nodes_array_35)
    }
    
    for config_name, (topology, nodes_array_config) in configs.items():
        num_nodes = len(topology)
        num_edges = sum(sum(row) for row in topology) // 2  # 无向图，边数除以2
        avg_degree = (2 * num_edges) / num_nodes
        num_sfs = sum(len(node['sf_ids']) for node in nodes_array_config)
        print(f"{config_name}: 节点数={num_nodes}, 边数={num_edges}, 平均度数={avg_degree:.2f}, SF总数={num_sfs}")

if __name__ == "__main__":
    # 打印拓扑配置信息
    print_topology_info()
    
    # 设置安全需求值
    test_theta = theta  # 使用默认的theta值
    
    # 设置每个配置的试验次数
    num_trials = 1000
    
    # 运行比较
    results_df = compare_algorithms_by_topology_size(test_theta, num_trials)
    
    # 打印结果摘要
    print("\n===== 算法性能比较结果摘要 =====")
    print(f"安全需求 theta = {test_theta}")
    print(f"每个配置目标运行 {num_trials} 次试验")
    print("注意: 如果算法返回无效结果（空链路、运行时间≤0或成本≤0），该次计算会被丢弃并重试")
    print("最终结果仅基于有效的试验数据计算")
    print("每次试验都会随机选择源节点和目标节点")
    
    print("\n运行时间对比 (ms) - 均值:")
    time_df = results_df[["拓扑大小", 
                         "近源算法运行时间均值(ms)", 
                         "随机分层算法运行时间均值(ms)"]]
    print(time_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n成本对比 ($/天) - 均值:")
    cost_df = results_df[["拓扑大小", 
                         "近源算法总成本均值($/天)", 
                         "随机分层算法总成本均值($/天)"]]
    print(cost_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n安全等级对比 - 均值:")
    security_df = results_df[["拓扑大小", 
                             "近源算法安全等级均值", 
                             "随机分层算法安全等级均值"]]
    print(security_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n详细结果已保存到 'algorithm_comparison_by_topology_size_results.csv'")
    print("对比图表已保存到 'algorithm_comparison_by_topology_size_plots.png'")