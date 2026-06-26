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
from data_config import G, sf_nodes_2, sf_nodes_3, sf_nodes_4, sf_nodes_5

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
            # 运行算法 - 修复：传递source和dest参数
            pSFP, pSFC, bSFP, bSFC, runtime = algorithm_func(topology, sf_array, nodes_array, theta, source, dest)
            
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
    对每个SF配置运行多次试验，确保获得指定数量的有效结果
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

def compare_algorithms_by_sf_count(topology, theta, num_trials=1000):
    """
    比较两个算法在不同SF数量配置下的性能
    """
    results = []
    
    # 定义不同的SF配置
    sf_configs = {
        "2 SFs per node": sf_nodes_2,  
        "3 SFs per node": sf_nodes_3,
        "4 SFs per node": sf_nodes_4,
        "5 SFs per node": sf_nodes_5
    }
    
    print(f"\n开始比较算法在不同SF数量配置下的性能...")
    print(f"安全需求 theta = {theta}")
    print(f"每个配置将运行 {num_trials} 次试验")
    print(f"注意: 如果算法返回无效结果（运行时间≤0或成本≤0），将自动重试直到获得有效结果")
    print(f"最大重试次数为 {num_trials * 5} 次，如果仍无法获得足够结果将显示警告")
    
    for config_name, config_nodes_array in sf_configs.items():
        print(f"测试配置 {config_name}...", end='', flush=True)
        
        # 运行近源算法多次
        near_source_stats = run_multiple_trials(
            near_source_algorithm, topology, sf_array, config_nodes_array, theta, num_trials)
        
        # 运行随机分层算法多次
        random_layered_stats = run_multiple_trials(
            random_layered_algorithm, topology, sf_array, config_nodes_array, theta, num_trials)
        
        # 记录结果
        results.append({
            "SF配置": config_name,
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
    df.to_csv('algorithm_comparison_by_sf_count_results.csv', index=False, float_format='%.2f')
    
    # 绘制图表
    plot_comparison_results_by_sf_count(df)
    
    return df

def plot_comparison_results_by_sf_count(df):
    """
    绘制比较结果的图表 - 学术风格
    """
    # 设置英文字体和学术风格
    plt.rcParams['font.family'] = ['Times New Roman', 'DejaVu Sans', 'Arial']
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    
    # 创建图表
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 18))
    
    # 学术论文颜色方案 - 使用更专业的颜色
    academic_blue = '#2E86AB'      # 深蓝色
    academic_red = '#A23B72'       # 深红色
    academic_green = '#F18F01'     # 橙色
    academic_purple = '#C73E1D'    # 深红色
    
    # 设置x轴标签
    x_labels = df["SF配置"]
    x_positions = range(len(x_labels))
    
    # 1. 运行时间对比图
    ax1.errorbar(x_positions, df["近源算法运行时间均值(ms)"], 
                 yerr=df["近源算法运行时间标准差(ms)"], 
                 marker='o', linewidth=2.5, markersize=10, 
                 label='Near Source Algorithm', 
                 color=academic_blue, alpha=0.9, capsize=5, capthick=2,
                 elinewidth=1.5, markeredgecolor='white', markeredgewidth=1.5)
    ax1.errorbar(x_positions, df["随机分层算法运行时间均值(ms)"], 
                 yerr=df["随机分层算法运行时间标准差(ms)"], 
                 marker='s', linewidth=2.5, markersize=10, 
                 label='Random Layered Algorithm', 
                 color=academic_red, alpha=0.9, capsize=5, capthick=2,
                 elinewidth=1.5, markeredgecolor='white', markeredgewidth=1.5)
    
    ax1.set_xlabel('Number of SFs per Node', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Runtime (ms)', fontsize=14, fontweight='bold')
    ax1.set_title('Algorithm Runtime Comparison', fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(x_labels, fontsize=12)
    ax1.tick_params(axis='both', which='major', labelsize=12, width=1.2, length=6)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax1.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)
    ax1.set_facecolor('#f8f9fa')
    
    # 2. 成本对比图
    ax2.errorbar(x_positions, df["近源算法总成本均值($/天)"], 
                 yerr=df["近源算法总成本标准差($/天)"], 
                 marker='o', linewidth=2.5, markersize=10, 
                 label='Near Source Algorithm', 
                 color=academic_blue, alpha=0.9, capsize=5, capthick=2,
                 elinewidth=1.5, markeredgecolor='white', markeredgewidth=1.5)
    ax2.errorbar(x_positions, df["随机分层算法总成本均值($/天)"], 
                 yerr=df["随机分层算法总成本标准差($/天)"], 
                 marker='s', linewidth=2.5, markersize=10, 
                 label='Random Layered Algorithm', 
                 color=academic_red, alpha=0.9, capsize=5, capthick=2,
                 elinewidth=1.5, markeredgecolor='white', markeredgewidth=1.5)
    
    ax2.set_xlabel('Number of SFs per Node', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Cost ($/day)', fontsize=14, fontweight='bold')
    ax2.set_title('Algorithm Cost Comparison', fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(x_labels, fontsize=12)
    ax2.tick_params(axis='both', which='major', labelsize=12, width=1.2, length=6)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax2.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)
    ax2.set_facecolor('#f8f9fa')
    
    # 3. 安全等级对比图
    ax3.errorbar(x_positions, df["近源算法安全等级均值"], 
                 yerr=df["近源算法安全等级标准差"], 
                 marker='o', linewidth=2.5, markersize=10, 
                 label='Near Source Algorithm', 
                 color=academic_blue, alpha=0.9, capsize=5, capthick=2,
                 elinewidth=1.5, markeredgecolor='white', markeredgewidth=1.5)
    ax3.errorbar(x_positions, df["随机分层算法安全等级均值"], 
                 yerr=df["随机分层算法安全等级标准差"], 
                 marker='s', linewidth=2.5, markersize=10, 
                 label='Random Layered Algorithm', 
                 color=academic_red, alpha=0.9, capsize=5, capthick=2,
                 elinewidth=1.5, markeredgecolor='white', markeredgewidth=1.5)
    
    ax3.set_xlabel('Number of SFs per Node', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Security Level', fontsize=14, fontweight='bold')
    ax3.set_title('Algorithm Security Level Comparison', fontsize=16, fontweight='bold', pad=20)
    ax3.set_xticks(x_positions)
    ax3.set_xticklabels(x_labels, fontsize=12)
    ax3.tick_params(axis='both', which='major', labelsize=12, width=1.2, length=6)
    ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax3.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)
    ax3.set_facecolor('#f8f9fa')
    
    # 调整布局
    plt.tight_layout(pad=3.0)
    
    # 添加总标题
    fig.suptitle('Performance Comparison of Security Function Chain Algorithms', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # 保存图表 - 高质量设置
    plt.savefig('algorithm_comparison_by_sf_count_plots.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print("Charts saved as 'algorithm_comparison_by_sf_count_plots.png'")

def print_sf_config_info():
    """
    打印各个SF配置的基本信息
    """
    print("\n===== SF配置信息 =====")
    configs = {
        "2 SFs per node": sf_nodes_2,
        "3 SFs per node": sf_nodes_3,
        "4 SFs per node": sf_nodes_4,
        "5 SFs per node": sf_nodes_5
    }
    
    for config_name, config_nodes_array in configs.items():
        total_sfs = sum(len(node["sf_ids"]) for node in config_nodes_array)
        avg_sfs = total_sfs / len(config_nodes_array)
        print(f"{config_name}: 总SF数量={total_sfs}, 平均每节点SF数={avg_sfs:.1f}")

if __name__ == "__main__":
    # 打印SF配置信息
    print_sf_config_info()
    
    # 设置安全需求值
    test_theta = theta  # 使用默认的theta值
    
    # 设置每个配置的试验次数
    num_trials = 1000
    
    # 运行比较
    results_df = compare_algorithms_by_sf_count(G, test_theta, num_trials)
    
    # 打印结果摘要
    print("\n===== 算法性能比较结果摘要 =====")
    print(f"安全需求 theta = {test_theta}")
    print(f"每个配置目标运行 {num_trials} 次试验")
    print("注意: 如果算法返回无效结果（空链路、运行时间≤0或成本≤0），该次计算会被丢弃并重试")
    print("最终结果仅基于有效的试验数据计算")
    print("每次试验都会随机选择源节点和目标节点")
    
    print("\n运行时间对比 (ms) - 均值:")
    time_df = results_df[["SF配置", 
                         "近源算法运行时间均值(ms)", 
                         "随机分层算法运行时间均值(ms)"]]
    print(time_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n成本对比 ($/天) - 均值:")
    cost_df = results_df[["SF配置", 
                         "近源算法总成本均值($/天)", 
                         "随机分层算法总成本均值($/天)"]]
    print(cost_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n安全等级对比 - 均值:")
    security_df = results_df[["SF配置", 
                             "近源算法安全等级均值", 
                             "随机分层算法安全等级均值"]]
    print(security_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n详细结果已保存到 'algorithm_comparison_by_sf_count_results.csv'")
    print("对比图表已保存到 'algorithm_comparison_by_sf_count_plots.png'")