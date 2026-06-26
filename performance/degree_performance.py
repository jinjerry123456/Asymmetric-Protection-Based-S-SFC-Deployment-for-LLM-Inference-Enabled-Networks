import time
import pandas as pd
import matplotlib.pyplot as plt
import sys
import io
import numpy as np
import random
import os
from contextlib import contextmanager

# 添加父目录到路径以导入模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chainandnode_near_source_algorithm import (
    near_source_algorithm, evaluate_chains,
    sf_array, bandwidth_consumption_capacity
)
from benchmark_random_layered_algorithm import random_layered_algorithm
from data_config import (
    degree_3, degree_4, degree_5, degree_6,
    sf_nodes_2, sf_nodes_3, sf_nodes_4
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
            # 运行算法 - 传递source和dest参数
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

def run_multiple_trials(algorithm_func, topology, sf_array, nodes_array, theta, num_trials=50):
    """
    对每个配置运行多次试验，确保获得指定数量的有效结果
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

def collect_all_data_by_degree(num_trials=50):
    """
    收集所有配置在不同degree下的数据
    """
    # 定义测试参数
    test_thetas = [10, 15, 20, 25, 30, 35, 40]  # 不同的安全需求
    topologies = {
        "degree_3": degree_3,
        "degree_4": degree_4,
        "degree_5": degree_5,
        "degree_6": degree_6
    }
    sf_configs = {
        "sf_nodes_2": sf_nodes_2,
        "sf_nodes_3": sf_nodes_3,
        "sf_nodes_4": sf_nodes_4
    }
    
    # 存储所有数据
    all_data = []
    
    print(f"\n开始收集degree性能数据...")
    print(f"安全需求: {test_thetas}")
    print(f"拓扑度数: {list(topologies.keys())}")
    print(f"SF配置: {list(sf_configs.keys())}")
    print(f"每个配置将运行 {num_trials} 次试验")
    
    total_combinations = len(test_thetas) * len(topologies) * len(sf_configs)
    current_combination = 0
    
    # 遍历所有参数组合
    for degree_name, topology in topologies.items():
        print(f"\n处理degree = {degree_name}")
        
        for theta in test_thetas:
            for sf_config_name, config_nodes_array in sf_configs.items():
                current_combination += 1
                print(f"  配置 {current_combination}/{total_combinations}: theta={theta} + {sf_config_name}...", end='', flush=True)
                
                # 运行近源算法多次
                near_source_stats = run_multiple_trials(
                    near_source_algorithm, topology, sf_array, config_nodes_array, theta, num_trials)
                
                # 运行随机分层算法多次
                random_layered_stats = run_multiple_trials(
                    random_layered_algorithm, topology, sf_array, config_nodes_array, theta, num_trials)
                
                # 记录结果
                all_data.append({
                    "拓扑度数": degree_name,
                    "安全需求(theta)": theta,
                    "SF配置": sf_config_name,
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
    df = pd.DataFrame(all_data)
    
    # 设置显示格式
    pd.set_option('display.float_format', lambda x: '%.2f' % x)
    
    # 创建combine_result文件夹（如果不存在）
    output_dir = 'combine_result'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 保存结果到CSV
    df.to_csv(os.path.join(output_dir, 'degree_performance_all_results.csv'), index=False, float_format='%.2f')
    
    # 绘制图表
    plot_degree_performance_results(df, output_dir)
    
    return df

def plot_degree_performance_results(df, output_dir):
    """
    绘制degree性能比较结果的图表 - 合并所有配置的数据，三组均为柱状图并加趋势线
    """
    # 设置学术字体和样式
    plt.rcParams['font.family'] = ['Times New Roman', 'DejaVu Sans', 'serif']
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.left'] = True
    plt.rcParams['axes.spines.bottom'] = True
    
    # 创建图表
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 6))
    
    # 学术配色方案
    academic_blue = '#56AEDE'      # R86 G174 B222
    academic_red = '#EE7A5F'       # R238 G122 B95
    
    # 按degree值分组计算统计信息
    degree_values = sorted(df['拓扑度数'].unique())
    x_labels = [deg.replace('degree_', '') for deg in degree_values]
    x_positions = np.arange(len(x_labels))
    width = 0.35  # 柱状图宽度
    
    # 计算每个degree值下所有配置的统计信息
    near_source_runtime_means = []
    near_source_runtime_stds = []
    random_layered_runtime_means = []
    random_layered_runtime_stds = []
    
    near_source_cost_means = []
    near_source_cost_stds = []
    random_layered_cost_means = []
    random_layered_cost_stds = []
    
    near_source_security_means = []
    near_source_security_stds = []
    random_layered_security_means = []
    random_layered_security_stds = []
    
    for degree in degree_values:
        degree_data = df[df['拓扑度数'] == degree]
        
        # 运行时间统计
        near_source_runtime_means.append(degree_data['近源算法运行时间均值(ms)'].mean())
        near_source_runtime_stds.append(degree_data['近源算法运行时间均值(ms)'].std())
        random_layered_runtime_means.append(degree_data['随机分层算法运行时间均值(ms)'].mean())
        random_layered_runtime_stds.append(degree_data['随机分层算法运行时间均值(ms)'].std())
        
        # 成本统计
        near_source_cost_means.append(degree_data['近源算法总成本均值($/天)'].mean())
        near_source_cost_stds.append(degree_data['近源算法总成本均值($/天)'].std())
        random_layered_cost_means.append(degree_data['随机分层算法总成本均值($/天)'].mean())
        random_layered_cost_stds.append(degree_data['随机分层算法总成本均值($/天)'].std())
        
        # 安全等级统计
        near_source_security_means.append(degree_data['近源算法安全等级均值'].mean())
        near_source_security_stds.append(degree_data['近源算法安全等级均值'].std())
        random_layered_security_means.append(degree_data['随机分层算法安全等级均值'].mean())
        random_layered_security_stds.append(degree_data['随机分层算法安全等级均值'].std())
    
    # 1. 成本对比图 - 柱状图+趋势线
    bars3 = ax1.bar(x_positions - width/2, near_source_cost_means, width, 
                    label='Near Source Algorithm', color=academic_blue, alpha=0.9, 
                    yerr=near_source_cost_stds, capsize=3, ecolor='gray', 
                    edgecolor='white', linewidth=1.5)
    bars4 = ax1.bar(x_positions + width/2, random_layered_cost_means, width, 
                    label='Random Layered Algorithm', color=academic_red, alpha=0.9, 
                    yerr=random_layered_cost_stds, capsize=3, ecolor='gray', 
                    edgecolor='white', linewidth=1.5)
    ax1.plot(x_positions, near_source_cost_means, color=academic_blue, marker='o', linestyle='--', linewidth=2, label='Near Source Trend')
    ax1.plot(x_positions, random_layered_cost_means, color=academic_red, marker='s', linestyle='--', linewidth=2, label='Random Layered Trend')
    # 数值标签 - 显示均值和标准差
    # for i, (bar, mean_val, std_val) in enumerate(zip(bars3, near_source_cost_means, near_source_cost_stds)):
    #     height = bar.get_height()
    #     ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01, 
    #             f'{mean_val:.2f}\n±{std_val:.2f}', ha='center', va='bottom', 
    #             fontsize=12, fontweight='bold')
    # for i, (bar, mean_val, std_val) in enumerate(zip(bars4, random_layered_cost_means, random_layered_cost_stds)):
    #     height = bar.get_height()
    #     ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01, 
    #             f'{mean_val:.2f}\n±{std_val:.2f}', ha='center', va='bottom', 
    #             fontsize=12, fontweight='bold')
    ax1.set_xlabel('Topology Degree', fontsize=24, fontweight='bold')
    ax1.set_ylabel('Cost ($/day)', fontsize=24, fontweight='bold')
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(x_labels, fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax1.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax1.get_yticklabels():
        label.set_fontweight('bold')
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax1.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':14})
    ax1.set_facecolor('#f8f9fa')
    y_max = max(max(near_source_cost_means), max(random_layered_cost_means))
    ax1.set_ylim(0, y_max * 1.6)
    
    # 2. 安全等级对比图 - 柱状图+趋势线
    bars5 = ax2.bar(x_positions - width/2, near_source_security_means, width, 
                    label='Near Source Algorithm', color=academic_blue, alpha=0.9, 
                    yerr=near_source_security_stds, capsize=3, ecolor='gray', 
                    edgecolor='white', linewidth=1.5)
    bars6 = ax2.bar(x_positions + width/2, random_layered_security_means, width, 
                    label='Random Layered Algorithm', color=academic_red, alpha=0.9, 
                    yerr=random_layered_security_stds, capsize=3, ecolor='gray', 
                    edgecolor='white', linewidth=1.5)
    ax2.plot(x_positions, near_source_security_means, color=academic_blue, marker='o', linestyle='--', linewidth=2, label='Near Source Trend')
    ax2.plot(x_positions, random_layered_security_means, color=academic_red, marker='s', linestyle='--', linewidth=2, label='Random Layered Trend')
    ax2.set_xlabel('Topology Degree', fontsize=24, fontweight='bold')
    ax2.set_ylabel('Security Level', fontsize=24, fontweight='bold')
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(x_labels, fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax2.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax2.get_yticklabels():
        label.set_fontweight('bold')
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax2.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':14})
    ax2.set_facecolor('#f8f9fa')
    y_max = max(max(near_source_security_means), max(random_layered_security_means))
    ax2.set_ylim(0, y_max * 1.6)
    
    # 3. 运行时间对比图 - 柱状图+趋势线
    bars1 = ax3.bar(x_positions - width/2, near_source_runtime_means, width, 
                    label='Near Source Algorithm', color=academic_blue, alpha=0.9, 
                    yerr=near_source_runtime_stds, capsize=3, ecolor='gray', 
                    edgecolor='white', linewidth=1.5)
    bars2 = ax3.bar(x_positions + width/2, random_layered_runtime_means, width, 
                    label='Random Layered Algorithm', color=academic_red, alpha=0.9, 
                    yerr=random_layered_runtime_stds, capsize=3, ecolor='gray', 
                    edgecolor='white', linewidth=1.5)
    ax3.plot(x_positions, near_source_runtime_means, color=academic_blue, marker='o', linestyle='--', linewidth=2, label='Near Source Trend')
    ax3.plot(x_positions, random_layered_runtime_means, color=academic_red, marker='s', linestyle='--', linewidth=2, label='Random Layered Trend')
    ax3.set_xlabel('Topology Degree', fontsize=24, fontweight='bold')
    ax3.set_ylabel('Runtime (ms)', fontsize=24, fontweight='bold')
    ax3.set_xticks(x_positions)
    ax3.set_xticklabels(x_labels, fontsize=20)
    ax3.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax3.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax3.get_yticklabels():
        label.set_fontweight('bold')
    ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax3.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':14})
    ax3.set_facecolor('#f8f9fa')
    y_max = max(max(near_source_runtime_means), max(random_layered_runtime_means))
    ax3.set_ylim(0, y_max * 1.6)
    
    # 调整布局
    plt.tight_layout(pad=3.0)
    
    # 添加总标题
    # fig.suptitle('Performance Comparison of Security Function Chain Algorithms by Degree\n(Averaged Across All Security Requirements and SF Configurations)', 
    #              fontsize=16, fontweight='bold', y=0.98)
    
    # 保存图表 - 高质量设置
    plt.savefig(os.path.join(output_dir, 'degree_performance_comparison_plots.png'), 
                dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none',
                pad_inches=0.2)
    plt.close()
    
    print("Charts saved as 'degree_performance_comparison_plots.png'")
    
    print(f"\n详细结果已保存到:")
    print(f"- '{output_dir}/degree_performance_all_results.csv' (所有详细数据)")
    print(f"- '{output_dir}/degree_performance_comparison_plots.png' (对比图表)")

def print_degree_summary(df):
    """
    打印degree性能比较结果摘要
    """
    print("\n===== Degree性能比较结果摘要 =====")
    print(f"测试的安全需求: {sorted(df['安全需求(theta)'].unique())}")
    print(f"测试的拓扑度数: {sorted(df['拓扑度数'].unique())}")
    print(f"测试的SF配置: {sorted(df['SF配置'].unique())}")
    print(f"每个degree值包含 {len(df) // len(df['拓扑度数'].unique())} 个配置组合")
    
    print("\n运行时间对比 (ms) - 所有配置的平均值:")
    time_df = df.groupby('拓扑度数')[["近源算法运行时间均值(ms)", "随机分层算法运行时间均值(ms)"]].mean()
    print(time_df.to_string(float_format=lambda x: '%.2f' % x))
    
    print("\n成本对比 ($/天) - 所有配置的平均值:")
    cost_df = df.groupby('拓扑度数')[["近源算法总成本均值($/天)", "随机分层算法总成本均值($/天)"]].mean()
    print(cost_df.to_string(float_format=lambda x: '%.2f' % x))
    
    print("\n安全等级对比 - 所有配置的平均值:")
    security_df = df.groupby('拓扑度数')[["近源算法安全等级均值", "随机分层算法安全等级均值"]].mean()
    print(security_df.to_string(float_format=lambda x: '%.2f' % x))

if __name__ == "__main__":
    # 设置每个配置的试验次数
    num_trials = 1
    
    # 收集所有数据
    results_df = collect_all_data_by_degree(num_trials)
    
    # 打印结果摘要
    print_degree_summary(results_df)
    
    print("\n详细结果已保存到:")
    print("- 'combine_result/degree_performance_all_results.csv' (所有详细数据)")
    print("- 'combine_result/degree_performance_comparison_plots.png' (对比图表)") 