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
    sf_array, bandwidth_consumption_capacity, theta
)
from benchmark_random_layered_algorithm import random_layered_algorithm
from data_config import G, sf_nodes_2, sf_nodes_3, sf_nodes_4, sf_nodes_5, degree_3, degree_4, degree_5, degree_6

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

def run_multiple_trials(algorithm_func, topology, sf_array, nodes_array, theta, num_trials=100):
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

def compare_algorithms_comprehensive_by_sf_count(num_trials=100):
    """
    综合比较算法在不同SF数量配置下的性能
    测试所有安全需求和拓扑度数的组合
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
        "2": sf_nodes_2,
        "3": sf_nodes_3,
        "4": sf_nodes_4,
        "5": sf_nodes_5
    }
    algorithms = {
        "Near_Source": near_source_algorithm,
        "Random_Layered": random_layered_algorithm
    }
    
    # 存储所有详细结果
    all_detailed_results = []
    
    # 存储每个SF配置的汇总结果
    sf_summary_results = []
    
    print(f"\n开始综合算法性能比较...")
    print(f"安全需求: {test_thetas}")
    print(f"拓扑度数: {list(topologies.keys())}")
    print(f"SF配置: {list(sf_configs.keys())}")
    print(f"每个配置将运行 {num_trials} 次试验")
    
    total_combinations = len(test_thetas) * len(topologies) * len(sf_configs) * len(algorithms)
    current_combination = 0
    
    # 遍历所有参数组合
    for sf_config_name, config_nodes_array in sf_configs.items():
        print(f"\n处理SF配置: {sf_config_name}")
        
        # 存储当前SF配置的所有结果
        sf_runtime_results = []
        sf_cost_results = []
        sf_security_results = []
        
        for theta in test_thetas:
            for topology_name, topology in topologies.items():
                for algorithm_name, algorithm_func in algorithms.items():
                    current_combination += 1
                    print(f"进度: {current_combination}/{total_combinations} - "
                          f"θ={theta}, 拓扑={topology_name}, 算法={algorithm_name}")
                    
                    # 运行多次试验
                    stats = run_multiple_trials(
                        algorithm_func, topology, sf_array, config_nodes_array, theta, num_trials)
                    
                    # 记录详细结果
                    detailed_result = {
                        "SF配置": sf_config_name,
                        "theta": theta,
                        "topology": topology_name,
                        "algorithm": algorithm_name,
                        "runtime_mean": stats["runtime"]["mean"],
                        "runtime_std": stats["runtime"]["std"],
                        "runtime_min": stats["runtime"]["min"],
                        "runtime_max": stats["runtime"]["max"],
                        "cost_mean": stats["cost"]["mean"],
                        "cost_std": stats["cost"]["std"],
                        "cost_min": stats["cost"]["min"],
                        "cost_max": stats["cost"]["max"],
                        "security_mean": stats["security"]["mean"],
                        "security_std": stats["security"]["std"],
                        "security_min": stats["security"]["min"],
                        "security_max": stats["security"]["max"]
                    }
                    all_detailed_results.append(detailed_result)
                    
                    # 收集当前SF配置的所有结果用于汇总
                    sf_runtime_results.extend([
                        stats["runtime"]["mean"], stats["runtime"]["min"], stats["runtime"]["max"]
                    ])
                    sf_cost_results.extend([
                        stats["cost"]["mean"], stats["cost"]["min"], stats["cost"]["max"]
                    ])
                    sf_security_results.extend([
                        stats["security"]["mean"], stats["security"]["min"], stats["security"]["max"]
                    ])
        
        # 计算当前SF配置的汇总统计
        sf_summary = {
            "SF配置": sf_config_name,
            "近源算法运行时间均值(ms)": np.mean([r["runtime_mean"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法运行时间标准差(ms)": np.mean([r["runtime_std"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法运行时间最小值(ms)": np.min([r["runtime_min"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法运行时间最大值(ms)": np.max([r["runtime_max"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "随机分层算法运行时间均值(ms)": np.mean([r["runtime_mean"] for r in all_detailed_results 
                                                 if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法运行时间标准差(ms)": np.mean([r["runtime_std"] for r in all_detailed_results 
                                                 if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法运行时间最小值(ms)": np.min([r["runtime_min"] for r in all_detailed_results 
                                                 if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法运行时间最大值(ms)": np.max([r["runtime_max"] for r in all_detailed_results 
                                                 if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "近源算法总成本均值($/天)": np.mean([r["cost_mean"] for r in all_detailed_results 
                                             if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法总成本标准差($/天)": np.mean([r["cost_std"] for r in all_detailed_results 
                                             if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法总成本最小值($/天)": np.min([r["cost_min"] for r in all_detailed_results 
                                             if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法总成本最大值($/天)": np.max([r["cost_max"] for r in all_detailed_results 
                                             if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "随机分层算法总成本均值($/天)": np.mean([r["cost_mean"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法总成本标准差($/天)": np.mean([r["cost_std"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法总成本最小值($/天)": np.min([r["cost_min"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法总成本最大值($/天)": np.max([r["cost_max"] for r in all_detailed_results 
                                               if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "近源算法安全等级均值": np.mean([r["security_mean"] for r in all_detailed_results 
                                        if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法安全等级标准差": np.mean([r["security_std"] for r in all_detailed_results 
                                        if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法安全等级最小值": np.min([r["security_min"] for r in all_detailed_results 
                                        if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "近源算法安全等级最大值": np.max([r["security_max"] for r in all_detailed_results 
                                        if r["SF配置"] == sf_config_name and r["algorithm"] == "Near_Source"]),
            "随机分层算法安全等级均值": np.mean([r["security_mean"] for r in all_detailed_results 
                                          if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法安全等级标准差": np.mean([r["security_std"] for r in all_detailed_results 
                                          if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法安全等级最小值": np.min([r["security_min"] for r in all_detailed_results 
                                          if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"]),
            "随机分层算法安全等级最大值": np.max([r["security_max"] for r in all_detailed_results 
                                          if r["SF配置"] == sf_config_name and r["algorithm"] == "Random_Layered"])
        }
        sf_summary_results.append(sf_summary)
    
    # 转换为DataFrame
    detailed_df = pd.DataFrame(all_detailed_results)
    summary_df = pd.DataFrame(sf_summary_results)
    
    # 设置显示格式
    pd.set_option('display.float_format', lambda x: '%.2f' % x)
    
    # 创建combine_result文件夹（如果不存在）
    output_dir = 'combine_result'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 保存结果到CSV
    detailed_df.to_csv(os.path.join(output_dir, 'comprehensive_algorithm_detailed_results.csv'), index=False, float_format='%.2f')
    summary_df.to_csv(os.path.join(output_dir, 'comprehensive_algorithm_summary_results.csv'), index=False, float_format='%.2f')
    
    # 绘制图表
    plot_comprehensive_results_by_sf_count(summary_df, output_dir)
    
    print("Charts saved as 'comprehensive_algorithm_comparison_by_sf_count_plots.png'")
    
    print("\n详细结果已保存到:")
    print("- 'combine_result/comprehensive_algorithm_detailed_results.csv' (所有详细数据)")
    print("- 'combine_result/comprehensive_algorithm_summary_results.csv' (汇总数据)")
    print("- 'combine_result/comprehensive_algorithm_comparison_by_sf_count_plots.png' (对比图表)")
    
    return detailed_df, summary_df

def plot_comprehensive_results_by_sf_count(df, output_dir):
    """
    绘制综合比较结果的图表 - 学术风格柱状图
    """
    # 设置学术字体和样式
    plt.rcParams['font.family'] = ['Times New Roman', 'DejaVu Sans', 'serif']
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.left'] = True
    plt.rcParams['axes.spines.bottom'] = True
    
    # 创建图表 - 调整长宽比，使其更合适
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30, 6))
    
    # 统一配色和样式
    color_ns = '#8b9bb4'   # RGB(139,155,180)
    color_rl = '#d8aa82'   # RGB(216,170,130)
    hatch_ns = '///'       # 斜纹
    hatch_rl = '...'       # 点纹
    alpha_val = 0.5  # 增加透明度
    errcolor_ns = '#3B4A6B'  # 更鲜艳的蓝色
    errcolor_rl = '#B85C00'  # 更鲜艳的橙色
    errlinewidth = 3  # error bar更粗
    edgecolor_ns = '#2C3E50'  # 深色边框
    edgecolor_rl = '#7B3F00'  # 深色边框
    edgewidth = 2  # 边框更粗
    trend_ns = ':'
    trend_rl = '--'
    trend_ns_color = '#1f3a93'
    trend_rl_color = '#719679'
    
    # 设置x轴标签和位置
    x_labels = df["SF配置"]
    x_positions = np.arange(len(x_labels))
    width = 0.22  # 更细的柱状图宽度
    
    # 1. 成本对比图 - 柱状图
    bars3 = ax1.bar(x_positions - width/2, df["近源算法总成本均值($/天)"], 
                    width, label='NS-SD', 
                    color=color_ns, alpha=alpha_val, edgecolor=edgecolor_ns, linewidth=edgewidth, hatch=hatch_ns,
                    yerr=df["近源算法总成本标准差($/天)"], capsize=5, ecolor=errcolor_ns, error_kw={'elinewidth': errlinewidth})
    bars4 = ax1.bar(x_positions + width/2, df["随机分层算法总成本均值($/天)"], 
                    width, label='RL-SD', 
                    color=color_rl, alpha=alpha_val, edgecolor=edgecolor_rl, linewidth=edgewidth, hatch=hatch_rl,
                    yerr=df["随机分层算法总成本标准差($/天)"], capsize=5, ecolor=errcolor_rl, error_kw={'elinewidth': errlinewidth})
    
    # 添加趋势线
    x_trend = np.arange(len(x_labels))
    near_source_cost_trend = np.polyfit(x_trend, df["近源算法总成本均值($/天)"], 1)
    random_layered_cost_trend = np.polyfit(x_trend, df["随机分层算法总成本均值($/天)"], 1)
    ax1.plot(x_positions - width/2, np.polyval(near_source_cost_trend, x_trend), 
             trend_ns, color=trend_ns_color, linewidth=2.5, label='NS-SD Trend')
    ax1.plot(x_positions + width/2, np.polyval(random_layered_cost_trend, x_trend), 
             trend_rl, color=trend_rl_color, linewidth=2.5, label='RL-SD Trend')
    
    # 设置图表属性
    ax1.set_xlabel('# of SFs per Node', fontsize=24, fontweight='bold')
    ax1.set_ylabel(' Resource Cost ($/day)', fontsize=24, fontweight='bold')
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(x_labels, fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax1.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax1.get_yticklabels():
        label.set_fontweight('bold')
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles, labels, loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':24})
    ax1.set_facecolor('#f8f9fa')
    
    # 调整Y轴范围，给柱状图更多上方空间
    y_max = max(df["近源算法总成本均值($/天)"].max(), df["随机分层算法总成本均值($/天)"].max())
    ax1.set_ylim(0, y_max * 1.7)  # 增加60%的上方空间
    
    # 2. 安全等级对比图 - 柱状图
    bars5 = ax2.bar(x_positions - width/2, df["近源算法安全等级均值"], 
                    width, label='NS-SD', 
                    color=color_ns, alpha=alpha_val, edgecolor=edgecolor_ns, linewidth=edgewidth, hatch=hatch_ns,
                    yerr=df["近源算法安全等级标准差"], capsize=5, ecolor=errcolor_ns, error_kw={'elinewidth': errlinewidth})
    bars6 = ax2.bar(x_positions + width/2, df["随机分层算法安全等级均值"], 
                    width, label='RL-SD', 
                    color=color_rl, alpha=alpha_val, edgecolor=edgecolor_rl, linewidth=edgewidth, hatch=hatch_rl,
                    yerr=df["随机分层算法安全等级标准差"], capsize=5, ecolor=errcolor_rl, error_kw={'elinewidth': errlinewidth})
    
    # 添加趋势线
    near_source_security_trend = np.polyfit(x_trend, df["近源算法安全等级均值"], 1)
    random_layered_security_trend = np.polyfit(x_trend, df["随机分层算法安全等级均值"], 1)
    ax2.plot(x_positions - width/2, np.polyval(near_source_security_trend, x_trend), 
             trend_ns, color=trend_ns_color, linewidth=2.5, label='NS-SD Trend')
    ax2.plot(x_positions + width/2, np.polyval(random_layered_security_trend, x_trend), 
             trend_rl, color=trend_rl_color, linewidth=2.5, label='RL-SD Trend')
    
    # 设置图表属性
    ax2.set_xlabel('# of SFs per Node', fontsize=24, fontweight='bold')
    ax2.set_ylabel('SeLA Level', fontsize=24, fontweight='bold')
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(x_labels, fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax2.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax2.get_yticklabels():
        label.set_fontweight('bold')
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax2.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':24})
    ax2.set_facecolor('#f8f9fa')
    
    # 调整Y轴范围，给柱状图更多上方空间
    y_max = max(df["近源算法安全等级均值"].max(), df["随机分层算法安全等级均值"].max())
    ax2.set_ylim(0, y_max * 1.7)  # 增加60%的上方空间
    
    # 3. 运行时间对比图 - 柱状图
    bars1 = ax3.bar(x_positions - width/2, df["近源算法运行时间均值(ms)"], 
                    width, label='NS-SD', 
                    color=color_ns, alpha=alpha_val, edgecolor=edgecolor_ns, linewidth=edgewidth, hatch=hatch_ns,
                    yerr=df["近源算法运行时间标准差(ms)"], capsize=5, ecolor=errcolor_ns, error_kw={'elinewidth': errlinewidth})
    bars2 = ax3.bar(x_positions + width/2, df["随机分层算法运行时间均值(ms)"], 
                    width, label='RL-SD', 
                    color=color_rl, alpha=alpha_val, edgecolor=edgecolor_rl, linewidth=edgewidth, hatch=hatch_rl,
                    yerr=df["随机分层算法运行时间标准差(ms)"], capsize=5, ecolor=errcolor_rl, error_kw={'elinewidth': errlinewidth})
    
    # 添加趋势线
    near_source_trend = np.polyfit(x_trend, df["近源算法运行时间均值(ms)"], 1)
    random_layered_trend = np.polyfit(x_trend, df["随机分层算法运行时间均值(ms)"], 1)
    ax3.plot(x_positions - width/2, np.polyval(near_source_trend, x_trend), 
             trend_ns, color=trend_ns_color, linewidth=2.5, label='NS-SD Trend')
    ax3.plot(x_positions + width/2, np.polyval(random_layered_trend, x_trend), 
             trend_rl, color=trend_rl_color, linewidth=2.5, label='RL-SD Trend')
    
    # 设置图表属性
    ax3.set_xlabel('# of SFs per Node', fontsize=24, fontweight='bold')
    ax3.set_ylabel('Runtime (ms)', fontsize=24, fontweight='bold')
    ax3.set_xticks(x_positions)
    ax3.set_xticklabels(x_labels, fontsize=20)
    ax3.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax3.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax3.get_yticklabels():
        label.set_fontweight('bold')
    ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax3.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':24})
    ax3.set_facecolor('#f8f9fa')
    
    # 调整Y轴范围，给柱状图更多上方空间
    y_max = max(df["近源算法运行时间均值(ms)"].max(), df["随机分层算法运行时间均值(ms)"].max())
    ax3.set_ylim(0, y_max * 1.8)  # 增加100%的上方空间
    
    # 调整布局
    plt.tight_layout(pad=3.0)
    
    # 添加总标题
    # fig.suptitle('Performance Comparison of Security Function Chain Algorithms\nComprehensive Analysis Across All Security Requirements and Topology Degrees', 
    #              fontsize=15, fontweight='bold', y=0.98)
    
    # 保存图表 - 高质量设置
    plt.savefig(os.path.join(output_dir, 'comprehensive_algorithm_comparison_by_sf_count_plots.png'), 
                dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none',
                pad_inches=0.2)
    plt.close()
    
    print("Charts saved as 'comprehensive_algorithm_comparison_by_sf_count_plots.png'")

def print_comprehensive_summary(df):
    """
    打印综合比较结果摘要
    """
    print("\n" + "="*80)
    print("综合算法性能比较结果摘要")
    print("="*80)
    print("测试范围:")
    print("- 安全需求 θ: [10, 15, 20, 25, 30, 35, 40]")
    print("- 拓扑度数: [degree_3, degree_4, degree_5, degree_6]")
    print("- SF配置: [2, 3, 4, 5 SFs per node]")
    print("- 每个配置运行100次试验")
    print("结果说明:")
    print("- 均值: 所有情况（不同θ和拓扑度数）的平均值")
    print("- 最小值/最大值: 所有情况中的最小值和最大值")
    print("- Error bar: 显示所有情况的变化范围")
    
    print("\n运行时间对比 (ms):")
    time_df = df[["SF配置", 
                 "近源算法运行时间均值(ms)", 
                 "随机分层算法运行时间均值(ms)"]]
    print(time_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n成本对比 ($/天):")
    cost_df = df[["SF配置", 
                 "近源算法总成本均值($/天)", 
                 "随机分层算法总成本均值($/天)"]]
    print(cost_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n安全等级对比:")
    security_df = df[["SF配置", 
                     "近源算法安全等级均值", 
                     "随机分层算法安全等级均值"]]
    print(security_df.to_string(index=False, float_format=lambda x: '%.2f' % x))
    
    print("\n详细结果已保存到:")
    print("- 'combine_result/comprehensive_algorithm_detailed_results.csv' (所有详细数据)")
    print("- 'combine_result/comprehensive_algorithm_summary_results.csv' (汇总数据)")
    print("- 'combine_result/comprehensive_algorithm_comparison_by_sf_count_plots.png' (对比图表)")

def print_optimization_ratios_by_sf_count(df):
    """
    输出每个SF配置下Near Source算法在cost和runtime上相较于Random Layered Algorithm优化了多少倍
    """
    print("\n===== Near Source算法相较于Random Layered Algorithm的优化倍数（Cost & Runtime，按SF配置）=====")
    for idx, row in df.iterrows():
        sf_config = row["SF配置"]
        ns_cost = row["近源算法总成本均值($/天)"]
        rl_cost = row["随机分层算法总成本均值($/天)"]
        ns_runtime = row["近源算法运行时间均值(ms)"]
        rl_runtime = row["随机分层算法运行时间均值(ms)"]

        cost_ratio = rl_cost / ns_cost if ns_cost > 0 else float('inf')
        runtime_ratio = rl_runtime / ns_runtime if ns_runtime > 0 else float('inf')

        print(f"SF配置={sf_config}:")
        print(f"  Cost优化倍数: {cost_ratio:.2f} 倍")
        print(f"  Runtime优化倍数: {runtime_ratio:.2f} 倍")

if __name__ == "__main__":
    # 设置每个配置的试验次数
    num_trials = 1
    
    # 运行综合比较
    detailed_results, summary_results = compare_algorithms_comprehensive_by_sf_count(num_trials)
    
    # 打印结果摘要
    print_comprehensive_summary(summary_results)
    
    # 打印优化倍数
    print_optimization_ratios_by_sf_count(summary_results)