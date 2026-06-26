import time
import pandas as pd
import matplotlib.pyplot as plt
import sys
import io
import numpy as np
import random
import os
from contextlib import contextmanager
import matplotlib.patches as mpatches

# 添加父目录到路径以导入模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chainandnode_near_source_algorithm import (
    near_source_algorithm, evaluate_chains,
    sf_array, bandwidth_consumption_capacity
)
from benchmark_random_layered_algorithm import random_layered_algorithm
from data_config import (
    degree_3, degree_4, degree_5, degree_6,
    sf_nodes_2, sf_nodes_3, sf_nodes_4, sf_nodes_5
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

def collect_all_data_by_theta(num_trials=50):
    """
    收集所有配置在不同theta值下的数据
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
        "sf_nodes_4": sf_nodes_4,
        "sf_nodes_5": sf_nodes_5
    }
    
    # 存储所有数据
    all_data = []
    
    print(f"\n开始收集theta性能数据...")
    print(f"安全需求: {test_thetas}")
    print(f"拓扑度数: {list(topologies.keys())}")
    print(f"SF配置: {list(sf_configs.keys())}")
    print(f"每个配置将运行 {num_trials} 次试验")
    
    total_combinations = len(test_thetas) * len(topologies) * len(sf_configs)
    current_combination = 0
    
    # 遍历所有参数组合
    for theta in test_thetas:
        print(f"\n处理theta = {theta}")
        
        for topology_name, topology in topologies.items():
            for sf_config_name, config_nodes_array in sf_configs.items():
                current_combination += 1
                print(f"  配置 {current_combination}/{total_combinations}: {topology_name} + {sf_config_name}...", end='', flush=True)
                
                # 运行近源算法多次
                near_source_stats = run_multiple_trials(
                    near_source_algorithm, topology, sf_array, config_nodes_array, theta, num_trials)
                
                # 运行随机分层算法多次
                random_layered_stats = run_multiple_trials(
                    random_layered_algorithm, topology, sf_array, config_nodes_array, theta, num_trials)
                
                # 记录结果
                all_data.append({
                    "安全需求(theta)": theta,
                    "拓扑度数": topology_name,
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
    df.to_csv(os.path.join(output_dir, 'theta_performance_all_results.csv'), index=False, float_format='%.2f')
    
    # 绘制图表
    plot_theta_performance_results(df, output_dir)
    
    return df

def plot_theta_performance_results(df, output_dir):
    """
    绘制theta性能比较结果的图表 - 合并所有配置的数据，绘制带error bar的折线图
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
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30, 6))
    
    # 学术配色方案
    academic_blue = '#56AEDE'      # R86 G174 B222
    academic_red = '#EE7A5F'       # R238 G122 B95
    trend_blue = '#9FCDC9'         # R159 G205 B201
    trend_red = '#FDD39F'          # R253 G211 B159
    
    # 按theta值分组计算统计信息
    theta_values = sorted(df['安全需求(theta)'].unique())
    
    # 计算每个theta值下所有配置的统计信息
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
    
    for theta in theta_values:
        theta_data = df[df['安全需求(theta)'] == theta]
        
        # 运行时间统计
        near_source_runtime_means.append(theta_data['近源算法运行时间均值(ms)'].mean())
        near_source_runtime_stds.append(theta_data['近源算法运行时间均值(ms)'].std())
        random_layered_runtime_means.append(theta_data['随机分层算法运行时间均值(ms)'].mean())
        random_layered_runtime_stds.append(theta_data['随机分层算法运行时间均值(ms)'].std())
        
        # 成本统计
        near_source_cost_means.append(theta_data['近源算法总成本均值($/天)'].mean())
        near_source_cost_stds.append(theta_data['近源算法总成本均值($/天)'].std())
        random_layered_cost_means.append(theta_data['随机分层算法总成本均值($/天)'].mean())
        random_layered_cost_stds.append(theta_data['随机分层算法总成本均值($/天)'].std())
        
        # 安全等级统计
        near_source_security_means.append(theta_data['近源算法安全等级均值'].mean())
        near_source_security_stds.append(theta_data['近源算法安全等级均值'].std())
        random_layered_security_means.append(theta_data['随机分层算法安全等级均值'].mean())
        random_layered_security_stds.append(theta_data['随机分层算法安全等级均值'].std())
    
    # 1. 成本对比图 - 柱状图带error bar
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

    x_positions = np.arange(len(theta_values))
    width = 0.35  # 柱状图宽度

    bars1 = ax1.bar(x_positions - width/2, near_source_cost_means, width, 
                    label='NS-SD', 
                    color=color_ns, alpha=alpha_val, 
                    yerr=near_source_cost_stds, 
                    capsize=5, ecolor=errcolor_ns, 
                    error_kw={'elinewidth': errlinewidth},
                    edgecolor=edgecolor_ns, linewidth=edgewidth, hatch=hatch_ns)
    bars2 = ax1.bar(x_positions + width/2, random_layered_cost_means, width, 
                    label='RL-SD', 
                    color=color_rl, alpha=alpha_val, 
                    yerr=random_layered_cost_stds, 
                    capsize=5, ecolor=errcolor_rl, 
                    error_kw={'elinewidth': errlinewidth},
                    edgecolor=edgecolor_rl, linewidth=edgewidth, hatch=hatch_rl)
    
    ax1.set_xlabel('SeLA Requirements', fontsize=24, fontweight='bold')
    ax1.set_ylabel('Resource Cost ($/day)', fontsize=24, fontweight='bold')
    ax1.set_title('', fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(theta_values, fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax1.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax1.get_yticklabels():
        label.set_fontweight('bold')
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax1.set_facecolor('#f8f9fa')
    
    # 自定义图例
    legend_handles = [
        mpatches.Patch(facecolor=color_ns, hatch=hatch_ns, label='NS-SD', edgecolor='white', alpha=alpha_val),
        mpatches.Patch(facecolor=color_rl, hatch=hatch_rl, label='RL-SD', edgecolor='white', alpha=alpha_val),
        mpatches.Patch(facecolor='none', edgecolor='#719679', label='RL-SD Trend', linewidth=2.5, linestyle='--'),
        mpatches.Patch(facecolor='none', edgecolor='#b1b99f', label='NS-SD Trend', linewidth=2.5, linestyle='--'),
    ]
    
    # 添加趋势线（NS-SD为点线，RL-SD为虚线）
    x_trend = np.arange(len(theta_values))
    near_source_cost_trend = np.polyfit(x_trend, near_source_cost_means, 1)
    random_layered_cost_trend = np.polyfit(x_trend, random_layered_cost_means, 1)
    line1, = ax1.plot(x_positions - width/2, np.polyval(near_source_cost_trend, x_trend), 
             ':', color='#1f3a93', linewidth=2.5, label='NS-SD Trend')
    line2, = ax1.plot(x_positions + width/2, np.polyval(random_layered_cost_trend, x_trend), 
             '--', color='#719679', linewidth=2.5, label='RL-SD Trend')
    
    # 合并柱状图和趋势线的图例
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles, labels, loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':24})
    
    # 2. 安全等级对比图 - 柱状图带error bar
    # NS-SD柱状图
    bars3 = ax2.bar(x_positions - width/2, near_source_security_means, width, 
                    label='NS-SD', 
                    color=color_ns, alpha=alpha_val, 
                    yerr=near_source_security_stds, 
                    capsize=5, ecolor=errcolor_ns, 
                    error_kw={'elinewidth': errlinewidth},
                    edgecolor=edgecolor_ns, linewidth=edgewidth, hatch=hatch_ns)
    # RL-SD柱状图
    bars4 = ax2.bar(x_positions + width/2, random_layered_security_means, width, 
                    label='RL-SD', 
                    color=color_rl, alpha=alpha_val, 
                    yerr=random_layered_security_stds, 
                    capsize=5, ecolor=errcolor_rl, 
                    error_kw={'elinewidth': errlinewidth},
                    edgecolor=edgecolor_rl, linewidth=edgewidth, hatch=hatch_rl)
    
    # 在柱状图上添加数值标签 - 显示均值和标准差
    # for i, (bar, mean_val, std_val) in enumerate(zip(bars3, near_source_security_means, near_source_security_stds)):
    #     height = bar.get_height()
    #     ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
    #             f'{mean_val:.1f}\n±{std_val:.1f}', ha='center', va='bottom', 
    #             fontsize=12, fontweight='bold')
    # for i, (bar, mean_val, std_val) in enumerate(zip(bars4, random_layered_security_means, random_layered_security_stds)):
    #     height = bar.get_height()
    #     ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
    #             f'{mean_val:.1f}\n±{std_val:.1f}', ha='center', va='bottom', 
    #             fontsize=12, fontweight='bold')
    
    # 添加趋势线
    near_source_security_trend = np.polyfit(x_trend, near_source_security_means, 1)
    random_layered_security_trend = np.polyfit(x_trend, random_layered_security_means, 1)
    ax2.plot(x_positions - width/2, np.polyval(near_source_security_trend, x_trend), 
             ':', color='#1f3a93', linewidth=2.5, label='NS-SD Trend')
    ax2.plot(x_positions + width/2, np.polyval(random_layered_security_trend, x_trend), 
             '--', color='#719679', linewidth=2.5, label='RL-SD Trend')
    
    # 设置图表属性
    ax2.set_xlabel('SeLA Requirements', fontsize=24, fontweight='bold')
    ax2.set_ylabel('SeLA Level', fontsize=24, fontweight='bold')
    ax2.set_title('', fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(theta_values, fontsize=20)
    ax2.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax2.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax2.get_yticklabels():
        label.set_fontweight('bold')
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax2.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':24})
    ax2.set_facecolor('#f8f9fa')
    
    # 调整Y轴范围，给柱状图更多上方空间
    y_max = max(max(near_source_security_means), max(random_layered_security_means))
    ax2.set_ylim(0, y_max * 1.4)
    
    # 3. 运行时间对比图 - 柱状图带error bar
    # NS-SD柱状图
    bars5 = ax3.bar(x_positions - width/2, near_source_runtime_means, width, 
                    label='NS-SD', 
                    color=color_ns, alpha=alpha_val, 
                    yerr=near_source_runtime_stds, 
                    capsize=5, ecolor=errcolor_ns, 
                    error_kw={'elinewidth': errlinewidth},
                    edgecolor=edgecolor_ns, linewidth=edgewidth, hatch=hatch_ns)
    # RL-SD柱状图
    bars6 = ax3.bar(x_positions + width/2, random_layered_runtime_means, width, 
                    label='RL-SD', 
                    color=color_rl, alpha=alpha_val, 
                    yerr=random_layered_runtime_stds, 
                    capsize=5, ecolor=errcolor_rl, 
                    error_kw={'elinewidth': errlinewidth},
                    edgecolor=edgecolor_rl, linewidth=edgewidth, hatch=hatch_rl)
    
    # 添加趋势线
    near_source_runtime_trend = np.polyfit(x_trend, near_source_runtime_means, 1)
    random_layered_runtime_trend = np.polyfit(x_trend, random_layered_runtime_means, 1)
    ax3.plot(x_positions - width/2, np.polyval(near_source_runtime_trend, x_trend), 
             ':', color='#1f3a93', linewidth=2.5, label='NS-SD Trend')
    ax3.plot(x_positions + width/2, np.polyval(random_layered_runtime_trend, x_trend), 
             '--', color='#719679', linewidth=2.5, label='RL-SD Trend')
    
    # 设置图表属性
    ax3.set_xlabel('SeLA Requirements', fontsize=24, fontweight='bold')
    ax3.set_ylabel('Runtime (ms)', fontsize=24, fontweight='bold')
    ax3.set_title('', fontsize=16, fontweight='bold', pad=20)
    ax3.set_xticks(x_positions)
    ax3.set_xticklabels(theta_values, fontsize=20)
    ax3.tick_params(axis='both', which='major', labelsize=20, width=1.2, length=6)
    for label in ax3.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax3.get_yticklabels():
        label.set_fontweight('bold')
    ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, axis='y')
    ax3.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, framealpha=0.9, ncol=2, prop={'weight':'bold', 'size':24})
    ax3.set_facecolor('#f8f9fa')
    
    # 调整Y轴范围，给柱状图更多上方空间
    y_max = max(max(near_source_runtime_means), max(random_layered_runtime_means))
    ax3.set_ylim(0, y_max * 1.4)
    
    # 调整布局
    plt.tight_layout(pad=3.0)
    
    # 添加总标题
    # fig.suptitle('Performance Comparison of Security Function Chain Algorithms by Theta\n(Averaged Across All Topology Degrees and SF Configurations)', 
    #              fontsize=16, fontweight='bold', y=0.98)
    
    # 保存图表 - 高质量设置
    plt.savefig(os.path.join(output_dir, 'theta_performance_comparison_plots.png'), 
                dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none',
                pad_inches=0.2)
    plt.close()
    
    print("Charts saved as 'theta_performance_comparison_plots.png'")
    
    print(f"\n详细结果已保存到:")
    print(f"- '{output_dir}/theta_performance_all_results.csv' (所有详细数据)")
    print(f"- '{output_dir}/theta_performance_comparison_plots.png' (对比图表)")

def print_theta_summary(df):
    """
    打印theta性能比较结果摘要
    """
    print("\n===== Theta性能比较结果摘要 =====")
    print(f"测试的安全需求: {sorted(df['安全需求(theta)'].unique())}")
    print(f"测试的拓扑度数: {sorted(df['拓扑度数'].unique())}")
    print(f"测试的SF配置: {sorted(df['SF配置'].unique())}")
    print(f"每个theta值包含 {len(df) // len(df['安全需求(theta)'].unique())} 个配置组合")
    
    print("\n运行时间对比 (ms) - 所有配置的平均值:")
    time_df = df.groupby('安全需求(theta)')[["近源算法运行时间均值(ms)", "随机分层算法运行时间均值(ms)"]].mean()
    print(time_df.to_string(float_format=lambda x: '%.2f' % x))
    
    print("\n成本对比 ($/天) - 所有配置的平均值:")
    cost_df = df.groupby('安全需求(theta)')[["近源算法总成本均值($/天)", "随机分层算法总成本均值($/天)"]].mean()
    print(cost_df.to_string(float_format=lambda x: '%.2f' % x))
    
    print("\n安全等级对比 - 所有配置的平均值:")
    security_df = df.groupby('安全需求(theta)')[["近源算法安全等级均值", "随机分层算法安全等级均值"]].mean()
    print(security_df.to_string(float_format=lambda x: '%.2f' % x))

def print_optimization_ratios(df):
    """
    输出Near Source算法在cost和runtime上相较于Random Layered Algorithm优化了多少倍
    """
    print("\n===== Near Source算法相较于Random Layered Algorithm的优化倍数（Cost & Runtime）=====")
    numeric_cols = [
        "近源算法总成本均值($/天)", "随机分层算法总成本均值($/天)",
        "近源算法运行时间均值(ms)", "随机分层算法运行时间均值(ms)"
    ]
    grouped = df.groupby('安全需求(theta)')[numeric_cols].mean()
    for theta in grouped.index:
        ns_cost = grouped.loc[theta, "近源算法总成本均值($/天)"]
        rl_cost = grouped.loc[theta, "随机分层算法总成本均值($/天)"]
        ns_runtime = grouped.loc[theta, "近源算法运行时间均值(ms)"]
        rl_runtime = grouped.loc[theta, "随机分层算法运行时间均值(ms)"]

        cost_ratio = rl_cost / ns_cost if ns_cost > 0 else float('inf')
        runtime_ratio = rl_runtime / ns_runtime if ns_runtime > 0 else float('inf')

        print(f"安全需求theta={theta}:")
        print(f"  Cost优化倍数: {cost_ratio:.2f} 倍")
        print(f"  Runtime优化倍数: {runtime_ratio:.2f} 倍")

if __name__ == "__main__":
    # 设置每个配置的试验次数
    num_trials = 10000
    
    # 收集所有数据
    results_df = collect_all_data_by_theta(num_trials)
    
    # 打印结果摘要
    print_theta_summary(results_df)
    
    # 打印优化倍数
    print_optimization_ratios(results_df)
    
    print("\n详细结果已保存到:")
    print("- 'combine_result/theta_performance_all_results.csv' (所有详细数据)")
    print("- 'combine_result/theta_performance_comparison_plots.png' (对比图表)") 