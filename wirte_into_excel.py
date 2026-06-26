import pandas as pd
import numpy as np
from datetime import datetime
from chainandnode_near_source_algorithm import (
    G, sf_array, nodes_array, bandwidth_consumption_capacity,
    vendor_type_security_distribution, near_source_algorithm, evaluate_chains,
    source, dest, theta
)
from benchmark_random_layered_algorithm import random_layered_algorithm

# 定义正确的SF类型名称映射
SF_TYPE_MAPPING = {
    "FW": "Firewall",
    "IPS": "IPS",
    "WAF": "WAF",
    "VPN": "VPN",
    "SIEM": "SIEM",
    "MFA": "MFA",
    "CF": "CF",
    "DPI": "DPI",
    "DE": "DE",
    "NAC": "NAC"
}

def export_security_distribution_to_excel():
    # 为每个vendor创建一个Excel文件
    for vendor in ['A', 'B', 'C', 'D']:
        # 创建一个DataFrame来存储数据
        data = []
        
        # 获取该vendor的所有SF类型数据
        vendor_data = vendor_type_security_distribution[vendor]
        
        # 为每个SF类型创建一行数据
        for sf_type, display_name in SF_TYPE_MAPPING.items():
            # 获取该SF类型的安全分布数据
            security_dist = vendor_data[sf_type]
            # 计算安全等级总和
            total_security = sum(security_dist)
            
            # 创建一行数据，使用display_name作为显示名称
            row_data = [display_name] + security_dist + [total_security]
            data.append(row_data)
        
        # 创建列名
        columns = ['SF类型'] + [f'attack{i+1}' for i in range(12)] + ['security level']
        
        # 创建DataFrame
        df = pd.DataFrame(data, columns=columns)
        
        # 设置Excel写入器
        excel_file = f'security_distribution_{vendor}.xlsx'
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            # 将数据写入Excel
            df.to_excel(writer, sheet_name='安全分布', index=False)
            
            # 获取工作表
            worksheet = writer.sheets['安全分布']
            
            # 设置列宽
            for idx, col in enumerate(df.columns):
                max_length = max(
                    df[col].astype(str).apply(len).max(),
                    len(col)
                )
                worksheet.column_dimensions[chr(65 + idx)].width = max_length + 2
            
            # 设置标题行格式
            for cell in worksheet[1]:
                cell.font = cell.font.copy(bold=True)
                cell.alignment = cell.alignment.copy(horizontal='center')
            
            # 设置数据行格式
            for row in worksheet.iter_rows(min_row=2, max_row=len(df)+1):
                for cell in row:
                    cell.alignment = cell.alignment.copy(horizontal='center')
        
        print(f"已成功导出 {vendor} 的安全分布数据到 {excel_file}")

def export_single_algorithm_to_excel(algorithm_name, pSFP, pSFC, bSFP, bSFC, primary_metrics, backup_metrics, source, dest, filename=None):
    """
    将单个算法的评估结果导出到Excel文件
    
    参数:
    - algorithm_name: 算法名称
    - pSFP, pSFC, bSFP, bSFC: 算法生成的路径和SF放置方案
    - primary_metrics, backup_metrics: 性能评估指标
    - source, dest: 源节点和目标节点
    - filename: 输出的Excel文件名，如果为None则使用时间戳生成
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{algorithm_name}_evaluation_{timestamp}.xlsx"
    
    # 创建Excel写入器
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        # 1. 创建性能指标DataFrame
        metrics_data = {
            '指标': list(primary_metrics.keys()),
            'Primary链路': list(primary_metrics.values()),
            'Backup链路': list(backup_metrics.values())
        }
        metrics_df = pd.DataFrame(metrics_data)
        
        # 2. 创建总体评估DataFrame
        total_metrics = {
            '指标': ['总CPU消耗(core)', '总带宽消耗(Mbps)', '总安全等级', '总运行时间(ms)', 
                    '平均安全效率', '总CPU成本($/天)', '总带宽成本($/天)', '总体成本($/天)'],
            '数值': [
                primary_metrics["CPU消耗(core)"] + backup_metrics["CPU消耗(core)"],
                primary_metrics["带宽消耗(Mbps)"] + backup_metrics["带宽消耗(Mbps)"],
                primary_metrics["安全等级"] + backup_metrics["安全等级"],
                max(primary_metrics["运行时间(ms)"], backup_metrics["运行时间(ms)"]),
                (primary_metrics['安全效率'] + backup_metrics['安全效率'])/2,
                primary_metrics["CPU成本($/天)"] + backup_metrics["CPU成本($/天)"],
                primary_metrics["带宽成本($/天)"] + backup_metrics["带宽成本($/天)"],
                primary_metrics["总成本($/天)"] + backup_metrics["总成本($/天)"]
            ]
        }
        total_df = pd.DataFrame(total_metrics)
        
        # 3. 创建路径信息DataFrame
        path_data = {
            '链路类型': ['Primary SFP', 'Primary SFC', 'Backup SFP', 'Backup SFC'],
            '路径': [
                str([(sf['id'], sf['type'], node+1) for sf, node in pSFP]),
                str([n+1 for n in pSFC]),
                str([(sf['id'], sf['type'], node+1) for sf, node in bSFP]),
                str([n+1 for n in bSFC])
            ]
        }
        path_df = pd.DataFrame(path_data)
        
        # 4. 创建Disjointness分析DataFrame
        common_nodes = set(pSFC) & set(bSFC) - {source, dest}
        disjointness_data = {
            '分析项': ['是否完全不相交', '共同节点数量', '共同节点列表', '源节点', '目标节点'],
            '结果': [
                '是' if not common_nodes else '否',
                len(common_nodes),
                ' -> '.join([str(n+1) for n in common_nodes]) if common_nodes else '无',
                str(source+1),
                str(dest+1)
            ]
        }
        disjointness_df = pd.DataFrame(disjointness_data)
        
        # 5. 创建评估时间信息
        time_data = {
            '评估时间': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            '算法名称': [algorithm_name]
        }
        time_df = pd.DataFrame(time_data)
        
        # 将数据写入不同的sheet
        metrics_df.to_excel(writer, sheet_name='性能指标', index=False)
        total_df.to_excel(writer, sheet_name='总体评估', index=False)
        path_df.to_excel(writer, sheet_name='路径信息', index=False)
        disjointness_df.to_excel(writer, sheet_name='Disjointness分析', index=False)
        time_df.to_excel(writer, sheet_name='评估时间', index=False)
        
        # 设置所有工作表的格式
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            # 设置列宽
            for idx, col in enumerate(metrics_df.columns if sheet_name == '性能指标' 
                                   else total_df.columns if sheet_name == '总体评估'
                                   else path_df.columns if sheet_name == '路径信息'
                                   else disjointness_df.columns if sheet_name == 'Disjointness分析'
                                   else time_df.columns):
                max_length = max(
                    metrics_df[col].astype(str).apply(len).max() if sheet_name == '性能指标'
                    else total_df[col].astype(str).apply(len).max() if sheet_name == '总体评估'
                    else path_df[col].astype(str).apply(len).max() if sheet_name == '路径信息'
                    else disjointness_df[col].astype(str).apply(len).max() if sheet_name == 'Disjointness分析'
                    else time_df[col].astype(str).apply(len).max(),
                    len(col)
                )
                worksheet.column_dimensions[chr(65 + idx)].width = max_length + 2
            
            # 设置标题行格式
            for cell in worksheet[1]:
                cell.font = cell.font.copy(bold=True)
                cell.alignment = cell.alignment.copy(horizontal='center')
            
            # 设置数据行格式
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = cell.alignment.copy(horizontal='center')
    
    print(f"\n{algorithm_name}的评估结果已保存到文件: {filename}")
    return filename

def export_algorithm_comparison_to_excel(filename=None):
    """
    将随机分层算法和近源算法的结果保存到Excel文件中
    
    Args:
        filename: Excel文件名，如果为None则使用时间戳生成
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"algorithm_comparison_{timestamp}.xlsx"
    
    print("\n===== 运行算法比较 =====")
    
    # 1. 运行随机分层算法
    print("1. 运行随机分层算法...")
    random_pSFP, random_pSFC, random_bSFP, random_bSFC, random_runtime = random_layered_algorithm(G, sf_array, nodes_array, theta)
    random_metrics = evaluate_chains(
        random_pSFP, random_pSFC, random_bSFP, random_bSFC, G, sf_array, nodes_array, bandwidth_consumption_capacity, random_runtime)
    
    # 导出随机分层算法的单独评估结果
    random_filename = export_single_algorithm_to_excel(
        "随机分层算法", random_pSFP, random_pSFC, random_bSFP, random_bSFC,
        random_metrics[0], random_metrics[1], source, dest
    )
    
    # 2. 运行近源算法
    print("\n2. 运行近源算法...")
    near_pSFP, near_pSFC, near_bSFP, near_bSFC, near_runtime = near_source_algorithm(G, sf_array, nodes_array, theta)
    near_metrics = evaluate_chains(
        near_pSFP, near_pSFC, near_bSFP, near_bSFC, G, sf_array, nodes_array, bandwidth_consumption_capacity, near_runtime)
    
    # 导出近源算法的单独评估结果
    near_filename = export_single_algorithm_to_excel(
        "近源算法", near_pSFP, near_pSFC, near_bSFP, near_bSFC,
        near_metrics[0], near_metrics[1], source, dest
    )
    
    # 3. 创建比较Excel文件
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        # 1. 保存路径信息
        path_data = {
            '算法': ['随机分层算法'] * 4 + ['近源算法'] * 4,
            '链路类型': ['Primary SFP', 'Primary SFC', 'Backup SFP', 'Backup SFC'] * 2,
            '路径': [
                str([(sf['id'], sf['type'], node+1) for sf, node in random_pSFP]),
                str([n+1 for n in random_pSFC]),
                str([(sf['id'], sf['type'], node+1) for sf, node in random_bSFP]),
                str([n+1 for n in random_bSFC]),
                str([(sf['id'], sf['type'], node+1) for sf, node in near_pSFP]),
                str([n+1 for n in near_pSFC]),
                str([(sf['id'], sf['type'], node+1) for sf, node in near_bSFP]),
                str([n+1 for n in near_bSFC])
            ]
        }
        df_path = pd.DataFrame(path_data)
        df_path.to_excel(writer, sheet_name='路径信息', index=False)
        
        # 2. 保存性能指标
        metrics_data = {
            '算法': ['随机分层算法'] * 2 + ['近源算法'] * 2,
            '链路类型': ['Primary', 'Backup'] * 2,
            'CPU消耗(core)': [
                random_metrics[0]['CPU消耗(core)'],
                random_metrics[1]['CPU消耗(core)'],
                near_metrics[0]['CPU消耗(core)'],
                near_metrics[1]['CPU消耗(core)']
            ],
            '带宽消耗(Mbps)': [
                random_metrics[0]['带宽消耗(Mbps)'],
                random_metrics[1]['带宽消耗(Mbps)'],
                near_metrics[0]['带宽消耗(Mbps)'],
                near_metrics[1]['带宽消耗(Mbps)']
            ],
            '总资源消耗': [
                random_metrics[0]['总资源消耗'],
                random_metrics[1]['总资源消耗'],
                near_metrics[0]['总资源消耗'],
                near_metrics[1]['总资源消耗']
            ],
            '安全等级': [
                random_metrics[0]['安全等级'],
                random_metrics[1]['安全等级'],
                near_metrics[0]['安全等级'],
                near_metrics[1]['安全等级']
            ],
            '路径长度': [
                random_metrics[0]['路径长度'],
                random_metrics[1]['路径长度'],
                near_metrics[0]['路径长度'],
                near_metrics[1]['路径长度']
            ],
            '平均跳数': [
                random_metrics[0]['平均跳数'],
                random_metrics[1]['平均跳数'],
                near_metrics[0]['平均跳数'],
                near_metrics[1]['平均跳数']
            ],
            '安全效率': [
                random_metrics[0]['安全效率'],
                random_metrics[1]['安全效率'],
                near_metrics[0]['安全效率'],
                near_metrics[1]['安全效率']
            ],
            'CPU利用率': [
                random_metrics[0]['CPU利用率'],
                random_metrics[1]['CPU利用率'],
                near_metrics[0]['CPU利用率'],
                near_metrics[1]['CPU利用率']
            ],
            '带宽利用率': [
                random_metrics[0]['带宽利用率'],
                random_metrics[1]['带宽利用率'],
                near_metrics[0]['带宽利用率'],
                near_metrics[1]['带宽利用率']
            ],
            '运行时间(ms)': [
                random_metrics[0]['运行时间(ms)'],
                random_metrics[1]['运行时间(ms)'],
                near_metrics[0]['运行时间(ms)'],
                near_metrics[1]['运行时间(ms)']
            ],
            'CPU成本($/天)': [
                random_metrics[0]['CPU成本($/天)'],
                random_metrics[1]['CPU成本($/天)'],
                near_metrics[0]['CPU成本($/天)'],
                near_metrics[1]['CPU成本($/天)']
            ],
            '带宽成本($/天)': [
                random_metrics[0]['带宽成本($/天)'],
                random_metrics[1]['带宽成本($/天)'],
                near_metrics[0]['带宽成本($/天)'],
                near_metrics[1]['带宽成本($/天)']
            ],
            '总成本($/天)': [
                random_metrics[0]['总成本($/天)'],
                random_metrics[1]['总成本($/天)'],
                near_metrics[0]['总成本($/天)'],
                near_metrics[1]['总成本($/天)']
            ]
        }
        df_metrics = pd.DataFrame(metrics_data)
        df_metrics.to_excel(writer, sheet_name='性能指标', index=False)
        
        # 3. 保存总体评估指标
        overall_data = {
            '算法': ['随机分层算法', '近源算法'],
            '总CPU消耗(core)': [
                random_metrics[0]['CPU消耗(core)'] + random_metrics[1]['CPU消耗(core)'],
                near_metrics[0]['CPU消耗(core)'] + near_metrics[1]['CPU消耗(core)']
            ],
            '总带宽消耗(Mbps)': [
                random_metrics[0]['带宽消耗(Mbps)'] + random_metrics[1]['带宽消耗(Mbps)'],
                near_metrics[0]['带宽消耗(Mbps)'] + near_metrics[1]['带宽消耗(Mbps)']
            ],
            '总安全等级': [
                random_metrics[0]['安全等级'] + random_metrics[1]['安全等级'],
                near_metrics[0]['安全等级'] + near_metrics[1]['安全等级']
            ],
            '总运行时间(ms)': [
                max(random_metrics[0]['运行时间(ms)'], random_metrics[1]['运行时间(ms)']),
                max(near_metrics[0]['运行时间(ms)'], near_metrics[1]['运行时间(ms)'])
            ],
            '平均安全效率': [
                (random_metrics[0]['安全效率'] + random_metrics[1]['安全效率']) / 2,
                (near_metrics[0]['安全效率'] + near_metrics[1]['安全效率']) / 2
            ],
            '总CPU成本($/天)': [
                random_metrics[0]['CPU成本($/天)'] + random_metrics[1]['CPU成本($/天)'],
                near_metrics[0]['CPU成本($/天)'] + near_metrics[1]['CPU成本($/天)']
            ],
            '总带宽成本($/天)': [
                random_metrics[0]['带宽成本($/天)'] + random_metrics[1]['带宽成本($/天)'],
                near_metrics[0]['带宽成本($/天)'] + near_metrics[1]['带宽成本($/天)']
            ],
            '总体成本($/天)': [
                random_metrics[0]['总成本($/天)'] + random_metrics[1]['总成本($/天)'],
                near_metrics[0]['总成本($/天)'] + near_metrics[1]['总成本($/天)']
            ]
        }
        df_overall = pd.DataFrame(overall_data)
        df_overall.to_excel(writer, sheet_name='总体评估', index=False)
        
        # 4. 创建Disjointness比较DataFrame
        random_common_nodes = set(random_pSFC) & set(random_bSFC) - {source, dest}
        near_common_nodes = set(near_pSFC) & set(near_bSFC) - {source, dest}
        
        disjointness_data = {
            '算法': ['随机分层算法', '近源算法'],
            '是否完全不相交': [
                '是' if not random_common_nodes else '否',
                '是' if not near_common_nodes else '否'
            ],
            '共同节点数量': [
                len(random_common_nodes),
                len(near_common_nodes)
            ],
            '共同节点列表': [
                ' -> '.join([str(n+1) for n in random_common_nodes]) if random_common_nodes else '无',
                ' -> '.join([str(n+1) for n in near_common_nodes]) if near_common_nodes else '无'
            ]
        }
        df_disjointness = pd.DataFrame(disjointness_data)
        df_disjointness.to_excel(writer, sheet_name='Disjointness比较', index=False)
        
        # 5. 创建评估时间信息
        time_data = {
            '评估时间': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            '随机分层算法文件': [random_filename],
            '近源算法文件': [near_filename]
        }
        time_df = pd.DataFrame(time_data)
        time_df.to_excel(writer, sheet_name='评估时间', index=False)
        
        # 设置所有工作表的格式
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            # 设置列宽
            for idx, col in enumerate(df_path.columns if sheet_name == '路径信息' 
                                   else df_metrics.columns if sheet_name == '性能指标'
                                   else df_overall.columns if sheet_name == '总体评估'
                                   else df_disjointness.columns if sheet_name == 'Disjointness比较'
                                   else time_df.columns):
                max_length = max(
                    df_path[col].astype(str).apply(len).max() if sheet_name == '路径信息'
                    else df_metrics[col].astype(str).apply(len).max() if sheet_name == '性能指标'
                    else df_overall[col].astype(str).apply(len).max() if sheet_name == '总体评估'
                    else df_disjointness[col].astype(str).apply(len).max() if sheet_name == 'Disjointness比较'
                    else time_df[col].astype(str).apply(len).max(),
                    len(col)
                )
                worksheet.column_dimensions[chr(65 + idx)].width = max_length + 2
            
            # 设置标题行格式
            for cell in worksheet[1]:
                cell.font = cell.font.copy(bold=True)
                cell.alignment = cell.alignment.copy(horizontal='center')
            
            # 设置数据行格式
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = cell.alignment.copy(horizontal='center')
    
    print(f"\n算法比较结果已保存到文件: {filename}")
    return filename, random_filename, near_filename

if __name__ == "__main__":
    print("请选择要执行的操作：")
    print("1. 导出安全分布数据")
    print("2. 导出算法比较结果")
    print("3. 导出所有数据")
    
    choice = input("请输入选项（1/2/3）: ")
    
    if choice == "1":
        export_security_distribution_to_excel()
    elif choice == "2":
        export_algorithm_comparison_to_excel()
    elif choice == "3":
        export_security_distribution_to_excel()
        export_algorithm_comparison_to_excel()
    else:
        print("无效的选项！") 