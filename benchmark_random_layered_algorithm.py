import random
import copy
import heapq
import time
from collections import defaultdict
from chainandnode_near_source_algorithm import (
    G, sf_array, nodes_array, bandwidth_consumption_capacity,
    vendor_type_security_distribution, calculate_merged_security_level,
    edge_bandwidth, cpu_cost_per_core_per_day, bandwidth_cost_per_mbps,
    source, dest, theta, evaluate_chains
)

def build_layered_graph(G, sf_array, nodes_array, selected_sfs, source, dest, exclude_nodes=None):
    """
    构建分层图
    selected_sfs: 已选择的SF列表，格式为[(sf_dict, node_idx), ...]
    source, dest: 源节点和目标节点索引
    exclude_nodes: 需要排除的节点集合，用于实现primary和backup路径的互斥
    返回: 分层图的邻接表表示
    """
    n = len(G)  # 原始节点数
    num_layers = len(selected_sfs) + 2  # 层数 = SF数量 + 源层 + 目标层
    
    # 创建分层图的邻接表
    layered_graph = defaultdict(list)
    
    # 获取需要排除的节点集合
    exclude_nodes = exclude_nodes or set()
    
    # 1. 添加源层到第一层SF的边
    first_sf_node = selected_sfs[0][1]  # 第一个SF所在的节点
    # 从源节点到第一个SF节点的路径
    path_to_first = find_shortest_path(G, source, first_sf_node, exclude_nodes)
    if path_to_first:
        for i in range(len(path_to_first)-1):
            layered_graph[(0, path_to_first[i])].append(
                (0, path_to_first[i+1], 1))
        layered_graph[(0, first_sf_node)].append((1, first_sf_node, 1))
    
    # 2. 添加SF层之间的边
    for i in range(len(selected_sfs)-1):
        current_layer = i + 1
        next_layer = i + 2
        current_node = selected_sfs[i][1]
        next_node = selected_sfs[i+1][1]
        
        # 使用Dijkstra找到当前节点到下一节点的最短路径
        path = find_shortest_path(G, current_node, next_node, exclude_nodes)
        if path:
            # 添加路径上的所有边
            for j in range(len(path)-1):
                layered_graph[(current_layer, path[j])].append(
                    (current_layer, path[j+1], 1))
            # 添加层间连接
            layered_graph[(current_layer, next_node)].append(
                (next_layer, next_node, 1))
    
    # 3. 添加最后一层SF到目标层的边
    last_sf_node = selected_sfs[-1][1]  # 最后一个SF所在的节点
    # 从最后一个SF节点到目标节点的路径
    path_to_dest = find_shortest_path(G, last_sf_node, dest, exclude_nodes)
    if path_to_dest:
        for i in range(len(path_to_dest)-1):
            layered_graph[(num_layers-2, path_to_dest[i])].append(
                (num_layers-2, path_to_dest[i+1], 1))
        layered_graph[(num_layers-2, dest)].append(
            (num_layers-1, dest, 1))
    
    return layered_graph

def find_shortest_path(G, start, end, exclude_nodes=None):
    """使用Dijkstra算法找到最短路径，排除指定节点"""
    n = len(G)
    dist = [float('inf')] * n
    parent = [None] * n
    dist[start] = 0
    visited = [False] * n
    heap = [(0, start)]
    
    # 获取需要排除的节点集合
    exclude_nodes = exclude_nodes or set()
    
    while heap:
        d, u = heapq.heappop(heap)
        if u == end:
            break
        if visited[u]:
            continue
        visited[u] = True
        for v, w in enumerate(G[u]):
            if w and not visited[v] and v not in exclude_nodes:  # 排除指定节点
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, v))
    
    # 重建路径
    path = []
    u = end
    while u is not None:
        path.append(u)
        u = parent[u]
    return list(reversed(path))

def bellman_ford(layered_graph, num_layers, num_nodes, source, dest):
    """
    使用Bellman-Ford算法在分层图中找到最短路径
    source, dest: 源节点和目标节点索引
    返回: 路径和距离
    """
    # 初始化距离和前驱节点
    dist = defaultdict(lambda: float('inf'))
    parent = defaultdict(lambda: None)
    dist[(0, source)] = 0
    
    # 对每条边进行松弛操作
    for _ in range(num_layers * num_nodes - 1):
        for (layer, node) in list(layered_graph.keys()):  # 使用list避免运行时修改字典
            if dist[(layer, node)] != float('inf'):
                for next_layer, next_node, weight in layered_graph[(layer, node)]:
                    if dist[(layer, node)] + weight < dist[(next_layer, next_node)]:
                        dist[(next_layer, next_node)] = dist[(layer, node)] + weight
                        parent[(next_layer, next_node)] = (layer, node)
    
    # 重建路径
    path = []
    current = (num_layers-1, dest)
    
    # 检查是否存在到目标节点的路径
    if dist[current] == float('inf'):
        print("警告: 无法找到从源节点到目标节点的路径")
        return [], dist
    
    while current is not None:
        path.append(current)
        current = parent[current]
    
    # 检查路径是否从源节点开始
    if not path or path[-1] != (0, source):
        print("警告: 找到的路径不是从源节点开始的完整路径")
        return [], dist
    
    return list(reversed(path)), dist

def convert_layered_path_to_nodes(path, source, dest):
    """将分层图路径转换为实际节点路径"""
    if not path:
        return []
    
    # 确保路径从源节点开始，到目标节点结束
    if path[0][1] != source or path[-1][1] != dest:
        print("警告: 路径不是从源节点到目标节点的完整路径")
        return []
    
    # 提取节点序列，去除重复节点
    nodes = []
    for _, node in path:
        if not nodes or nodes[-1] != node:  # 避免重复节点
            nodes.append(node)
    
    return nodes

def random_layered_algorithm(G, sf_array, nodes_array, theta, source=None, dest=None):
    """
    实现基于随机选择和分层图的AP-SDP算法
    G: 邻接矩阵
    sf_array: SF信息数组
    nodes_array: 节点信息数组
    theta: 安全阈值（安全等级总和）
    source, dest: 源节点和目标节点索引（0-based）- 如果为None，使用全局值
    Returns: pSFP, pSFC, bSFP, bSFC, runtime
    """
    # 如果source和dest为None，使用全局值
    if source is None:
        from data_config import source as global_source
        source = global_source
    if dest is None:
        from data_config import dest as global_dest
        dest = global_dest
    
    # 记录算法开始时间
    start_time = time.time()
    
    print(f"\n===== 随机分层图算法参数 =====")
    print(f"源节点: {source+1}, 目标节点: {dest+1}, 安全阈值 θ: {theta}")
    
    # 1. 初始化SF到节点的映射
    sf_to_node = {}
    for node in nodes_array:
        idx = node['node_id'] - 1
        for sfid in node['sf_ids']:
            sf_to_node[sfid] = idx
    
    # 2. 随机选择SF
    pSFP = []  # primary SFP
    bSFP = []  # backup SFP
    Secp = 0
    Secb = 0
    
    # 用于跟踪已使用的节点和SF类型
    p_used_nodes = set()
    b_used_nodes = set()
    p_used_types = set()
    b_used_types = set()
    
    # 获取可用的SF列表（排除源节点和目标节点上的SF）
    available_sfs = []
    for sf in sf_array:
        node_idx = sf_to_node.get(sf['id'])
        if node_idx is not None and node_idx != source and node_idx != dest:
            available_sfs.append((sf, node_idx))
    
    print(f"可用SF数量: {len(available_sfs)}")
    print(f"安全阈值 θ: {theta}")
    
    # 随机打乱SF列表
    random.shuffle(available_sfs)
    
    # 3. 贪心选择SF直到满足安全要求
    print("\n===== 随机选择SF =====")
    iteration = 1
    max_iterations = len(available_sfs) * 2  # 设置最大迭代次数
    
    while Secp < theta or Secb < theta:
        print(f"\n--- 迭代 {iteration} ---")
        print(f"当前安全等级: Secp = {Secp}, Secb = {Secb}")
        
        # 跟踪本次迭代是否选择了SF
        primary_selected = False
        backup_selected = False
        
        # 为primary选择SF
        if Secp < theta:
            print(f"尝试为Primary链路选择SF (当前安全等级: {Secp}, 目标: {theta})")
            for sf, node_idx in available_sfs:
                if (node_idx not in p_used_nodes and 
                    sf['type'] not in p_used_types and 
                    node_idx not in b_used_nodes):
                    
                    pSFP.append((sf, node_idx))
                    Secp = calculate_merged_security_level(pSFP, vendor_type_security_distribution)
                    p_used_nodes.add(node_idx)
                    p_used_types.add(sf['type'])
                    primary_selected = True
                    
                    print(f"Primary链路选择SF: {sf['id']} ({sf['type']}), 节点 {node_idx+1}, "
                          f"安全级别 {sf['security_level']}, 累计安全等级 {Secp}")
                    break
            else:
                print(f"Primary链路无法找到合适的SF (已使用节点: {len(p_used_nodes)}, 已使用类型: {len(p_used_types)})")
        
        # 为backup选择SF
        if Secb < theta:
            print(f"尝试为Backup链路选择SF (当前安全等级: {Secb}, 目标: {theta})")
            for sf, node_idx in available_sfs:
                if (node_idx not in b_used_nodes and 
                    sf['type'] not in b_used_types and 
                    node_idx not in p_used_nodes):
                    
                    bSFP.append((sf, node_idx))
                    Secb = calculate_merged_security_level(bSFP, vendor_type_security_distribution)
                    b_used_nodes.add(node_idx)
                    b_used_types.add(sf['type'])
                    backup_selected = True
                    
                    print(f"Backup链路选择SF: {sf['id']} ({sf['type']}), 节点 {node_idx+1}, "
                          f"安全级别 {sf['security_level']}, 累计安全等级 {Secb}")
                    break
            else:
                print(f"Backup链路无法找到合适的SF (已使用节点: {len(b_used_nodes)}, 已使用类型: {len(b_used_types)})")
        
        iteration += 1
        
        # 检查退出条件
        # 1. 如果无法选择更多SF，退出循环
        if len(pSFP) + len(bSFP) >= len(available_sfs):
            print("无法选择更多SF，算法终止")
            break
        
        # 2. 如果本次迭代没有选择任何SF，退出循环
        if not primary_selected and not backup_selected:
            print("本次迭代无法选择任何SF，算法终止")
            break
        
        # 3. 如果达到最大迭代次数，退出循环
        if iteration > max_iterations:
            print(f"达到最大迭代次数 {max_iterations}，算法终止")
            break
        
        # 4. 如果所有SF都已被使用，退出循环
        if len(p_used_nodes) + len(b_used_nodes) >= len(available_sfs):
            print("所有可用SF都已被使用，算法终止")
            break
    
    # 4. 构建分层图并找到路径
    print("\n===== 构建分层图并找到路径 =====")
    
    # 获取primary和backup使用的节点集合
    p_used_nodes = {node_idx for _, node_idx in pSFP}
    b_used_nodes = {node_idx for _, node_idx in bSFP}
    
    # 为primary构建分层图，排除backup节点
    p_layered_graph = build_layered_graph(G, sf_array, nodes_array, pSFP, source, dest, exclude_nodes=b_used_nodes)
    p_path, _ = bellman_ford(p_layered_graph, len(pSFP) + 2, len(G), source, dest)
    
    if not p_path:
        print("错误: 无法为Primary链路找到有效路径")
        return [], [], [], [], 0
    
    # 为backup构建分层图，排除primary节点
    b_layered_graph = build_layered_graph(G, sf_array, nodes_array, bSFP, source, dest, exclude_nodes=p_used_nodes)
    
    # 获取primary路径中的所有边
    primary_edges = set()
    for i in range(len(p_path)-1):
        current_layer, current_node = p_path[i]
        next_layer, next_node = p_path[i+1]
        primary_edges.add((current_layer, current_node, next_layer, next_node))
    
    # 修改backup图的边权重，避免与primary路径重叠
    for layer, node in list(b_layered_graph.keys()):
        # 获取当前节点的所有出边
        edges = b_layered_graph[(layer, node)][:]
        # 清空当前节点的所有出边
        b_layered_graph[(layer, node)].clear()
        
        # 重新添加边，但需要处理primary路径的边
        for next_layer, next_node, weight in edges:
            # 检查这条边是否在primary路径中
            is_primary_edge = any(
                pl == layer and pn == node and pnl == next_layer and pnn == next_node
                for pl, pn, pnl, pnn in primary_edges
            )
            
            if is_primary_edge:
                # 如果是primary路径的边，在当前层级将其权重设为负值
                if layer == next_layer - 1:  # 只在当前层级处理
                    b_layered_graph[(layer, node)].append((next_layer, next_node, -1))
            else:
                # 如果不是primary路径的边，检查是否在其他层级中需要删除
                should_keep = True
                for pl, pn, pnl, pnn in primary_edges:
                    if (pl != layer and pn == node and pnl == next_layer and pnn == next_node):
                        should_keep = False
                        break
                
                if should_keep:
                    b_layered_graph[(layer, node)].append((next_layer, next_node, weight))
    
    # 删除没有出边的节点
    b_layered_graph = {k: v for k, v in b_layered_graph.items() if v}
    
    b_path, _ = bellman_ford(b_layered_graph, len(bSFP) + 2, len(G), source, dest)
    
    if not b_path:
        print("错误: 无法为Backup链路找到有效路径")
        return [], [], [], [], 0
    
    # 5. 处理重叠路径
    print("\n===== 处理重叠路径 =====")
    
    # 将分层图路径转换为实际节点路径
    pSFC = convert_layered_path_to_nodes(p_path, source, dest)
    bSFC = convert_layered_path_to_nodes(b_path, source, dest)
    
    if not pSFC or not bSFC:
        print("错误: 无法生成有效的节点路径")
        return [], [], [], [], 0
    
    # # 检查并处理重叠路径
    # common_edges = set(zip(pSFC[:-1], pSFC[1:])) & set(zip(bSFC[:-1], bSFC[1:]))
    # if common_edges:
    #     print(f"发现重叠边: {[(u+1, v+1) for u, v in common_edges]}")
    #     # 处理重叠边
    #     for u, v in common_edges:
    #         # 找到重叠边在两条路径中的位置
    #         p_idx = pSFC.index(u)
    #         b_idx = bSFC.index(u)
            
    #         # 交换路径段
    #         p_segment = pSFC[p_idx:]
    #         b_segment = bSFC[b_idx:]
    #         pSFC[p_idx:], bSFC[b_idx:] = b_segment, p_segment
    
    print(f"\n===== 最终服务功能链 =====")
    print(f"Primary链路:")
    print(f"- 节点路径: {[n+1 for n in pSFC]}")
    print(f"- 总安全等级: {Secp}")
    print(f"- 使用的SF: {[(sf['id'], sf['type'], sf['vendor']) for sf, _ in pSFP]}")
    
    print(f"\nBackup链路:")
    print(f"- 节点路径: {[n+1 for n in bSFC]}")
    print(f"- 总安全等级: {Secb}")
    print(f"- 使用的SF: {[(sf['id'], sf['type'], sf['vendor']) for sf, _ in bSFP]}")
    
    # 检查不相交性
    common_nodes = set(pSFC) & set(bSFC) - {source, dest}
    if common_nodes:
        print(f"\n警告: 两条链路有共同节点: {[n+1 for n in common_nodes]}")
    else:
        print(f"\n链路验证: Primary和Backup实现disjointness")
    
    # 记录算法结束时间并计算运行时间（毫秒）
    end_time = time.time()
    runtime = (end_time - start_time) * 1000  # 转换为毫秒
    
    return pSFP, pSFC, bSFP, bSFC, runtime

if __name__ == "__main__":
    # 这里可以设置不同的theta值来测试不同安全需求
    test_theta = theta  # 使用默认的theta值
    # 运行随机分层图算法
    pSFP, pSFC, bSFP, bSFC, runtime = random_layered_algorithm(G, sf_array, nodes_array, test_theta)
    
    # 评估链路性能
    primary_metrics, backup_metrics = evaluate_chains(
        pSFP, pSFC, bSFP, bSFC, G, sf_array, nodes_array, bandwidth_consumption_capacity, runtime)