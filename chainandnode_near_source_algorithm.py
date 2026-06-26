# adjacent matrix
from collections import deque
import heapq
from data_config import (
    G,
    sf_array,
    nodes_array,
    bandwidth_consumption_capacity,
    vendor_type_security_distribution,
    source,
    dest,
    theta,
    edge_bandwidth,
    cpu_cost_per_core_per_day,
    bandwidth_cost_per_mbps
)
import time

# 定义10种基本SF类型
SF_TYPES = [
    "Firewall",      # 防火墙
    "LoadBalancer",  # 负载均衡器
    "WAF",          # Web应用防火墙
    "IDS",          # 入侵检测系统
    "IPS",          # 入侵防御系统
    "VPN",          # 虚拟专用网络
    "DDoS",         # DDoS防护
    "Proxy",        # 代理服务器
    "NAC",          # 网络访问控制
    "DLP"           # 数据泄露防护
]

# 初始化bSFP, pSFP数组
bSFP = []
pSFP = []

def bfs_hop_counts(G, source):
    """
    Compute hop count (shortest path in hops) from source to all nodes using BFS.
    G: adjacency matrix (list of lists)
    source: node index (0-based)
    Returns: list of hop counts
    """
    n = len(G)
    hop = [float('inf')] * n
    q = deque([source])
    hop[source] = 0
    while q:
        u = q.popleft()
        for v, connected in enumerate(G[u]):
            if connected and hop[v] == float('inf'):
                hop[v] = hop[u] + 1
                q.append(v)
    return hop


def dijkstra(G, source):
    """
    Compute shortest-path distances from source to all nodes using Dijkstra's.
    G: adjacency matrix with weights (0 means no edge)
    source: node index (0-based)
    Returns: tuple(distances, parents)
    """
    n = len(G)
    dist = [float('inf')] * n
    parent = [None] * n
    dist[source] = 0
    visited = [False] * n
    heap = [(0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if visited[u]:
            continue
        visited[u] = True
        for v, w in enumerate(G[u]):
            if w and not visited[v]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, v))
    return dist, parent


def reconstruct_path(parent, dest):
    """
    Reconstruct path from source to dest using parent pointers.
    """
    path = []
    u = dest
    while u is not None:
        path.append(u)
        u = parent[u]
    return list(reversed(path))


def calculate_merged_security_level(sf_list, vendor_type_security_distribution):
    """
    计算多个SF合并后的安全等级
    sf_list: 包含(sf_dict, node_idx)元组的列表
    vendor_type_security_distribution: 安全分布矩阵
    返回: 合并后的安全等级
    """
    if not sf_list:
        return 0
        
    # 获取所有SF的安全分布数组
    security_arrays = []
    for sf, _ in sf_list:
        vendor = sf['vendor']
        sf_type = sf['type']
        if vendor in vendor_type_security_distribution and sf_type in vendor_type_security_distribution[vendor]:
            security_arrays.append(vendor_type_security_distribution[vendor][sf_type])
    
    if not security_arrays:
        return 0
        
    # 计算每列的最大值
    merged_array = [max(col) for col in zip(*security_arrays)]
    
    # 返回总和
    return sum(merged_array)


def bfs_path(G, start, end):
    """
    使用BFS在点与点之间生成最短路径
    G: 邻接矩阵
    start: 起始节点
    end: 目标节点
    返回: 从start到end的路径列表，如果没有路径则返回空列表
    """
    n = len(G)
    visited = [False] * n
    queue = deque([(start, [start])])  # (node, path_so_far)
    visited[start] = True

    while queue:
        node, path = queue.popleft()

        if node == end:
            return path

        for neighbor in range(n):
            if G[node][neighbor] and not visited[neighbor]:
                visited[neighbor] = True
                queue.append((neighbor, path + [neighbor]))

    return []  # 没有找到路径


def get_neighbors_and_selected(G, current_node, selected_nodes):
    """
    返回当前节点的所有邻居节点（跳数为1）和已选节点的合集
    """
    neighbors = [i for i, connected in enumerate(G[current_node]) if connected]
    return list(set(neighbors) | set(selected_nodes))


def find_best_sf_and_path(G, sf_infos, used_nodes, used_types, current_node, chain_name, current_chain_nodes=None):
    """
    在当前节点的邻居和已选节点中找到最优的SF
    G: 当前链路的拓扑图
    sf_infos: SF信息列表，每个元素是(sf, node_idx)元组
    used_nodes: 已使用的节点集合（对方链路已用节点）
    used_types: 已使用的SF类型集合（本链路已用类型）
    current_node: 当前节点
    chain_name: 链路名称
    current_chain_nodes: 当前链路中已经包含的节点集合
    """
    if current_chain_nodes is None:
        current_chain_nodes = set()

    best_sf = None
    best_path = None
    best_score = -float('inf')

    # 获取候选节点（邻居+已选节点）
    candidate_nodes = get_neighbors_and_selected(G, current_node, current_chain_nodes)
    print(f"\n[{chain_name}] 当前节点 {current_node+1} 的候选节点: {[n+1 for n in candidate_nodes]}")

    for sf, node_idx in sf_infos:
        # 只考虑候选节点，且不能在对方链路已用节点，且类型未被本链路用过
        if node_idx not in candidate_nodes or node_idx in used_nodes or sf['type'] in used_types:
            continue
        # 路径为直接连接
        path = [current_node, node_idx] if node_idx != current_node else [current_node]
        # 跳数为1（邻居）或0（已选节点）
        hops = 1 if node_idx != current_node else 0
        scb_n = sf['security_level'] / (sf['cpu_consumption'] + (hops * edge_bandwidth))
        if scb_n > best_score:
            best_score = scb_n
            best_sf = (sf, node_idx)
            best_path = path
        print(f"评估 SF {sf['id']} ({sf['type']}): 节点={node_idx+1}, 跳数={hops}, 安全级别={sf['security_level']}, CPU消耗={sf['cpu_consumption']}, SCB_n={scb_n:.4f}")

    if best_sf:
        sf, node_idx = best_sf
        print(f"\n[{chain_name}] 选择最优SF: {sf['id']} ({sf['type']}), 节点 {node_idx+1}, SCB_n={best_score:.4f}")
    else:
        print(f"[{chain_name}] 没有可用的SF")

    return best_sf, best_path


def remove_path_from_topology(G, path, source, dest):
    """
    从拓扑图中删除指定路径上的节点（除了起点和终点）
    """
    G_new = [row[:] for row in G]
    nodes_to_remove = set(path) - {source, dest}
    for node in nodes_to_remove:
        for i in range(len(G)):
            G_new[i][node] = 0
            G_new[node][i] = 0
    return G_new


def find_path_to_dest(G, start_node, dest, exclude_nodes=None):
    """
    使用Dijkstra算法找到从当前节点到终点的最短路径
    G: 拓扑图
    start_node: 起始节点
    dest: 目标节点
    exclude_nodes: 需要排除的节点集合（用于保持disjointness）
    """
    if exclude_nodes is None:
        exclude_nodes = set()
        
    # 创建临时拓扑图，排除指定节点
    W = [[1 if G[i][j] and i not in exclude_nodes and j not in exclude_nodes else 0 
          for j in range(len(G))] for i in range(len(G))]
    
    # 使用Dijkstra算法找最短路径
    _, parent = dijkstra(W, start_node)
    path = reconstruct_path(parent, dest)
    
    # 如果找到的路径包含被排除的节点，返回空列表
    if any(node in exclude_nodes for node in path):
        return []
        
    return path


def near_source_algorithm(G, sf_array, nodes_array, theta, source=None, dest=None):
    """
    Implements the Near Source Algorithm with disjoint paths.
    G: adjacency matrix (unweighted) for topology connectivity
    sf_array: list of dicts with keys: id, type, security_level, cpu_consumption
    nodes_array: list of dicts with keys: node_id, cpu_capacity, sf_ids
    theta: security threshold (sum of security levels)
    source, dest: node indices (0-based) - if None, use global values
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
    
    n = len(G)
    print(f"\n===== 算法参数 =====")
    print(f"源节点: {source+1}, 目标节点: {dest+1}, 安全阈值 θ: {theta}")

    # 1) 初始化SF信息
    sf_infos = []  # list of (score, sf_dict, node_index)
    # map SF id to node index
    sf_to_node = {}
    for node in nodes_array:
        idx = node['node_id'] - 1  # convert to 0-based
        for sfid in node['sf_ids']:
            sf_to_node[sfid] = idx
 
    # print(f"\n===== SF分布 =====")
    # for sf in sf_array:
    #     sid = sf['id']
    #     if sid in sf_to_node:
    #         node_idx = sf_to_node[sid]
    #         print(f"SF {sid} ({sf['type']}) 位于节点 {node_idx+1}")

    # 筛选掉源节点和目标节点上的SF
    filtered_sfs = []
    for sf in sf_array:
        sid = sf['id']
        node_idx = sf_to_node.get(sid)
        if node_idx is None:
            continue

        if node_idx == source or node_idx == dest:
            print(f"跳过 SF {sid} ({sf['type']}): 位于源节点或目标节点 {node_idx+1}")
            continue

        filtered_sfs.append((sf, node_idx))

    print(f"\n===== 筛选后的SF数量: {len(filtered_sfs)} =====")

    # 2) 初始化两个链路的拓扑和状态
    G_primary = [row[:] for row in G]  # Primary链路的拓扑
    G_backup = [row[:] for row in G]   # Backup链路的拓扑
    
    pSFP = []  # Primary链路的SF列表
    bSFP = []  # Backup链路的SF列表
    pSFC = [source]  # Primary链路的路径
    bSFC = [source]  # Backup链路的路径
    
    p_used_nodes = set()  # Primary链路已使用的节点
    b_used_nodes = set()  # Backup链路已使用的节点
    p_used_types = set()  # Primary链路已使用的SF类型
    b_used_types = set()  # Backup链路已使用的SF类型
    
    Secp = 0  # Primary链路的安全等级
    Secb = 0  # Backup链路的安全等级
    
    current_p_node = source  # Primary链路的当前节点
    current_b_node = source  # Backup链路的当前节点
    
    iteration = 1
    max_iterations = len(filtered_sfs) * 3  # 设置最大迭代次数
    print(f"\n===== 开始交替构建链路 =====")
    print(f"最大迭代次数: {max_iterations}")
    
    while Secp < theta or Secb < theta:
        print(f"\n--- 迭代 {iteration} ---")
        print(f"当前安全等级: Primary = {Secp}, Backup = {Secb}")
        
        # 检查最大迭代次数
        if iteration > max_iterations:
            print(f"达到最大迭代次数 {max_iterations}，算法终止")
            break
        
        # 跟踪本次迭代是否选择了SF
        primary_selected = False
        backup_selected = False
        
        # Primary链路选择
        if Secp < theta:
            print(f"\nPrimary链路选择:")
            best_sf, best_path = find_best_sf_and_path(
                G_primary, filtered_sfs, b_used_nodes, p_used_types, 
                current_p_node, "Primary", set(pSFC))
            
            if best_sf:
                sf, node_idx = best_sf
                pSFP.append((sf, node_idx))
                Secp = calculate_merged_security_level(pSFP, vendor_type_security_distribution)
                p_used_nodes.add(node_idx)
                p_used_types.add(sf['type'])
                primary_selected = True
                
                # 更新路径
                pSFC.extend(best_path[1:])
                current_p_node = node_idx
                
                # 从Backup拓扑中删除这条路径
                G_backup = remove_path_from_topology(G_backup, best_path, source, dest)
                
                print(f"选择SF: {sf['id']} ({sf['type']}), 节点 {node_idx+1}")
                print(f"添加路径段: {[n+1 for n in best_path]}")
                print(f"当前安全等级: {Secp}")
            else:
                print("Primary链路无法找到合适的SF")
        
        # Backup链路选择
        if Secb < theta:
            print(f"\nBackup链路选择:")
            best_sf, best_path = find_best_sf_and_path(
                G_backup, filtered_sfs, p_used_nodes, b_used_types, 
                current_b_node, "Backup", set(bSFC))
            
            if best_sf:
                sf, node_idx = best_sf
                bSFP.append((sf, node_idx))
                Secb = calculate_merged_security_level(bSFP, vendor_type_security_distribution)
                b_used_nodes.add(node_idx)
                b_used_types.add(sf['type'])
                backup_selected = True
                
                # 更新路径
                bSFC.extend(best_path[1:])
                current_b_node = node_idx
                
                # 从Primary拓扑中删除这条路径
                G_primary = remove_path_from_topology(G_primary, best_path, source, dest)
                
                print(f"选择SF: {sf['id']} ({sf['type']}), 节点 {node_idx+1}")
                print(f"添加路径段: {[n+1 for n in best_path]}")
                print(f"当前安全等级: {Secb}")
            else:
                print("Backup链路无法找到合适的SF")
        
        # 检查退出条件
        # 1. 如果两条链路都无法选择新的SF，终止循环
        if (Secp < theta and not best_sf) and (Secb < theta and not best_sf):
            print("两条链路都无法选择新的SF，算法终止")
            break
        
        # 2. 如果本次迭代没有选择任何SF，退出循环
        if not primary_selected and not backup_selected:
            print("本次迭代无法选择任何SF，算法终止")
            break
        
        # 3. 如果所有SF都已被使用，退出循环
        if len(p_used_nodes) + len(b_used_nodes) >= len(filtered_sfs):
            print("所有可用SF都已被使用，算法终止")
            break
        
        iteration += 1
    
    # 4) 为两条链路找到通往终点的最短路径
    print(f"\n===== 寻找通往终点的最短路径 =====")
    
    # 首先为Primary链路找到最短路径
    print("\nPrimary链路:")
    final_path = find_path_to_dest(G_primary, current_p_node, dest)
    if final_path:
        pSFC.extend(final_path[1:])
        print(f"添加最终路径段: {[n+1 for n in final_path]}")
        
        # 从Backup拓扑中删除Primary链路的最终路径（除了起点和终点）
        nodes_to_remove = set(final_path) - {source, dest}
        for node in nodes_to_remove:
            for i in range(len(G_backup)):
                G_backup[i][node] = 0
                G_backup[node][i] = 0
    else:
        print(f"警告: Primary链路无法找到通往终点的路径")
    
    # 然后为Backup链路找到最短路径，同时排除Primary链路的节点
    print("\nBackup链路:")
    # 获取Primary链路中除了起点和终点外的所有节点
    primary_nodes = set(pSFC) - {source, dest}
    final_path = find_path_to_dest(G_backup, current_b_node, dest, exclude_nodes=primary_nodes)
    if final_path:
        bSFC.extend(final_path[1:])
        print(f"添加最终路径段: {[n+1 for n in final_path]}")
    else:
        print(f"警告: Backup链路无法找到通往终点的路径")

    # 5) 打印最终结果
    print(f"\n===== 最终服务功能链 =====")
    print(f"Primary链路:")
    print(f"- 节点路径: {[n+1 for n in pSFC]}")
    print(f"- 总安全等级: {Secp}")
    print(f"- 使用的SF: {[(sf['id'], sf['type'], sf['vendor']) for sf, _ in pSFP]}")

    print(f"\nBackup链路:")
    print(f"- 节点路径: {[n+1 for n in bSFC]}")
    print(f"- 总安全等级: {Secb}")
    print(f"- 使用的SF: {[(sf['id'], sf['type'], sf['vendor']) for sf, _ in bSFP]}")

    # 检查不相交性（除了起点和终点）
    common_nodes = set(pSFC) & set(bSFC) - {source, dest}
    if common_nodes:
        print(f"\n警告: 两条链路有共同节点: {[n+1 for n in common_nodes]}")
    else:
        print(f"\n链路验证: Primary和Backup实现disjointness")

    # 记录算法结束时间并计算运行时间（毫秒）
    end_time = time.time()
    runtime = (end_time - start_time) * 1000  # 转换为毫秒
    
    return pSFP, pSFC, bSFP, bSFC, runtime


def evaluate_chains(pSFP, pSFC, bSFP, bSFC, G, sf_array, nodes_array, bandwidth_consumption_capacity, runtime=None):
    """
    评估两条链路的性能指标
    参数:
    - pSFP, bSFP: 主备链路的SF放置方案
    - pSFC, bSFC: 主备链路的路径
    - G: 邻接矩阵
    - sf_array: SF信息数组
    - nodes_array: 节点信息数组
    - bandwidth_consumption_capacity: 带宽容量矩阵（仅用于参考）
    - runtime: 算法的实际运行时间（毫秒）
    """
    def calculate_chain_metrics(SFP, SFC, chain_name):
        # 1. 计算CPU消耗
        cpu_consumption = sum(sf['cpu_consumption'] for sf, _ in SFP)

        # 2. 计算带宽消耗
        # 计算边的数量（路径长度）
        num_edges = len(SFC) - 1
        # 计算总带宽消耗
        bandwidth_consumption = num_edges * edge_bandwidth

        # 3. 计算总资源消耗
        total_resource_consumption = cpu_consumption + bandwidth_consumption

        # 4. 计算安全等级 - 使用新的计算方法
        security_level = calculate_merged_security_level(SFP, vendor_type_security_distribution)

        # 5. 计算路径长度和平均跳数
        path_length = len(SFC) - 1  # 减去1是因为节点数比边数多1
        avg_hops = path_length / (len(SFP) + 1)  # +1是因为要考虑SF之间的跳数

        # 6. 计算安全效率
        security_efficiency = security_level / \
            total_resource_consumption if total_resource_consumption > 0 else 0

        # 7. 计算资源利用率
        total_cpu_capacity = sum(node['cpu_capacity'] for node in nodes_array)
        cpu_utilization = cpu_consumption / \
            total_cpu_capacity if total_cpu_capacity > 0 else 0

        # 计算带宽利用率（基于实际使用的带宽和链路总容量）
        total_bandwidth_capacity = sum(sum(row)
                                       for row in bandwidth_consumption_capacity)
        bandwidth_utilization = bandwidth_consumption / \
            total_bandwidth_capacity if total_bandwidth_capacity > 0 else 0

        # 8. 计算成本
        cpu_cost = cpu_consumption * cpu_cost_per_core_per_day
        bandwidth_cost = bandwidth_consumption * bandwidth_cost_per_mbps
        total_cost = cpu_cost + bandwidth_cost

        metrics = {
            "链路名称": chain_name,
            "CPU消耗(core)": cpu_consumption,
            "带宽消耗(Mbps)": bandwidth_consumption,
            "总资源消耗": total_resource_consumption,
            "安全等级": security_level,
            "路径长度": path_length,
            "平均跳数": avg_hops,
            "安全效率": security_efficiency,
            "CPU利用率": cpu_utilization,
            "带宽利用率": bandwidth_utilization,
            "边数量": num_edges,
            "每条边带宽消耗(Mbps)": edge_bandwidth,
            "CPU成本($/天)": cpu_cost,
            "带宽成本($/天)": bandwidth_cost,
            "总成本($/天)": total_cost
        }
        
        return metrics

    # 计算两条链路的指标
    primary_metrics = calculate_chain_metrics(pSFP, pSFC, "Primary链路")
    backup_metrics = calculate_chain_metrics(bSFP, bSFC, "Backup链路")
    
    # 如果提供了运行时间，添加到指标中
    if runtime is not None:
        primary_metrics["运行时间(ms)"] = runtime
        backup_metrics["运行时间(ms)"] = runtime

    # 打印评估结果
    print("\n===== 链路性能评估 =====")
    print("\n1. Primary链路指标:")
    for key, value in primary_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    print("\n2. Backup链路指标:")
    for key, value in backup_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    # 计算总体指标
    print("\n3. 总体评估指标:")
    total_cpu = primary_metrics["CPU消耗(core)"] + backup_metrics["CPU消耗(core)"]
    total_bandwidth = primary_metrics["带宽消耗(Mbps)"] + \
        backup_metrics["带宽消耗(Mbps)"]
    total_security = primary_metrics["安全等级"] + backup_metrics["安全等级"]
    total_cpu_cost = primary_metrics["CPU成本($/天)"] + \
        backup_metrics["CPU成本($/天)"]
    total_bandwidth_cost = primary_metrics["带宽成本($/天)"] + \
        backup_metrics["带宽成本($/天)"]
    total_cost = primary_metrics["总成本($/天)"] + backup_metrics["总成本($/天)"]

    print(f"总CPU消耗(core): {total_cpu:.2f}")
    print(f"总带宽消耗(Mbps): {total_bandwidth:.2f}")
    print(f"总安全等级: {total_security:.2f}")
    if runtime is not None:
        print(f"算法运行时间: {runtime:.2f}ms")
    print(
        f"平均安全效率: {(primary_metrics['安全效率'] + backup_metrics['安全效率'])/2:.4f}")
    print(f"总CPU成本: ${total_cpu_cost:.2f}/天")
    print(f"总带宽成本: ${total_bandwidth_cost:.2f}/天")
    print(f"总体成本: ${total_cost:.2f}/天")

    return primary_metrics, backup_metrics


# 修改主函数调用
if __name__ == "__main__":
    # 这里可以设置不同的theta值来测试不同安全需求
    test_theta = theta  # 使用默认的theta值
    pSFP, pSFC, bSFP, bSFC, runtime = near_source_algorithm(
        G, sf_array, nodes_array, test_theta)

    # 评估链路性能
    primary_metrics, backup_metrics = evaluate_chains(
        pSFP, pSFC, bSFP, bSFC, G, sf_array, nodes_array, bandwidth_consumption_capacity, runtime)
