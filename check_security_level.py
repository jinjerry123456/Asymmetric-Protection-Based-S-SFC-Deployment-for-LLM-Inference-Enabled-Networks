# 这个代码用于检测sf数组的security 是否和 那个细分的数组（用于计算最后得分的数组）的security level对应

# 从near_source_algorithm.py导入数据
from data_config import vendor_type_security_distribution, sf_array


# Create a mapping from (vendor, type) to security_level
security_mapping = {(sf["vendor"], sf["type"]): sf["security_level"] for sf in sf_array}

# Check sums
mismatches = []
for vendor, types in vendor_type_security_distribution.items():
    for sf_type, dist in types.items():
        dist_sum = sum(dist)
        expected = security_mapping.get((vendor, sf_type))
        if expected is None:
            mismatches.append((vendor, sf_type, dist_sum, "No matching SF"))
        elif dist_sum != expected:
            mismatches.append((vendor, sf_type, dist_sum, expected))

def check_non_zero_positions():
    """
    检查所有vendor的每个SF类型的非零位置是否与vendor A一致
    """
    print("\n检查非零位置一致性：")
    
    # 获取vendor A的非零位置作为参考
    reference_positions = {}
    for sf_type, dist in vendor_type_security_distribution["A"].items():
        reference_positions[sf_type] = [i for i, val in enumerate(dist) if val != 0]
    
    # 检查其他vendor
    for vendor in ["B", "C", "D"]:
        print(f"\n厂商 {vendor}:")
        for sf_type, dist in vendor_type_security_distribution[vendor].items():
            current_positions = [i for i, val in enumerate(dist) if val != 0]
            ref_positions = reference_positions[sf_type]
            
            if set(current_positions) == set(ref_positions):
                print(f"  {sf_type}: ✓ 非零位置一致")
            else:
                print(f"  {sf_type}: ✗ 非零位置不一致")
                print(f"    参考位置: {ref_positions}")
                print(f"    当前位置: {current_positions}")
                print(f"    差异: {set(current_positions) ^ set(ref_positions)}")

if __name__ == "__main__":
    # 运行原有的检查
    print("检查结果：")
    if not mismatches:
        print("所有安全功能的分布值之和都与其security level匹配！")
    else:
        print("发现以下不匹配的情况：")
        for vendor, sf_type, actual_sum, expected in mismatches:
            if expected == "No matching SF":
                print(f"厂商 {vendor} 的 {sf_type} 没有对应的security level定义")
            else:
                print(f"厂商 {vendor} 的 {sf_type}: 分布值之和 = {actual_sum}, 期望值 = {expected}")

    # 打印每个安全功能的详细检查结果
    print("\n详细检查结果：")
    for vendor, types in vendor_type_security_distribution.items():
        print(f"\n厂商 {vendor}:")
        for sf_type, dist in types.items():
            dist_sum = sum(dist)
            expected = security_mapping.get((vendor, sf_type))
            status = "✓" if dist_sum == expected else "✗"
            print(f"  {sf_type}: {status} 分布值之和 = {dist_sum}, 期望值 = {expected}")
    
    # 运行非零位置检查
    check_non_zero_positions()
