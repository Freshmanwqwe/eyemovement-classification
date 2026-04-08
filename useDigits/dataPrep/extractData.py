import pandas as pd
import json

def letter_to_index(letter: str) -> int:
    index = 0
    for ch in letter:
        index = index * 26 + (ord(ch.upper()) - ord('A') + 1)
    return index - 1

# 文件路径
file_path = r"D:\_work\Microsoft\_work\GraduationProject\material\eyemovment-PG-Pure.xlsx"

# 读取两个工作表
df_main = pd.read_excel(file_path, sheet_name="总表", header=0)
df_eye = pd.read_excel(file_path, sheet_name="眼动", header=None, skiprows=1)   # 假设第一行是标题行，跳过

# 定义需要提取的列组（每个组是一个列表，元素为列字母）
groups = {
    "LateralFixation": ["G", "H", "I", "J", "K", "L"],
    "Smooth-Horizontal": ["O", "P", "Q", "R", "S", "T", "U", "V"],
    "Smooth-Vertical": ["Z", "AA", "AB", "AC", "AD", "AE", "AF", "AG", "AH"],
    "ProSaccade": ["AK", "AL", "AM", "AN", "AO", "AP"],
    "AntiSaccade": ["AS", "AT", "AU", "AV", "AW", "AX", "AY", "AZ", "BA", "BB", "BC", "BD"],
    "Explore": ["BG", "BH", "BI"]
}

# 预计算每个组对应的列索引列表
group_indices = {}
for group_name, letters in groups.items():
    group_indices[group_name] = [letter_to_index(letter) for letter in letters]

# 结果列表
result = []

# 遍历眼动表的每一行
for idx, row in df_eye.iterrows():
    # 第一列（索引0）是总表编号
    eye_id = row.iloc[0]
    if pd.isna(eye_id):
        continue

    # 在总表中查找对应编号的行（假设总表第一列列名为“编号”）
    main_row = df_main[df_main.iloc[:, 0] == eye_id]
    if main_row.empty:
        continue

    # 获取 MMSE 和 MOCA 值，全部转为字符串（空值转为空字符串）
    mmse_val = main_row.iloc[0]["MMSE分值"]
    moca_val = main_row.iloc[0]["MOCA"]
    mmse_str = str(mmse_val) if not pd.isna(mmse_val) else ""
    moca_str = str(moca_val) if not pd.isna(moca_val) else ""

    # 提取各组数据，每个数值都转为字符串（空值转为空字符串）
    data_dict = {}
    for group_name, indices in group_indices.items():
        values = []
        for col_idx in indices:
            val = row.iloc[col_idx]
            if pd.isna(val):
                values.append("")
            else:
                # 转换为字符串，注意保留原始数值的字符串形式（例如整数、小数）
                values.append(str(val))
        data_dict[group_name] = values

    # 构建单个样本
    sample = {
        "data": data_dict,
        "label": {
            "MMSE": mmse_str,
            "MOCA": moca_str
        }
    }
    result.append(sample)

# 写入 JSON 文件
output_path = r"data\data.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"成功生成 {output_path}，共处理 {len(result)} 条有效数据，所有值均为字符串（空值对应空字符串）。")