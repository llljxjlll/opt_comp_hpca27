import csv

def get_tsv_first_column_average(file_path):
    """
    读取 TSV 文件第一列（跳过标题）并计算平均值
    """
    values = []
    
    try:
        with open(file_path, mode='r', encoding='utf-8') as f:
            # 使用 csv.reader，并将分隔符设置为制表符 \t
            reader = csv.reader(f, delimiter='\t')
            
            # 跳过第一行（标题）
            next(reader, None)
            
            for row in reader:
                if row:  # 确保行不为空
                    try:
                        # 转换第一列数据为浮点数
                        values.append(float(row[0]))
                    except ValueError:
                        # 如果第一列包含非数字数据，这里可以选择跳过或处理
                        continue
        
        if not values:
            return 0.0
            
        return sum(values) / len(values)

    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
        return None

if __name__ == "__main__":
    file_path_code = "./AzureLLMInferenceTrace_code.tsv"  # 替换为你的 TSV 文件路径
    average = get_tsv_first_column_average(file_path_code)
    if average is not None:
        print(f"code_seq_avg: {average}")

    file_path_conv = "./AzureLLMInferenceTrace_conv.tsv"  # 替换为你的 TSV 文件路径
    average = get_tsv_first_column_average(file_path_conv)
    if average is not None:
        print(f"conv_seq_avg: {average}")