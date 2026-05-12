import json
import numpy as np
from pathlib import Path

# 1. 定义 BI-RADS 核心特征词库（你可以随时增减）
clinical_keywords = [
    # 增加 解剖学锚点 (Anatomical Anchors) - 极其重要！用于约束病灶位置
    "乳腺", "腋下", "淋巴结",
    "结节", "占位", "肿块", "囊肿",         
    "低回声", "无回声", "强回声",           
    "边界清晰", "边界不清", "光整", "毛刺",   
    "形态规整", "形态不规则",              
    "血流", "CDFI",                      
    "钙化", "术后", "Ca", "癌",           
    "左", "右"                        
]

def extract_labels():

    project_root = Path(__file__).resolve().parent.parent
    json_path = project_root / 'USData' / 'new_Mammary2.json'  # 原始数据集
    out_path = project_root / 'USData' / 'new_Mammary2_with_labels2.json'  # 输出带multihot标签的数据集
    
    print("正在读取 JSON 数据集...")
    with open(json_path, 'r', encoding='utf-8-sig') as f:
        data = json.load(f)
        
    # 第一步：只在 train 集里统计词频，防止测试集数据泄露
    train_reports = [item['finding'] for item in data.get('train', [])]
    total_train = len(train_reports)
    
    label_counts = {kw: 0 for kw in clinical_keywords}
    for text in train_reports:
        for kw in clinical_keywords:
            if kw in text:
                label_counts[kw] += 1
                
    valid_keywords = []
    pos_weights = []
    
    print("\n=== 标签挖掘报告 (基于 Train 集) ===")
    for kw in clinical_keywords:
        pos_count = label_counts[kw]
        neg_count = total_train - pos_count
        
        # 🚨 规则：出现必须大于 5 次，且不能是几乎每张图都有的废话
        if pos_count > 5 and pos_count < (total_train - 5):
            valid_keywords.append(kw)
            weight = neg_count / pos_count
            pos_weights.append(weight)
            print(f"[{kw}] 正样本:{pos_count}, 负样本:{neg_count}, 权重:{weight:.2f}")
        else:
            print(f"❌ [{kw}] 已被淘汰 (样本太少或太多: {pos_count})")
            
    # 第二步：将挖掘出的大纲，应用到所有的图片（train, val, test）
    for split_name, split_data in data.items():
        for item in split_data:
            text = item['finding']
            # 生成诸如 [1, 0, 1, 0, ...] 的多热向量
            multi_hot = [1 if kw in text else 0 for kw in valid_keywords]
            item['multi_hot_labels'] = multi_hot
            
    # 第三步：保存带有新标签的 JSON 文件
    with open(out_path, 'w', encoding='utf-8-sig') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
        
    print("\n✅ 挖掘完毕！")
    print(f"最终确定的多标签维度 N = {len(valid_keywords)}")
    print(f"保留的标签: {valid_keywords}")
    print(f"\n🔥 请将这段权重代码复制到 MyTrainer.py 中：")
    print(f"pos_weight = torch.tensor({[round(w, 2) for w in pos_weights]}).cuda()")
    print(f"\n💾 已保存新数据集: {out_path}")

if __name__ == '__main__':
    extract_labels()