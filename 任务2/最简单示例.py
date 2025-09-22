#!/usr/bin/env python3
"""
最简单的轴承故障诊断示例
适合初次使用者快速上手

运行方式：
python3 最简单示例.py
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def main():
    print("🚀 轴承故障诊断 - 最简单示例")
    print("=" * 50)
    
    # 步骤1：加载数据
    print("📊 步骤1：加载数据...")
    try:
        df = pd.read_csv('migration_dataset_with_features.csv')
        print(f"✅ 数据加载成功！数据形状: {df.shape}")
        print(f"📈 故障类型: {list(df['fault_type_name'].unique())}")
    except FileNotFoundError:
        print("❌ 找不到数据文件 migration_dataset_with_features.csv")
        print("请确保文件在当前目录下")
        return
    
    # 步骤2：准备特征和标签
    print("\n🔧 步骤2：准备特征和标签...")
    
    # 选择已提取的特征（这些特征已经在CSV中计算好了）
    feature_columns = [
        'peak', 'rms', 'mean', 'std', 'kurtosis', 'skewness',
        'crest_factor', 'impulse_factor', 'shape_factor',
        'freq_peak', 'freq_center', 
        'energy_band_1', 'energy_band_2', 'energy_band_3'
    ]
    
    # 提取特征矩阵X和标签y
    X = df[feature_columns].values  # 特征矩阵
    y = df['fault_type_name'].values  # 故障类型标签
    
    print(f"✅ 特征数量: {X.shape[1]}")
    print(f"✅ 样本数量: {X.shape[0]}")
    
    # 步骤3：数据预处理
    print("\n🔄 步骤3：数据预处理...")
    
    # 标签编码：将文字标签转换为数字
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # 特征标准化：使所有特征在相同的尺度上
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"✅ 标签编码完成，类别: {list(label_encoder.classes_)}")
    print("✅ 特征标准化完成")
    
    # 步骤4：分割数据
    print("\n✂️ 步骤4：分割训练集和测试集...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, 
        test_size=0.2,      # 20%作为测试集
        random_state=42,    # 固定随机种子，确保结果可重复
        stratify=y_encoded  # 分层抽样，保持各类别比例
    )
    
    print(f"✅ 训练集大小: {X_train.shape[0]} 样本")
    print(f"✅ 测试集大小: {X_test.shape[0]} 样本")
    
    # 步骤5：训练模型
    print("\n🤖 步骤5：训练随机森林模型...")
    
    # 使用随机森林分类器（简单但效果好的机器学习算法）
    model = RandomForestClassifier(
        n_estimators=100,   # 100棵决策树
        random_state=42,    # 固定随机种子
        max_depth=10        # 限制树的深度，避免过拟合
    )
    
    # 训练模型
    model.fit(X_train, y_train)
    print("✅ 模型训练完成！")
    
    # 步骤6：评估模型
    print("\n📊 步骤6：评估模型性能...")
    
    # 在测试集上预测
    y_pred = model.predict(X_test)
    
    # 计算准确率
    accuracy = accuracy_score(y_test, y_pred)
    print(f"🎯 测试准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 显示详细的分类报告
    print("\n📋 详细分类报告:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    
    # 步骤7：特征重要性分析
    print("\n🔍 步骤7：特征重要性分析...")
    
    # 获取特征重要性
    feature_importance = model.feature_importances_
    
    # 创建特征重要性的排序
    importance_pairs = list(zip(feature_columns, feature_importance))
    importance_pairs.sort(key=lambda x: x[1], reverse=True)
    
    print("最重要的5个特征:")
    for i, (feature, importance) in enumerate(importance_pairs[:5]):
        print(f"  {i+1}. {feature}: {importance:.4f}")
    
    # 步骤8：使用模型预测新样本
    print("\n🔮 步骤8：预测示例...")
    
    # 取测试集的第一个样本作为示例
    sample_features = X_test[0:1]  # 取第一个样本
    predicted_class = model.predict(sample_features)[0]
    predicted_proba = model.predict_proba(sample_features)[0]
    
    actual_class = y_test[0]
    
    print(f"实际故障类型: {label_encoder.classes_[actual_class]}")
    print(f"预测故障类型: {label_encoder.classes_[predicted_class]}")
    print("预测概率:")
    for i, prob in enumerate(predicted_proba):
        print(f"  {label_encoder.classes_[i]}: {prob:.4f}")
    
    print("\n" + "=" * 50)
    print("🎉 示例完成！")
    print("=" * 50)
    
    print("\n💡 总结:")
    print("1. 成功加载了轴承故障数据")
    print("2. 使用14个特征进行故障分类")
    print("3. 训练了随机森林分类模型")
    print(f"4. 在测试集上达到了 {accuracy*100:.2f}% 的准确率")
    print("5. 可以对新的轴承数据进行故障诊断")
    
    print("\n🔗 下一步可以:")
    print("- 尝试其他机器学习算法")
    print("- 调整模型参数")
    print("- 使用深度学习方法")
    print("- 处理更多轴承数据")

if __name__ == "__main__":
    main() 