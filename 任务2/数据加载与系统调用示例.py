"""
轴承故障诊断系统数据加载与调用示例
适配migration_dataset_with_features.csv和migration_dataset_with_features.pkl数据文件

本示例展示如何使用给定的数据文件来调用源域故障诊断系统
"""

import pandas as pd
import numpy as np
import pickle
import os
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# 导入我们的故障诊断系统
from 任务2_源域故障诊断模型代码 import SourceDomainFaultDiagnosis, SignalPreprocessor, FeatureExtractor

class DataLoader:
    """
    数据加载器类
    专门用于加载和处理migration_dataset_with_features数据文件
    """
    
    def __init__(self, csv_path: str, pkl_path: str):
        self.csv_path = csv_path
        self.pkl_path = pkl_path
        self.df = None
        self.pkl_data = None
        
    def load_data(self):
        """加载CSV和PKL数据文件"""
        print("正在加载数据文件...")
        
        # 加载CSV文件
        self.df = pd.read_csv(self.csv_path)
        print(f"CSV文件加载成功，数据形状: {self.df.shape}")
        
        # 加载PKL文件
        with open(self.pkl_path, 'rb') as f:
            self.pkl_data = pickle.load(f)
        print(f"PKL文件加载成功，数据类型: {type(self.pkl_data)}")
        
        # 显示数据信息
        self.display_data_info()
        
    def display_data_info(self):
        """显示数据的基本信息"""
        print("\n=== 数据集信息 ===")
        print(f"总样本数: {len(self.df)}")
        print(f"特征维度: {self.df.shape[1]}")
        
        print("\n故障类型分布:")
        fault_counts = self.df['fault_type_name'].value_counts()
        for fault_type, count in fault_counts.items():
            print(f"  {fault_type}: {count} 样本")
            
        print(f"\n转速范围: {self.df['rpm'].min():.1f} - {self.df['rpm'].max():.1f} RPM")
        print(f"负载条件: {sorted(self.df['load_condition'].unique())}")
        print(f"故障大小: {sorted(self.df['fault_size_inch'].unique())}")
        
        # 显示已提取的特征
        feature_columns = ['peak', 'rms', 'mean', 'std', 'kurtosis', 'skewness', 
                          'crest_factor', 'impulse_factor', 'shape_factor',
                          'freq_peak', 'freq_center', 'energy_band_1', 'energy_band_2', 'energy_band_3']
        print(f"\n已提取特征数量: {len(feature_columns)}")
        print("特征包括: 时域统计特征、频域特征、能量特征等")
        
    def extract_features_and_labels(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        从CSV文件中提取特征和标签
        
        Returns:
            X: 特征矩阵
            y: 标签数组
            class_names: 类别名称列表
        """
        # 选择特征列（已经计算好的特征）
        feature_columns = [
            'peak', 'rms', 'mean', 'std', 'kurtosis', 'skewness',
            'crest_factor', 'impulse_factor', 'shape_factor',
            'freq_peak', 'freq_center', 
            'energy_band_1', 'energy_band_2', 'energy_band_3'
        ]
        
        # 提取特征矩阵
        X = self.df[feature_columns].values
        
        # 提取标签
        labels = self.df['fault_type_name'].values
        class_names = list(self.df['fault_type_name'].unique())
        
        print(f"\n特征提取完成:")
        print(f"特征矩阵形状: {X.shape}")
        print(f"标签数量: {len(labels)}")
        print(f"类别: {class_names}")
        
        return X, labels, class_names
    
    def get_signal_data_from_pkl(self) -> Tuple[List[np.ndarray], List[str]]:
        """
        从PKL文件中提取原始信号数据（如果存在）
        
        Returns:
            signals: 信号数据列表
            labels: 对应的标签列表
        """
        signals = []
        labels = []
        
        if isinstance(self.pkl_data, dict):
            print("\nPKL文件包含字典数据，正在提取信号...")
            
            # 根据CSV文件的signal_key来匹配PKL中的信号
            for idx, row in self.df.iterrows():
                signal_key = row['signal_key']
                fault_type = row['fault_type_name']
                
                if signal_key in self.pkl_data:
                    signal_data = self.pkl_data[signal_key]
                    if hasattr(signal_data, '__len__') and len(signal_data) > 0:
                        signals.append(np.array(signal_data))
                        labels.append(fault_type)
                else:
                    print(f"警告: 未找到信号键 {signal_key}")
            
            print(f"成功提取 {len(signals)} 个信号")
            if len(signals) > 0:
                print(f"信号长度示例: {len(signals[0])}")
                
        return signals, labels

def demonstrate_system_usage():
    """
    演示如何使用故障诊断系统处理给定的数据
    """
    print("=" * 60)
    print("轴承故障诊断系统使用演示")
    print("=" * 60)
    
    # 数据文件路径
    csv_path = "migration_dataset_with_features.csv"
    pkl_path = "migration_dataset_with_features.pkl"
    
    # 检查文件是否存在
    if not os.path.exists(csv_path):
        print(f"错误: 找不到文件 {csv_path}")
        return
    if not os.path.exists(pkl_path):
        print(f"错误: 找不到文件 {pkl_path}")
        return
    
    # 1. 加载数据
    data_loader = DataLoader(csv_path, pkl_path)
    data_loader.load_data()
    
    # 2. 方法一：使用已提取的特征进行训练
    print("\n" + "="*50)
    print("方法一：使用CSV文件中已提取的特征")
    print("="*50)
    
    # 提取特征和标签
    X, y, class_names = data_loader.extract_features_and_labels()
    
    # 创建诊断系统（不需要重新提取特征）
    diagnosis_system = SourceDomainFaultDiagnosis(fs=48000.0, random_state=42)
    
    # 由于特征已经提取，我们需要手动设置标签编码器
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    diagnosis_system.label_encoder = label_encoder
    diagnosis_system.scaler = scaler
    
    print(f"使用已提取特征训练模型...")
    print(f"特征维度: {X_scaled.shape[1]}")
    print(f"样本数量: {X_scaled.shape[0]}")
    print(f"类别: {list(label_encoder.classes_)}")
    
    # 训练模型
    training_results = diagnosis_system.train_diagnosis_model(
        X_scaled, y_encoded,
        test_size=0.2,
        val_size=0.2,
        epochs=50,  # 减少epoch数量以加快演示
        batch_size=16,  # 适应小数据集
        learning_rate=0.001,
        patience=10
    )
    
    print("模型训练完成！")
    
    # 3. 方法二：如果PKL中有原始信号数据，使用完整的特征提取流程
    print("\n" + "="*50)
    print("方法二：检查是否可以从PKL文件提取原始信号")
    print("="*50)
    
    try:
        signals, signal_labels = data_loader.get_signal_data_from_pkl()
        
        if len(signals) > 0:
            print("找到原始信号数据，可以使用完整的特征提取流程")
            
            # 创建新的诊断系统实例
            full_system = SourceDomainFaultDiagnosis(fs=48000.0, random_state=42)
            
            # 使用原始信号进行完整的处理流程
            print("正在进行信号预处理和特征提取...")
            X_full, y_full = full_system.prepare_data(signals, signal_labels)
            
            print("使用完整流程训练模型...")
            full_results = full_system.train_diagnosis_model(
                X_full, y_full,
                test_size=0.2,
                val_size=0.2,
                epochs=30,
                batch_size=16,
                learning_rate=0.001,
                patience=8
            )
            
            print("完整流程模型训练完成！")
            
        else:
            print("PKL文件中未找到可用的原始信号数据")
            print("建议使用方法一（已提取特征）进行模型训练")
            
    except Exception as e:
        print(f"处理PKL文件时出错: {e}")
        print("建议使用方法一（已提取特征）进行模型训练")
    
    print("\n" + "="*60)
    print("演示完成！")
    print("="*60)

def create_custom_training_script():
    """
    创建一个自定义的训练脚本，专门适配您的数据格式
    """
    script_content = '''
"""
自定义轴承故障诊断训练脚本
专门适配migration_dataset_with_features数据格式
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def load_and_preprocess_data(csv_path):
    """加载并预处理数据"""
    # 读取数据
    df = pd.read_csv(csv_path)
    
    # 选择特征列
    feature_columns = [
        'peak', 'rms', 'mean', 'std', 'kurtosis', 'skewness',
        'crest_factor', 'impulse_factor', 'shape_factor',
        'freq_peak', 'freq_center', 
        'energy_band_1', 'energy_band_2', 'energy_band_3'
    ]
    
    # 提取特征和标签
    X = df[feature_columns].values
    y = df['fault_type_name'].values
    
    # 标签编码
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # 特征标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y_encoded, label_encoder, scaler

def train_model(X, y, num_classes, epochs=100, batch_size=16, learning_rate=0.001):
    """训练神经网络模型"""
    # 数据划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # 定义模型
    model = nn.Sequential(
        nn.Linear(X.shape[1], 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes)
    )
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 训练循环
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 20 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')
    
    # 测试模型
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        _, predicted = torch.max(test_outputs, 1)
        accuracy = (predicted == y_test_tensor).float().mean()
        print(f'Test Accuracy: {accuracy:.4f}')
    
    return model, accuracy

if __name__ == "__main__":
    # 使用示例
    csv_path = "migration_dataset_with_features.csv"
    
    # 加载和预处理数据
    X, y, label_encoder, scaler = load_and_preprocess_data(csv_path)
    
    print(f"数据形状: {X.shape}")
    print(f"类别数量: {len(label_encoder.classes_)}")
    print(f"类别: {list(label_encoder.classes_)}")
    
    # 训练模型
    model, accuracy = train_model(X, y, len(label_encoder.classes_))
    
    print("训练完成！")
    '''
    
    with open("自定义训练脚本.py", "w", encoding="utf-8") as f:
        f.write(script_content)
    
    print("已创建自定义训练脚本: 自定义训练脚本.py")

if __name__ == "__main__":
    # 运行演示
    demonstrate_system_usage()
    
    # 创建自定义脚本
    create_custom_training_script() 