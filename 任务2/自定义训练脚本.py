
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
    