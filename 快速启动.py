#!/usr/bin/env python3
"""
轴承故障诊断系统 - 快速启动脚本
自动检查环境、安装依赖并运行演示

使用方法：
python3 快速启动.py
"""

import sys
import subprocess
import os
import importlib

def check_python_version():
    """检查Python版本"""
    print("🔍 检查Python版本...")
    if sys.version_info < (3, 7):
        print("❌ Python版本过低，需要Python 3.7或更高版本")
        return False
    print(f"✅ Python版本: {sys.version}")
    return True

def install_package(package_name, import_name=None):
    """安装Python包"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"✅ {package_name} 已安装")
        return True
    except ImportError:
        print(f"📦 正在安装 {package_name}...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--user", package_name
            ])
            print(f"✅ {package_name} 安装成功")
            return True
        except subprocess.CalledProcessError:
            print(f"❌ {package_name} 安装失败")
            return False

def check_and_install_dependencies():
    """检查并安装所需依赖"""
    print("\n📦 检查和安装依赖包...")
    
    dependencies = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "sklearn"),
        ("torch", "torch"),
        ("PyWavelets", "pywt"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn")
    ]
    
    all_installed = True
    for package_name, import_name in dependencies:
        if not install_package(package_name, import_name):
            all_installed = False
    
    return all_installed

def check_data_files():
    """检查数据文件是否存在"""
    print("\n📁 检查数据文件...")
    
    required_files = [
        "migration_dataset_with_features.csv",
        "migration_dataset_with_features.pkl",
        "任务2_源域故障诊断模型代码.py"
    ]
    
    all_files_exist = True
    for filename in required_files:
        if os.path.exists(filename):
            print(f"✅ {filename}")
        else:
            print(f"❌ 缺少文件: {filename}")
            all_files_exist = False
    
    return all_files_exist

def run_quick_test():
    """运行快速测试"""
    print("\n🧪 运行快速测试...")
    
    try:
        import pandas as pd
        import numpy as np
        
        # 测试数据加载
        df = pd.read_csv('migration_dataset_with_features.csv')
        print(f"✅ 数据加载成功! 数据形状: {df.shape}")
        
        # 显示基本信息
        print(f"📊 故障类型: {list(df['fault_type_name'].unique())}")
        print(f"📊 样本分布: {dict(df['fault_type_name'].value_counts())}")
        
        return True
        
    except Exception as e:
        print(f"❌ 快速测试失败: {e}")
        return False

def run_demo():
    """运行完整演示"""
    print("\n🚀 启动完整演示程序...")
    
    try:
        # 检查演示脚本是否存在
        if os.path.exists("数据加载与系统调用示例.py"):
            print("运行演示脚本...")
            subprocess.run([sys.executable, "数据加载与系统调用示例.py"])
        else:
            print("演示脚本不存在，运行简化版本...")
            run_simplified_demo()
            
    except Exception as e:
        print(f"❌ 演示程序运行失败: {e}")
        print("尝试运行简化版本...")
        run_simplified_demo()

def run_simplified_demo():
    """运行简化演示"""
    print("\n🔧 运行简化演示...")
    
    try:
        import pandas as pd
        import numpy as np
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report, accuracy_score
        
        # 加载数据
        print("📊 加载数据...")
        df = pd.read_csv('migration_dataset_with_features.csv')
        
        # 选择特征
        feature_columns = [
            'peak', 'rms', 'mean', 'std', 'kurtosis', 'skewness',
            'crest_factor', 'impulse_factor', 'shape_factor',
            'freq_peak', 'freq_center', 
            'energy_band_1', 'energy_band_2', 'energy_band_3'
        ]
        
        X = df[feature_columns].values
        y = df['fault_type_name'].values
        
        # 数据预处理
        print("🔄 数据预处理...")
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # 训练简单模型
        print("🤖 训练随机森林模型...")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # 预测和评估
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📈 模型性能:")
        print(f"准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
        
        print("\n✅ 简化演示完成！系统运行正常。")
        
    except Exception as e:
        print(f"❌ 简化演示失败: {e}")
        print("请检查依赖安装或数据文件是否正确。")

def main():
    """主函数"""
    print("=" * 60)
    print("🎯 轴承故障诊断系统 - 快速启动")
    print("=" * 60)
    
    # 检查Python版本
    if not check_python_version():
        return
    
    # 检查并安装依赖
    if not check_and_install_dependencies():
        print("\n❌ 依赖安装失败，请手动安装缺失的包")
        return
    
    # 检查数据文件
    if not check_data_files():
        print("\n❌ 缺少必要的数据文件，请确保文件在当前目录")
        return
    
    # 运行快速测试
    if not run_quick_test():
        print("\n❌ 快速测试失败")
        return
    
    print("\n" + "=" * 60)
    print("🎉 环境检查完成！所有依赖已就绪。")
    print("=" * 60)
    
    # 询问是否运行完整演示
    response = input("\n是否运行完整演示程序？(y/n, 默认y): ").strip().lower()
    
    if response in ['', 'y', 'yes']:
        run_demo()
    else:
        print("\n✅ 环境准备完成！您可以手动运行以下命令:")
        print("python3 数据加载与系统调用示例.py")
    
    print("\n📖 更多信息请查看:")
    print("- 初次使用指南.md")
    print("- 系统调用指南.md")

if __name__ == "__main__":
    main() 