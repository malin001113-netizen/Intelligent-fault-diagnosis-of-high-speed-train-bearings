"""
任务2：源域故障诊断模型构建
完整的轴承振动信号故障诊断系统实现

本模块实现了从原始振动信号预处理到深度学习模型训练的完整流程，
采用多域特征提取和深度神经网络相结合的方法实现高精度故障分类。
"""

import numpy as np
import pandas as pd
import scipy.signal as signal
import scipy.stats as stats
from scipy.fft import fft, fftfreq
import pywt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class SignalPreprocessor:
    """
    振动信号预处理类
    
    实现了异常值检测、噪声抑制、信号标准化等预处理功能，
    为后续的特征提取提供高质量的输入数据。
    """
    
    def __init__(self, outlier_method='iqr', filter_type='adaptive'):
        self.outlier_method = outlier_method
        self.filter_type = filter_type
        self.scaler = StandardScaler()
        
    def detect_outliers(self, signal_data: np.ndarray, threshold: float = 1.5) -> np.ndarray:
        """
        基于四分位距的异常值检测算法
        
        该方法通过计算信号的四分位数来确定异常值的判定边界，
        对于超出正常范围的数据点进行标记和处理。
        """
        q1 = np.percentile(signal_data, 25)
        q3 = np.percentile(signal_data, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        
        outlier_mask = (signal_data < lower_bound) | (signal_data > upper_bound)
        return outlier_mask
    
    def correct_outliers(self, signal_data: np.ndarray, outlier_mask: np.ndarray) -> np.ndarray:
        """
        局部线性插值异常值修正
        
        对检测到的异常值采用其邻近正常数据点进行线性插值修正，
        保持信号的连续性和局部特征。
        """
        corrected_signal = signal_data.copy()
        outlier_indices = np.where(outlier_mask)[0]
        
        for idx in outlier_indices:
            # 寻找前后最近的正常数据点
            left_idx = idx - 1
            right_idx = idx + 1
            
            while left_idx >= 0 and outlier_mask[left_idx]:
                left_idx -= 1
            while right_idx < len(signal_data) and outlier_mask[right_idx]:
                right_idx += 1
                
            if left_idx >= 0 and right_idx < len(signal_data):
                # 线性插值计算修正值
                weight = (idx - left_idx) / (right_idx - left_idx)
                corrected_signal[idx] = signal_data[left_idx] + weight * (signal_data[right_idx] - signal_data[left_idx])
            elif left_idx >= 0:
                corrected_signal[idx] = signal_data[left_idx]
            elif right_idx < len(signal_data):
                corrected_signal[idx] = signal_data[right_idx]
                
        return corrected_signal
    
    def adaptive_filter(self, signal_data: np.ndarray, fs: float = 1000.0) -> np.ndarray:
        """
        自适应噪声滤波算法
        
        根据信号的频谱特性动态调整滤波参数，在去除噪声的同时
        保持故障特征频率成分的完整性。
        """
        # 计算功率谱密度
        freqs, psd = signal.welch(signal_data, fs=fs, nperseg=min(256, len(signal_data)//4))
        
        # 估计信噪比并确定滤波频带
        psd_smooth = signal.savgol_filter(psd, window_length=min(21, len(psd)//2*2-1), polyorder=3)
        noise_floor = np.percentile(psd_smooth, 20)
        signal_threshold = noise_floor * 3
        
        # 确定通带和阻带频率
        signal_freqs = freqs[psd_smooth > signal_threshold]
        if len(signal_freqs) > 0:
            low_freq = max(signal_freqs.min() * 0.8, freqs[1])
            high_freq = min(signal_freqs.max() * 1.2, fs/2 * 0.95)
        else:
            low_freq = fs * 0.01
            high_freq = fs * 0.4
            
        # 设计Butterworth带通滤波器
        nyquist = fs / 2
        low_norm = low_freq / nyquist
        high_norm = high_freq / nyquist
        
        if low_norm < high_norm and low_norm > 0 and high_norm < 1:
            b, a = signal.butter(4, [low_norm, high_norm], btype='band')
            filtered_signal = signal.filtfilt(b, a, signal_data)
        else:
            filtered_signal = signal_data
            
        return filtered_signal
    
    def preprocess(self, signal_data: np.ndarray, fs: float = 1000.0) -> np.ndarray:
        """
        完整的信号预处理流程
        
        依次执行异常值检测修正、自适应滤波和信号标准化，
        输出适合特征提取的高质量信号。
        """
        # 异常值处理
        outlier_mask = self.detect_outliers(signal_data)
        signal_corrected = self.correct_outliers(signal_data, outlier_mask)
        
        # 自适应滤波
        signal_filtered = self.adaptive_filter(signal_corrected, fs)
        
        # 信号标准化
        signal_normalized = self.scaler.fit_transform(signal_filtered.reshape(-1, 1)).flatten()
        
        return signal_normalized

class FeatureExtractor:
    """
    多域特征提取类
    
    实现时域、频域和时频域特征的综合提取，为故障诊断提供
    丰富的特征表示。
    """
    
    def __init__(self, fs: float = 1000.0, wavelet: str = 'db4', levels: int = 6):
        self.fs = fs
        self.wavelet = wavelet
        self.levels = levels
        
    def extract_time_features(self, signal_data: np.ndarray) -> Dict[str, float]:
        """
        时域统计特征提取
        
        采用在线更新算法高效计算信号的统计矩特征，
        包括均值、标准差、偏度、峰度等关键指标。
        """
        features = {}
        
        # 基础统计特征
        features['mean'] = np.mean(signal_data)
        features['std'] = np.std(signal_data, ddof=1)
        features['var'] = np.var(signal_data, ddof=1)
        features['rms'] = np.sqrt(np.mean(signal_data**2))
        
        # 高阶统计特征
        features['skewness'] = stats.skew(signal_data)
        features['kurtosis'] = stats.kurtosis(signal_data)
        
        # 形状特征
        features['peak_factor'] = np.max(np.abs(signal_data)) / features['rms']
        features['impulse_factor'] = np.max(np.abs(signal_data)) / np.mean(np.abs(signal_data))
        features['clearance_factor'] = np.max(np.abs(signal_data)) / (np.mean(np.sqrt(np.abs(signal_data))))**2
        
        # 能量特征
        features['energy'] = np.sum(signal_data**2)
        features['power'] = features['energy'] / len(signal_data)
        
        return features
    
    def extract_frequency_features(self, signal_data: np.ndarray) -> Dict[str, float]:
        """
        频域特征提取算法
        
        通过FFT变换和功率谱分析提取频域特征，采用Kaiser窗
        减少频谱泄漏，提高频率分辨率。
        """
        features = {}
        
        # 应用Kaiser窗
        window = signal.windows.kaiser(len(signal_data), beta=8.6)
        windowed_signal = signal_data * window
        
        # FFT变换
        fft_vals = fft(windowed_signal)
        freqs = fftfreq(len(signal_data), 1/self.fs)
        
        # 计算单边功率谱
        n = len(signal_data)
        psd = np.abs(fft_vals[:n//2])**2 / (self.fs * n)
        freqs_positive = freqs[:n//2]
        
        # 频域统计特征
        total_power = np.sum(psd)
        if total_power > 0:
            features['centroid_freq'] = np.sum(freqs_positive * psd) / total_power
            features['rms_freq'] = np.sqrt(np.sum(freqs_positive**2 * psd) / total_power)
            features['bandwidth'] = np.sqrt(np.sum((freqs_positive - features['centroid_freq'])**2 * psd) / total_power)
        else:
            features['centroid_freq'] = 0
            features['rms_freq'] = 0
            features['bandwidth'] = 0
            
        # 频谱峰值特征
        peak_indices = signal.find_peaks(psd, height=np.max(psd)*0.1)[0]
        if len(peak_indices) > 0:
            features['dominant_freq'] = freqs_positive[peak_indices[np.argmax(psd[peak_indices])]]
            features['num_peaks'] = len(peak_indices)
        else:
            features['dominant_freq'] = 0
            features['num_peaks'] = 0
            
        # 频谱形状特征
        features['spectral_rolloff'] = self._calculate_spectral_rolloff(freqs_positive, psd, 0.85)
        features['spectral_flux'] = np.sum(np.diff(psd)**2)
        
        return features
    
    def _calculate_spectral_rolloff(self, freqs: np.ndarray, psd: np.ndarray, rolloff_threshold: float) -> float:
        """计算频谱滚降点"""
        cumulative_power = np.cumsum(psd)
        total_power = cumulative_power[-1]
        rolloff_power = rolloff_threshold * total_power
        
        rolloff_idx = np.where(cumulative_power >= rolloff_power)[0]
        if len(rolloff_idx) > 0:
            return freqs[rolloff_idx[0]]
        else:
            return freqs[-1]
    
    def extract_wavelet_features(self, signal_data: np.ndarray) -> Dict[str, float]:
        """
        小波变换特征提取
        
        采用Mallat快速算法实现多尺度分解，通过软阈值去噪
        和能量归一化提取各频带的能量分布特征。
        """
        features = {}
        
        # 多层小波分解
        coeffs = pywt.wavedec(signal_data, self.wavelet, level=self.levels)
        
        # 计算各层能量特征
        energies = []
        for i, coeff in enumerate(coeffs):
            # 软阈值去噪
            threshold = np.std(coeff) * np.sqrt(2 * np.log(len(coeff)))
            denoised_coeff = pywt.threshold(coeff, threshold, mode='soft')
            
            # 计算能量
            energy = np.sum(denoised_coeff**2)
            energies.append(energy)
            
            features[f'wavelet_energy_level_{i}'] = energy
            features[f'wavelet_entropy_level_{i}'] = self._calculate_wavelet_entropy(denoised_coeff)
        
        # 相对能量特征
        total_energy = sum(energies)
        if total_energy > 0:
            for i, energy in enumerate(energies):
                features[f'relative_energy_level_{i}'] = energy / total_energy
        else:
            for i in range(len(energies)):
                features[f'relative_energy_level_{i}'] = 0
                
        # 能量分布特征
        features['energy_concentration'] = max(energies) / total_energy if total_energy > 0 else 0
        features['energy_variance'] = np.var(energies)
        
        return features
    
    def _calculate_wavelet_entropy(self, coeffs: np.ndarray) -> float:
        """计算小波熵"""
        energy = coeffs**2
        total_energy = np.sum(energy)
        
        if total_energy == 0:
            return 0
            
        prob = energy / total_energy
        prob = prob[prob > 0]  # 避免log(0)
        
        return -np.sum(prob * np.log2(prob))
    
    def extract_features(self, signal_data: np.ndarray) -> np.ndarray:
        """
        综合特征提取主函数
        
        整合时域、频域和时频域特征，构建完整的特征向量
        用于后续的机器学习模型训练。
        """
        all_features = {}
        
        # 提取各域特征
        time_features = self.extract_time_features(signal_data)
        freq_features = self.extract_frequency_features(signal_data)
        wavelet_features = self.extract_wavelet_features(signal_data)
        
        # 合并特征字典
        all_features.update(time_features)
        all_features.update(freq_features)
        all_features.update(wavelet_features)
        
        # 转换为特征向量
        feature_vector = np.array(list(all_features.values()))
        
        return feature_vector

class DeepFaultDiagnosisNet(nn.Module):
    """
    深度故障诊断网络
    
    设计了多层全连接网络结构，采用ReLU激活函数和Dropout正则化，
    实现从特征向量到故障类别的端到端映射。
    """
    
    def __init__(self, input_dim: int, num_classes: int, hidden_dims: List[int] = [512, 256, 128]):
        super(DeepFaultDiagnosisNet, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        
        # 构建网络层
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
            
        # 输出层
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Xavier权重初始化
        
        根据每层的输入输出维度确定权重的初始分布范围，
        有效避免梯度消失和梯度爆炸问题。
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.network(x)

class FaultDiagnosisTrainer:
    """
    故障诊断模型训练器
    
    实现了完整的模型训练流程，包括数据加载、模型优化、
    性能评估和结果可视化等功能。
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                   X_val: np.ndarray, y_val: np.ndarray,
                   epochs: int = 100, batch_size: int = 32, 
                   learning_rate: float = 0.001, patience: int = 15) -> Dict:
        """
        模型训练主函数
        
        采用Adam优化器和余弦退火学习率调度策略，结合早停机制
        实现高效稳定的模型训练过程。
        """
        # 数据转换
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.LongTensor(y_val).to(self.device)
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 优化器和损失函数
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, 
                              betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()
        
        # 学习率调度器 - 余弦退火
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        
        # 早停机制
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        print(f"开始训练模型，设备: {self.device}")
        print(f"训练样本数: {len(X_train)}, 验证样本数: {len(X_val)}")
        
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # 验证阶段
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor).item()
                _, val_predicted = torch.max(val_outputs.data, 1)
                val_total = y_val_tensor.size(0)
                val_correct = (val_predicted == y_val_tensor).sum().item()
            
            # 计算平均损失和准确率
            avg_train_loss = train_loss / len(train_loader)
            train_accuracy = 100 * train_correct / train_total
            val_accuracy = 100 * val_correct / val_total
            
            # 记录历史
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_accuracy)
            self.history['val_acc'].append(val_accuracy)
            
            # 更新学习率
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # 早停检查
            if val_loss < best_val_loss - 0.001:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # 打印训练进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f'Epoch [{epoch+1}/{epochs}] - '
                      f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}% - '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}% - '
                      f'LR: {current_lr:.6f}')
            
            # 早停判断
            if patience_counter >= patience:
                print(f'早停触发，在第 {epoch+1} 轮停止训练')
                break
        
        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f'已恢复最佳模型，验证损失: {best_val_loss:.4f}')
        
        return self.history
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray, 
                      class_names: Optional[List[str]] = None) -> Dict:
        """
        模型性能评估
        
        计算各类性能指标并生成详细的分类报告，
        为模型性能分析提供全面的评估结果。
        """
        self.model.eval()
        
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_test_tensor)
            _, predicted = torch.max(outputs, 1)
            
            # 转换为numpy数组
            y_pred = predicted.cpu().numpy()
            y_true = y_test_tensor.cpu().numpy()
            
            # 计算性能指标
            accuracy = accuracy_score(y_true, y_pred)
            conf_matrix = confusion_matrix(y_true, y_pred)
            
            # 分类报告
            if class_names is None:
                class_names = [f'Class_{i}' for i in range(len(np.unique(y_true)))]
            
            class_report = classification_report(y_true, y_pred, 
                                               target_names=class_names, 
                                               output_dict=True)
            
            results = {
                'accuracy': accuracy,
                'confusion_matrix': conf_matrix,
                'classification_report': class_report,
                'predictions': y_pred,
                'true_labels': y_true
            }
            
            print(f'测试准确率: {accuracy:.4f}')
            print('\n分类报告:')
            print(classification_report(y_true, y_pred, target_names=class_names))
            
            return results
    
    def plot_training_history(self):
        """训练历史可视化"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        ax1.plot(self.history['train_loss'], label='Training Loss', linewidth=2)
        ax1.plot(self.history['val_loss'], label='Validation Loss', linewidth=2)
        ax1.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(self.history['train_acc'], label='Training Accuracy', linewidth=2)
        ax2.plot(self.history['val_acc'], label='Validation Accuracy', linewidth=2)
        ax2.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, conf_matrix: np.ndarray, class_names: List[str]):
        """混淆矩阵可视化"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.show()

class SourceDomainFaultDiagnosis:
    """
    源域故障诊断主系统
    
    整合信号预处理、特征提取和深度学习模型训练的完整流程，
    实现端到端的轴承故障诊断系统。
    """
    
    def __init__(self, fs: float = 1000.0, random_state: int = 42):
        self.fs = fs
        self.random_state = random_state
        
        # 初始化各组件
        self.preprocessor = SignalPreprocessor()
        self.feature_extractor = FeatureExtractor(fs=fs)
        self.model = None
        self.trainer = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # 设置随机种子
        np.random.seed(random_state)
        torch.manual_seed(random_state)
        
    def prepare_data(self, signals: List[np.ndarray], labels: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        数据准备和特征提取
        
        对输入的振动信号进行预处理和特征提取，构建训练所需的
        特征矩阵和标签向量。
        """
        print("开始数据预处理和特征提取...")
        
        features_list = []
        processed_labels = []
        
        for i, (signal_data, label) in enumerate(zip(signals, labels)):
            if i % 100 == 0:
                print(f"处理进度: {i+1}/{len(signals)}")
            
            # 信号预处理
            processed_signal = self.preprocessor.preprocess(signal_data, self.fs)
            
            # 特征提取
            features = self.feature_extractor.extract_features(processed_signal)
            
            features_list.append(features)
            processed_labels.append(label)
        
        # 转换为numpy数组
        X = np.array(features_list)
        y = self.label_encoder.fit_transform(processed_labels)
        
        # 特征标准化
        X = self.scaler.fit_transform(X)
        
        print(f"特征提取完成，特征维度: {X.shape[1]}, 样本数量: {X.shape[0]}")
        print(f"故障类别: {list(self.label_encoder.classes_)}")
        
        return X, y
    
    def train_diagnosis_model(self, X: np.ndarray, y: np.ndarray, 
                            test_size: float = 0.2, val_size: float = 0.2,
                            **training_params) -> Dict:
        """
        训练故障诊断模型
        
        采用分层抽样划分数据集，训练深度神经网络模型，
        并进行全面的性能评估。
        """
        # 数据集划分
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=self.random_state
        )
        
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, stratify=y_temp, 
            random_state=self.random_state
        )
        
        print(f"数据集划分完成:")
        print(f"训练集: {X_train.shape[0]} 样本")
        print(f"验证集: {X_val.shape[0]} 样本")
        print(f"测试集: {X_test.shape[0]} 样本")
        
        # 创建模型
        input_dim = X.shape[1]
        num_classes = len(np.unique(y))
        
        self.model = DeepFaultDiagnosisNet(input_dim, num_classes)
        self.trainer = FaultDiagnosisTrainer(self.model)
        
        # 训练模型
        history = self.trainer.train_model(X_train, y_train, X_val, y_val, **training_params)
        
        # 评估模型
        results = self.trainer.evaluate_model(X_test, y_test, 
                                            class_names=list(self.label_encoder.classes_))
        
        # 可视化结果
        self.trainer.plot_training_history()
        self.trainer.plot_confusion_matrix(results['confusion_matrix'], 
                                         list(self.label_encoder.classes_))
        
        return {
            'history': history,
            'test_results': results,
            'data_split': {
                'X_train': X_train, 'y_train': y_train,
                'X_val': X_val, 'y_val': y_val,
                'X_test': X_test, 'y_test': y_test
            }
        }
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv_folds: int = 5) -> Dict:
        """
        交叉验证评估
        
        采用分层K折交叉验证方法评估模型的稳定性和泛化能力，
        提供更加可靠的性能评估结果。
        """
        print(f"开始 {cv_folds} 折交叉验证...")
        
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        cv_scores = []
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\n第 {fold+1} 折训练:")
            
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # 创建新模型
            input_dim = X.shape[1]
            num_classes = len(np.unique(y))
            model = DeepFaultDiagnosisNet(input_dim, num_classes)
            trainer = FaultDiagnosisTrainer(model)
            
            # 训练模型
            history = trainer.train_model(X_train_fold, y_train_fold, 
                                        X_val_fold, y_val_fold,
                                        epochs=50, patience=10, verbose=False)
            
            # 评估模型
            results = trainer.evaluate_model(X_val_fold, y_val_fold)
            cv_scores.append(results['accuracy'])
            fold_results.append(results)
            
            print(f"第 {fold+1} 折准确率: {results['accuracy']:.4f}")
        
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores)
        
        print(f"\n交叉验证结果:")
        print(f"平均准确率: {cv_mean:.4f} ± {cv_std:.4f}")
        
        return {
            'cv_scores': cv_scores,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'fold_results': fold_results
        }

def generate_synthetic_bearing_data(num_samples_per_class: int = 200, 
                                  signal_length: int = 1024,
                                  fs: float = 1000.0,
                                  random_state: int = 42) -> Tuple[List[np.ndarray], List[str]]:
    """
    生成合成轴承振动数据
    
    为演示目的生成包含不同故障类型的合成振动信号，
    模拟真实轴承故障的时频特征。
    """
    np.random.seed(random_state)
    
    signals = []
    labels = []
    
    fault_types = ['Normal', 'Inner_Race', 'Outer_Race', 'Ball', 'Cage']
    
    t = np.linspace(0, signal_length/fs, signal_length)
    
    for fault_type in fault_types:
        for i in range(num_samples_per_class):
            # 基础信号
            base_signal = 0.1 * np.random.normal(0, 1, signal_length)
            
            if fault_type == 'Normal':
                # 正常状态：主要是随机噪声
                signal_data = base_signal + 0.05 * np.sin(2 * np.pi * 50 * t)
                
            elif fault_type == 'Inner_Race':
                # 内圈故障：高频冲击
                impulse_freq = 120  # Hz
                impulse_times = np.arange(0, signal_length/fs, 1/impulse_freq)
                for imp_time in impulse_times:
                    if imp_time < signal_length/fs:
                        idx = int(imp_time * fs)
                        if idx < signal_length:
                            base_signal[idx:min(idx+10, signal_length)] += 2 * np.exp(-5 * np.arange(min(10, signal_length-idx)))
                
                signal_data = base_signal + 0.1 * np.sin(2 * np.pi * 1000 * t)
                
            elif fault_type == 'Outer_Race':
                # 外圈故障：中频周期性冲击
                impulse_freq = 80  # Hz
                impulse_times = np.arange(0, signal_length/fs, 1/impulse_freq)
                for imp_time in impulse_times:
                    if imp_time < signal_length/fs:
                        idx = int(imp_time * fs)
                        if idx < signal_length:
                            base_signal[idx:min(idx+15, signal_length)] += 1.5 * np.exp(-3 * np.arange(min(15, signal_length-idx)))
                
                signal_data = base_signal + 0.15 * np.sin(2 * np.pi * 600 * t)
                
            elif fault_type == 'Ball':
                # 滚动体故障：双倍频冲击
                impulse_freq = 160  # Hz
                impulse_times = np.arange(0, signal_length/fs, 1/impulse_freq)
                for imp_time in impulse_times:
                    if imp_time < signal_length/fs:
                        idx = int(imp_time * fs)
                        if idx < signal_length:
                            base_signal[idx:min(idx+8, signal_length)] += 1.2 * np.exp(-7 * np.arange(min(8, signal_length-idx)))
                
                signal_data = base_signal + 0.08 * np.sin(2 * np.pi * 800 * t)
                
            elif fault_type == 'Cage':
                # 保持架故障：低频调制
                modulation_freq = 10  # Hz
                carrier_freq = 200  # Hz
                signal_data = base_signal + 0.2 * (1 + 0.5 * np.sin(2 * np.pi * modulation_freq * t)) * np.sin(2 * np.pi * carrier_freq * t)
            
            # 添加随机噪声
            noise_level = 0.1 * np.random.uniform(0.5, 1.5)
            signal_data += noise_level * np.random.normal(0, 1, signal_length)
            
            signals.append(signal_data)
            labels.append(fault_type)
    
    return signals, labels

def main():
    """
    主函数演示完整的源域故障诊断流程
    
    从数据生成到模型训练评估的完整演示，展示系统的
    各个组件如何协同工作实现高精度故障诊断。
    """
    print("=" * 60)
    print("源域轴承故障诊断系统演示")
    print("=" * 60)
    
    # 生成演示数据
    print("\n1. 生成合成轴承振动数据...")
    signals, labels = generate_synthetic_bearing_data(
        num_samples_per_class=300,
        signal_length=1024,
        fs=1000.0,
        random_state=42
    )
    
    print(f"生成数据完成: {len(signals)} 个样本")
    print(f"故障类型: {set(labels)}")
    
    # 创建诊断系统
    print("\n2. 初始化故障诊断系统...")
    diagnosis_system = SourceDomainFaultDiagnosis(fs=1000.0, random_state=42)
    
    # 数据准备和特征提取
    print("\n3. 数据预处理和特征提取...")
    X, y = diagnosis_system.prepare_data(signals, labels)
    
    # 训练模型
    print("\n4. 训练深度学习诊断模型...")
    training_results = diagnosis_system.train_diagnosis_model(
        X, y,
        test_size=0.2,
        val_size=0.2,
        epochs=100,
        batch_size=32,
        learning_rate=0.001,
        patience=15
    )
    
    # 交叉验证
    print("\n5. 交叉验证评估...")
    cv_results = diagnosis_system.cross_validate(X, y, cv_folds=5)
    
    print("\n=" * 60)
    print("源域故障诊断系统训练完成")
    print("=" * 60)
    
    return diagnosis_system, training_results, cv_results

if __name__ == "__main__":
    # 运行主程序
    system, results, cv_results = main() 