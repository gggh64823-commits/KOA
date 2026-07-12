import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, accuracy_score, classification_report, recall_score, f1_score, mean_squared_error, confusion_matrix
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# 设置 matplotlib 风格为类似 R 语言的 ggplot 风格
plt.style.use('ggplot')

# 定义基础Transformer模型（移除了类别特定注意力机制）
class BasicTransformerModel(nn.Module):
    def __init__(self, input_dim, d_model, nhead, dim_feedforward, num_layers, output_dim):
        super(BasicTransformerModel, self).__init__()
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                batch_first=True  # 设置 batch_first=True
            ),
            num_layers=num_layers
        )
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x):
        x = self.input_embedding(x)  # 输入嵌入 (batch_size, seq_length=1, feature_dim)
        x = self.transformer_encoder(x)  # Transformer编码器
        x = x[:, -1, :]  # 取最后一个时间步的输出
        x = self.fc(x)  # 输出层
        return x


# 数据预处理
file_path = r'/XYFS01/HDD_POOL/cqaa_shqdiao/cqaa_shqdiao_2/膝盖/数据/KNEE_data1001.xlsx'
try:
    data = pd.read_excel(file_path)
    data.columns = data.columns.astype(str)
    # 检查并处理缺失值，使用固定值 0 进行插补
    if data.isnull().sum().sum() > 0:  # 检查是否存在缺失值
        print("数据中存在缺失值，使用固定值 0 进行插补...")
        data.fillna(0, inplace=True)  # 使用 0 填充缺失值
        print("缺失值处理完成。")
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]
    
    # 显示原始类别分布
    print("原始数据集的类别分布:", Counter(y))
    
    # 将类别标签转换为0和1（因为原类别是2和3）
    class_mapping = {2: 0, 3: 1}
    y = y.map(class_mapping)
    
    # 显示转换后的类别分布
    print("转换后的类别分布:", Counter(y))
    
except FileNotFoundError:
    print(f"文件 {file_path} 未找到，请检查文件路径。")
    exit(1)

# 显示数据集的形状
print("数据集的形状 (样本数, 特征数):", X.shape)

# 定义五折交叉验证
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 定义设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 使用所有特征进行最终模型训练和评估
X_selected = X  # 使用全部特征

# 初始化评估指标存储列表
auc_scores = []
accuracy_scores = []
recall_scores = []
f1_scores = []
rmse_scores = []
specificity_scores = []
confusion_matrices = []
classification_reports = []

# 以下部分为模型训练和评估
for i, (train_index, test_index) in enumerate(cv.split(X_selected, y)):
    # 数据划分
    X_train, X_test = X_selected.iloc[train_index], X_selected.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    # 检查训练集中是否包含两个类别的样本
    train_classes = set(y_train)
    if len(train_classes) < 2:
        print(f"警告: 第 {i+1} 折训练集只包含 {train_classes} 类，无法进行有效训练，跳过此折")
        continue

    # 数据标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 转换为Tensor
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1).to(device)  # (batch_size, seq_length=1, feature_dim)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32).unsqueeze(1).to(device)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1).to(device)  # (batch_size, seq_length=1, feature_dim)

    # DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)  # 禁用多进程

    # 动态计算正样本权重，添加防止除以零的处理
    pos_count = sum(y_train == 1)  # 正样本是1（原类别3）
    neg_count = sum(y_train == 0)  # 负样本是0（原类别2）
    
    # 避免除以零，如果正样本数量为0，设置默认权重
    if pos_count == 0:
        pos_weight = torch.tensor([1.0], dtype=torch.float32).to(device)
        print("警告: 训练集中正样本数量为0，使用默认权重1.0")
    else:
        pos_weight = torch.tensor([2 * neg_count / pos_count], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 初始化基础Transformer模型（无类别注意力）
    model = BasicTransformerModel(input_dim=X_selected.shape[1], d_model=128, nhead=8, dim_feedforward=128, num_layers=1, output_dim=1)
    model.to(device)

    # 损失函数和优化器
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    print(f"开始第 {i + 1} 折的训练...")
    for epoch in range(25):  # 训练轮次
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)  # 不再传入labels参数
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)

        model.eval()
        with torch.no_grad():
            y_logits = model(X_test_tensor).cpu().numpy().flatten()
            y_prob = torch.sigmoid(torch.tensor(y_logits)).numpy()
            # 将y_pred转换为pandas Series，以便使用map方法
            y_pred = pd.Series((y_prob > 0.5).astype(int), index=y_test.index)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            epoch_auc = auc(fpr, tpr)
            epoch_accuracy = accuracy_score(y_test, y_pred)

        print(f"Fold {i + 1}, Epoch {epoch + 1}/25, Loss: {avg_loss:.4f}, AUC: {epoch_auc:.4f}, Accuracy: {epoch_accuracy:.4f}")

    # 每折的评估指标
    model.eval()
    with torch.no_grad():
        y_logits = model(X_test_tensor).cpu().numpy().flatten()
        y_prob = torch.sigmoid(torch.tensor(y_logits)).numpy()
        # 将y_pred转换为pandas Series，以便使用map方法
        y_pred = pd.Series((y_prob > 0.5).astype(int), index=y_test.index)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

    roc_auc = auc(fpr, tpr)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    # 转换回原始类别标签以生成报告
    report = classification_report(
        y_test.map({0: 2, 1: 3}), 
        y_pred.map({0: 2, 1: 3}), 
        target_names=["类别2", "类别3"], 
        output_dict=True
    )

    auc_scores.append(roc_auc)
    accuracy_scores.append(accuracy)
    recall_scores.append(recall)
    f1_scores.append(f1)
    rmse_scores.append(rmse)
    specificity_scores.append(specificity)
    confusion_matrices.append(cm)
    classification_reports.append(report)

    print(f"\nFold {i + 1} 的混淆矩阵:")
    print(cm)
    print(f"Fold {i + 1} 的分类报告:")
    print(classification_report(
        y_test.map({0: 2, 1: 3}), 
        y_pred.map({0: 2, 1: 3}), 
        target_names=["类别2", "类别3"]
    ))

# 计算平均指标和标准差
if auc_scores:  # 检查是否有有效的评估结果
    mean_auc = np.mean(auc_scores)
    std_auc = np.std(auc_scores)
    
    mean_accuracy = np.mean(accuracy_scores)
    std_accuracy = np.std(accuracy_scores)
    
    mean_recall = np.mean(recall_scores)
    std_recall = np.std(recall_scores)
    
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)
    
    mean_rmse = np.mean(rmse_scores)
    std_rmse = np.std(rmse_scores)
    
    mean_specificity = np.mean(specificity_scores)
    std_specificity = np.std(specificity_scores)

    print("\n------------------- 5折交叉验证的平均指标和标准差 -------------------")
    print(f"AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"Accuracy: {mean_accuracy:.4f} ± {std_accuracy:.4f}")
    print(f"Recall: {mean_recall:.4f} ± {std_recall:.4f}")
    print(f"F1 Score: {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"RMSE: {mean_rmse:.4f} ± {std_rmse:.4f}")
    print(f"Specificity: {mean_specificity:.4f} ± {std_specificity:.4f}")

    # 打印平均混淆矩阵和标准差
    mean_cm = np.mean(confusion_matrices, axis=0)
    std_cm = np.std(confusion_matrices, axis=0)
    print("\nMean Confusion Matrix:")
    print(mean_cm)
    print("\nStandard Deviation of Confusion Matrix:")
    print(std_cm)

    # 打印平均分类报告和标准差
    avg_report = {}
    std_report = {}
    for report in classification_reports:
        # 只处理包含指标的键，跳过总体指标如'accuracy'
        for key, metrics in report.items():
            # 检查是否是包含指标的字典
            if isinstance(metrics, dict):
                if key not in avg_report:
                    avg_report[key] = {k: 0.0 for k in metrics.keys()}
                    std_report[key] = {k: [] for k in metrics.keys()}
                for metric, value in metrics.items():
                    avg_report[key][metric] += value
                    std_report[key][metric].append(value)

    num_folds = len(classification_reports)
    # 计算平均值
    for key, metrics in avg_report.items():
        for metric in metrics:
            avg_report[key][metric] /= num_folds
    
    # 计算标准差
    for key, metrics in std_report.items():
        for metric in metrics:
            std_report[key][metric] = np.std(metrics[metric])

    avg_report_df = pd.DataFrame(avg_report).T
    std_report_df = pd.DataFrame(std_report).T
    print("\nAverage Classification Report:")
    print(avg_report_df)
    print("\nStandard Deviation of Classification Report:")
    print(std_report_df)
else:
    print("没有有效的评估结果，可能是因为所有折的训练集都只包含单一类别。")

