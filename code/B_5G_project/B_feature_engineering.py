"""
B: 特征工程（删除id列版本）
- 对离散特征进行 LabelEncoder
- 对数值特征进行标准化
- 随机森林特征重要性筛选（累积95%）
- 划分训练集/测试集（stratify保持不平衡比例）
- 产出给 C/D/E 同学的文件
"""

import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt

# ==================== 1. 加载数据 ====================
print("正在读取 train_cleaned.csv ...")
df = pd.read_csv('train_cleaned.csv')

# 删除 id 列
if 'id' in df.columns:
    df = df.drop('id', axis=1)
    print("✓ 已删除 id 列")

with open('col_info.json', 'r') as f:
    col_info = json.load(f)

# 注意：col_info 中的列名可能包含 id，需要过滤掉
cat_cols = [col for col in col_info['cat_cols'] if col in df.columns]
num_cols = [col for col in col_info['num_cols'] if col in df.columns]

print(f"离散特征: {len(cat_cols)}个")
print(f"数值特征: {len(num_cols)}个")

# ==================== 2. 分离特征和标签 ====================
X = df.drop('target', axis=1)
y = df['target']
print(f"特征形状: {X.shape}")
print(f"标签形状: {y.shape}")
print(f"正样本比例: {y.mean():.3f}")

# ==================== 3. 离散特征编码 ====================
label_encoders = {}
X_encoded = X.copy()

for col in cat_cols:
    le = LabelEncoder()
    X_encoded[col] = X_encoded[col].astype(str)
    X_encoded[col] = le.fit_transform(X_encoded[col])
    label_encoders[col] = le

joblib.dump(label_encoders, 'label_encoders.pkl')
print("✓ 离散特征编码完成")

# ==================== 4. 数值特征标准化 ====================
scaler = StandardScaler()
X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])
joblib.dump(scaler, 'scaler.pkl')
print("✓ 数值特征标准化完成")

# ==================== 5. 特征选择（随机森林重要性） ====================
print("正在计算特征重要性...")
rf_quick = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_quick.fit(X_encoded, y)

importance = pd.DataFrame({
    'feature': X_encoded.columns,
    'importance': rf_quick.feature_importances_
}).sort_values('importance', ascending=False)

print("\n特征重要性 Top 15:")
print(importance.head(15))

# 可视化
plt.figure(figsize=(10, 8))
top_features = importance.head(20)
plt.barh(top_features['feature'], top_features['importance'])
plt.xlabel('Importance')
plt.title('Top 20 Feature Importance (id removed)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()

# 选择累积重要性达95%的特征
importance['cumsum'] = importance['importance'].cumsum()
n_features = (importance['cumsum'] <= 0.95).sum() + 1
important_features = importance.head(n_features)['feature'].tolist()
print(f"\n选中 {len(important_features)} 个特征，累积重要性达95%")
X_selected = X_encoded[important_features]

# ==================== 6. 划分训练集和测试集 ====================
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"训练集大小: {X_train.shape}")
print(f"测试集大小: {X_test.shape}")
print(f"训练集正样本比例: {y_train.mean():.3f}")
print(f"测试集正样本比例: {y_test.mean():.3f}")

# ==================== 7. 保存结果 ====================
joblib.dump((X_train, X_test, y_train, y_test), 'train_test_split.pkl')
joblib.dump(important_features, 'important_features.pkl')

print("\n✓ 所有结果已保存:")
print("  - label_encoders.pkl")
print("  - scaler.pkl")
print("  - train_test_split.pkl")
print("  - important_features.pkl")
print("  - feature_importance.png")