# ====================== A任务：5G用户预测 - 数据预处理与EDA ======================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

# 1. 读取数据
df = pd.read_csv('train.csv')

print(df['target'].value_counts(normalize=True))

# 2. 查看数据基本信息
print("===== 数据形状 =====")
print(df.shape)

print("\n===== 前5行 =====")
print(df.head())

print("\n===== 数据类型 =====")
print(df.info())

print("\n===== 统计信息 =====")
print(df.describe())

# 3. 缺失值检查
missing = df.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
print("\n===== 缺失值 =====")
print(missing)

# 缺失值处理
for col in df.columns:
    if df[col].isnull().mean() > 0.5:
        df.drop(col, axis=1, inplace=True)

num_cols = [c for c in df.columns if c.startswith('num_')]
cat_cols = [c for c in df.columns if c.startswith('cat_')]

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# 4. 目标变量分布
print("\n===== target分布 =====")
print(df['target'].value_counts())
print(df['target'].value_counts(normalize=True))

plt.figure(figsize=(5,3))
sns.countplot(x='target', data=df)
plt.title('5G用户分布 0=否 1=是')
plt.savefig('target.png', dpi=150)
plt.show()

# 5. 特征分析
print(f"\n离散特征：{len(cat_cols)} 个")
print(f"数值特征：{len(num_cols)} 个")

# 数值特征分布
df[num_cols[:10]].hist(figsize=(12,8), bins=20)
plt.savefig('num_dist.png', dpi=150)
plt.show()

# 6. 相关性
corr = df[num_cols].corrwith(df['target']).sort_values(ascending=False)
print("\n===== 与target相关性 Top10 =====")
print(corr.head(10))

plt.figure(figsize=(12,10))
sns.heatmap(df[num_cols[:20]].corr(), cmap='coolwarm')
plt.title('特征相关性')
plt.savefig('corr.png', dpi=150)
plt.show()

# 7. 保存结果（给B同学用）
df.to_csv('train_cleaned.csv', index=False)

col_info = {
    'cat_cols': cat_cols,
    'num_cols': num_cols,
    'high_cardinality': [c for c in cat_cols if df[c].nunique() > 50]
}

with open('col_info.json', 'w') as f:
    json.dump(col_info, f, indent=4)
