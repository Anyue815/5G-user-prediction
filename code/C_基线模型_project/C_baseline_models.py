"""
C: 逻辑回归 + 随机森林（基线模型）
- 读取 B 同学产出的 train_test_split.pkl
- 训练逻辑回归和随机森林模型
- 评估模型性能（AUC, F1, Precision, Recall）
- 产出 rf_predictions.json 和 baseline_results.json
"""

import pandas as pd
import numpy as np
import json
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)

# ==================== 1. 加载数据 ====================
print("正在读取 train_test_split.pkl ...")
X_train, X_test, y_train, y_test = joblib.load('train_test_split.pkl')

print(f"训练集特征形状: {X_train.shape}")
print(f"测试集特征形状: {X_test.shape}")
print(f"训练集标签形状: {y_train.shape}")
print(f"测试集标签形状: {y_test.shape}")
print(f"训练集正样本比例: {y_train.mean():.3f}")
print(f"测试集正样本比例: {y_test.mean():.3f}")

# ==================== 2. 训练逻辑回归模型 ====================
print("\n" + "="*50)
print("训练逻辑回归模型...")
print("="*50)

lr = LogisticRegression(
    penalty='l2',
    C=1.0,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    max_iter=1000
)
lr.fit(X_train, y_train)

# 预测
lr_pred = lr.predict(X_test)
lr_pred_proba = lr.predict_proba(X_test)[:, 1]

# 评估
lr_metrics = {
    'model': 'Logistic Regression',
    'accuracy': accuracy_score(y_test, lr_pred),
    'precision': precision_score(y_test, lr_pred),
    'recall': recall_score(y_test, lr_pred),
    'f1': f1_score(y_test, lr_pred),
    'auc': roc_auc_score(y_test, lr_pred_proba),
    'confusion_matrix': confusion_matrix(y_test, lr_pred).tolist()
}

print("\n逻辑回归评估结果:")
print(f"准确率: {lr_metrics['accuracy']:.4f}")
print(f"精确率: {lr_metrics['precision']:.4f}")
print(f"召回率: {lr_metrics['recall']:.4f}")
print(f"F1分数: {lr_metrics['f1']:.4f}")
print(f"AUC: {lr_metrics['auc']:.4f}")
print(f"混淆矩阵:\n{np.array(lr_metrics['confusion_matrix'])}")

# ==================== 3. 训练随机森林模型 ====================
print("\n" + "="*50)
print("训练随机森林模型...")
print("="*50)

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# 预测
rf_pred = rf.predict(X_test)
rf_pred_proba = rf.predict_proba(X_test)[:, 1]

# 评估
rf_metrics = {
    'model': 'Random Forest',
    'accuracy': accuracy_score(y_test, rf_pred),
    'precision': precision_score(y_test, rf_pred),
    'recall': recall_score(y_test, rf_pred),
    'f1': f1_score(y_test, rf_pred),
    'auc': roc_auc_score(y_test, rf_pred_proba),
    'confusion_matrix': confusion_matrix(y_test, rf_pred).tolist()
}

print("\n随机森林评估结果:")
print(f"准确率: {rf_metrics['accuracy']:.4f}")
print(f"精确率: {rf_metrics['precision']:.4f}")
print(f"召回率: {rf_metrics['recall']:.4f}")
print(f"F1分数: {rf_metrics['f1']:.4f}")
print(f"AUC: {rf_metrics['auc']:.4f}")
print(f"混淆矩阵:\n{np.array(rf_metrics['confusion_matrix'])}")

# 获取特征重要性
rf_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False).to_dict('records')

# ==================== 4. 保存结果 ====================
print("\n" + "="*50)
print("保存结果...")
print("="*50)

# 保存随机森林预测结果
rf_predictions = {
    'y_true': y_test.tolist(),
    'y_pred': rf_pred.tolist(),
    'y_proba': rf_pred_proba.tolist()
}

with open('rf_predictions.json', 'w', encoding='utf-8') as f:
    json.dump(rf_predictions, f, indent=4)

# 保存基线模型结果
baseline_results = {
    'logistic_regression': lr_metrics,
    'random_forest': rf_metrics,
    'random_forest_feature_importance': rf_importance,
    'train_samples': X_train.shape[0],
    'test_samples': X_test.shape[0],
    'features': X_train.columns.tolist()
}

with open('baseline_results.json', 'w', encoding='utf-8') as f:
    json.dump(baseline_results, f, indent=4)

# 保存模型
joblib.dump(lr, 'logistic_regression.pkl')
joblib.dump(rf, 'random_forest.pkl')

print("\n✓ 所有结果已保存:")
print("  - rf_predictions.json")
print("  - baseline_results.json")
print("  - logistic_regression.pkl")
print("  - random_forest.pkl")

print("\n🎉 C任务完成！请将 rf_predictions.json 和 baseline_results.json 传给 D 和 E 同学。")
