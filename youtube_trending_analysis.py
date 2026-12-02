"""
Group 25 Project: YouTube Trending Video Analysis
Objective: Explore video dataset, define engagement labels, engineer features,
           train a Decision Tree Classifier, and visualize important features & evaluation metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)

# 1. Load Dataset
df = pd.read_csv("youtube_trending_videos.csv")
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing Values:\n", df.isnull().sum())

# 2. Feature Engineering
# Engagement metrics
df["like_ratio"] = df["likes"] / df["views"]
df["dislike_ratio"] = df["dislikes"] / df["views"]
df["comment_ratio"] = df["comment_count"] / df["views"]
df["like_dislike_ratio"] = df["likes"] / (df["dislikes"] + 1)

# Overall Engagement Rate (%)
df["engagement_rate"] = ((df["likes"] + df["comment_count"]) / df["views"]) * 100

# 3. Define Target Label: High-Engagement Group
# Videos above the median engagement rate are labeled 1 (High Engagement), else 0
median_engagement = df["engagement_rate"].median()
df["high_engagement"] = (df["engagement_rate"] >= median_engagement).astype(int)

print(f"\nMedian Engagement Rate Threshold: {median_engagement:.3f}%")
print("Class Distribution:\n", df["high_engagement"].value_counts())

# 4. Prepare Features (X) and Target (y)
# Note: To avoid data leakage from exact ratios used to define target, we use raw & metadata attributes
feature_cols = [
    "views", "likes", "dislikes", "comment_count",
    "category_id", "publish_hour", "days_to_trend",
    "title_length", "tags_count"
]
X = pd.get_dummies(df[feature_cols], columns=["category_id"], drop_first=True)
y = df["high_engagement"]

# Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Train Decision Tree Classifier
clf = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    random_state=42
)
clf.fit(X_train, y_train)

# 6. Model Evaluation
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

print("\n--- Model Evaluation Metrics ---")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Visualizations
sns.set_theme(style="whitegrid")

# Plot A: Feature Importances
importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(10, 5))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Top 10 Most Important Features (Decision Tree)")
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.close()

# Plot B: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Standard (0)", "High Engagement (1)"],
            yticklabels=["Standard (0)", "High Engagement (1)"])
plt.title("Confusion Matrix - Decision Tree Classifier")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

# Plot C: Decision Tree Structure (Top 3 Levels)
plt.figure(figsize=(18, 9))
plot_tree(clf, feature_names=X.columns, class_names=["Standard", "High Engagement"],
          filled=True, max_depth=3, fontsize=9, rounded=True)
plt.title("Decision Tree Structure (Top 3 Levels)")
plt.tight_layout()
plt.savefig("decision_tree_plot.png", dpi=300)
plt.close()

print("\nVisualizations saved: feature_importance.png, confusion_matrix.png, decision_tree_plot.png")
