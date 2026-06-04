"""
=============================================================
  Car Evaluation System — Complete ML Pipeline
  Dataset: UCI Car Evaluation Dataset (1728 instances)
=============================================================
  Sections:
    1. Data Loading & Exploration
    2. Preprocessing & Encoding
    3. Model Training (6 classifiers)
    4. Evaluation & Comparison
    5. Feature Importance
    6. Confusion Matrices
    7. Figures saved to outputs/
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)

# ─────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────
BG      = "#F4F6F9"
COLORS  = {
    "unacc": "#E53935",
    "acc":   "#FB8C00",
    "good":  "#43A047",
    "vgood": "#1E88E5",
}
CLASS_ORDER = ["unacc", "acc", "good", "vgood"]
PALETTE = [COLORS[c] for c in CLASS_ORDER]
MODEL_COLORS = ["#1565C0","#2E7D32","#F57F17","#6A1B9A","#C62828","#00838F"]
sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "DejaVu Sans",
                     "axes.spines.top": False,
                     "axes.spines.right": False})

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
print("=" * 60)
print("  CAR EVALUATION SYSTEM — ML PIPELINE")
print("=" * 60)

df = pd.read_csv("/home/claude/car.data")
df.columns = ["buying","maint","doors","persons","lug_boot","safety","class"]

print(f"\n📊 Dataset Shape    : {df.shape}")
print(f"   Features         : {df.shape[1]-1}")
print(f"   Instances        : {df.shape[0]}")
print(f"\n   Class Distribution:")
for cls in CLASS_ORDER:
    n = (df["class"] == cls).sum()
    print(f"     {cls:<8}: {n:>4}  ({n/len(df)*100:.1f}%)")
print(f"\n   Missing Values   : {df.isnull().sum().sum()}")
print(f"   Duplicates       : {df.duplicated().sum()}")

print("\n📋 Feature Value Counts:")
for col in df.columns[:-1]:
    print(f"   {col:<12}: {sorted(df[col].unique().tolist())}")

# ─────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────
# Ordinal encoding preserving domain order
ordinal_map = {
    "buying":   ["low","med","high","vhigh"],
    "maint":    ["low","med","high","vhigh"],
    "doors":    ["2","3","4","5more"],
    "persons":  ["2","4","more"],
    "lug_boot": ["small","med","big"],
    "safety":   ["low","med","high"],
}
feature_cols = list(ordinal_map.keys())

for col, order in ordinal_map.items():
    df[col + "_enc"] = df[col].map({v: i for i, v in enumerate(order)})

le = LabelEncoder()
df["label"] = le.fit_transform(df["class"])   # unacc=3, acc=0, good=1, vgood=2
label_names = le.classes_                      # alphabetical: acc, good, unacc, vgood

X = df[[c + "_enc" for c in feature_cols]].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✂️  Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────
models = {
    "Logistic Regression":  LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    "Decision Tree":        DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
    "AdaBoost":             AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
    "K-Nearest Neighbors":  KNeighborsClassifier(n_neighbors=5, weights="distance"),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n🏋️  Training with 5-Fold Cross-Validation...\n")

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results[name] = {
        "model":       model,
        "y_pred":      y_pred,
        "accuracy":    accuracy_score(y_test, y_pred),
        "f1_macro":    f1_score(y_test, y_pred, average="macro"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "cv_mean":     cv_scores.mean(),
        "cv_std":      cv_scores.std(),
    }
    print(f"  ✅ {name:<24}  CV Acc: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}  |  Test Acc: {results[name]['accuracy']:.4f}")

# ─────────────────────────────────────────
# 4. METRICS TABLE
# ─────────────────────────────────────────
metrics_df = pd.DataFrame({
    name: {
        "Accuracy":     f"{r['accuracy']*100:.2f}%",
        "F1 Macro":     f"{r['f1_macro']:.4f}",
        "F1 Weighted":  f"{r['f1_weighted']:.4f}",
        "CV Accuracy":  f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}",
    }
    for name, r in results.items()
}).T

print("\n📊 Model Performance:")
print(metrics_df.to_string())

best_name = max(results, key=lambda n: results[n]["accuracy"])
print(f"\n🏆 Best Model: {best_name}  (Acc={results[best_name]['accuracy']*100:.2f}%)")

# ─────────────────────────────────────────
# 5. FIGURES
# ─────────────────────────────────────────

# ── FIG 1: EDA ──────────────────────────
fig1, axes = plt.subplots(2, 3, figsize=(18, 11))
fig1.suptitle("Car Evaluation Dataset — Exploratory Data Analysis", fontsize=17, fontweight="bold")
fig1.patch.set_facecolor(BG)

# Class distribution
ax = axes[0, 0]
counts = df["class"].value_counts().reindex(CLASS_ORDER)
bars = ax.bar(CLASS_ORDER, counts.values, color=PALETTE, width=0.55, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+12,
            str(val), ha="center", fontweight="bold", fontsize=12)
ax.set_title("Class Distribution", fontweight="bold"); ax.set_ylabel("Count"); ax.set_facecolor(BG)
ax.set_xticklabels(["Unacceptable","Acceptable","Good","V.Good"], fontsize=9)

# Buying price vs class
ax = axes[0, 1]
buying_order = ["low","med","high","vhigh"]
ct = pd.crosstab(df["buying"], df["class"])[CLASS_ORDER].reindex(buying_order)
ct.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.7)
ax.set_title("Buying Price vs Class", fontweight="bold")
ax.set_xlabel("Buying Price"); ax.set_ylabel("Count")
ax.set_xticklabels(buying_order, rotation=0); ax.set_facecolor(BG)
ax.legend(title="Class", fontsize=8)

# Safety vs class
ax = axes[0, 2]
safety_order = ["low","med","high"]
ct2 = pd.crosstab(df["safety"], df["class"])[CLASS_ORDER].reindex(safety_order)
ct2.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.7)
ax.set_title("Safety Level vs Class", fontweight="bold")
ax.set_xlabel("Safety"); ax.set_ylabel("Count")
ax.set_xticklabels(safety_order, rotation=0); ax.set_facecolor(BG)
ax.legend(title="Class", fontsize=8)

# Persons vs class
ax = axes[1, 0]
persons_order = ["2","4","more"]
ct3 = pd.crosstab(df["persons"], df["class"])[CLASS_ORDER].reindex(persons_order)
ct3.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.7)
ax.set_title("Persons Capacity vs Class", fontweight="bold")
ax.set_xlabel("Persons"); ax.set_ylabel("Count")
ax.set_xticklabels(persons_order, rotation=0); ax.set_facecolor(BG)
ax.legend(title="Class", fontsize=8)

# Maintenance vs class
ax = axes[1, 1]
maint_order = ["low","med","high","vhigh"]
ct4 = pd.crosstab(df["maint"], df["class"])[CLASS_ORDER].reindex(maint_order)
ct4.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.7)
ax.set_title("Maintenance Cost vs Class", fontweight="bold")
ax.set_xlabel("Maintenance"); ax.set_ylabel("Count")
ax.set_xticklabels(maint_order, rotation=0); ax.set_facecolor(BG)
ax.legend(title="Class", fontsize=8)

# Encoded correlation heatmap
ax = axes[1, 2]
enc_cols = [c+"_enc" for c in feature_cols]
corr_df  = df[enc_cols + ["label"]].rename(
    columns={c+"_enc": c for c in feature_cols})
sns.heatmap(corr_df.corr(), ax=ax, cmap="coolwarm", center=0,
            annot=True, fmt=".2f", annot_kws={"size":8},
            linewidths=0.5, cbar_kws={"shrink":0.8})
ax.set_title("Feature Correlation Heatmap", fontweight="bold")
ax.tick_params(labelsize=8)

fig1.tight_layout()
fig1.savefig("/mnt/user-data/outputs/fig1_eda.png", dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("\n✅ Saved fig1_eda.png")

# ── FIG 2: Model Comparison ──────────────
fig2, axes = plt.subplots(1, 3, figsize=(20, 6))
fig2.suptitle("Car Evaluation — Model Evaluation & Comparison", fontsize=16, fontweight="bold")
fig2.patch.set_facecolor(BG)

names_short = ["LR","DT","RF","GB","AB","KNN"]
full_names  = list(results.keys())

# Test accuracy bar
ax = axes[0]
accs = [results[n]["accuracy"]*100 for n in full_names]
bars = ax.bar(names_short, accs, color=MODEL_COLORS, edgecolor="white", width=0.6)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f"{val:.2f}%", ha="center", fontsize=9, fontweight="bold")
ax.set_ylim(min(accs)-3, 103)
ax.set_ylabel("Test Accuracy (%)"); ax.set_title("Test Accuracy by Model", fontweight="bold")
ax.set_facecolor(BG)

# F1 macro + weighted
ax = axes[1]
x   = np.arange(len(full_names))
w   = 0.35
f1m = [results[n]["f1_macro"]*100 for n in full_names]
f1w = [results[n]["f1_weighted"]*100 for n in full_names]
b1 = ax.bar(x - w/2, f1m, w, label="F1 Macro",    color="#1565C0", alpha=0.85, edgecolor="white")
b2 = ax.bar(x + w/2, f1w, w, label="F1 Weighted", color="#43A047", alpha=0.85, edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(names_short)
ax.set_ylabel("F1 Score (%)"); ax.set_title("F1 Macro vs Weighted", fontweight="bold")
ax.legend(); ax.set_facecolor(BG)

# CV accuracy with error bars
ax = axes[2]
cv_means = [results[n]["cv_mean"]*100 for n in full_names]
cv_stds  = [results[n]["cv_std"]*100  for n in full_names]
bars = ax.bar(names_short, cv_means, yerr=cv_stds, color=MODEL_COLORS, edgecolor="white",
              capsize=6, width=0.6)
for bar, val in zip(bars, cv_means):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{val:.2f}%", ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("CV Accuracy (%)"); ax.set_title("5-Fold CV Accuracy (mean ± std)", fontweight="bold")
ax.set_facecolor(BG)

fig2.tight_layout()
fig2.savefig("/mnt/user-data/outputs/fig2_model_comparison.png", dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Saved fig2_model_comparison.png")

# ── FIG 3: Confusion Matrices ────────────
fig3, axes = plt.subplots(2, 3, figsize=(20, 12))
fig3.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold")
fig3.patch.set_facecolor(BG)
axes = axes.flatten()

for idx, (name, r) in enumerate(results.items()):
    ax  = axes[idx]
    cm  = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=label_names, yticklabels=label_names,
                annot_kws={"size":11,"weight":"bold"}, linewidths=1)
    short = names_short[idx]
    ax.set_title(f"{short} — {name}\nAcc={r['accuracy']*100:.2f}%  F1={r['f1_macro']:.3f}",
                 fontweight="bold", fontsize=10)
    ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("Actual", fontsize=9)
    ax.tick_params(labelsize=8)

fig3.tight_layout()
fig3.savefig("/mnt/user-data/outputs/fig3_confusion_matrices.png", dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Saved fig3_confusion_matrices.png")

# ── FIG 4: Feature Importance ────────────
fig4, axes = plt.subplots(1, 2, figsize=(16, 7))
fig4.suptitle("Feature Importance Analysis", fontsize=16, fontweight="bold")
fig4.patch.set_facecolor(BG)

# Random Forest importance
ax = axes[0]
rf_imp = pd.Series(
    results["Random Forest"]["model"].feature_importances_,
    index=feature_cols
).sort_values()
bar_colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(rf_imp)))
ax.barh(rf_imp.index, rf_imp.values, color=bar_colors, edgecolor="white", height=0.6)
for i, v in enumerate(rf_imp.values):
    ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=10)
ax.set_title("Random Forest Feature Importances", fontweight="bold")
ax.set_xlabel("Importance Score"); ax.set_facecolor(BG)
ax.set_xlim(0, rf_imp.max() * 1.2)

# Gradient Boosting importance
ax = axes[1]
gb_imp = pd.Series(
    results["Gradient Boosting"]["model"].feature_importances_,
    index=feature_cols
).sort_values()
bar_colors2 = plt.cm.PuBuGn(np.linspace(0.3, 0.9, len(gb_imp)))
ax.barh(gb_imp.index, gb_imp.values, color=bar_colors2, edgecolor="white", height=0.6)
for i, v in enumerate(gb_imp.values):
    ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=10)
ax.set_title("Gradient Boosting Feature Importances", fontweight="bold")
ax.set_xlabel("Importance Score"); ax.set_facecolor(BG)
ax.set_xlim(0, gb_imp.max() * 1.2)

fig4.tight_layout()
fig4.savefig("/mnt/user-data/outputs/fig4_feature_importance.png", dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Saved fig4_feature_importance.png")

# ── FIG 5: Best Model Deep-Dive ──────────
best_r = results[best_name]
fig5, axes = plt.subplots(1, 3, figsize=(20, 6))
fig5.suptitle(f"Best Model Deep-Dive: {best_name}  (Acc={best_r['accuracy']*100:.2f}%)",
              fontsize=15, fontweight="bold")
fig5.patch.set_facecolor(BG)

# Per-class F1
ax = axes[0]
report = classification_report(y_test, best_r["y_pred"], target_names=label_names, output_dict=True)
classes = list(label_names)
f1s = [report[c]["f1-score"] for c in classes]
bars = ax.bar(classes, f1s, color=[COLORS.get(c, "#888") for c in classes], edgecolor="white", width=0.55)
for bar, val in zip(bars, f1s):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.12); ax.set_ylabel("F1-Score")
ax.set_title("Per-Class F1-Score", fontweight="bold"); ax.set_facecolor(BG)

# Precision vs Recall scatter
ax = axes[1]
precs = [report[c]["precision"] for c in classes]
recs  = [report[c]["recall"]    for c in classes]
supports = [report[c]["support"] for c in classes]
scatter_colors = [COLORS.get(c, "#888") for c in classes]
sc = ax.scatter(recs, precs, s=[s*3 for s in supports],
                c=scatter_colors, edgecolors="white", linewidth=1.5, zorder=5)
for i, cls in enumerate(classes):
    ax.annotate(cls, (recs[i], precs[i]),
                textcoords="offset points", xytext=(8,5), fontsize=10, fontweight="bold")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision vs Recall\n(bubble size = support)", fontweight="bold")
ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.05, 1.15); ax.set_facecolor(BG)
ax.plot([0,1],[0,1],"k--",lw=1,alpha=0.4)

# Classification report heatmap
ax = axes[2]
report_df = pd.DataFrame(report).T.iloc[:len(classes), :3]
sns.heatmap(report_df.astype(float), annot=True, fmt=".3f", cmap="YlGn", ax=ax,
            cbar=False, linewidths=1, annot_kws={"size":12,"weight":"bold"})
ax.set_title("Classification Report\n(Precision / Recall / F1)", fontweight="bold")
ax.tick_params(labelsize=9)

fig5.tight_layout()
fig5.savefig("/mnt/user-data/outputs/fig5_best_model.png", dpi=140, bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Saved fig5_best_model.png")

# ─────────────────────────────────────────
# 6. FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
for name, r in sorted(results.items(), key=lambda x: -x[1]["accuracy"]):
    star = "  ⭐ BEST" if name == best_name else ""
    print(f"  {name:<26}  Acc={r['accuracy']*100:.2f}%  F1={r['f1_macro']:.4f}{star}")

print(f"""
🏆 Recommended Model  : {best_name}
   Test Accuracy      : {best_r['accuracy']*100:.2f}%
   F1 Macro           : {best_r['f1_macro']:.4f}
   F1 Weighted        : {best_r['f1_weighted']:.4f}

📌 Top Features (Random Forest):""")
rf_top = pd.Series(
    results["Random Forest"]["model"].feature_importances_, index=feature_cols
).nlargest(6)
for feat, imp in rf_top.items():
    print(f"   • {feat:<14} {imp:.4f}")

print("\n✅ Pipeline complete. All 5 figures saved.\n")
