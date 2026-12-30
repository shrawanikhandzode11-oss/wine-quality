import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Load and clean
df = pd.read_csv("winequality-red.csv", sep=";")
df = df.drop_duplicates()
print(df.shape)
print(df.isnull().sum())

# 2. Explore (close each chart window to continue)
sns.countplot(x="quality", data=df)
plt.show()
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.tight_layout()
plt.show()

# 3. Prepare: good wine = quality 7 or higher
X = df.drop(columns="quality")
y = (df["quality"] >= 7).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 4. Compare models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "SVM": make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    scores[name] = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
    print(name, round(scores[name], 3))

# 5. Test the best model
best_name = max(scores, key=scores.get)
best = models[best_name].fit(X_train, y_train)
pred = best.predict(X_test)
print("Best:", best_name)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred))
ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.show()

# 6. Feature importance (from Random Forest)
rf = models["Random Forest"].fit(X_train, y_train)
pd.Series(rf.feature_importances_, index=X.columns).sort_values().plot.barh()
plt.tight_layout()
plt.show()

# 7. Save the model
joblib.dump(best, "wine_model.pkl")