from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pytorch_tabnet.tab_model import TabNetClassifier
import joblib

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "stress_dataset.csv"
MODELS = ROOT / "models"

df = pd.read_csv(DATASET)

# ---------------- DROP NON-FEATURE COLUMNS ---------------- #

# Drop columns only if they exist
drop_cols = ["timestamp", "stress_probability", "stress_level", "distraction_score"]

existing_cols = [col for col in drop_cols if col in df.columns]

X = df.drop(columns=existing_cols)
y = df["stress_level"]
print("Features used for training:", len(X.columns))
print(X.columns.tolist())

print(f"Training Features: {X.shape[1]}")   # Should print 29

# ---------------- LABEL ENCODER ---------------- #

encoder = LabelEncoder()
y = encoder.fit_transform(y)

joblib.dump(encoder, MODELS / "label_encoder.pkl")

# ---------------- STANDARD SCALER ---------------- #

scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

joblib.dump(scaler, MODELS / "scaler.pkl")

# ---------------- TRAIN / TEST SPLIT ---------------- #

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# ---------------- TABNET MODEL ---------------- #

model = TabNetClassifier(
    n_d=32,
    n_a=32,
    n_steps=5,
    gamma=1.5,
    optimizer_params=dict(lr=0.02),
    seed=42,
)

model.fit(
    X_train.values,
    y_train,
    eval_set=[(X_test.values, y_test)],
    eval_name=["validation"],
    eval_metric=["accuracy"],
    max_epochs=50,
    patience=10,
    batch_size=256,
    virtual_batch_size=128,
)

# ---------------- SAVE MODEL ---------------- #

model.save_model(str(MODELS / "mindtrace_tabnet"))

# ---------------- EVALUATE ---------------- #

pred = model.predict(X_test.values)

acc = accuracy_score(y_test, pred)

print(f"\nAccuracy: {acc*100:.2f}%\n")

report = classification_report(
    y_test,
    pred,
    target_names=encoder.classes_,
    output_dict=True
)

print(classification_report(y_test, pred, target_names=encoder.classes_))

cm = pd.DataFrame(
    confusion_matrix(y_test, pred),
    index=encoder.classes_,
    columns=encoder.classes_
)

cm.to_csv(MODELS / "confusion_matrix.csv")
pd.DataFrame(report).transpose().to_csv(MODELS / "classification_report.csv")

print("\nModel saved successfully.")