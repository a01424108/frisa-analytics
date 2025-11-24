import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import joblib

from sklearn.metrics import classification_report, roc_auc_score

# =========================================
# 1. Cargar el DataFrame limpio de entrenamiento
# =========================================

df_filtered_target = pd.read_csv("df_filtered_target.csv")

print("Columnas del dataframe:")
print(df_filtered_target.columns)

# Comprobamos que exista la columna target_is_panda
if "target_is_panda" not in df_filtered_target.columns:
    raise ValueError(
        "El dataframe no tiene la columna 'target_is_panda'. "
        "Revisa que en el notebook la hayas creado antes de guardar el CSV."
    )

# =========================================
# 2. Selección REAL de 10 features del dataframe
# (TODAS ESTAS COLUMNAS EXISTEN)
# =========================================
FEATURES = [
    "Estandar_rolas",
    "ConsecutivoEstandar_maquinados",
    "MedidaMaquinaAltura",
    "MaxFuerzaRadial",
    "MaxFuerzaAxial",
    "FuerzaRadialPromedio",
    "RGSMaximo",
    "RGSModa",
    "TiempoEnOperacion_rolas",
    "TiempoEquipoActivo",
]

# Verificar que las columnas existan
for col in FEATURES:
    if col not in df_filtered_target.columns:
        raise ValueError(f"La columna '{col}' NO existe en el dataframe.")

# Filtramos filas sin NaN en estos features + target
df_model = df_filtered_target.dropna(subset=FEATURES + ["target_is_panda"]).copy()

X = df_model[FEATURES]
y = df_model["target_is_panda"]

print(f"\nShape X: {X.shape}, y: {y.shape}")

# Split train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================================
# 3. Pipeline: StandardScaler + XGBClassifier
# =========================================

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight_value = neg_count / pos_count

print(f"\nNegativos (no Panda): {neg_count}, Positivos (Panda): {pos_count}")
print(f"scale_pos_weight = {scale_pos_weight_value:.2f}")

xgb_model = XGBClassifier(
    random_state=42,
    scale_pos_weight=scale_pos_weight_value,
    eval_metric="logloss",
    n_estimators=80,
    max_depth=3,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("xgb", xgb_model),
])

print("\nEntrenando modelo XGBoost...")
pipeline.fit(X_train, y_train)
print("Entrenado.")

# Evaluación rápida
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("\nClassification report (test):\n")
print(classification_report(y_test, y_pred))
print("ROC-AUC (test):", roc_auc_score(y_test, y_proba))

# Importancia de features
importances = pipeline.named_steps["xgb"].feature_importances_
print("\nImportancia de features:")
for name, imp in sorted(zip(FEATURES, importances), key=lambda x: x[1], reverse=True):
    print(f"{name}: {imp:.4f}")

# =========================================
# 4. Guardar pipeline a disco
# =========================================
joblib.dump(
    {
        "pipeline": pipeline,
        "features": FEATURES,
    },
    "modelo_panda_xgb.joblib",
)

print("\nModelo guardado como 'modelo_panda_xgb.joblib'")
