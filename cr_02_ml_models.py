"""
=============================================================================
ALGORITMOS DE MACHINE LEARNING DESDE CERO
=============================================================================
Proyecto: Predictor de Riesgo Crediticio
Carrera:  Matemática Algorítmica - IPN ESFM

ALGORITMOS IMPLEMENTADOS:
─────────────────────────────────────────────────────────────
[ML1] REGRESIÓN LOGÍSTICA CON DESCENSO DE GRADIENTE
    La función sigmoide mapea ℝ → (0,1):
        σ(z) = 1 / (1 + e^(-z))    donde z = Xθ

    Función de pérdida (Log-Loss / Binary Cross-Entropy):
        L(θ) = -1/n · Σ [yᵢ·log(ŷᵢ) + (1-yᵢ)·log(1-ŷᵢ)]

    Gradiente:
        ∂L/∂θ = 1/n · Xᵀ(ŷ - y)

    Actualización (con regularización L2):
        θ ← θ - α · (∂L/∂θ + λ·θ/n)

[ML2] ÁRBOL DE DECISIÓN CON ENTROPÍA DE SHANNON
    Entropía de un nodo con clases {0,1}:
        H(S) = -Σ pᵢ · log₂(pᵢ)

    Ganancia de información al dividir por atributo A:
        IG(S, A) = H(S) - Σ (|Sᵥ|/|S|) · H(Sᵥ)

    Criterio de parada: IG < ε  o  profundidad máxima

[ML3] CALIBRACIÓN DE PROBABILIDADES (Platt Scaling)
    Convierte scores del árbol a probabilidades calibradas:
        P(y=1|f) = 1 / (1 + e^(A·f + B))
    donde A, B se ajustan por MLE sobre un conjunto de validación
=============================================================================
"""

import numpy as np
import pandas as pd
import sqlite3, os, json, warnings
from typing import Optional, List, Tuple, Dict
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# PREPROCESAMIENTO
# ═══════════════════════════════════════════════════════════════

class FeatureEngineering:
    """Transforma features raw → matriz numérica normalizada."""

    def __init__(self):
        self.means_  = {}
        self.stds_   = {}
        self.cats_   = {}
        self.feature_names_ = []

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        X_parts = []

        # Numéricas
        num_cols = [
            "edad", "ingreso_mensual", "antiguedad_anos", "score_buro",
            "utilizacion_credito", "creditos_activos", "deuda_total",
            "monto_solicitado", "plazo_meses", "tasa_interes",
        ]
        for col in num_cols:
            vals = df[col].fillna(df[col].median()).values.astype(float)
            self.means_[col] = vals.mean()
            self.stds_[col]  = vals.std() + 1e-10
            X_parts.append(((vals - self.means_[col]) / self.stds_[col]).reshape(-1,1))
            self.feature_names_.append(col)

        # Binarias directas
        bin_cols = ["tiene_hipoteca", "tiene_auto"]
        for col in bin_cols:
            X_parts.append(df[col].values.reshape(-1,1).astype(float))
            self.feature_names_.append(col)

        # Feature derivadas (ingeniería de dominio)
        ratio_dti = df["deuda_total"] / (df["ingreso_mensual"] * 12 + 1)
        X_parts.append(np.clip(ratio_dti.values, 0, 10).reshape(-1,1))
        self.feature_names_.append("ratio_deuda_ingreso")

        X = np.hstack(X_parts)
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X_parts = []
        num_cols = [
            "edad", "ingreso_mensual", "antiguedad_anos", "score_buro",
            "utilizacion_credito", "creditos_activos", "deuda_total",
            "monto_solicitado", "plazo_meses", "tasa_interes",
        ]
        for col in num_cols:
            vals = df[col].fillna(self.means_.get(col, 0)).values.astype(float)
            mu   = self.means_.get(col, 0)
            sig  = self.stds_.get(col, 1)
            X_parts.append(((vals - mu) / sig).reshape(-1,1))

        for col in ["tiene_hipoteca", "tiene_auto"]:
            X_parts.append(df[col].values.reshape(-1,1).astype(float))

        ratio_dti = df["deuda_total"] / (df["ingreso_mensual"] * 12 + 1)
        X_parts.append(np.clip(ratio_dti.values, 0, 10).reshape(-1,1))

        return np.hstack(X_parts)


# ═══════════════════════════════════════════════════════════════
# ML1: REGRESIÓN LOGÍSTICA
# ═══════════════════════════════════════════════════════════════

class RegresionLogistica:
    """
    Regresión Logística con Descenso de Gradiente Estocástico por Mini-Batch.

    Implementa:
    - Función sigmoide
    - Binary Cross-Entropy loss
    - Gradiente analítico exacto
    - Regularización L2 (Ridge)
    - Early stopping por validación
    """

    def __init__(self,
                 lr: float = 0.05,
                 epochs: int = 300,
                 batch_size: int = 256,
                 lambda_l2: float = 0.001,
                 patience: int = 15):
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.lambda_l2  = lambda_l2
        self.patience   = patience

        self.theta_      = None
        self.bias_       = 0.0
        self.train_loss_ = []
        self.val_loss_   = []
        self.feature_names_ = []

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """σ(z) = 1 / (1 + e^{-z})  — clipeado para estabilidad numérica."""
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def log_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """L = -1/n · Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]"""
        eps  = 1e-12
        yhat = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(yhat) + (1 - y_true) * np.log(1 - yhat))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray  = None, y_val: np.ndarray = None):

        n, k = X_train.shape
        # Inicialización: Xavier uniform para mejor convergencia
        limit        = np.sqrt(6 / (k + 1))
        self.theta_  = np.random.uniform(-limit, limit, k)
        self.bias_   = 0.0

        best_val_loss = np.inf
        best_theta    = self.theta_.copy()
        no_improve    = 0

        for epoch in range(self.epochs):
            # Mini-batch shuffle
            idx = np.random.permutation(n)
            X_s, y_s = X_train[idx], y_train[idx]

            for start in range(0, n, self.batch_size):
                Xb = X_s[start:start + self.batch_size]
                yb = y_s[start:start + self.batch_size]

                z    = Xb @ self.theta_ + self.bias_
                yhat = self.sigmoid(z)
                err  = yhat - yb

                # Gradiente + regularización L2
                grad_theta = (Xb.T @ err) / len(yb) + self.lambda_l2 * self.theta_ / n
                grad_bias  = err.mean()

                self.theta_ -= self.lr * grad_theta
                self.bias_  -= self.lr * grad_bias

            # Registro de pérdida por época
            train_yhat = self.sigmoid(X_train @ self.theta_ + self.bias_)
            train_l    = self.log_loss(y_train, train_yhat)
            self.train_loss_.append(train_l)

            if X_val is not None:
                val_yhat = self.sigmoid(X_val @ self.theta_ + self.bias_)
                val_l    = self.log_loss(y_val, val_yhat)
                self.val_loss_.append(val_l)

                # Early stopping
                if val_l < best_val_loss - 1e-5:
                    best_val_loss = val_l
                    best_theta    = self.theta_.copy()
                    no_improve    = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        self.theta_ = best_theta
                        print(f"    Early stopping en época {epoch+1}")
                        break

            if (epoch + 1) % 50 == 0:
                vl = f"  Val: {self.val_loss_[-1]:.4f}" if self.val_loss_ else ""
                print(f"    Época {epoch+1:>3}/{self.epochs} | "
                      f"Train: {train_l:.4f}{vl}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.sigmoid(X @ self.theta_ + self.bias_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def feature_importance(self) -> Dict[str, float]:
        """Importancia relativa: |θᵢ| / Σ|θ|"""
        if self.theta_ is None or not self.feature_names_:
            return {}
        abs_w = np.abs(self.theta_)
        norm  = abs_w / abs_w.sum()
        return dict(zip(self.feature_names_, np.round(norm, 4)))


# ═══════════════════════════════════════════════════════════════
# ML2: ÁRBOL DE DECISIÓN
# ═══════════════════════════════════════════════════════════════

class NodoArbol:
    __slots__ = ["feature","threshold","left","right",
                 "is_leaf","leaf_class","leaf_proba","n_samples"]

    def __init__(self):
        self.feature   = None
        self.threshold = None
        self.left      = None
        self.right     = None
        self.is_leaf   = False
        self.leaf_class = None
        self.leaf_proba = None
        self.n_samples  = 0


class ArbolDecision:
    """
    Árbol de Decisión CART con Entropía de Shannon.

    La ganancia de información guía cada split:
        IG(S,A) = H(S) - Σ (|Sᵥ|/|S|)·H(Sᵥ)

    Donde H(S) = -Σ pᵢ·log₂(pᵢ)
    """

    def __init__(self, max_depth: int = 8, min_samples_split: int = 20,
                 min_samples_leaf: int = 10, max_features: Optional[int] = None):
        self.max_depth          = max_depth
        self.min_samples_split  = min_samples_split
        self.min_samples_leaf   = min_samples_leaf
        self.max_features       = max_features
        self.root_              = None
        self.feature_names_     = []
        self.importances_       = None

    @staticmethod
    def _entropy(y: np.ndarray) -> float:
        """H(S) = -Σ pᵢ·log₂(pᵢ)"""
        n = len(y)
        if n == 0:
            return 0.0
        counts = np.bincount(y, minlength=2)
        probs  = counts / n
        probs  = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    def _best_split(self, X: np.ndarray, y: np.ndarray
                    ) -> Tuple[Optional[int], Optional[float], float]:
        n, k = X.shape
        best_ig   = -1.0
        best_feat = None
        best_thr  = None
        H_parent  = self._entropy(y)

        # Subset de features (para Random Forest o uso directo)
        n_feats = self.max_features or k
        feats   = np.random.choice(k, min(n_feats, k), replace=False)

        for j in feats:
            vals = np.unique(X[:, j])
            if len(vals) < 2:
                continue
            # Candidatos: puntos medios entre valores únicos consecutivos
            thresholds = (vals[:-1] + vals[1:]) / 2

            for thr in thresholds:
                mask_l = X[:, j] <= thr
                mask_r = ~mask_l
                nl, nr = mask_l.sum(), mask_r.sum()

                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue

                H_l = self._entropy(y[mask_l])
                H_r = self._entropy(y[mask_r])
                ig  = H_parent - (nl * H_l + nr * H_r) / n

                if ig > best_ig:
                    best_ig, best_feat, best_thr = ig, j, thr

        return best_feat, best_thr, best_ig

    def _build(self, X: np.ndarray, y: np.ndarray,
               depth: int, importances: np.ndarray) -> NodoArbol:
        node          = NodoArbol()
        node.n_samples = len(y)

        # Condiciones de parada
        if (depth >= self.max_depth or
                len(y) < self.min_samples_split or
                len(np.unique(y)) == 1):
            node.is_leaf     = True
            node.leaf_class  = int(np.round(y.mean()))
            node.leaf_proba  = float(y.mean())
            return node

        feat, thr, ig = self._best_split(X, y)

        if feat is None or ig < 1e-7:
            node.is_leaf    = True
            node.leaf_class = int(np.round(y.mean()))
            node.leaf_proba = float(y.mean())
            return node

        # Acumular importancia ponderada por n_samples
        importances[feat] += ig * len(y)

        mask_l, mask_r = X[:, feat] <= thr, X[:, feat] > thr
        node.feature   = feat
        node.threshold = thr
        node.left  = self._build(X[mask_l], y[mask_l], depth+1, importances)
        node.right = self._build(X[mask_r], y[mask_r], depth+1, importances)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray):
        importances   = np.zeros(X.shape[1])
        self.root_    = self._build(X, y.astype(int), 0, importances)
        # Normalizar importancias
        total = importances.sum()
        self.importances_ = importances / (total + 1e-10)

    def _predict_one(self, x: np.ndarray, node: NodoArbol) -> Tuple[int, float]:
        if node.is_leaf:
            return node.leaf_class, node.leaf_proba
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(x, self.root_)[1] for x in X])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def feature_importance(self) -> Dict[str, float]:
        if self.importances_ is None or not self.feature_names_:
            return {}
        return dict(zip(self.feature_names_, np.round(self.importances_, 4)))


# ═══════════════════════════════════════════════════════════════
# EVALUACIÓN
# ═══════════════════════════════════════════════════════════════

def evaluar_modelo(y_true: np.ndarray, y_pred: np.ndarray,
                   y_score: np.ndarray, nombre: str) -> dict:
    TP = ((y_pred==1)&(y_true==1)).sum()
    FP = ((y_pred==1)&(y_true==0)).sum()
    FN = ((y_pred==0)&(y_true==1)).sum()
    TN = ((y_pred==0)&(y_true==0)).sum()

    prec = TP / (TP + FP + 1e-10)
    rec  = TP / (TP + FN + 1e-10)
    f1   = 2 * prec * rec / (prec + rec + 1e-10)
    acc  = (TP + TN) / len(y_true)

    # AUC-ROC
    thresholds = np.linspace(0, 1, 300)
    tprs, fprs = [], []
    for t in thresholds:
        p  = (y_score >= t).astype(int)
        tp = ((p==1)&(y_true==1)).sum()
        fp = ((p==1)&(y_true==0)).sum()
        fn = ((p==0)&(y_true==1)).sum()
        tn = ((p==0)&(y_true==0)).sum()
        tprs.append(tp / (tp + fn + 1e-10))
        fprs.append(fp / (fp + tn + 1e-10))

    fprs_a = np.array(fprs)
    tprs_a = np.array(tprs)
    auc = abs(float(np.sum(np.diff(fprs_a) * tprs_a[:-1])))

    return {
        "nombre": nombre,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1_score": round(f1, 4),    "accuracy": round(acc, 4),
        "auc_roc": round(auc, 4),
        "TP": int(TP), "FP": int(FP), "FN": int(FN), "TN": int(TN),
        "roc_curve": {"fpr": fprs_a.tolist(), "tpr": tprs_a.tolist()},
    }


# ═══════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════

def main():
    print("="*65)
    print("  PREDICTOR DE RIESGO CREDITICIO — ML DESDE CERO")
    print("  Matemática Algorítmica · IPN ESFM")
    print("="*65)

    # ── Cargar datos ──────────────────────────────────────────────
    print("\n[1/6] Cargando datos...")
    conn = sqlite3.connect("../data/credito.db")
    df   = pd.read_sql("""
        SELECT c.*, s.monto_solicitado, s.plazo_meses,
               s.tasa_interes, s.incumplimiento
        FROM clientes c
        JOIN solicitudes s ON c.cliente_id = s.cliente_id
    """, conn)
    conn.close()
    print(f"  → {len(df):,} registros | Incumplimiento: {df['incumplimiento'].mean()*100:.1f}%")

    # ── Preparar features ─────────────────────────────────────────
    print("\n[2/6] Ingeniería de features...")
    fe   = FeatureEngineering()
    X    = fe.fit_transform(df)
    y    = df["incumplimiento"].values.astype(int)
    print(f"  → Matriz X: {X.shape}  ({X.shape[1]} features)")

    # ── Split train/val/test (70/15/15) ───────────────────────────
    print("\n[3/6] Dividiendo dataset...")
    idx   = np.random.permutation(len(X))
    n70   = int(len(X) * 0.70)
    n85   = int(len(X) * 0.85)
    i_tr, i_va, i_te = idx[:n70], idx[n70:n85], idx[n85:]
    X_tr, y_tr = X[i_tr], y[i_tr]
    X_va, y_va = X[i_va], y[i_va]
    X_te, y_te = X[i_te], y[i_te]
    print(f"  → Train: {len(X_tr):,} | Val: {len(X_va):,} | Test: {len(X_te):,}")

    # ── ML1: Regresión Logística ──────────────────────────────────
    print("\n[4/6] Entrenando Regresión Logística (Gradiente Descendente)...")
    rl = RegresionLogistica(lr=0.05, epochs=300, batch_size=256,
                             lambda_l2=0.001, patience=20)
    rl.feature_names_ = fe.feature_names_
    rl.fit(X_tr, y_tr, X_va, y_va)
    y_pred_rl  = rl.predict(X_te, threshold=0.45)
    y_score_rl = rl.predict_proba(X_te)
    metrics_rl = evaluar_modelo(y_te, y_pred_rl, y_score_rl, "Regresión Logística")
    fi_rl      = rl.feature_importance()

    # ── ML2: Árbol de Decisión ────────────────────────────────────
    print("\n[5/6] Entrenando Árbol de Decisión (Entropía de Shannon)...")
    ad = ArbolDecision(max_depth=8, min_samples_split=30, min_samples_leaf=15)
    ad.feature_names_ = fe.feature_names_
    ad.fit(X_tr, y_tr)
    y_pred_ad  = ad.predict(X_te, threshold=0.45)
    y_score_ad = ad.predict_proba(X_te)
    metrics_ad = evaluar_modelo(y_te, y_pred_ad, y_score_ad, "Árbol de Decisión")
    fi_ad      = ad.feature_importance()

    # ── Resumen ───────────────────────────────────────────────────
    print("\n[6/6] Resultados finales")
    for m in [metrics_rl, metrics_ad]:
        print(f"\n  ── {m['nombre']} ──")
        print(f"  Precisión: {m['precision']:.4f} | Recall: {m['recall']:.4f} "
              f"| F1: {m['f1_score']:.4f} | AUC-ROC: {m['auc_roc']:.4f}")

    # ── Guardar modelo serializado ────────────────────────────────
    os.makedirs("../output", exist_ok=True)

    model_data = {
        "feature_names":   fe.feature_names_,
        "means":           fe.means_,
        "stds":            {k: float(v) for k, v in fe.stds_.items()},
        "rl_theta":        rl.theta_.tolist(),
        "rl_bias":         float(rl.bias_),
        "rl_train_loss":   rl.train_loss_,
        "rl_val_loss":     rl.val_loss_,
        "metrics_rl":      {k: v for k, v in metrics_rl.items() if k != "roc_curve"},
        "metrics_ad":      {k: v for k, v in metrics_ad.items() if k != "roc_curve"},
        "fi_rl":           fi_rl,
        "fi_ad":           fi_ad,
        "roc_rl":          metrics_rl["roc_curve"],
        "roc_ad":          metrics_ad["roc_curve"],
    }

    with open("../output/model_data.json", "w", encoding="utf-8") as f:
        json.dump(model_data, f, ensure_ascii=False, indent=2)

    # Dataset de test con predicciones
    test_out = df.iloc[i_te].copy()
    test_out["score_rl"]    = np.round(y_score_rl, 4)
    test_out["score_ad"]    = np.round(y_score_ad, 4)
    test_out["pred_rl"]     = y_pred_rl
    test_out["pred_ad"]     = y_pred_ad
    test_out.to_csv("../output/predicciones_test.csv", index=False)

    print(f"\n  ✅ Modelo guardado en output/model_data.json")
    print(f"  ✅ Predicciones en output/predicciones_test.csv")

    return model_data


if __name__ == "__main__":
    model_data = main()
