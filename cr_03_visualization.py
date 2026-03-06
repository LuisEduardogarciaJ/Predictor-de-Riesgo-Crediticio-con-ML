"""
=============================================================================
ANÁLISIS VISUAL — RIESGO CREDITICIO
=============================================================================
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
import sqlite3

COLORS = {
    "primary": "#0d1f3c",
    "accent":  "#00b4d8",
    "danger":  "#e63946",
    "success": "#2d9b6e",
    "gold":    "#f4a261",
    "mid":     "#457b9d",
    "bg":      "#f0f4f8",
    "bg2":     "#e2eaf2",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": COLORS["bg"], "axes.facecolor": COLORS["bg"],
})


def load_data():
    with open("../output/model_data.json", "r") as f:
        md = json.load(f)
    conn = sqlite3.connect("../data/credito.db")
    clientes = pd.read_sql("SELECT * FROM clientes", conn)
    sols     = pd.read_sql("SELECT * FROM solicitudes", conn)
    conn.close()
    preds = pd.read_csv("../output/predicciones_test.csv")
    return md, clientes, sols, preds


def plot_roc_curves(md, ax):
    for key, label, color in [
        ("roc_rl", f"Reg. Logística  AUC={md['metrics_rl']['auc_roc']:.4f}", COLORS["accent"]),
        ("roc_ad", f"Árbol Decisión  AUC={md['metrics_ad']['auc_roc']:.4f}", COLORS["gold"]),
    ]:
        fpr = np.array(md[key]["fpr"])
        tpr = np.array(md[key]["tpr"])
        ax.plot(fpr, tpr, color=color, lw=2.5, label=label)
        ax.fill_between(fpr, tpr, alpha=0.06, color=color)

    ax.plot([0,1],[0,1], color=COLORS["mid"], ls="--", lw=1.5, label="Aleatorio (AUC=0.50)")
    ax.set_title("Curva ROC — Comparación de Modelos")
    ax.set_xlabel("Tasa de Falsos Positivos")
    ax.set_ylabel("Tasa de Verdaderos Positivos")
    ax.legend(fontsize=9)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])


def plot_feature_importance(md, ax):
    fi = md["fi_rl"]
    items = sorted(fi.items(), key=lambda x: x[1])[-10:]
    names, vals = zip(*items)
    friendly = {
        "score_buro": "Score Buró", "utilizacion_credito": "Utilización crédito",
        "ingreso_mensual": "Ingreso mensual", "deuda_total": "Deuda total",
        "tasa_interes": "Tasa interés", "monto_solicitado": "Monto solicitado",
        "ratio_deuda_ingreso": "Ratio Deuda/Ingreso", "antiguedad_anos": "Antigüedad",
        "plazo_meses": "Plazo (meses)", "creditos_activos": "Créditos activos",
        "edad": "Edad", "tiene_hipoteca": "Hipoteca", "tiene_auto": "Auto",
    }
    names_f = [friendly.get(n, n) for n in names]
    colors  = [COLORS["danger"] if v > np.median(vals) else COLORS["mid"] for v in vals]
    bars = ax.barh(names_f, vals, color=colors, edgecolor="white")
    for bar, val in zip(bars, vals):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=8)
    ax.set_title("Importancia de Features\n(Regresión Logística |θ| normalizado)")
    ax.set_xlabel("Peso relativo")


def plot_score_dist(preds, ax):
    for label, color, col in [
        ("Sin incumplimiento", COLORS["success"], 0),
        ("Con incumplimiento", COLORS["danger"],  1),
    ]:
        subset = preds[preds["incumplimiento"] == col]["score_rl"]
        ax.hist(subset, bins=50, alpha=0.6, color=color,
                label=f"{label} (n={len(subset):,})", density=True)
    ax.axvline(0.45, color=COLORS["gold"], ls="--", lw=2, label="Umbral 0.45")
    ax.set_title("Distribución de Scores — Regresión Logística")
    ax.set_xlabel("P(incumplimiento)")
    ax.set_ylabel("Densidad")
    ax.legend(fontsize=9)


def plot_score_by_buro(preds, ax):
    bins  = pd.cut(preds["score_buro"], bins=[299,449,599,699,749,850],
                   labels=["300-449","450-599","600-699","700-749","750-850"])
    means = preds.groupby(bins, observed=True)["score_rl"].mean()
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(means)))
    bars = ax.bar(means.index, means.values, color=colors, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("Score Promedio por Rango de Score Buró")
    ax.set_xlabel("Rango Score Buró")
    ax.set_ylabel("P(incumplimiento) promedio")
    ax.set_ylim(0, 0.8)


def plot_learning_curve(md, ax):
    tr = md["rl_train_loss"]
    va = md["rl_val_loss"]
    ep = range(1, len(tr)+1)
    ax.plot(ep, tr, color=COLORS["accent"], lw=2, label="Train Loss")
    if va:
        va_ep = range(1, len(va)+1)
        ax.plot(va_ep, va, color=COLORS["gold"], lw=2, label="Val Loss")
    ax.set_title("Curva de Aprendizaje\nDescenso de Gradiente")
    ax.set_xlabel("Época")
    ax.set_ylabel("Binary Cross-Entropy")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)


def plot_metrics_table(md, ax):
    ax.axis("off")
    ax.set_title("Comparativa de Modelos", fontweight="bold", pad=15)

    rows = []
    for m_key in ["metrics_rl", "metrics_ad"]:
        m = md[m_key]
        rows.append([
            m["nombre"],
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1_score']:.4f}",
            f"{m['auc_roc']:.4f}",
            f"{m['accuracy']:.4f}",
        ])

    headers = ["Modelo", "Precisión", "Recall", "F1-Score", "AUC-ROC", "Accuracy"]
    table   = ax.table(
        cellText=rows, colLabels=headers,
        cellLoc="center", loc="center",
        bbox=[0, 0.2, 1, 0.7]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(COLORS["primary"])
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(COLORS["bg2"] if r % 2 == 0 else COLORS["bg"])
        cell.set_edgecolor("white")
        cell.set_linewidth(1.5)


def generate_dashboard(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    md, clientes, sols, preds = load_data()

    fig = plt.figure(figsize=(20, 14), facecolor=COLORS["bg"])
    fig.suptitle(
        "Predictor de Riesgo Crediticio — Machine Learning desde Cero\n"
        "Matemática Algorítmica · IPN ESFM  |  Regresión Logística · Árbol de Decisión",
        fontsize=14, fontweight="bold", color=COLORS["primary"], y=0.98
    )

    gs = GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38,
                  top=0.92, bottom=0.06)

    axes = {
        "roc":      fig.add_subplot(gs[0, 0]),
        "fi":       fig.add_subplot(gs[0:2, 1]),
        "learning": fig.add_subplot(gs[0, 2]),
        "scores":   fig.add_subplot(gs[1, 0]),
        "buro":     fig.add_subplot(gs[1, 2]),
        "table":    fig.add_subplot(gs[2, :]),
    }

    plot_roc_curves(md, axes["roc"])
    plot_feature_importance(md, axes["fi"])
    plot_learning_curve(md, axes["learning"])
    plot_score_dist(preds, axes["scores"])
    plot_score_by_buro(preds, axes["buro"])
    plot_metrics_table(md, axes["table"])

    out_path = os.path.join(output_dir, "dashboard_credito.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"  → Dashboard guardado: {out_path}")


if __name__ == "__main__":
    print("="*65)
    print("  GENERANDO DASHBOARD VISUAL")
    print("="*65)
    generate_dashboard("../output")
    print("  ✅ Listo")
