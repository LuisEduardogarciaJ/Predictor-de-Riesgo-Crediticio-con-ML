"""
=============================================================================
GENERADOR DE BASE DE DATOS — RIESGO CREDITICIO
=============================================================================
Proyecto: Predictor de Riesgo Crediticio con ML desde Cero
Carrera:  Matemática Algorítmica - IPN ESFM

Conceptos matemáticos en la generación:
  - Distribución log-normal para ingresos
  - Distribución Beta para tasas de utilización (valores en [0,1])
  - Cadenas de Markov para historial de pagos
  - Mezcla de gaussianas para scores crediticios
=============================================================================
"""

import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os, random

np.random.seed(2024)
random.seed(2024)

N_CLIENTS = 20_000
DB_PATH   = "../data/credito.db"

ESTADOS = ["CDMX","Jalisco","NL","Puebla","Veracruz","Guanajuato",
           "Chihuahua","Sonora","Baja California","Oaxaca"]

OCUPACIONES = {
    "Empleado":         (0.35, 12_000, 4_000),
    "Independiente":    (0.20, 18_000, 9_000),
    "Empresario":       (0.10, 45_000, 25_000),
    "Profesionista":    (0.20, 25_000, 10_000),
    "Obrero":           (0.10,  8_000, 2_500),
    "Comerciante":      (0.05, 14_000, 6_000),
}

def generar_historial_pagos(n: int, prob_base_default: float) -> np.ndarray:
    """
    Cadena de Markov de 2 estados (al_dia, moroso).
    Matriz de transición:
        P = [[p00, p01],
             [p10, p11]]
    donde p01 = prob_base_default, p10 = 0.6 (recuperación)
    """
    p01 = prob_base_default
    p10 = 0.60
    estados = np.zeros(n, dtype=int)
    for i in range(1, n):
        if estados[i-1] == 0:
            estados[i] = 1 if np.random.random() < p01 else 0
        else:
            estados[i] = 0 if np.random.random() < p10 else 1
    return estados

def main():
    os.makedirs("../data", exist_ok=True)
    print("="*60)
    print("  GENERANDO BASE DE DATOS CREDITICIA")
    print("="*60)

    # ── 1. Generar clientes ───────────────────────────────────────
    print("\n[1/4] Generando perfiles de clientes...")

    ocp_names  = list(OCUPACIONES.keys())
    ocp_probs  = [OCUPACIONES[o][0] for o in ocp_names]
    ocupacion  = np.random.choice(ocp_names, N_CLIENTS, p=ocp_probs)

    # Ingresos log-normales por ocupación
    ingreso = np.array([
        max(1_500, np.random.lognormal(
            np.log(OCUPACIONES[o][1]),
            OCUPACIONES[o][2] / OCUPACIONES[o][1]
        ))
        for o in ocupacion
    ])

    edad = np.random.randint(20, 72, N_CLIENTS)

    # Antigüedad laboral correlacionada con edad
    antiguedad = np.clip(
        np.random.normal(edad * 0.4 - 5, 4).astype(int), 0, 40
    )

    # Score crediticio: mezcla de 3 gaussianas
    # (malo 300-550, regular 550-700, bueno 700-850)
    scores_raw = np.concatenate([
        np.random.normal(430, 60, int(N_CLIENTS * 0.25)),
        np.random.normal(635, 50, int(N_CLIENTS * 0.45)),
        np.random.normal(760, 40, int(N_CLIENTS * 0.30)),
    ])[:N_CLIENTS]
    score_buro = np.clip(scores_raw, 300, 850).astype(int)

    # Utilización de crédito ~ Beta(2, 5) sesgada hacia valores bajos
    utilizacion = np.random.beta(2, 5, N_CLIENTS)

    # Número de créditos activos ~ Poisson(λ=2)
    creditos_activos = np.random.poisson(2, N_CLIENTS)

    # Deuda total correlacionada con ingresos
    deuda_total = np.abs(np.random.normal(
        ingreso * 2.5, ingreso * 1.5
    ))

    clients = pd.DataFrame({
        "cliente_id":      [f"CLI{str(i).zfill(6)}" for i in range(1, N_CLIENTS+1)],
        "edad":            edad,
        "ocupacion":       ocupacion,
        "ingreso_mensual": np.round(ingreso, 2),
        "antiguedad_anos": antiguedad,
        "estado":          np.random.choice(ESTADOS, N_CLIENTS),
        "score_buro":      score_buro,
        "utilizacion_credito": np.round(utilizacion, 4),
        "creditos_activos":    creditos_activos,
        "deuda_total":     np.round(deuda_total, 2),
        "tiene_hipoteca":  (np.random.random(N_CLIENTS) < 0.25).astype(int),
        "tiene_auto":      (np.random.random(N_CLIENTS) < 0.40).astype(int),
    })

    # ── 2. Generar solicitudes de crédito ─────────────────────────
    print("[2/4] Generando solicitudes y etiquetas de riesgo...")

    # Probabilidad de default basada en factores reales
    prob_default = (
        0.35 * (1 - (clients["score_buro"] - 300) / 550) +  # score crediticio
        0.20 * clients["utilizacion_credito"] +               # utilización
        0.15 * (1 - np.clip(clients["ingreso_mensual"] / 50_000, 0, 1)) +
        0.10 * (clients["deuda_total"] / (clients["ingreso_mensual"] * 24 + 1)) +
        0.10 * (clients["creditos_activos"] > 4).astype(float) +
        0.10 * (1 - np.clip(clients["antiguedad_anos"] / 20, 0, 1))
    )
    prob_default = np.clip(prob_default, 0.02, 0.95)

    incumplimiento = (np.random.random(N_CLIENTS) < prob_default).astype(int)

    monto_solicitado = np.round(np.abs(np.random.normal(
        clients["ingreso_mensual"] * 8,
        clients["ingreso_mensual"] * 4
    )), 2)

    plazo_meses = np.random.choice([12, 24, 36, 48, 60], N_CLIENTS,
                                    p=[0.15, 0.25, 0.30, 0.20, 0.10])

    tasa_interes = np.round(
        np.clip(28 - (clients["score_buro"] - 300) / 550 * 18 +
                np.random.normal(0, 2, N_CLIENTS), 8, 50), 2
    )

    solicitudes = pd.DataFrame({
        "solicitud_id":     [f"SOL{str(i).zfill(6)}" for i in range(1, N_CLIENTS+1)],
        "cliente_id":       clients["cliente_id"],
        "monto_solicitado": monto_solicitado,
        "plazo_meses":      plazo_meses,
        "tasa_interes":     tasa_interes,
        "prob_default_real": np.round(prob_default, 4),
        "incumplimiento":   incumplimiento,
        "fecha_solicitud":  [
            (datetime(2022,1,1) + timedelta(days=random.randint(0,730))).strftime("%Y-%m-%d")
            for _ in range(N_CLIENTS)
        ],
    })

    # ── 3. Historial de pagos (últimos 12 meses) ──────────────────
    print("[3/4] Generando historial de pagos (Cadenas de Markov)...")

    pagos_rows = []
    for _, row in clients.sample(5000).iterrows():
        p_def = prob_default[clients["cliente_id"] == row["cliente_id"]].values[0]
        historial = generar_historial_pagos(12, p_def * 0.15)
        for mes, estado in enumerate(historial, 1):
            pagos_rows.append({
                "cliente_id": row["cliente_id"],
                "mes":        mes,
                "estado_pago": "moroso" if estado else "al_dia",
            })

    pagos_df = pd.DataFrame(pagos_rows)

    # ── 4. Guardar en SQLite ──────────────────────────────────────
    print(f"[4/4] Guardando en {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.executescript("""
        DROP TABLE IF EXISTS clientes;
        DROP TABLE IF EXISTS solicitudes;
        DROP TABLE IF EXISTS historial_pagos;

        CREATE TABLE clientes (
            cliente_id          TEXT PRIMARY KEY,
            edad                INTEGER,
            ocupacion           TEXT,
            ingreso_mensual     REAL,
            antiguedad_anos     INTEGER,
            estado              TEXT,
            score_buro          INTEGER,
            utilizacion_credito REAL,
            creditos_activos    INTEGER,
            deuda_total         REAL,
            tiene_hipoteca      INTEGER,
            tiene_auto          INTEGER
        );

        CREATE TABLE solicitudes (
            solicitud_id        TEXT PRIMARY KEY,
            cliente_id          TEXT,
            monto_solicitado    REAL,
            plazo_meses         INTEGER,
            tasa_interes        REAL,
            prob_default_real   REAL,
            incumplimiento      INTEGER,
            fecha_solicitud     TEXT,
            FOREIGN KEY (cliente_id) REFERENCES clientes(cliente_id)
        );

        CREATE TABLE historial_pagos (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            cliente_id  TEXT,
            mes         INTEGER,
            estado_pago TEXT,
            FOREIGN KEY (cliente_id) REFERENCES clientes(cliente_id)
        );

        CREATE INDEX idx_sol_cliente ON solicitudes(cliente_id);
        CREATE INDEX idx_pago_cliente ON historial_pagos(cliente_id);
        CREATE INDEX idx_incumplimiento ON solicitudes(incumplimiento);
    """)

    clients.to_sql("clientes",    conn, if_exists="append", index=False)
    solicitudes.to_sql("solicitudes", conn, if_exists="append", index=False)
    pagos_df.to_sql("historial_pagos", conn, if_exists="append", index=False)
    conn.commit()

    total_def = int(solicitudes["incumplimiento"].sum())
    print(f"\n{'─'*60}")
    print(f"  ✅ BASE DE DATOS GENERADA EXITOSAMENTE")
    print(f"{'─'*60}")
    print(f"  Clientes:        {N_CLIENTS:,}")
    print(f"  Incumplimientos: {total_def:,} ({total_def/N_CLIENTS*100:.1f}%)")
    print(f"  Registros pagos: {len(pagos_df):,}")

    # Distribución de riesgo
    q = solicitudes["prob_default_real"]
    print(f"\n  Distribución de riesgo:")
    print(f"    Bajo  (<20%):  {(q < 0.2).sum():>6,} clientes")
    print(f"    Medio (20-50%): {((q>=0.2)&(q<0.5)).sum():>6,} clientes")
    print(f"    Alto  (>50%):  {(q >= 0.5).sum():>6,} clientes")
    print(f"{'─'*60}\n")

    conn.close()

if __name__ == "__main__":
    main()
