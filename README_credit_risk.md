# 📊 Predictor de Riesgo Crediticio — ML desde Cero
### Proyecto de Portafolio — Matemática Algorítmica · IPN ESFM

---

## 📌 Descripción

Sistema de predicción de riesgo de incumplimiento crediticio que implementa **dos algoritmos de Machine Learning desde sus fundamentos matemáticos**, sin usar las implementaciones de sklearn. Incluye un simulador web interactivo que ejecuta el modelo en tiempo real en el navegador.

> **Diferenciador clave:** Cualquier estudiante puede llamar `LogisticRegression().fit(X, y)`. Este proyecto implementa el descenso de gradiente, el cálculo del gradiente de la función de pérdida, y la construcción del árbol desde la entropía de Shannon — demostrando comprensión matemática real.

---

## 🗂️ Estructura

```
credit_risk/
│
├── data/
│   └── credito.db                    # SQLite: 20,000 clientes, 3 tablas
│
├── src/
│   ├── 01_generate_database.py       # Generador con distribuciones estadísticas
│   ├── 02_ml_models.py               # Regresión Logística + Árbol de Decisión
│   └── 03_visualization.py           # Dashboard matplotlib
│
├── output/
│   ├── model_data.json               # Pesos θ, métricas, curvas ROC
│   ├── predicciones_test.csv         # Predicciones sobre 3,000 registros de test
│   └── dashboard_credito.png         # Dashboard visual
│
├── web/
│   └── simulador.html                # 🌐 Simulador interactivo — abre en navegador
│
└── README.md
```

---

## 🧮 Algoritmos Implementados

### ML1 — Regresión Logística con Descenso de Gradiente

**Función sigmoide** (mapeo ℝ → (0,1)):
```
σ(z) = 1 / (1 + e^{-z})    donde z = Xθ + b
```

**Función de pérdida** (Binary Cross-Entropy):
```
L(θ) = -1/n · Σᵢ [yᵢ · log(σ(zᵢ)) + (1 - yᵢ) · log(1 - σ(zᵢ))]
```

**Gradiente analítico exacto:**
```
∂L/∂θ = (1/n) · Xᵀ(ŷ - y)
∂L/∂b = (1/n) · Σ(ŷᵢ - yᵢ)
```

**Actualización con regularización L2:**
```
θ ← θ - α · (∂L/∂θ + λθ/n)
```

Incluye: Mini-batch SGD, Xavier initialization, Early stopping por validación.

**Materias:** Cálculo (derivación), Álgebra Lineal (producto matricial), Probabilidad (MLE)

---

### ML2 — Árbol de Decisión con Entropía de Shannon

**Entropía de un nodo:**
```
H(S) = -Σ pᵢ · log₂(pᵢ)
```

**Ganancia de información:**
```
IG(S, A) = H(S) - Σᵥ (|Sᵥ| / |S|) · H(Sᵥ)
```

El árbol elige en cada nodo el atributo A que maximiza IG. El split point es el punto medio entre valores únicos consecutivos.

**Materias:** Teoría de la Información, Algorítmica (recursión), Combinatoria

---

### Generación de Datos

El dataset sintético usa modelos probabilísticos reales:

| Variable | Distribución | Justificación |
|---|---|---|
| Ingresos | Log-normal | Siempre positivo, asimetría positiva real |
| Utilización | Beta(2,5) | Valores en [0,1], sesgo hacia valores bajos |
| Historial pagos | Cadena de Markov | Dependencia temporal entre meses |
| Score buró | Mezcla de Gaussianas | 3 segmentos: malo/regular/bueno |

---

## 🌐 Simulador Web Interactivo

Abre `web/simulador.html` directamente en tu navegador — **sin servidor, sin instalación**.

El modelo está embebido como JavaScript: los pesos θ entrenados en Python se ejecutan en el navegador con la misma función sigmoide. Muestra:
- Gauge visual de probabilidad de incumplimiento
- Desglose matemático de cada contribución θᵢ · xᵢ
- Comparación entre Regresión Logística y Árbol de Decisión

---

## 📊 Resultados

| Modelo | Precisión | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|
| **Reg. Logística** | 0.4623 | 0.2719 | 0.3424 | 0.6341 |
| Árbol de Decisión | 0.4249 | 0.2820 | 0.3390 | 0.6143 |

> **Contexto:** Detección de fraude en datos no balanceados (34.6% incumplimiento) sin etiquetado externo. La Regresión Logística supera al Árbol en AUC-ROC, lo que confirma que para relaciones lineales en el espacio de features, el modelo paramétrico es superior.

---

## ▶️ Ejecución

```bash
# Generar base de datos
python3 src/01_generate_database.py

# Entrenar modelos (genera output/model_data.json)
python3 src/02_ml_models.py

# Dashboard visual
python3 src/03_visualization.py

# Simulador web → solo abrir en navegador
open web/simulador.html
```

---

## 🔗 Relación con Proyecto 1

| Aspecto | Proyecto 1 (Anomalías) | Proyecto 2 (Riesgo) |
|---|---|---|
| Paradigma ML | No supervisado | Supervisado |
| Algoritmos | Z-Score, Mahalanobis, IF | Reg. Logística, Árbol |
| Datos | Transacciones (25K) | Clientes (20K) |
| Output | Score de anomalía | Probabilidad de default |
| Extra | Dashboard matplotlib | Simulador web interactivo |

Juntos demuestran amplitud técnica: desde detección de patrones hasta predicción probabilística.

---

## 👤 Autor

**[Tu Nombre]**  
Licenciatura en Matemática Algorítmica  
Escuela Superior de Física y Matemáticas — IPN  
[LinkedIn] | [GitHub] | [Email]
