# Pipeline de Carga de Datos para IA

> **Asignatura:** Gestión de Datos para IA  
> **Dataset:** Iris (scikit-learn) — clasificación de 3 especies de flores del género *Iris*

---

## Objetivo del Dataset

Clasificar tres especies de flores del género *Iris* basándose en las medidas morfológicas de sus pétalos y sépalos:

| Especie | target |
|---|---|
| *Iris setosa* | 0 |
| *Iris versicolor* | 1 |
| *Iris virginica* | 2 |

---

## Estructura del Proyecto

```
pipeline_datos/
│
├── pipeline.py          ← Script principal (punto de entrada)
├── requirements.txt     ← Dependencias del proyecto
├── README.md            ← Este archivo
│
├── data/                ← Creada automáticamente
│   └── raw_data.csv     ← Dataset crudo descargado
│
├── output/              ← Creada automáticamente
│   ├── data_final.csv       ← Registros que pasaron TODAS las validaciones
│   └── rejected_records.csv ← Registros que fallaron (con motivo de rechazo)
│
└── logs/                ← Creada automáticamente
    └── process.log      ← Log con fecha, hora, conteos y resumen del pipeline
```

> Las carpetas se crean automáticamente al ejecutar el script.

---

## Requisitos Previos

- Python **3.10** o superior
- Conexión a internet

---

## Instalación y Ejecución en VS Code

### 1. Abrir la carpeta en VS Code

```bash
code pipeline_datos/
```

### 2. Crear entorno virtual

Abre la terminal integrada (**Ctrl + ñ**):

```bash
python -m venv .venv
```

### 3. Activar el entorno

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 4. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 5. Ejecutar

```bash
python pipeline.py
```

---

## Dataset: Iris (scikit-learn)

**Fuente:** repositorio oficial de scikit-learn en GitHub  
`https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/iris.csv`

Los nombres de columna son idénticos a los que expone `sklearn.datasets.load_iris()`:

| Columna | Tipo | Descripción |
|---|---|---|
| `sepal length (cm)` | float | Largo del sépalo en centímetros |
| `sepal width (cm)` | float | Ancho del sépalo en centímetros |
| `petal length (cm)` | float | Largo del pétalo en centímetros |
| `petal width (cm)` | float | Ancho del pétalo en centímetros |
| `target` | int | Especie: **0**=setosa, **1**=versicolor, **2**=virginica |
| `species` *(añadida)* | str | Nombre legible de la especie |

> El CSV crudo tiene una primera fila de metadata (`150,4,setosa,versicolor,virginica`) que el pipeline omite automáticamente con `skiprows=1`.

---

## Etapas del Pipeline

| Etapa | Función | Descripción |
|---|---|---|
| 1 | `descargar_datos()` | Descarga el CSV con `requests` y lo guarda en `data/` |
| 2 | `cargar_csv()` | Lee el CSV con `pandas`, omite la fila de metadata y asigna los nombres de columna |
| 3 | `validar_datos()` | Aplica las 4 reglas de validación |
| 4 | `guardar_resultados()` | Persiste registros limpios y rechazados en `output/` |
| 5 | `generar_reporte()` | Escribe el resumen estadístico en `logs/process.log` |

---

## Reglas de Validación

### Regla 1 — Columnas críticas (no pueden ser nulas)
Todas las columnas deben tener valor: `sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`, `petal width (cm)`, `target`.

### Regla 2 — Validación de tipos de datos numéricos
Las 4 medidas morfológicas deben ser **float**; `target` debe ser un **entero** convertible con `pd.to_numeric()`. Un valor como `"N/A"` o `"?"` produce rechazo.

### Regla 3 — Rangos biológicamente válidos (cm)

| Columna | Mínimo | Máximo |
|---|---|---|
| `sepal length (cm)` | 4.0 | 8.0 |
| `sepal width (cm)` | 1.5 | 5.0 |
| `petal length (cm)` | 0.5 | 8.0 |
| `petal width (cm)` | 0.0 | 3.0 |

### Regla 4 — Target válido
`target` solo acepta los valores enteros **0**, **1** o **2**.

Un registro es **rechazado** si incumple cualquiera de estas reglas. En `rejected_records.csv` se añade la columna `motivo_rechazo` con el detalle exacto del fallo (puede acumular varios motivos separados por `|`).

---

## Ejemplo de Salida del Log

```
2025-05-14 10:23:01 | INFO     | =======================================================
2025-05-14 10:23:01 | INFO     |   PIPELINE DE DATOS - INICIO
2025-05-14 10:23:01 | INFO     | =======================================================
2025-05-14 10:23:01 | INFO     | Iniciando descarga desde: https://raw.githubusercontent.com/...
2025-05-14 10:23:02 | INFO     | Descarga exitosa -> data/raw_data.csv  (4.4 KB)
2025-05-14 10:23:02 | INFO     | CSV cargado: 150 filas x 5 columnas
2025-05-14 10:23:02 | INFO     | Columnas: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)', 'target']
2025-05-14 10:23:02 | INFO     | Validacion completa -> Registros validos: 150 | Registros rechazados: 0
2025-05-14 10:23:02 | INFO     | Registros limpios guardados -> output/data_final.csv
2025-05-14 10:23:02 | INFO     | Registros rechazados guardados -> output/rejected_records.csv
2025-05-14 10:23:02 | INFO     | -------------------------------------------------------
2025-05-14 10:23:02 | INFO     | REPORTE FINAL DEL PIPELINE
2025-05-14 10:23:02 | INFO     | -------------------------------------------------------
2025-05-14 10:23:02 | INFO     |   Total registros      : 150
2025-05-14 10:23:02 | INFO     |   Registros validos    : 150  (100.0 %)
2025-05-14 10:23:02 | INFO     |   Registros rechazados : 0    (0.0 %)
2025-05-14 10:23:02 | INFO     | =======================================================
```