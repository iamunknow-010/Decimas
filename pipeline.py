"""
Pipeline de Carga de Datos para IA
====================================
Dataset : Iris (scikit-learn)
Columnas: sepal length (cm) | sepal width (cm) | petal length (cm) | petal width (cm) | target

Etapas:
  1. Descarga automatica del CSV desde GitHub (scikit-learn oficial)
  2. Validacion de tipos de datos y rangos biologicos
  3. Separacion en registros validos / rechazados
  4. Persistencia en /output/
  5. Generacion de log con metricas del proceso
"""

import logging
import requests
import pandas as pd
from datetime import datetime
from pathlib import Path

# --- Rutas del proyecto -------------------------------------------------------
BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / "data"
OUTPUT_DIR    = BASE_DIR / "output"
LOGS_DIR      = BASE_DIR / "logs"

DATA_FILE     = DATA_DIR   / "raw_data.csv"
CLEAN_FILE    = OUTPUT_DIR / "data_final.csv"
REJECTED_FILE = OUTPUT_DIR / "rejected_records.csv"
LOG_FILE      = LOGS_DIR   / "process.log"

# --- Dataset ------------------------------------------------------------------
DATA_URL = (
    "https://raw.githubusercontent.com/scikit-learn/scikit-learn/"
    "main/sklearn/datasets/data/iris.csv"
)

# Nombres de columna identicos a los de sklearn.datasets.load_iris()
# El CSV crudo NO tiene cabecera propia: la primera fila es metadata y se omite.
IRIS_COLUMNS = [
    "sepal length (cm)",   # Largo del sepalo  - float
    "sepal width (cm)",    # Ancho del sepalo   - float
    "petal length (cm)",   # Largo del petalo   - float
    "petal width (cm)",    # Ancho del petalo   - float
    "target",              # Especie: 0=setosa, 1=versicolor, 2=virginica - int
]

# --- Reglas de validacion -----------------------------------------------------

# Regla 1: estas columnas NO pueden tener valores nulos
CRITICAL_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
    "target",
]

# Regla 2: estas columnas deben ser numericas
#   - Las 4 medidas morfologicas: float
#   - target: entero (0, 1 o 2)
NUMERIC_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
    "target",
]

# Regla 3: rangos biologicamente validos para las medidas morfologicas (cm)
RANGOS_VALIDOS = {
    "sepal length (cm)": (4.0, 8.0),
    "sepal width (cm)":  (1.5, 5.0),
    "petal length (cm)": (0.5, 8.0),
    "petal width (cm)":  (0.0, 3.0),
}

# Regla 4: target solo acepta los enteros 0, 1 o 2
TARGET_VALIDOS = {0, 1, 2}

# Mapa numerico -> nombre de especie (enriquece data_final.csv)
ESPECIE_NOMBRE = {0: "setosa", 1: "versicolor", 2: "virginica"}


# --- 0. Logging ---------------------------------------------------------------
def setup_logging() -> logging.Logger:
    """Configura el logger para archivo (process.log) y consola."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# --- 1. Descarga --------------------------------------------------------------
def descargar_datos(url: str, destino: Path, logger: logging.Logger) -> bool:
    """
    Descarga el CSV desde `url` con requests y lo guarda en `destino`.
    Retorna True si tuvo exito, False en caso contrario.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Iniciando descarga desde: {url}")

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        destino.write_bytes(response.content)
        size_kb = len(response.content) / 1024
        logger.info(f"Descarga exitosa -> {destino}  ({size_kb:.1f} KB)")
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Error durante la descarga: {e}")
        return False


# --- 2. Carga del CSV ---------------------------------------------------------
def cargar_csv(ruta: Path, logger: logging.Logger) -> pd.DataFrame | None:
    """
    Lee el CSV de Iris y devuelve un DataFrame con columnas nombradas.

    Formato especial del archivo:
      Fila 0  -> metadata: '150,4,setosa,versicolor,virginica'  (se omite)
      Filas 1-150 -> datos numericos sin cabecera

    Se salta la fila de metadata con skiprows=1 y se asignan los nombres
    de IRIS_COLUMNS, equivalentes a los de sklearn.datasets.load_iris().
    """
    try:
        df = pd.read_csv(
            ruta,
            header=None,        # el archivo no tiene fila de cabecera propia
            skiprows=1,         # saltar la fila de metadata
            names=IRIS_COLUMNS, # asignar nombres estandar de sklearn
        )
        logger.info(f"CSV cargado: {len(df):,} filas x {len(df.columns)} columnas")
        logger.info(f"Columnas: {list(df.columns)}")
        return df
    except Exception as e:
        logger.error(f"No se pudo leer el CSV: {e}")
        return None


# --- 3. Validacion y limpieza -------------------------------------------------
def validar_datos(
    df: pd.DataFrame, logger: logging.Logger
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aplica 4 reglas de validacion y separa el DataFrame en:
      - df_limpio     : registros que pasan TODAS las reglas
      - df_rechazados : registros que fallan al menos una regla
                        (incluye columna 'motivo_rechazo' para trazabilidad)

    Reglas
    ------
    1. Columnas criticas: ninguna de CRITICAL_COLUMNS puede ser NaN.
    2. Tipos numericos  : NUMERIC_COLUMNS deben convertirse con pd.to_numeric().
                          Las 4 medidas deben ser float; target debe ser int.
    3. Rangos validos   : cada medida morfologica dentro de RANGOS_VALIDOS (cm).
    4. Target valido    : 'target' solo acepta los enteros 0, 1 o 2.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rechazados_idx: set = set()
    motivos: dict = {}

    # Regla 1: nulos en columnas criticas
    for col in CRITICAL_COLUMNS:
        if col not in df.columns:
            logger.warning(f"Columna critica '{col}' no encontrada en el dataset.")
            continue
        for idx in df.index[df[col].isna()]:
            rechazados_idx.add(idx)
            motivos.setdefault(idx, []).append(f"Nulo en columna critica '{col}'")

    # Regla 2: tipo numerico
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        convertido = pd.to_numeric(df[col], errors="coerce")
        no_num = convertido.isna() & df[col].notna()
        for idx in df.index[no_num]:
            rechazados_idx.add(idx)
            motivos.setdefault(idx, []).append(
                f"Tipo invalido en '{col}': se esperaba numerico, "
                f"se encontro '{df.at[idx, col]}'"
            )

    # Regla 3: rangos biologicos validos
    for col, (minv, maxv) in RANGOS_VALIDOS.items():
        if col not in df.columns:
            continue
        valores = pd.to_numeric(df[col], errors="coerce")
        fuera = valores.notna() & ((valores < minv) | (valores > maxv))
        for idx in df.index[fuera]:
            rechazados_idx.add(idx)
            motivos.setdefault(idx, []).append(
                f"'{col}' = {df.at[idx, col]} fuera del rango valido "
                f"[{minv}, {maxv}] cm"
            )

    # Regla 4: target valido (entero 0, 1 o 2)
    if "target" in df.columns:
        target_num = pd.to_numeric(df["target"], errors="coerce")
        invalidos = target_num.notna() & ~target_num.isin(TARGET_VALIDOS)
        for idx in df.index[invalidos]:
            rechazados_idx.add(idx)
            motivos.setdefault(idx, []).append(
                f"'target' = {df.at[idx, 'target']} no es un entero "
                f"valido {TARGET_VALIDOS}"
            )

    # Separar registros
    mask          = df.index.isin(rechazados_idx)
    df_rechazados = df[mask].copy()
    df_limpio     = df[~mask].copy()

    # Columna de trazabilidad en los rechazados
    df_rechazados["motivo_rechazo"] = [
        " | ".join(motivos.get(i, ["Desconocido"])) for i in df_rechazados.index
    ]

    # Forzar tipos correctos en el df limpio
    medidas = ["sepal length (cm)", "sepal width (cm)",
               "petal length (cm)", "petal width (cm)"]
    for col in medidas:
        if col in df_limpio.columns:
            df_limpio[col] = pd.to_numeric(df_limpio[col], errors="coerce").astype(float)

    if "target" in df_limpio.columns:
        df_limpio["target"] = (
            pd.to_numeric(df_limpio["target"], errors="coerce").astype(int)
        )
        # Columna legible con el nombre de la especie
        df_limpio["species"] = df_limpio["target"].map(ESPECIE_NOMBRE)

    logger.info(
        f"Validacion completa -> "
        f"Registros validos: {len(df_limpio):,} | "
        f"Registros rechazados: {len(df_rechazados):,}"
    )
    return df_limpio, df_rechazados


# --- 4. Persistencia ----------------------------------------------------------
def guardar_resultados(
    df_limpio: pd.DataFrame,
    df_rechazados: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    """
    Guarda los registros validos en data_final.csv y los rechazados
    en rejected_records.csv, ambos dentro de /output/.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_limpio.to_csv(CLEAN_FILE, index=False, encoding="utf-8")
    logger.info(f"Registros limpios guardados -> {CLEAN_FILE}")
    df_rechazados.to_csv(REJECTED_FILE, index=False, encoding="utf-8")
    logger.info(f"Registros rechazados guardados -> {REJECTED_FILE}")


# --- 5. Reporte final ---------------------------------------------------------
def generar_reporte(
    total: int,
    validos: int,
    rechazados: int,
    inicio: datetime,
    logger: logging.Logger,
) -> None:
    """Escribe un bloque de resumen estadistico al log."""
    duracion  = (datetime.now() - inicio).total_seconds()
    sep = "-" * 55
    logger.info(sep)
    logger.info("REPORTE FINAL DEL PIPELINE")
    logger.info(sep)
    logger.info(f"  Fecha/hora de inicio : {inicio.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Duracion total       : {duracion:.2f} s")
    logger.info(f"  Total registros      : {total:,}")
    logger.info(f"  Registros validos    : {validos:,}  ({validos/total*100:.1f} %)")
    logger.info(f"  Registros rechazados : {rechazados:,}  ({rechazados/total*100:.1f} %)")
    logger.info(f"  Archivo limpio       : {CLEAN_FILE}")
    logger.info(f"  Archivo rechazados   : {REJECTED_FILE}")
    logger.info(f"  Log del proceso      : {LOG_FILE}")
    logger.info(sep)


# --- Punto de entrada ---------------------------------------------------------
def main() -> None:
    inicio = datetime.now()
    logger = setup_logging()

    logger.info("=" * 55)
    logger.info("  PIPELINE DE DATOS - INICIO")
    logger.info("=" * 55)

    # Etapa 1: Descarga
    if not descargar_datos(DATA_URL, DATA_FILE, logger):
        logger.error("Abortando pipeline: fallo en la descarga.")
        return

    # Etapa 2: Carga
    df = cargar_csv(DATA_FILE, logger)
    if df is None:
        logger.error("Abortando pipeline: fallo al leer el CSV.")
        return

    total = len(df)

    # Etapa 3: Validacion y limpieza
    df_limpio, df_rechazados = validar_datos(df, logger)

    # Etapa 4: Persistencia
    guardar_resultados(df_limpio, df_rechazados, logger)

    # Etapa 5: Reporte
    generar_reporte(total, len(df_limpio), len(df_rechazados), inicio, logger)

    logger.info("  PIPELINE FINALIZADO CORRECTAMENTE")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
