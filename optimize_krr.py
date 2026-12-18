"""Optimización de hiperparámetros del Kernel Ridge Regressor (ICMD, top-10 series).

Esquema:
  - Objetivo: Cantidad_Neta mensual (las 10 series de continuidad 100%, las
    mismas que el notebook exporta en `series_prioritarias.json`).
  - Horizonte h=1; hold-out = últimos 6 meses (2024-09 a 2025-02).
  - Dos arquitecturas: modelo GLOBAL (pooled, 10 series) y modelo POR SERIE.
  - Se optimizan conjuntamente cuatro decisiones:
      (a) conjunto de características (corto / estacional / extendido),
      (b) transformación log1p del objetivo,
      (c) parametrización en nivel y[t] o en diferencia y[t]-y[t-1],
      (d) hiperparámetros del KRR (kernel, alpha, gamma, degree, coef0).
  - Selección por MAE de validación cruzada temporal (TimeSeriesSplit expansivo),
    siempre medido en UNIDADES ORIGINALES para que todas las configuraciones
    sean comparables entre sí.
  - Se contrastan tres líneas base: naive, naive estacional y media móvil de 12.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "salidas"
N_TEST = 6
MAX_LAG = 12


@dataclass(frozen=True)
class Config:
    nombre: str
    lags: tuple[int, ...]
    ventanas: tuple[int, ...]
    estacional: bool
    log: bool
    diff: bool


# Combinaciones evaluadas. Se excluye log+diferencia a propósito: varias series
# tocan valores cercanos a cero y la diferencia de logaritmos allí explota,
# produciendo predicciones inestables (MASE > 5 en pruebas preliminares).
CONFIGS: tuple[Config, ...] = tuple(
    Config(f"{nombre}{'_log' if log else ''}{'_diff' if diff else '_nivel'}",
           lags, ventanas, estacional, log, diff)
    for nombre, lags, ventanas, estacional in (
        ("corto", (1, 2, 3), (3,), False),
        ("estacional", (1, 2, 3, 12), (3, 12), True),
        ("extendido", (1, 2, 3, 4, 5, 6, 12), (3, 6, 12), True),
    )
    for log, diff in ((False, False), (True, False), (False, True))
)


# --------------------------------------------------------------------------- #
# Ingeniería de características
# --------------------------------------------------------------------------- #
def construir_matriz(serie: pd.Series, cfg: Config) -> pd.DataFrame:
    """Matriz supervisada para h=1.

    Devuelve columnas de características, `y` (objetivo en el espacio del modelo)
    y `ancla` (= y[t-1] en ese mismo espacio), que permite reconstruir el nivel
    cuando la parametrización es en diferencias. No se incluye una tendencia
    lineal: un método kernel no extrapola fuera del rango visto en train.
    """
    y = serie.astype(float)
    if cfg.log:
        y = np.log1p(y.clip(lower=0))
    tabla = pd.DataFrame({"y": y}, index=serie.index)
    for lag in cfg.lags:
        tabla[f"lag_{lag}"] = tabla["y"].shift(lag)
    for v in cfg.ventanas:
        tabla[f"media_{v}"] = tabla["y"].shift(1).rolling(v).mean()
    tabla["dif_1"] = tabla["y"].shift(1) - tabla["y"].shift(2)
    tabla["dif_2"] = tabla["y"].shift(2) - tabla["y"].shift(3)
    if cfg.estacional:
        mes = tabla.index.month.to_numpy()
        tabla["mes_sin"] = np.sin(2 * np.pi * mes / 12)
        tabla["mes_cos"] = np.cos(2 * np.pi * mes / 12)
    tabla["ancla"] = tabla["y"].shift(1)
    return tabla.iloc[MAX_LAG:].dropna()


def nombres_features(tabla: pd.DataFrame) -> list[str]:
    return [c for c in tabla.columns if c not in ("y", "ancla")]


# Las cuatro últimas columnas de X no son características: viajan pegadas a la
# matriz solo para que el scorer pueda reconstruir el nivel en unidades reales
# dentro de cada pliegue de la validación cruzada.
N_EXTRAS = 4  # ancla, mu, sd, techo


class DescartarExtras(BaseEstimator, TransformerMixin):
    """Quita las columnas auxiliares antes de escalar y ajustar el KRR."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, :-N_EXTRAS]


def pipeline() -> Pipeline:
    return Pipeline([("extras", DescartarExtras()),
                     ("esc", StandardScaler()),
                     ("krr", KernelRidge())])


# --------------------------------------------------------------------------- #
# Reconstrucción del nivel y scorer en unidades originales
# --------------------------------------------------------------------------- #
def a_nivel(objetivo: np.ndarray, extras: np.ndarray, cfg: Config) -> np.ndarray:
    """Deshace estandarización, diferenciación y log para volver a unidades.

    `extras` son las columnas auxiliares [ancla, mu, sd, techo]. El techo acota
    la predicción a un rango plausible: un kernel polinómico puede dispararse
    fuera del soporte de entrenamiento y una sola predicción absurda arruina el
    MAE de toda la serie.
    """
    ancla, mu, sd, techo = (extras[:, 0], extras[:, 1], extras[:, 2], extras[:, 3])
    valores = objetivo * sd + mu
    if cfg.diff:
        valores = valores + ancla
    if cfg.log:
        valores = np.expm1(np.clip(valores, None, 700))
    return np.clip(valores, 0, techo)


def separar_extras(X: np.ndarray) -> np.ndarray:
    return np.asarray(X)[:, -N_EXTRAS:]


def crear_scorer(cfg: Config):
    def scorer(estimador, X, y):
        extras = separar_extras(X)
        pred = a_nivel(estimador.predict(X), extras, cfg)
        real = a_nivel(np.asarray(y), extras, cfg)
        return -float(np.mean(np.abs(real - pred)))
    return scorer


# --------------------------------------------------------------------------- #
# Métricas de evaluación
# --------------------------------------------------------------------------- #
def metricas(y: np.ndarray, p: np.ndarray, y_train: np.ndarray, m: int = 12) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = y - p
    mae = float(np.mean(np.abs(err)))
    no_cero = y != 0
    den = (np.abs(y) + np.abs(p)) / 2
    var = np.var(y)
    esc_naive = np.mean(np.abs(np.diff(y_train)))
    esc_est = np.mean(np.abs(y_train[m:] - y_train[:-m])) if len(y_train) > m else np.nan
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err[no_cero] / y[no_cero])) * 100) if no_cero.any() else np.nan,
        "sMAPE_%": float(np.mean(np.abs(err[den > 0]) / den[den > 0]) * 100) if (den > 0).any() else np.nan,
        "R2": float(1 - np.mean(err ** 2) / var) if var > 0 else np.nan,
        "MASE": float(mae / esc_naive) if esc_naive > 0 else np.nan,
        "MASE_estacional": float(mae / esc_est) if esc_est and esc_est > 0 else np.nan,
        "sesgo_medio": float(np.mean(err)),
        "sesgo_%": float(np.mean(err) / np.mean(np.abs(y)) * 100) if np.mean(np.abs(y)) else np.nan,
    }


# --------------------------------------------------------------------------- #
# Rejilla del KRR
# --------------------------------------------------------------------------- #
ALPHAS = [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
GAMMAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def rejilla() -> list[dict]:
    return [
        {"krr__kernel": ["linear"], "krr__alpha": ALPHAS},
        {"krr__kernel": ["rbf"], "krr__alpha": ALPHAS, "krr__gamma": GAMMAS},
        {"krr__kernel": ["laplacian"], "krr__alpha": ALPHAS, "krr__gamma": GAMMAS},
        {"krr__kernel": ["poly"], "krr__alpha": ALPHAS,
         "krr__gamma": [1e-3, 1e-2, 1e-1, 1.0], "krr__degree": [2, 3],
         "krr__coef0": [0.0, 1.0]},
    ]


def limpiar(params: dict) -> dict:
    return {k.replace("krr__", ""): v for k, v in params.items()}


COMPLEJIDAD_KERNEL = {"linear": 0, "poly": 1, "rbf": 2, "laplacian": 3}


def seleccionar_1se(bus: GridSearchCV) -> tuple[dict, float]:
    """Regla de 1 error estándar: el modelo más simple estadísticamente empatado.

    Con 44 observaciones de entrenamiento y ~385 candidatos, quedarse con el
    mínimo puntual del CV selecciona ruido. Entre todos los candidatos que caen
    dentro de un error estándar del mejor, se prefiere el más regularizado (alpha
    mayor) y el kernel más simple.
    """
    res = bus.cv_results_
    medias = res["mean_test_score"]
    i_mejor = int(np.argmax(medias))
    error_std = res["std_test_score"][i_mejor] / np.sqrt(bus.n_splits_)
    umbral = medias[i_mejor] - error_std

    candidatos = [i for i in range(len(medias)) if medias[i] >= umbral]
    def orden(i: int):
        p = res["params"][i]
        return (-p["krr__alpha"],
                COMPLEJIDAD_KERNEL[p["krr__kernel"]] + 0.5 * (p.get("krr__degree", 2) - 2))
    elegido = min(candidatos, key=orden)
    return res["params"][elegido], -float(medias[elegido])


# --------------------------------------------------------------------------- #
# Líneas base
# --------------------------------------------------------------------------- #
def lineas_base(series: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for nombre, fn in (
        ("Naive (y[t-1])", lambda y: y[-N_TEST - 1:-1]),
        ("Naive estacional (y[t-12])", lambda y: y[-N_TEST - 12:-12]),
        ("Media móvil 12", lambda y: np.repeat(y[-N_TEST - 12:-N_TEST].mean(), N_TEST)),
    ):
        acumulado = [metricas(series[c].to_numpy(float)[-N_TEST:],
                              fn(series[c].to_numpy(float)),
                              series[c].to_numpy(float)[:-N_TEST])
                     for c in series.columns]
        filas.append({"modelo": nombre,
                      **{k: float(np.nanmean([a[k] for a in acumulado])) for k in acumulado[0]}})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- #
# Modelos POR SERIE
# --------------------------------------------------------------------------- #
def preparar_serie(serie: pd.Series, cfg: Config):
    """Matriz X (con las 4 columnas auxiliares al final) y objetivo estandarizado."""
    tabla = construir_matriz(serie, cfg)
    cols = nombres_features(tabla)
    objetivo = (tabla["y"] - tabla["ancla"] if cfg.diff else tabla["y"]).to_numpy()
    obj_tr = objetivo[:-N_TEST]
    mu, sd = float(obj_tr.mean()), float(obj_tr.std() or 1.0)

    n = len(tabla)
    techo = 1.5 * float(serie.to_numpy(float)[:-N_TEST].max())
    extras = np.column_stack([tabla["ancla"].to_numpy(),
                              np.full(n, mu), np.full(n, sd), np.full(n, techo)])
    X = np.column_stack([tabla[cols].to_numpy(), extras])
    return tabla, cols, X, (objetivo - mu) / sd


def optimizar_por_serie(series: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    filas, mejores = [], {}
    for codigo in series.columns:
        mejor = None
        for cfg in CONFIGS:
            _, cols, X, objetivo = preparar_serie(series[codigo], cfg)
            bus = GridSearchCV(pipeline(), rejilla(), scoring=crear_scorer(cfg),
                               cv=TimeSeriesSplit(n_splits=6, test_size=2), n_jobs=-1)
            bus.fit(X[:-N_TEST], objetivo[:-N_TEST])
            params, cv = seleccionar_1se(bus)
            if mejor is None or cv < mejor["cv"]:
                est = pipeline().set_params(**params).fit(X[:-N_TEST], objetivo[:-N_TEST])
                mejor = {"cv": cv, "cfg": cfg, "est": est,
                         "params": limpiar(params), "cols": cols, "X": X}

        cfg, X = mejor["cfg"], mejor["X"]
        pred = a_nivel(mejor["est"].predict(X[-N_TEST:]), separar_extras(X[-N_TEST:]), cfg)
        y_raw = series[codigo].to_numpy(float)[MAX_LAG:][-len(X):]
        m = metricas(y_raw[-N_TEST:], pred, y_raw[:-N_TEST])

        mejores[codigo] = {"config": cfg.nombre, **mejor["params"]}
        filas.append({"codigo_producto": codigo, "config": cfg.nombre,
                      "cv_MAE": mejor["cv"], **mejor["params"], **m})
        print(f"  {codigo:14s} {cfg.nombre:20s} {str(mejor['params']):74s} "
              f"MAE={m['MAE']:>9,.0f}  MASE={m['MASE']:.3f}  R2={m['R2']:7.3f}")
    return pd.DataFrame(filas), mejores


# --------------------------------------------------------------------------- #
# Modelo GLOBAL (pooled)
# --------------------------------------------------------------------------- #
def armar_pool(series: pd.DataFrame, cfg: Config):
    """Apila las 10 series normalizando cada una con su media/desv. de train.

    Las columnas de nivel se centran y escalan; las de diferencia solo se
    escalan (no llevan offset). Así las diez series viven en una escala común y
    un solo kernel las cubre. Las columnas auxiliares guardan mu, sd y techo de
    la serie de origen, de modo que el scorer reconstruye unidades reales.
    """
    bloques, escalas = [], {}
    columnas_dif = ("dif_1", "dif_2")
    for i, codigo in enumerate(series.columns):
        tabla = construir_matriz(series[codigo], cfg)
        nivel_tr = tabla["y"].to_numpy()[:-N_TEST]
        mu, sd = float(nivel_tr.mean()), float(nivel_tr.std() or 1.0)
        escalas[codigo] = (mu, sd)

        bloque = pd.DataFrame(index=tabla.index)
        for c in nombres_features(tabla):
            if c in columnas_dif:
                bloque[c] = tabla[c] / sd
            elif c in ("mes_sin", "mes_cos"):
                bloque[c] = tabla[c]
            else:
                bloque[c] = (tabla[c] - mu) / sd
        for j in range(len(series.columns)):
            bloque[f"prod_{j}"] = float(i == j)

        y_std = (tabla["y"] - mu) / sd
        ancla_std = (tabla["ancla"] - mu) / sd
        bloque["objetivo"] = (y_std - ancla_std) if cfg.diff else y_std
        # a_nivel calcula obj*sd + mu (+ ancla): el ancla debe ir sin centrar.
        bloque["_ancla"] = ancla_std * sd
        bloque["_mu"] = mu
        bloque["_sd"] = sd
        bloque["_techo"] = 1.5 * float(series[codigo].to_numpy(float)[:-N_TEST].max())
        bloque["codigo"] = codigo
        bloque["mes"] = tabla.index
        bloque["fold"] = ["train"] * (len(tabla) - N_TEST) + ["test"] * N_TEST
        bloques.append(bloque)

    pool = (pd.concat(bloques, ignore_index=True)
            .sort_values("mes", kind="stable").reset_index(drop=True))
    cols = [c for c in pool.columns
            if not c.startswith("_") and c not in ("objetivo", "codigo", "mes", "fold")]
    return pool, escalas, cols


def matriz_pool(bloque: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.column_stack([bloque[cols].to_numpy(),
                            bloque[["_ancla", "_mu", "_sd", "_techo"]].to_numpy()])


def optimizar_global(series: pd.DataFrame) -> tuple[dict, pd.DataFrame, float]:
    mejor = None
    for cfg in CONFIGS:
        pool, escalas, cols = armar_pool(series, cfg)
        tr = pool[pool["fold"] == "train"]
        bus = GridSearchCV(pipeline(), rejilla(), scoring=crear_scorer(cfg),
                           cv=TimeSeriesSplit(n_splits=6, test_size=2 * len(series.columns)),
                           n_jobs=-1)
        X_tr, y_tr = matriz_pool(tr, cols), tr["objetivo"].to_numpy()
        bus.fit(X_tr, y_tr)
        params, cv = seleccionar_1se(bus)
        print(f"  config {cfg.nombre:22s} CV MAE={cv:>10,.0f}  {limpiar(params)}")
        if mejor is None or cv < mejor["cv"]:
            mejor = {"cv": cv, "cfg": cfg,
                     "est": pipeline().set_params(**params).fit(X_tr, y_tr),
                     "params": limpiar(params), "pool": pool, "cols": cols}

    cfg, pool, cols = mejor["cfg"], mejor["pool"], mejor["cols"]
    te = pool[pool["fold"] == "test"]
    X_te = matriz_pool(te, cols)
    pred = a_nivel(mejor["est"].predict(X_te), separar_extras(X_te), cfg)

    filas = []
    for codigo in series.columns:
        mask = (te["codigo"] == codigo).to_numpy()
        y_raw = series[codigo].to_numpy(float)[MAX_LAG:]
        m = metricas(y_raw[-N_TEST:], pred[mask], y_raw[:-N_TEST])
        filas.append({"codigo_producto": codigo, **m})
        print(f"  {codigo:14s} MAE={m['MAE']:>9,.0f}  MASE={m['MASE']:.3f}  R2={m['R2']:7.3f}")

    print(f"\n  GLOBAL -> config='{cfg.nombre}'  {mejor['params']}  "
          f"(CV MAE={mejor['cv']:,.0f})")
    return {"config": cfg.nombre, **mejor["params"]}, pd.DataFrame(filas), mejor["cv"]


def main() -> None:
    series = pd.read_csv(SALIDA / "series_top10.csv", index_col="mes", parse_dates=True)
    print(f"Series: {series.shape[1]} productos x {series.shape[0]} meses "
          f"({series.index.min():%Y-%m} a {series.index.max():%Y-%m})")
    print(f"Hold-out: últimos {N_TEST} meses "
          f"({series.index[-N_TEST]:%Y-%m} a {series.index[-1]:%Y-%m})")
    print(f"Configuraciones evaluadas: {len(CONFIGS)}\n")

    print("=== LÍNEAS BASE ===")
    base = lineas_base(series)
    print(base[["modelo", "MAE", "RMSE", "sMAPE_%", "MASE", "R2"]].to_string(index=False))

    print("\n=== MODELO GLOBAL (pooled) ===")
    params_global, met_global, cv_global = optimizar_global(series)

    print("\n=== MODELOS POR SERIE ===")
    met_serie, mejores_serie = optimizar_por_serie(series)

    # La media queda dominada por las series de mayor escala y por rupturas
    # estructurales; la mediana describe mejor el comportamiento típico.
    def resumir(nombre: str, tabla: pd.DataFrame) -> dict:
        return {"modelo": nombre,
                **{k: tabla[k].mean() for k in ["MAE", "RMSE", "sMAPE_%", "MASE", "R2"]},
                "MAE_mediana": tabla["MAE"].median(),
                "MASE_mediana": tabla["MASE"].median()}

    detalle_base = {nombre: pd.DataFrame([
        metricas(series[c].to_numpy(float)[-N_TEST:], fn(series[c].to_numpy(float)),
                 series[c].to_numpy(float)[:-N_TEST]) for c in series.columns])
        for nombre, fn in (
            ("Naive (y[t-1])", lambda y: y[-N_TEST - 1:-1]),
            ("Naive estacional (y[t-12])", lambda y: y[-N_TEST - 12:-12]),
            ("Media móvil 12", lambda y: np.repeat(y[-N_TEST - 12:-N_TEST].mean(), N_TEST)))}

    resumen = pd.DataFrame(
        [resumir(n, d) for n, d in detalle_base.items()]
        + [resumir("KRR GLOBAL", met_global), resumir("KRR POR SERIE", met_serie)])

    print("\n=== COMPARACIÓN (10 series, hold-out 6 meses) ===")
    print(resumen.to_string(index=False))

    # Diagnóstico: series cuyo nivel se rompe en el hold-out (ningún modelo las acierta).
    quiebres = []
    for c in series.columns:
        y = series[c].to_numpy(float)
        razon = y[-N_TEST:].mean() / (y[:-N_TEST].mean() or 1)
        if razon < 0.5 or razon > 2.0:
            quiebres.append((c, razon))
    if quiebres:
        print("\nRuptura estructural en el hold-out (nivel medio vs. entrenamiento):")
        for c, r in quiebres:
            print(f"  {c}: {r:.0%} del nivel histórico")

    base.to_csv(SALIDA / "metricas_lineas_base.csv", index=False)
    met_global.to_csv(SALIDA / "metricas_global.csv", index=False)
    met_serie.to_csv(SALIDA / "metricas_por_serie.csv", index=False)
    resumen.to_csv(SALIDA / "comparacion_modelos.csv", index=False)
    with open(SALIDA / "mejores_hiperparametros.json", "w", encoding="utf-8") as fh:
        json.dump({"global": params_global, "cv_mae_global": cv_global,
                   "por_serie": mejores_serie}, fh, ensure_ascii=False, indent=2)
    print(f"\nResultados en {SALIDA}")


if __name__ == "__main__":
    main()
