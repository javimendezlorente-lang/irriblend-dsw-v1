"""
irriblend_timeseries.py
=======================
Módulo de Series Temporales para irriblend-dsw-v1
Autor: Refactorización colaborativa — fork experimental

Propósito:
    Proveer al modelo de balance de masa un flujo discretizado de
    evapotranspiración (ET) y variables climáticas para pasar de
    simulaciones estáticas a simulaciones dinámicas (diarias/decadales/mensuales).

Dependencias:
    numpy, pandas, scipy, matplotlib
    (geopandas opcional, requerido en Fase 2 — integración espacial)

Integración con el modelo principal:
    from irriblend_timeseries import TimeSeriesLoader, compute_etc
    ts = TimeSeriesLoader("climate_data.xlsx")
    time_series_df = ts.get_daily_etc(crop="maiz", kc_stage="mid")
    read_input_and_run_simulation(user_input_xlsx, time_series_df=time_series_df)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import warnings


# ---------------------------------------------------------------------------
# 1. CONSTANTES AGRONÓMICAS
# ---------------------------------------------------------------------------

# Coeficientes de cultivo Kc estándar (FAO-56, Tabla 12)
# Estructura: {cultivo: {"ini": Kc_ini, "mid": Kc_mid, "end": Kc_end}}
KC_FAO56: dict[str, dict[str, float]] = {
    "maiz":       {"ini": 0.30, "mid": 1.20, "end": 0.60},
    "trigo":      {"ini": 0.30, "mid": 1.15, "end": 0.40},
    "girasol":    {"ini": 0.35, "mid": 1.10, "end": 0.35},
    "algodón":    {"ini": 0.35, "mid": 1.15, "end": 0.70},
    "tomate":     {"ini": 0.60, "mid": 1.15, "end": 0.80},
    "vid":        {"ini": 0.30, "mid": 0.85, "end": 0.45},
    "olivo":      {"ini": 0.65, "mid": 0.70, "end": 0.65},
    "cesped":     {"ini": 0.90, "mid": 1.00, "end": 0.95},
}

# Pasos temporales soportados
VALID_TIMESTEPS = ("daily", "decadal", "monthly")


# ---------------------------------------------------------------------------
# 2. CÁLCULO DE ET₀ — MÉTODO HARGREAVES-SAMANI (simplificado)
#    Útil cuando no hay datos de humedad/viento (común en datos agronómicos
#    de campo en España). Para mayor precisión usar Penman-Monteith (FAO-56).
# ---------------------------------------------------------------------------

def compute_et0_hargreaves(
    tmax: np.ndarray | pd.Series,
    tmin: np.ndarray | pd.Series,
    ra: np.ndarray | pd.Series,
) -> np.ndarray:
    """
    Calcula la evapotranspiración de referencia ET₀ por Hargreaves-Samani.

    ET₀ = 0.0023 · Ra · (Tmean + 17.8) · (Tmax - Tmin)^0.5

    Parámetros
    ----------
    tmax : array-like
        Temperatura máxima diaria [°C]
    tmin : array-like
        Temperatura mínima diaria [°C]
    ra : array-like
        Radiación extraterrestre diaria [MJ m⁻² día⁻¹]
        (puede calcularse con `compute_ra_extraterrestrial`)

    Retorna
    -------
    np.ndarray
        ET₀ en mm/día

    Referencias
    -----------
    Hargreaves & Samani (1985). Reference crop evapotranspiration from temperature.
    Allen et al. (1998). FAO-56 Irrigation and Drainage Paper No. 56.
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    ra   = np.asarray(ra,   dtype=float)

    tmean = (tmax + tmin) / 2.0
    td    = np.clip(tmax - tmin, 0, None)  # diferencia térmica, no negativa

    et0 = 0.0023 * ra * (tmean + 17.8) * np.sqrt(td)
    return np.clip(et0, 0, None)


def compute_ra_extraterrestrial(
    doy: np.ndarray | pd.Series,
    lat_deg: float,
) -> np.ndarray:
    """
    Radiación extraterrestre Ra [MJ m⁻² día⁻¹] según FAO-56, Ec. 21.

    Parámetros
    ----------
    doy : array-like
        Día del año (1–365)
    lat_deg : float
        Latitud en grados decimales (positivo Norte)

    Retorna
    -------
    np.ndarray
        Ra en MJ m⁻² día⁻¹
    """
    doy   = np.asarray(doy, dtype=float)
    lat_r = np.deg2rad(lat_deg)

    dr    = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)          # distancia relativa Tierra-Sol
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)       # declinación solar [rad]
    ws    = np.arccos(-np.tan(lat_r) * np.tan(delta))           # ángulo horario al amanecer [rad]

    Gsc = 0.0820  # constante solar [MJ m⁻² min⁻¹]

    ra = (24 * 60 / np.pi) * Gsc * dr * (
        ws * np.sin(lat_r) * np.sin(delta)
        + np.cos(lat_r) * np.cos(delta) * np.sin(ws)
    )
    return np.clip(ra, 0, None)


# ---------------------------------------------------------------------------
# 3. CÁLCULO DE ETc (ET DEL CULTIVO)
# ---------------------------------------------------------------------------

def compute_etc(
    et0: np.ndarray | pd.Series,
    crop: str,
    kc_stage: str = "mid",
    kc_custom: Optional[float] = None,
) -> np.ndarray:
    """
    Calcula la evapotranspiración del cultivo ETc = Kc · ET₀.

    Parámetros
    ----------
    et0 : array-like
        ET de referencia en mm/día
    crop : str
        Nombre del cultivo (ver KC_FAO56). Case-insensitive.
    kc_stage : str
        Etapa fenológica: 'ini', 'mid', 'end'
    kc_custom : float, opcional
        Si se provee, sobreescribe el Kc tabulado.

    Retorna
    -------
    np.ndarray
        ETc en mm/día
    """
    et0 = np.asarray(et0, dtype=float)

    if kc_custom is not None:
        kc = float(kc_custom)
    else:
        crop_key = crop.lower()
        if crop_key not in KC_FAO56:
            raise ValueError(
                f"Cultivo '{crop}' no reconocido. "
                f"Opciones: {list(KC_FAO56.keys())}. "
                f"Usa kc_custom para un Kc específico."
            )
        if kc_stage not in ("ini", "mid", "end"):
            raise ValueError(f"kc_stage debe ser 'ini', 'mid' o 'end'. Recibido: '{kc_stage}'")
        kc = KC_FAO56[crop_key][kc_stage]

    return et0 * kc


# ---------------------------------------------------------------------------
# 4. CARGADOR DE DATOS CLIMÁTICOS
# ---------------------------------------------------------------------------

class TimeSeriesLoader:
    """
    Carga, valida y preprocesa series temporales climáticas desde Excel o CSV.

    Columnas esperadas en el archivo de entrada
    -------------------------------------------
    - date       : fecha (cualquier formato parseable por pandas)
    - tmax       : temperatura máxima [°C]
    - tmin       : temperatura mínima [°C]
    - precip     : precipitación [mm]          (opcional)
    - et0        : ET₀ directa [mm/día]        (opcional; si no existe se calcula)
    - lat        : latitud [°] para cálculo Ra (opcional si et0 está presente)

    Ejemplo de uso
    --------------
    >>> ts = TimeSeriesLoader("climate_data.xlsx")
    >>> df = ts.get_daily_etc(crop="maiz", kc_stage="mid")
    >>> df.head()
    """

    REQUIRED_COLS_BASE  = {"date", "tmax", "tmin"}
    OPTIONAL_COLS       = {"precip", "et0", "lat"}

    def __init__(
        self,
        filepath: str | Path,
        lat_deg: Optional[float] = None,
        sheet_name: str | int = 0,
    ) -> None:
        """
        Parámetros
        ----------
        filepath : str | Path
            Ruta al archivo de datos (.xlsx o .csv)
        lat_deg : float, opcional
            Latitud de la zona [°]. Requerida si el archivo no contiene
            columna 'et0' ni 'lat'.
        sheet_name : str | int
            Hoja Excel a leer (por defecto la primera).
        """
        self.filepath  = Path(filepath)
        self.lat_deg   = lat_deg
        self.sheet_name = sheet_name
        self._df: Optional[pd.DataFrame] = None

        self._load_and_validate()

    # ------------------------------------------------------------------
    # Carga y validación
    # ------------------------------------------------------------------

    def _load_and_validate(self) -> None:
        """Carga el archivo y valida la estructura mínima."""
        path = self.filepath
        if not path.exists():
            raise FileNotFoundError(f"Archivo de clima no encontrado: {path}")

        if path.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(path, sheet_name=self.sheet_name)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            raise ValueError(f"Formato no soportado: '{path.suffix}'. Usar .xlsx o .csv")

        # Normalizar nombres de columna
        df.columns = [c.strip().lower() for c in df.columns]

        missing = self.REQUIRED_COLS_BASE - set(df.columns)
        if missing:
            raise ValueError(
                f"Columnas requeridas ausentes: {missing}. "
                f"El archivo debe contener: {self.REQUIRED_COLS_BASE}"
            )

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        # Detectar y advertir sobre NaN
        nan_counts = df[list(self.REQUIRED_COLS_BASE)].isna().sum()
        if nan_counts.any():
            warnings.warn(
                f"Valores faltantes detectados:\n{nan_counts[nan_counts > 0]}\n"
                "Se aplicará interpolación lineal.",
                UserWarning
            )
            df[list(self.REQUIRED_COLS_BASE)] = (
                df[list(self.REQUIRED_COLS_BASE)]
                .interpolate(method="linear")
                .ffill()
                .bfill()
            )

        self._df = df

    # ------------------------------------------------------------------
    # Cálculo de ET₀
    # ------------------------------------------------------------------

    def _ensure_et0(self) -> None:
        """Calcula ET₀ si no está en el archivo."""
        if "et0" not in self._df.columns:
            lat = self.lat_deg
            if "lat" in self._df.columns:
                lat = self._df["lat"].iloc[0]
            if lat is None:
                raise ValueError(
                    "Latitud requerida para calcular ET₀. "
                    "Pasa lat_deg al constructor o incluye columna 'lat' en el archivo."
                )
            doy = self._df["date"].dt.dayofyear.values
            ra  = compute_ra_extraterrestrial(doy, lat)
            self._df["et0"] = compute_et0_hargreaves(
                self._df["tmax"].values,
                self._df["tmin"].values,
                ra,
            )

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def get_daily_etc(
        self,
        crop: str,
        kc_stage: str = "mid",
        kc_custom: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Retorna DataFrame diario con ET₀ y ETc calculados.

        Columnas del resultado
        ----------------------
        date, tmax, tmin, precip (si existe), et0, etc, kc

        Parámetros
        ----------
        crop : str
            Cultivo objetivo (ver KC_FAO56)
        kc_stage : str
            'ini' | 'mid' | 'end'
        kc_custom : float, opcional
            Kc personalizado

        Retorna
        -------
        pd.DataFrame con índice DatetimeIndex
        """
        self._ensure_et0()

        kc_val = kc_custom if kc_custom is not None else KC_FAO56.get(crop.lower(), {}).get(kc_stage, np.nan)

        df_out = self._df.copy()
        df_out["etc"] = compute_etc(df_out["et0"].values, crop, kc_stage, kc_custom)
        df_out["kc"]  = kc_val
        df_out = df_out.set_index("date")

        return df_out

    def resample(
        self,
        freq: str = "monthly",
        crop: str = "maiz",
        kc_stage: str = "mid",
    ) -> pd.DataFrame:
        """
        Agrega la serie temporal a paso decadal o mensual.

        Parámetros
        ----------
        freq : str
            'decadal' (10 días) | 'monthly' | 'weekly'
        crop : str
            Cultivo para ETc
        kc_stage : str
            Etapa fenológica

        Retorna
        -------
        pd.DataFrame con sumas acumuladas de ET₀, ETc y precip
        """
        freq_map = {
            "monthly": "ME",
            "decadal": "10D",
            "weekly":  "W",
        }
        if freq not in freq_map:
            raise ValueError(f"freq debe ser uno de {list(freq_map.keys())}")

        df_daily = self.get_daily_etc(crop=crop, kc_stage=kc_stage)
        agg_cols  = {
            "et0":  "sum",
            "etc":  "sum",
        }
        if "precip" in df_daily.columns:
            agg_cols["precip"] = "sum"

        return df_daily.resample(freq_map[freq]).agg(agg_cols).round(2)

    def summary_stats(self, crop: str = "maiz", kc_stage: str = "mid") -> pd.DataFrame:
        """Estadísticas descriptivas de ET₀ y ETc."""
        df = self.get_daily_etc(crop=crop, kc_stage=kc_stage)
        return df[["et0", "etc"]].describe().round(3)

    @property
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Rango de fechas del dataset."""
        return self._df["date"].min(), self._df["date"].max()

    @property
    def n_days(self) -> int:
        """Número de días en el dataset."""
        return len(self._df)


# ---------------------------------------------------------------------------
# 5. INTEGRACIÓN CON LA FUNCIÓN PRINCIPAL DEL MODELO
# ---------------------------------------------------------------------------

def attach_timeseries_to_simulation(
    simulation_df: pd.DataFrame,
    time_series_df: pd.DataFrame,
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Fusiona el DataFrame de simulación de parcelas con la serie temporal climática.

    Permite que cada fila de la simulación (una parcela en un instante)
    incorpore ET₀ y ETc del día correspondiente.

    Parámetros
    ----------
    simulation_df : pd.DataFrame
        Output del modelo irriblend con columna de fecha
    time_series_df : pd.DataFrame
        Output de TimeSeriesLoader.get_daily_etc() (índice DatetimeIndex)
    date_col : str
        Nombre de la columna de fecha en simulation_df

    Retorna
    -------
    pd.DataFrame
        simulation_df enriquecido con columnas et0, etc, kc
    """
    sim = simulation_df.copy()
    sim[date_col] = pd.to_datetime(sim[date_col])

    ts = time_series_df[["et0", "etc", "kc"]].copy()
    ts.index.name = date_col

    merged = sim.merge(ts, left_on=date_col, right_index=True, how="left")

    n_unmatched = merged["et0"].isna().sum()
    if n_unmatched > 0:
        warnings.warn(
            f"{n_unmatched} filas de simulación no encontraron fecha en la serie climática. "
            "Revisa el rango de fechas del dataset climático.",
            UserWarning
        )
    return merged


# ---------------------------------------------------------------------------
# 6. EJEMPLO DE USO / SMOKE TEST
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import io

    # Generar datos sintéticos de prueba (365 días)
    rng   = pd.date_range("2023-01-01", periods=365, freq="D")
    np.random.seed(42)

    # Simular clima mediterráneo semi-árido (e.g., Murcia)
    tmax_synth = 15 + 15 * np.sin(2 * np.pi * (rng.dayofyear - 80) / 365) + np.random.normal(0, 2, 365)
    tmin_synth = tmax_synth - (8 + 4 * np.sin(2 * np.pi * rng.dayofyear / 365))
    prec_synth = np.random.exponential(scale=2, size=365)
    prec_synth[prec_synth < 1.5] = 0  # umbral mínimo

    df_test = pd.DataFrame({
        "date":   rng,
        "tmax":   np.round(tmax_synth, 1),
        "tmin":   np.round(tmin_synth, 1),
        "precip": np.round(prec_synth, 1),
    })

    # Guardar como CSV temporal
    tmp_path = Path("/tmp/climate_test.csv")
    df_test.to_csv(tmp_path, index=False)

    # --- Test del módulo ---
    print("=" * 60)
    print("SMOKE TEST — irriblend_timeseries.py")
    print("=" * 60)

    # Latitud de referencia: Murcia ~38°N
    ts = TimeSeriesLoader(tmp_path, lat_deg=38.0)

    print(f"\n📅 Rango de fechas : {ts.date_range[0].date()} → {ts.date_range[1].date()}")
    print(f"📊 Días en dataset : {ts.n_days}")

    # ETc diaria para maíz en fase media
    df_etc = ts.get_daily_etc(crop="maiz", kc_stage="mid")
    print(f"\n🌽 ETc diaria (maíz, Kc_mid={KC_FAO56['maiz']['mid']}):")
    print(df_etc[["tmax", "tmin", "et0", "etc"]].head(10).to_string())

    # Agregación mensual
    df_monthly = ts.resample(freq="monthly", crop="maiz", kc_stage="mid")
    print(f"\n📆 Resumen mensual (ET₀ + ETc acumulada [mm]):")
    print(df_monthly.to_string())

    # Estadísticas
    print(f"\n📈 Estadísticas descriptivas:")
    print(ts.summary_stats(crop="maiz").to_string())

    print("\n✅ Smoke test completado sin errores.")
    print("   Siguiente paso: integrar con read_input_and_run_simulation()")
