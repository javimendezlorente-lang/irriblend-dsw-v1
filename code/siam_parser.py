"""
siam_parser.py
==============
Parser para datos agroclimáticos del SIAM (Murcia) — Estación CA42 Balsapintada
Convierte el CSV nativo del SIAM al formato estándar que acepta TimeSeriesLoader.

Uso
---
    python siam_parser.py informeagrometeorologico.csv

Salida
------
    climate_data.xlsx  — listo para usar con TimeSeriesLoader
    siam_summary.txt   — estadísticas de calidad del dataset
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# MAPEO DE COLUMNAS SIAM → irriblend_timeseries
# ---------------------------------------------------------------------------
SIAM_COL_MAP = {
    "FECHA":          "date",
    "TMAX":           "tmax",       # Temperatura máxima media (°C)
    "TMIN":           "tmin",       # Temperatura mínima media (°C)
    "TMED":           "tmed",       # Temperatura media (°C)
    "PREC":           "precip",     # Precipitación acumulada (mm)
    "ETO_PM_FAO":     "et0",        # ET₀ Penman-Monteith FAO-56 (mm) ← oro puro
    "HRMED":          "hr_med",     # Humedad relativa media (%)
    "RADACU":         "rad_mj",     # Radiación acumulada (MJ/m²)
    "VVMED":          "viento_ms",  # Velocidad viento media (m/s)
    "DEWPT":          "dewpt",      # Punto de rocío (°C)
    "RVIENTO":        "rviento",    # Recorrido del viento (km/día)
    "ESTACION":       "estacion",
    "MUNICIPIO":      "municipio",
    "PARAJE":         "paraje",
}

# Columnas numéricas que deben parsearse con coma decimal (formato español)
NUMERIC_COLS_ES = [
    "tmax", "tmin", "tmed", "precip", "et0",
    "hr_med", "rad_mj", "viento_ms", "dewpt", "rviento",
]


# ---------------------------------------------------------------------------
# FUNCIÓN PRINCIPAL DE PARSEO
# ---------------------------------------------------------------------------

def parse_siam_csv(
    filepath: str | Path,
    output_path: str | Path = "climate_data.xlsx",
    encoding: str = "ISO-8859-1",
) -> pd.DataFrame:
    """
    Lee el CSV del SIAM, limpia y exporta a Excel estándar.

    Parámetros
    ----------
    filepath : str | Path
        Ruta al archivo CSV descargado del SIAM
    output_path : str | Path
        Ruta de salida del Excel procesado
    encoding : str
        Codificación del archivo (por defecto ISO-8859-1)

    Retorna
    -------
    pd.DataFrame limpio y normalizado
    """
    filepath    = Path(filepath)
    output_path = Path(output_path)

    print(f"\n{'='*60}")
    print(f"SIAM PARSER — irriblend-dsw-v1")
    print(f"{'='*60}")
    print(f"📂 Archivo   : {filepath.name}")

    # --- 1. Lectura raw ---
    df_raw = pd.read_csv(
        filepath,
        sep=";",
        encoding=encoding,
        decimal=",",
        quotechar='"',
        na_values=["", " ", "—", "-"],
        low_memory=False,
    )

    # Limpiar nombres de columna
    df_raw.columns = [c.strip().strip('"').split("(")[0].strip().replace(" ", "_")
                      for c in df_raw.columns]

    print(f"📊 Filas raw  : {len(df_raw):,}")
    print(f"📋 Columnas   : {list(df_raw.columns)}")

    # --- 2. Renombrar según mapa ---
    rename_map = {}
    for siam_col, std_col in SIAM_COL_MAP.items():
        # Búsqueda flexible (el CSV puede tener variantes con espacios)
        match = [c for c in df_raw.columns if siam_col in c.upper()]
        if match:
            rename_map[match[0]] = std_col

    df = df_raw.rename(columns=rename_map)

    # --- 3. Parsear fechas (formato DD/MM/YY del SIAM) ---
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%y", dayfirst=True)

    # Corrección de años 2000 (pandas puede interpretar 99 como 2099)
    mask_futuro = df["date"].dt.year > 2030
    if mask_futuro.any():
        df.loc[mask_futuro, "date"] = df.loc[mask_futuro, "date"].apply(
            lambda d: d.replace(year=d.year - 100)
        )

    df = df.sort_values("date").reset_index(drop=True)

    # --- 4. Asegurar tipos numéricos ---
    for col in NUMERIC_COLS_ES:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = (
                    df[col].astype(str)
                    .str.replace(",", ".", regex=False)
                    .str.strip()
                    .replace("", np.nan)
                )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- 5. Control de calidad ---
    print(f"\n📅 Rango fechas : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"📆 Días totales : {len(df):,}")
    years = df["date"].dt.year.nunique()
    print(f"📈 Años         : {years}")

    # Detectar gaps en la serie temporal
    date_idx     = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    missing_days = date_idx.difference(df["date"])
    if len(missing_days) > 0:
        print(f"⚠️  Días faltantes en serie: {len(missing_days)}")
        # Reindexar y rellenar por interpolación
        df = df.set_index("date").reindex(date_idx)
        df.index.name = "date"
        df[NUMERIC_COLS_ES] = (
            df[NUMERIC_COLS_ES]
            .interpolate(method="linear")
            .ffill()
            .bfill()
        )
        df = df.reset_index()
        print(f"   ✅ Rellenados por interpolación lineal")
    else:
        print(f"✅ Serie temporal continua (sin gaps)")

    # Estadísticas de NaN por columna clave
    nan_report = df[NUMERIC_COLS_ES].isna().sum()
    nan_report = nan_report[nan_report > 0]
    if not nan_report.empty:
        print(f"\n⚠️  NaN residuales tras interpolación:")
        for col, n in nan_report.items():
            pct = n / len(df) * 100
            print(f"   {col:<15}: {n:4d} días ({pct:.1f}%)")
    else:
        print(f"✅ Sin NaN residuales en columnas numéricas clave")

    # --- 6. Validación de rangos físicos ---
    _validate_ranges(df)

    # --- 7. Seleccionar columnas de salida ---
    output_cols = ["date"] + [c for c in NUMERIC_COLS_ES if c in df.columns]
    if "estacion" in df.columns:
        output_cols += ["estacion", "municipio", "paraje"]

    df_out = df[output_cols].copy()

    # --- 8. Exportar a Excel ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_excel(output_path, index=False, sheet_name="SIAM_CA42")
    print(f"\n💾 Exportado   : {output_path}")
    print(f"   Filas       : {len(df_out):,}")
    print(f"   Columnas    : {list(df_out.columns)}")

    # --- 9. Resumen estadístico ---
    _print_summary(df_out)
    _save_summary(df_out, output_path.with_suffix(".txt"))

    return df_out


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _validate_ranges(df: pd.DataFrame) -> None:
    """Verifica rangos físicamente plausibles y advierte sobre outliers."""
    checks = {
        "tmax":   (-10, 50,  "°C"),
        "tmin":   (-15, 40,  "°C"),
        "et0":    (0,   20,  "mm/día"),
        "precip": (0,   300, "mm"),
        "hr_med": (0,   100, "%"),
    }
    print(f"\n🔍 Validación de rangos físicos:")
    for col, (lo, hi, unit) in checks.items():
        if col not in df.columns:
            continue
        out = df[(df[col] < lo) | (df[col] > hi)][col].dropna()
        if len(out) > 0:
            print(f"   ⚠️  {col:<10}: {len(out)} valores fuera de [{lo}, {hi}] {unit}")
            print(f"         min={out.min():.2f}, max={out.max():.2f}")
        else:
            print(f"   ✅ {col:<10}: rango OK [{lo}, {hi}] {unit}")


def _print_summary(df: pd.DataFrame) -> None:
    """Imprime estadísticas clave del dataset."""
    print(f"\n📊 ESTADÍSTICAS DESCRIPTIVAS (ET₀ y variables clave):")
    cols_show = [c for c in ["et0", "tmax", "tmin", "precip", "hr_med", "rad_mj"] if c in df.columns]
    print(df[cols_show].describe().round(2).to_string())

    # ET₀ mensual media
    df_tmp = df.copy()
    df_tmp["mes"] = pd.to_datetime(df_tmp["date"]).dt.month
    meses = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
    et0_mensual = df_tmp.groupby("mes")["et0"].mean().round(2)
    print(f"\n🌞 ET₀ media mensual (mm/día) — {df_tmp['date'].dt.year.nunique()} años:")
    for m, v in et0_mensual.items():
        bar = "█" * int(v * 3)
        print(f"   {meses[m-1]}: {v:5.2f} {bar}")

    # Precipitación anual media
    df_tmp["año"] = pd.to_datetime(df_tmp["date"]).dt.year
    prec_anual = df_tmp.groupby("año")["precip"].sum().round(1)
    print(f"\n🌧  Precipitación anual [mm] (media={prec_anual.mean():.0f} mm/año):")
    for yr, v in prec_anual.items():
        bar = "█" * int(v / 20)
        print(f"   {yr}: {v:6.1f} {bar}")


def _save_summary(df: pd.DataFrame, path: Path) -> None:
    """Guarda resumen en archivo de texto."""
    import io
    buf = io.StringIO()
    buf.write("SIAM CA42 Balsapintada — Resumen del dataset\n")
    buf.write("=" * 50 + "\n\n")
    cols_show = [c for c in ["et0", "tmax", "tmin", "precip", "hr_med"] if c in df.columns]
    buf.write(df[cols_show].describe().round(2).to_string())
    path.write_text(buf.getvalue(), encoding="utf-8")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "informeagrometeorologico.csv"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "climate_data.xlsx"

    df = parse_siam_csv(input_file, output_file)
    print(f"\n✅ Parser completado. Usa climate_data.xlsx con TimeSeriesLoader.")
    print(f"   Ejemplo:")
    print(f"   from irriblend_timeseries import TimeSeriesLoader")
    print(f"   ts = TimeSeriesLoader('climate_data.xlsx')  # ET₀ ya incluida, no necesita lat_deg")
    print(f"   df = ts.get_daily_etc(crop='maiz', kc_stage='mid')")
