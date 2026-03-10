"""
irriblend_spatial.py
====================
Módulo de Integración Espacial — Fase 2 de irriblend-dsw-v1

Propósito
---------
Carga Shapefiles o GeoJSON de parcelas de una Comunidad de Regantes,
los vincula geoespacialmente con la serie climática del SIAM (ET₀ PM-FAO56)
y enriquece cada parcela con su demanda hídrica de campaña.

Arquitectura
------------
    SpatialLoader         ← lee y reprojecta el GDF de parcelas
    assign_et0_to_parcels ← join espacial estación → parcela
    compute_parcel_water_demand ← balance hídrico por parcela
    ParcelHydroReport     ← genera resumen tabular y exporta

Integración con el modelo principal
------------------------------------
    from irriblend_spatial import SpatialLoader, compute_parcel_water_demand
    gdf = SpatialLoader("parcelas.shp").load()
    result = compute_parcel_water_demand(gdf, time_series_df, crop="maiz")
    read_input_and_run_simulation(user_input_xlsx,
                                  time_series_df=time_series_df,
                                  spatial_gdf=result)

Dependencias
------------
    geopandas, shapely, pandas, numpy, matplotlib
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely.ops import unary_union


# ---------------------------------------------------------------------------
# CONSTANTES
# ---------------------------------------------------------------------------

# CRS de referencia para cálculos de área (UTM zona 30N — estándar en España)
CRS_UTM30N  = "EPSG:25830"
CRS_WGS84   = "EPSG:4326"

# Eficiencias de riego por sistema (FAO Riego y Drenaje nº 24)
EFICIENCIA_RIEGO: dict[str, float] = {
    "goteo":        0.90,
    "microaspersion": 0.85,
    "aspersion":    0.75,
    "gravedad":     0.60,
    "desconocido":  0.70,
}

# Coordenadas estación SIAM CA42 Balsapintada
SIAM_CA42 = {"nombre": "CA42_Balsapintada", "lon": -1.0917, "lat": 37.7167}


# ---------------------------------------------------------------------------
# 1. CARGADOR ESPACIAL
# ---------------------------------------------------------------------------

class SpatialLoader:
    """
    Carga y valida un GeoDataFrame de parcelas desde Shapefile o GeoJSON.

    Uso
    ---
    >>> loader = SpatialLoader("parcelas.shp")
    >>> gdf = loader.load()
    >>> loader.summary()
    """

    SUPPORTED_FORMATS = {".shp", ".geojson", ".gpkg", ".json"}

    def __init__(
        self,
        filepath: str | Path,
        target_crs: str = CRS_UTM30N,
        id_col: Optional[str] = None,
        crop_col: Optional[str] = None,
        system_col: Optional[str] = None,
    ) -> None:
        """
        Parámetros
        ----------
        filepath   : ruta al archivo vectorial
        target_crs : CRS de salida (por defecto UTM30N para áreas en m²)
        id_col     : columna con ID único de parcela (autodetectada si None)
        crop_col   : columna con tipo de cultivo
        system_col : columna con sistema de riego
        """
        self.filepath   = Path(filepath)
        self.target_crs = target_crs
        self.id_col     = id_col
        self.crop_col   = crop_col
        self.system_col = system_col
        self._gdf: Optional[gpd.GeoDataFrame] = None

    def load(self) -> gpd.GeoDataFrame:
        """Carga, valida, reprojecta y enriquece el GDF."""
        path = self.filepath
        if not path.exists():
            raise FileNotFoundError(f"Archivo espacial no encontrado: {path}")
        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Formato '{path.suffix}' no soportado. "
                f"Usar: {self.SUPPORTED_FORMATS}"
            )

        print(f"\n{'='*55}")
        print(f"SPATIAL LOADER — {path.name}")
        print(f"{'='*55}")

        gdf = gpd.read_file(path)
        print(f"✅ Geometrías cargadas : {len(gdf):,}")
        print(f"   CRS original        : {gdf.crs}")
        print(f"   Tipo geometría      : {gdf.geom_type.unique()}")
        print(f"   Columnas            : {list(gdf.columns)}")

        # Reprojectar a UTM30N para cálculos métricos
        if gdf.crs is None:
            warnings.warn(
                "CRS no definido en el archivo. Asumiendo WGS84 (EPSG:4326).",
                UserWarning
            )
            gdf = gdf.set_crs(CRS_WGS84)

        if str(gdf.crs) != self.target_crs:
            gdf = gdf.to_crs(self.target_crs)
            print(f"   Reprojectado a      : {self.target_crs}")

        # Calcular área en hectáreas
        gdf["area_ha"] = (gdf.geometry.area / 10_000).round(4)

        # Detectar o crear columna ID
        if self.id_col and self.id_col in gdf.columns:
            gdf = gdf.rename(columns={self.id_col: "parcel_id"})
        elif "parcel_id" not in gdf.columns:
            # Autodetección
            candidates = [c for c in gdf.columns
                         if any(k in c.lower() for k in ["id", "cod", "ref", "parcela", "sigpac"])]
            if candidates:
                gdf = gdf.rename(columns={candidates[0]: "parcel_id"})
                print(f"   ID detectado        : '{candidates[0]}' → 'parcel_id'")
            else:
                gdf["parcel_id"] = [f"P{i:05d}" for i in range(len(gdf))]
                print(f"   ℹ️  ID autogenerado  : P00001…P{len(gdf):05d}")

        # Normalizar columna de cultivo
        if self.crop_col and self.crop_col in gdf.columns:
            gdf = gdf.rename(columns={self.crop_col: "cultivo"})
        elif "cultivo" not in gdf.columns:
            crop_candidates = [c for c in gdf.columns
                              if any(k in c.lower() for k in ["cultiv", "crop", "uso", "especie"])]
            if crop_candidates:
                gdf = gdf.rename(columns={crop_candidates[0]: "cultivo"})
            else:
                gdf["cultivo"] = "desconocido"
                warnings.warn(
                    "Columna de cultivo no encontrada. Se asigna 'desconocido'.",
                    UserWarning
                )

        # Normalizar sistema de riego
        if self.system_col and self.system_col in gdf.columns:
            gdf = gdf.rename(columns={self.system_col: "sistema_riego"})
        elif "sistema_riego" not in gdf.columns:
            sys_candidates = [c for c in gdf.columns
                             if any(k in c.lower() for k in ["riego", "sistem", "irrig"])]
            if sys_candidates:
                gdf = gdf.rename(columns={sys_candidates[0]: "sistema_riego"})
            else:
                gdf["sistema_riego"] = "desconocido"

        # Limpiar geometrías inválidas
        invalid = ~gdf.geometry.is_valid
        if invalid.any():
            gdf.geometry = gdf.geometry.buffer(0)
            print(f"   🔧 {invalid.sum()} geometrías reparadas con buffer(0)")

        self._gdf = gdf
        self.summary()
        return gdf

    def summary(self) -> None:
        """Imprime resumen del GeoDataFrame cargado."""
        if self._gdf is None:
            print("No hay datos cargados. Ejecuta .load() primero.")
            return
        gdf = self._gdf
        print(f"\n📐 RESUMEN ESPACIAL:")
        print(f"   Parcelas totales    : {len(gdf):,}")
        print(f"   Área total          : {gdf['area_ha'].sum():.2f} ha")
        print(f"   Área media/parcela  : {gdf['area_ha'].mean():.3f} ha")
        print(f"   Área min/max        : {gdf['area_ha'].min():.3f} / {gdf['area_ha'].max():.3f} ha")
        if "cultivo" in gdf.columns:
            print(f"\n   Cultivos detectados:")
            for cultivo, n in gdf["cultivo"].value_counts().items():
                ha = gdf[gdf["cultivo"] == cultivo]["area_ha"].sum()
                print(f"      {cultivo:<20}: {n:4d} parcelas  ({ha:.1f} ha)")
        if "sistema_riego" in gdf.columns:
            print(f"\n   Sistemas de riego:")
            for sys, n in gdf["sistema_riego"].value_counts().items():
                print(f"      {sys:<20}: {n:4d} parcelas")


# ---------------------------------------------------------------------------
# 2. ASIGNACIÓN DE ET₀ A PARCELAS
# ---------------------------------------------------------------------------

def assign_station_to_parcels(
    gdf: gpd.GeoDataFrame,
    stations: Optional[list[dict]] = None,
) -> gpd.GeoDataFrame:
    """
    Asigna a cada parcela la estación climática más cercana (Voronoi/distancia).

    Parámetros
    ----------
    gdf      : GeoDataFrame de parcelas (CRS UTM30N)
    stations : lista de dicts con keys: nombre, lon, lat
               Si None, usa SIAM CA42 Balsapintada por defecto

    Retorna
    -------
    GDF con columna 'estacion_asignada' y 'dist_estacion_km'
    """
    if stations is None:
        stations = [SIAM_CA42]

    # Crear GDF de estaciones
    gdf_stations = gpd.GeoDataFrame(
        stations,
        geometry=[Point(s["lon"], s["lat"]) for s in stations],
        crs=CRS_WGS84,
    ).to_crs(CRS_UTM30N)

    # Centroide de cada parcela
    gdf = gdf.copy()
    gdf["centroid"] = gdf.geometry.centroid

    # Para cada parcela, encontrar estación más cercana
    centroids_gdf = gpd.GeoDataFrame(
        gdf[["parcel_id"]],
        geometry=gdf["centroid"],
        crs=CRS_UTM30N,
    )

    # Nearest join (requiere geopandas >= 0.10)
    try:
        joined = gpd.sjoin_nearest(
            centroids_gdf,
            gdf_stations[["nombre", "geometry"]],
            how="left",
            distance_col="dist_m",
        )
        gdf["estacion_asignada"] = joined["nombre"].values
        gdf["dist_estacion_km"]  = (joined["dist_m"].values / 1000).round(2)
    except Exception:
        # Fallback manual si sjoin_nearest no está disponible
        gdf["estacion_asignada"] = stations[0]["nombre"]
        gdf["dist_estacion_km"]  = 0.0
        warnings.warn("sjoin_nearest no disponible. Asignando estación única.", UserWarning)

    gdf = gdf.drop(columns=["centroid"], errors="ignore")

    print(f"\n📡 Asignación de estaciones climáticas:")
    for est, n in gdf["estacion_asignada"].value_counts().items():
        dist_media = gdf[gdf["estacion_asignada"] == est]["dist_estacion_km"].mean()
        print(f"   {est}: {n} parcelas (dist. media {dist_media:.1f} km)")

    return gdf


# ---------------------------------------------------------------------------
# 3. BALANCE HÍDRICO POR PARCELA
# ---------------------------------------------------------------------------

def compute_parcel_water_demand(
    gdf: gpd.GeoDataFrame,
    time_series_df: pd.DataFrame,
    crop_col: str = "cultivo",
    kc_stage: str = "mid",
    kc_map: Optional[dict[str, float]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Calcula la demanda hídrica neta y bruta para cada parcela.

    Balance hídrico simplificado (FAO-56):
        ETc    = Kc · ET₀
        Neta   = ETc - Precipitación efectiva
        Bruta  = Neta / Eficiencia_riego
        Volumen = Bruta [mm] × Área [ha] × 10  [m³/ha·mm]

    Parámetros
    ----------
    gdf            : GeoDataFrame con parcelas (necesita area_ha, cultivo, sistema_riego)
    time_series_df : DataFrame con índice DatetimeIndex, columnas et0 y precip
    crop_col       : nombre de la columna de cultivo en gdf
    kc_stage       : 'ini' | 'mid' | 'end'
    kc_map         : dict {cultivo: Kc} para sobreescribir FAO-56
    start_date     : fecha inicio campaña (str 'YYYY-MM-DD')
    end_date       : fecha fin campaña

    Retorna
    -------
    GeoDataFrame enriquecido con columnas de demanda hídrica
    """
    from irriblend_timeseries import KC_FAO56

    # Filtrar periodo de campaña
    ts = time_series_df.copy()
    if start_date:
        ts = ts[ts.index >= pd.Timestamp(start_date)]
    if end_date:
        ts = ts[ts.index <= pd.Timestamp(end_date)]

    if len(ts) == 0:
        raise ValueError(
            f"Sin datos climáticos para el periodo {start_date} → {end_date}. "
            "Verifica el rango de fechas de tu time_series_df."
        )

    # Totales del periodo
    et0_total   = ts["et0"].sum()
    prec_total  = ts["precip"].sum() if "precip" in ts.columns else 0.0

    # Precipitación efectiva (método USDA-SCS simplificado)
    # Peff ≈ 0.8 × P  si P > 75 mm/mes, sino 0.6 × P
    peff_factor = 0.8 if prec_total > 75 else 0.6
    peff_total  = prec_total * peff_factor

    print(f"\n💧 BALANCE HÍDRICO — Periodo: {ts.index.min().date()} → {ts.index.max().date()}")
    print(f"   ET₀ acumulada          : {et0_total:.1f} mm")
    print(f"   Precipitación total    : {prec_total:.1f} mm")
    print(f"   Precipitación efectiva : {peff_total:.1f} mm (factor {peff_factor})")

    # Calcular demanda por parcela según cultivo
    gdf = gdf.copy()

    def _get_kc(cultivo: str) -> float:
        if kc_map and cultivo in kc_map:
            return kc_map[cultivo]
        cultivo_lower = str(cultivo).lower()
        if cultivo_lower in KC_FAO56:
            return KC_FAO56[cultivo_lower][kc_stage]
        return 0.85  # Kc genérico si cultivo desconocido

    def _get_eficiencia(sistema: str) -> float:
        return EFICIENCIA_RIEGO.get(str(sistema).lower(), 0.70)

    gdf["kc"]             = gdf[crop_col].apply(_get_kc)
    gdf["etc_mm"]         = (gdf["kc"] * et0_total).round(2)
    gdf["demanda_neta_mm"]  = np.clip(gdf["etc_mm"] - peff_total, 0, None).round(2)
    gdf["eficiencia_riego"] = gdf["sistema_riego"].apply(_get_eficiencia)
    gdf["demanda_bruta_mm"] = (gdf["demanda_neta_mm"] / gdf["eficiencia_riego"]).round(2)

    # Volumen total en m³ por parcela
    # 1 mm sobre 1 ha = 10 m³
    gdf["volumen_neto_m3"]  = (gdf["demanda_neta_mm"]  * gdf["area_ha"] * 10).round(1)
    gdf["volumen_bruto_m3"] = (gdf["demanda_bruta_mm"] * gdf["area_ha"] * 10).round(1)

    # Resumen agregado
    total_neto  = gdf["volumen_neto_m3"].sum()
    total_bruto = gdf["volumen_bruto_m3"].sum()
    area_total  = gdf["area_ha"].sum()

    print(f"\n📊 DEMANDA AGREGADA (todas las parcelas):")
    print(f"   Área total             : {area_total:.1f} ha")
    print(f"   Volumen neto total     : {total_neto/1e6:.3f} hm³  ({total_neto:,.0f} m³)")
    print(f"   Volumen bruto total    : {total_bruto/1e6:.3f} hm³  ({total_bruto:,.0f} m³)")
    print(f"   Dotación media         : {gdf['demanda_bruta_mm'].mean():.0f} mm/campaña")

    if "cultivo" in gdf.columns:
        print(f"\n   Por cultivo:")
        for cultivo in gdf["cultivo"].unique():
            sub = gdf[gdf["cultivo"] == cultivo]
            v   = sub["volumen_bruto_m3"].sum()
            a   = sub["area_ha"].sum()
            print(f"      {cultivo:<20}: {v/1e3:8.1f} km³  |  {a:.1f} ha  |  Kc={sub['kc'].iloc[0]:.2f}")

    return gdf


# ---------------------------------------------------------------------------
# 4. REPORTE Y EXPORTACIÓN
# ---------------------------------------------------------------------------

class ParcelHydroReport:
    """
    Genera reportes tabulares y exporta resultados espaciales.

    Uso
    ---
    >>> report = ParcelHydroReport(gdf_resultado)
    >>> report.to_excel("output/reporte_hidrico.xlsx")
    >>> report.to_geojson("output/parcelas_balance.geojson")
    """

    def __init__(self, gdf: gpd.GeoDataFrame) -> None:
        self.gdf = gdf

    def to_excel(self, path: str | Path) -> None:
        """Exporta tabla de demanda hídrica a Excel."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        cols = [
            "parcel_id", "cultivo", "sistema_riego", "area_ha",
            "kc", "etc_mm", "demanda_neta_mm", "demanda_bruta_mm",
            "eficiencia_riego", "volumen_neto_m3", "volumen_bruto_m3",
        ]
        if "estacion_asignada" in self.gdf.columns:
            cols += ["estacion_asignada", "dist_estacion_km"]

        df_out = self.gdf[[c for c in cols if c in self.gdf.columns]].copy()
        df_out.to_excel(path, index=False, sheet_name="Balance_Hidrico")
        print(f"💾 Excel exportado: {path}")

    def to_geojson(self, path: str | Path) -> None:
        """Exporta GeoDataFrame con balance hídrico a GeoJSON (WGS84)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        gdf_wgs = self.gdf.to_crs(CRS_WGS84)
        gdf_wgs.to_file(path, driver="GeoJSON")
        print(f"🗺️  GeoJSON exportado: {path}")

    def to_shapefile(self, path: str | Path) -> None:
        """Exporta a Shapefile."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.gdf.to_file(path)
        print(f"📦 Shapefile exportado: {path}")

    def summary_by_crop(self) -> pd.DataFrame:
        """Tabla resumen agrupada por cultivo."""
        return (
            self.gdf.groupby("cultivo")
            .agg(
                parcelas=("parcel_id", "count"),
                area_ha=("area_ha", "sum"),
                etc_mm=("etc_mm", "mean"),
                demanda_neta_mm=("demanda_neta_mm", "mean"),
                demanda_bruta_mm=("demanda_bruta_mm", "mean"),
                volumen_bruto_m3=("volumen_bruto_m3", "sum"),
            )
            .round(2)
        )


# ---------------------------------------------------------------------------
# 5. PIPELINE COMPLETO (función de conveniencia)
# ---------------------------------------------------------------------------

def run_spatial_hydro_pipeline(
    shapefile_path: str | Path,
    time_series_df: pd.DataFrame,
    output_dir: str | Path = "output",
    crop_col: Optional[str] = None,
    system_col: Optional[str] = None,
    kc_stage: str = "mid",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    stations: Optional[list[dict]] = None,
) -> gpd.GeoDataFrame:
    """
    Ejecuta el pipeline espacial completo de una sola llamada.

    Pasos:
        1. Carga y reprojecta el Shapefile
        2. Asigna estación climática a cada parcela
        3. Calcula balance hídrico por parcela
        4. Exporta Excel + GeoJSON

    Retorna
    -------
    GeoDataFrame con balance hídrico completo
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carga espacial
    loader = SpatialLoader(
        shapefile_path,
        crop_col=crop_col,
        system_col=system_col,
    )
    gdf = loader.load()

    # 2. Asignación de estación
    gdf = assign_station_to_parcels(gdf, stations=stations)

    # 3. Balance hídrico
    gdf = compute_parcel_water_demand(
        gdf, time_series_df,
        kc_stage=kc_stage,
        start_date=start_date,
        end_date=end_date,
    )

    # 4. Exportar
    report = ParcelHydroReport(gdf)
    report.to_excel(output_dir / "balance_hidrico_parcelas.xlsx")
    report.to_geojson(output_dir / "parcelas_balance.geojson")

    print(f"\n✅ Pipeline espacial completado.")
    print(f"   Resultados en: {output_dir}/")
    print(f"\n📋 Resumen por cultivo:")
    print(report.summary_by_crop().to_string())

    return gdf


# ---------------------------------------------------------------------------
# 6. GENERADOR DE SHAPEFILE SINTÉTICO (para test sin datos reales)
# ---------------------------------------------------------------------------

def generate_synthetic_shapefile(
    output_path: str | Path = "/tmp/parcelas_test.shp",
    n_parcelas: int = 50,
    center_lon: float = -1.09,
    center_lat: float = 37.72,
    seed: int = 42,
) -> str:
    """
    Genera un Shapefile sintético de parcelas alrededor de Balsapintada (CA42).
    Útil para test sin datos reales.
    """
    from shapely.geometry import box
    rng = np.random.default_rng(seed)

    cultivos = ["maiz", "tomate", "vid", "olivo", "trigo"]
    sistemas = ["goteo", "microaspersion", "aspersion", "gravedad"]

    records = []
    for i in range(n_parcelas):
        # Parcelas de 0.5–5 ha distribuidas alrededor del centro
        lon_c = center_lon + rng.uniform(-0.08, 0.08)
        lat_c = center_lat + rng.uniform(-0.06, 0.06)
        # Tamaño en grados (~100–300m)
        w = rng.uniform(0.003, 0.015)
        h = rng.uniform(0.002, 0.010)
        geom = box(lon_c - w/2, lat_c - h/2, lon_c + w/2, lat_c + h/2)
        records.append({
            "parcel_id":    f"SYN{i:04d}",
            "cultivo":      rng.choice(cultivos),
            "sistema_riego": rng.choice(sistemas),
            "geometry":     geom,
        })

    gdf = gpd.GeoDataFrame(records, crs=CRS_WGS84)
    gdf.to_file(output_path)
    print(f"✅ Shapefile sintético generado: {output_path} ({n_parcelas} parcelas)")
    return str(output_path)


# ---------------------------------------------------------------------------
# SMOKE TEST
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/mnt/user-data/outputs")

    print("=" * 60)
    print("SMOKE TEST — irriblend_spatial.py")
    print("=" * 60)

    # 1. Cargar serie temporal real del SIAM
    from irriblend_timeseries import TimeSeriesLoader
    ts_path = "/mnt/user-data/outputs/climate_data.xlsx"

    ts = TimeSeriesLoader(ts_path)
    time_series_df = ts.get_daily_etc(crop="maiz", kc_stage="mid")
    print(f"\n✅ Serie temporal cargada: {len(time_series_df)} días")

    # 2. Generar Shapefile sintético (Balsapintada, Murcia)
    shp_path = generate_synthetic_shapefile(
        output_path="/tmp/parcelas_test.shp",
        n_parcelas=50,
        center_lon=-1.0917,
        center_lat=37.7167,
    )

    # 3. Ejecutar pipeline completo
    gdf_result = run_spatial_hydro_pipeline(
        shapefile_path=shp_path,
        time_series_df=time_series_df,
        output_dir="/tmp/irriblend_output",
        kc_stage="mid",
        start_date="2024-04-01",   # Campaña de primavera-verano
        end_date="2024-09-30",
        stations=[SIAM_CA42],
    )

    print(f"\n🔍 Primeras 5 parcelas del resultado:")
    cols_show = ["parcel_id", "cultivo", "area_ha", "etc_mm",
                 "demanda_bruta_mm", "volumen_bruto_m3"]
    print(gdf_result[cols_show].head().to_string(index=False))
    print("\n✅ Smoke test espacial completado sin errores.")
