"""Dataset diario histórico (1981 -> último año con etiquetas) para varias ciudades costeras de México.

Una fila por (ciudad, fecha).

X (clima):
  - Punto de la ciudad: NASA POWER (nasa_*) + Copernicus ERA5 vía Open-Meteo (era5_*)
  - Puntos regionales a 500 y 1000 km al N/E/S/O (n500_*, e1000_*, ...), NASA POWER:
    presión, viento y temperatura de superficie (sobre el mar ~ temperatura del mar).
    Sirven para "ver venir" el ciclón antes de que llegue a la ciudad.
y (etiquetas), NOAA HURDAT2 (Atlántico + Pacífico nororiental), radio RADIO_KM:
    huracan / huracan_72h = huracán (HU) ese día / en alguno de los 3 días siguientes
    ciclon  / ciclon_72h  = tormenta tropical o huracán (TS o HU), igual que arriba (más positivos)

Uso:  python clima_mx.py     (edita CIUDADES para agregar o quitar puntos)
"""
import re
from datetime import date

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CIUDADES = {  # Atlántico/Golfo y Pacífico
    "Cancun": (21.16, -86.85), "Chetumal": (18.50, -88.30), "Veracruz": (19.18, -96.13),
    "Tampico": (22.25, -97.86), "Acapulco": (16.85, -99.88), "Los Cabos": (22.89, -109.91),
}
RADIO_KM = 300
DISTANCIAS_KM = (500, 1000)  # un ciclón avanza ~300-500 km/día: 1000 km ~ 2-3 días antes
DIRECCIONES = {"n": 0, "e": 90, "s": 180, "o": 270}
START = date(1981, 1, 1)  # NASA POWER diario empieza en 1981
HURDAT_URL = "https://www.nhc.noaa.gov/data/hurdat/"

http = requests.Session()  # reintenta si la API responde 429/5xx; son ~60 descargas
http.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=10,
                                                     status_forcelist=(429, 500, 502, 503, 504))))


def hurdat2():
    """Scrapea el índice de NOAA, baja el HURDAT2 más reciente de cada cuenca y lo regresa como tabla."""
    html = http.get(HURDAT_URL, timeout=60).text
    puntos = []
    for cuenca in ("1851", "nepac-1949"):  # Atlántico, Pacífico nororiental
        archivos = set(re.findall(rf'hurdat2-{cuenca}-(\d{{4}})-(\d+)\.txt', html))
        # shortcut: entre archivos del mismo año final toma el último por nombre; NOAA mezcla MMDDYY/MMDDYYYY
        anio, sufijo = max(archivos)
        txt = http.get(f"{HURDAT_URL}hurdat2-{cuenca}-{anio}-{sufijo}.txt", timeout=120).text
        for linea in txt.splitlines():
            c = [x.strip() for x in linea.split(",")]
            if len(c) > 6 and c[0].isdigit() and len(c[0]) == 8:  # fila de trayectoria (no encabezado de tormenta)
                lat = float(c[4][:-1]) * (1 if c[4][-1] == "N" else -1)
                lon = float(c[5][:-1]) * (-1 if c[5][-1] == "W" else 1)
                puntos.append((c[0], c[3], lat, lon))
    df = pd.DataFrame(puntos, columns=["fecha", "estatus", "lat", "lon"])
    df["fecha"] = pd.to_datetime(df["fecha"], format="%Y%m%d")
    return df


def distancia_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def desplazar(lat, lon, km, rumbo_deg):
    # shortcut: aproximación plana, error de pocos km a <=1000 km; usar geodésica si se va más lejos
    b = np.radians(rumbo_deg)
    return round(lat + km / 111 * np.cos(b), 2), round(lon + km / (111 * np.cos(np.radians(lat))) * np.sin(b), 2)


def nasa_power(lat, lon, end, params):
    r = http.get(
        "https://power.larc.nasa.gov/api/temporal/daily/point",
        params={"parameters": ",".join(params), "community": "RE", "latitude": lat, "longitude": lon,
                "start": START.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON"},
        timeout=300,
    )
    r.raise_for_status()
    df = pd.DataFrame(r.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.mask(df == -999)  # -999 = dato faltante en POWER
    return df.rename(columns={"T2M": "temp_c", "RH2M": "humedad_pct", "PS": "presion_kpa",
                              "WS10M": "viento_ms", "WD10M": "viento_dir_deg",
                              "PRECTOTCORR": "precip_mm", "TS": "temp_sup_c"})


def copernicus_era5(lat, lon, end):
    r = http.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={"latitude": lat, "longitude": lon, "start_date": START, "end_date": end,
                "daily": "temperature_2m_mean,relative_humidity_2m_mean,pressure_msl_mean,"
                         "wind_speed_10m_max,wind_direction_10m_dominant,precipitation_sum",
                "wind_speed_unit": "ms", "models": "era5", "timezone": "auto"},
        timeout=300,
    )
    r.raise_for_status()
    df = pd.DataFrame(r.json()["daily"]).set_index("time")
    df.index = pd.to_datetime(df.index)
    return df.rename(columns={"temperature_2m_mean": "temp_c", "relative_humidity_2m_mean": "humedad_pct",
                              "pressure_msl_mean": "presion_hpa", "wind_speed_10m_max": "viento_max_ms",
                              "wind_direction_10m_dominant": "viento_dir_deg",
                              "precipitation_sum": "precip_mm"}).add_prefix("era5_")


def etiquetas(fechas, cerca):
    hoy = pd.Series(fechas.isin(cerca["fecha"]).astype(int), index=fechas)
    # max de los días d+1..d+3; los 3 últimos días quedan NaN porque no se conoce su futuro
    return hoy, hoy[::-1].rolling(3, min_periods=3).max().shift(1)[::-1]


def ciudad(nombre, lat, lon, tracks, end):
    print(f"{nombre}: punto central", flush=True)
    df = nasa_power(lat, lon, end, ["T2M", "RH2M", "PS", "WS10M", "WD10M", "PRECTOTCORR"]).add_prefix("nasa_")
    df = df.join(copernicus_era5(lat, lon, end), how="outer")
    for km in DISTANCIAS_KM:
        for d, rumbo in DIRECCIONES.items():
            print(f"{nombre}: {d}{km}", flush=True)
            plat, plon = desplazar(lat, lon, km, rumbo)
            df = df.join(nasa_power(plat, plon, end, ["PS", "WS10M", "TS"]).add_prefix(f"{d}{km}_"))

    dist = distancia_km(lat, lon, tracks["lat"], tracks["lon"]) <= RADIO_KM
    df["huracan"], df["huracan_72h"] = etiquetas(df.index, tracks[dist & (tracks["estatus"] == "HU")])
    df["ciclon"], df["ciclon_72h"] = etiquetas(df.index, tracks[dist & tracks["estatus"].isin(["TS", "HU"])])

    assert df.index.is_unique and len(df) == (end - START).days + 1, f"{nombre}: faltan o sobran días"
    assert (df["ciclon"] >= df["huracan"]).all(), f"{nombre}: todo huracán debe contar como ciclón"
    df.insert(0, "ciudad", nombre)
    df.insert(1, "lat", lat)
    df.insert(2, "lon", lon)
    return df


if __name__ == "__main__":
    tracks = hurdat2()
    end = date(tracks["fecha"].dt.year.max(), 12, 31)  # sin etiquetas después del último año de HURDAT2

    df = pd.concat([ciudad(n, lat, lon, tracks, end) for n, (lat, lon) in CIUDADES.items()])
    df.index.name = "fecha"

    out = f"dataset_mx_{START.year}-{end.year}.csv"
    df.to_csv(out)
    print(f"\n{len(df)} filas, {df.shape[1]} columnas | radio {RADIO_KM} km")
    print(df.groupby("ciudad")[["huracan", "huracan_72h", "ciclon", "ciclon_72h"]].sum().astype(int).to_string())
    print("Columnas con NaN:", df.columns[df.isna().any()].tolist())
    print(f"Guardado en {out}")
