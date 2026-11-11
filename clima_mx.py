import re
from datetime import date

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CIUDADES = {
    "Cancun": (21.16, -86.85),
    "Chetumal": (18.50, -88.30),
    "Veracruz": (19.18, -96.13),
    "Tampico": (22.25, -97.86),
    "Acapulco": (16.85, -99.88),
    "Los Cabos": (22.89, -109.91),
}
RADIO_KM = 300
DISTANCIAS_KM = [500, 1000] 
DIRECCIONES = {"n": 0, "e": 90, "s": 180, "o": 270}  
INICIO = date(1981, 1, 1)  
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
HURDAT_URL = "https://www.nhc.noaa.gov/data/hurdat/"

# Si un servidor falla un momento (errores 429/5xx), reintenta hasta 5 veces esperando cada vez más
internet = requests.Session()
internet.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=10, status_forcelist=[429, 500, 502, 503, 504])))


pagina = internet.get(HURDAT_URL, timeout=60).text
filas = []
for oceano in ["1851", "nepac-1949"]: 
    archivos = re.findall(rf"hurdat2-{oceano}-\d{{4}}-\d+\.txt", pagina)
    archivo = max(archivos) 
    texto = internet.get(HURDAT_URL + archivo, timeout=120).text

    for linea in texto.splitlines():
        partes = [p.strip() for p in linea.split(",")]
        if len(partes) > 6 and partes[0].isdigit() and len(partes[0]) == 8:
            lat = float(partes[4][:-1])  
            if partes[4][-1] == "S":
                lat = -lat
            lon = float(partes[5][:-1]) 
            if partes[5][-1] == "W":
                lon = -lon
            filas.append([partes[0], partes[3], lat, lon])

huracanes = pd.DataFrame(filas, columns=["fecha", "estatus", "lat", "lon"])
huracanes["fecha"] = pd.to_datetime(huracanes["fecha"], format="%Y%m%d")
FIN = date(huracanes["fecha"].dt.year.max(), 12, 31)  


tablas = []
for nombre, (lat, lon) in CIUDADES.items():
    print(nombre, flush=True)

    r = internet.get(NASA_URL, timeout=300, params={
        "parameters": "T2M,RH2M,PS,WS10M,WD10M,PRECTOTCORR", "community": "RE",
        "latitude": lat, "longitude": lon, "format": "JSON",
        "start": INICIO.strftime("%Y%m%d"), "end": FIN.strftime("%Y%m%d")})
    r.raise_for_status()
    nasa = pd.DataFrame(r.json()["properties"]["parameter"])
    nasa.index = pd.to_datetime(nasa.index, format="%Y%m%d")
    nasa = nasa.mask(nasa == -999)  
    nasa.columns = ["nasa_temp_c", "nasa_humedad_pct", "nasa_presion_kpa",
                    "nasa_viento_ms", "nasa_viento_dir_deg", "nasa_precip_mm"]


    r = internet.get(ERA5_URL, timeout=300, params={
        "latitude": lat, "longitude": lon, "start_date": INICIO, "end_date": FIN,
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,pressure_msl_mean,"
                 "wind_speed_10m_max,wind_direction_10m_dominant,precipitation_sum",
        "wind_speed_unit": "ms", "models": "era5", "timezone": "auto"})
    r.raise_for_status()
    era5 = pd.DataFrame(r.json()["daily"]).set_index("time")
    era5.index = pd.to_datetime(era5.index)
    era5.columns = ["era5_temp_c", "era5_humedad_pct", "era5_presion_hpa",
                    "era5_viento_max_ms", "era5_viento_dir_deg", "era5_precip_mm"]

    tabla = nasa.join(era5, how="outer")

    for km in DISTANCIAS_KM:
        for letra, grados in DIRECCIONES.items():
            print(f"  {letra}{km}", flush=True)
            punto_lat = round(lat + km / 111 * np.cos(np.radians(grados)), 2)
            punto_lon = round(lon + km / (111 * np.cos(np.radians(lat))) * np.sin(np.radians(grados)), 2)

            r = internet.get(NASA_URL, timeout=300, params={
                "parameters": "PS,WS10M,TS", "community": "RE",
                "latitude": punto_lat, "longitude": punto_lon, "format": "JSON",
                "start": INICIO.strftime("%Y%m%d"), "end": FIN.strftime("%Y%m%d")})
            r.raise_for_status()
            punto = pd.DataFrame(r.json()["properties"]["parameter"])
            punto.index = pd.to_datetime(punto.index, format="%Y%m%d")
            punto = punto.mask(punto == -999)
            punto = punto.rename(columns={"PS": "presion_kpa", "WS10M": "viento_ms", "TS": "temp_sup_c"})
            tabla = tabla.join(punto.add_prefix(f"{letra}{km}_"))


    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(huracanes["lat"]), np.radians(huracanes["lon"])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    distancia = 6371 * 2 * np.arcsin(np.sqrt(a))
    cerca = huracanes[distancia <= RADIO_KM]

    for etiqueta, estatus in [("huracan", ["HU"]), ("ciclon", ["TS", "HU"])]:
        fechas = cerca[cerca["estatus"].isin(estatus)]["fecha"]
        tabla[etiqueta] = tabla.index.isin(fechas).astype(int)
        siguientes = pd.concat([tabla[etiqueta].shift(-1), tabla[etiqueta].shift(-2), tabla[etiqueta].shift(-3)], axis=1)
        tabla[etiqueta + "_72h"] = siguientes.max(axis=1, skipna=False)

    assert len(tabla) == (FIN - INICIO).days + 1, f"{nombre}: faltan o sobran días"
    tabla.insert(0, "ciudad", nombre)
    tabla.insert(1, "lat", lat)
    tabla.insert(2, "lon", lon)
    tablas.append(tabla)


df = pd.concat(tablas)
df.index.name = "fecha"
archivo = f"dataset_mx_{INICIO.year}-{FIN.year}.csv"
df.to_csv(archivo)

print(f"\n{len(df)} filas, {df.shape[1]} columnas")
print(df.groupby("ciudad")[["huracan", "huracan_72h", "ciclon", "ciclon_72h"]].sum().astype(int))
print("Guardado en", archivo)
