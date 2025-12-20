import streamlit as st
import os
import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
from netCDF4 import Dataset
from datetime import datetime, timedelta, timezone
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
import cartopy.io.img_tiles as cimgt
import geopandas as gpd
from scipy.ndimage import gaussian_filter
from shapely.geometry import box
import warnings

# --- CONFIGURACIÓN ---
st.set_page_config(page_title="SAT Niebla Perú", layout="wide", page_icon="🛰️")
warnings.filterwarnings("ignore")

# --- RUTAS RELATIVAS (PARA GITHUB) ---
# Asegúrate de que tu carpeta en GitHub se llame 'shapes'
RUTA_RED_VIAL = 'shapes/red.shp'
RUTA_DEPTOS   = 'shapes/Departamentos.shp'
RUTA_LIMA     = 'shapes/LIMA.shp' 

# --- CLASES Y FUNCIONES ---
class GOESDownloader:
    def __init__(self, satelite=19):
        self.bucket_name = f'noaa-goes{satelite}'
        self.s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))

    def listar_archivos(self, dt):
        prefix = f"ABI-L2-CMIPF/{dt.strftime('%Y')}/{dt.strftime('%j')}/{dt.strftime('%H')}/"
        try:
            resp = self.s3_client.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)
            if 'Contents' not in resp: return []
            return [obj['Key'] for obj in resp['Contents']]
        except: return []

    def encontrar_ultima_imagen(self):
        ahora_utc = datetime.now(timezone.utc)
        minuto_base = (ahora_utc.minute // 10) * 10
        tiempo_inicio = ahora_utc.replace(minute=minuto_base, second=0, microsecond=0)
        
        for i in range(12): 
            tiempo_check = tiempo_inicio - timedelta(minutes=10 * i)
            files = self.listar_archivos(tiempo_check)
            c13 = [f for f in files if 'M6C13' in f or 'M3C13' in f]
            c07 = [f for f in files if 'M6C07' in f or 'M3C07' in f]
            
            target = tiempo_check.minute
            def match(lst):
                for f in lst:
                    try:
                        if abs(target - int(f.split('_s')[-1][9:11])) <= 5: return f
                    except: continue
                return None
            
            f13 = match(c13); f07 = match(c07)
            if f13 and f07: return f13, f07, tiempo_check
        return None, None, None

    def descargar(self, remote_file, output_dir='DATA'):
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        local = os.path.join(output_dir, remote_file.split('/')[-1])
        if not os.path.exists(local):
            try: self.s3_client.download_file(self.bucket_name, remote_file, local)
            except: return None
        return local

def lonlat2gestoacionario(lon, lat, x, y, lon_origin):
    req = 6378137.0; rpol = 6356752.31414; H = 42164160.0
    lon_rad = np.radians(lon); lat_rad = np.radians(lat); lambda_0 = np.radians(lon_origin)
    phi_c = np.arctan((rpol**2/req**2)*np.tan(lat_rad))
    r_c = rpol/np.sqrt(1-(1-rpol**2/req**2)*(np.cos(phi_c))**2)
    sx = r_c*np.cos(phi_c)*np.cos(lon_rad-lambda_0)
    sy = -r_c*np.cos(phi_c)*np.sin(lon_rad-lambda_0)
    sz = r_c*np.sin(phi_c)
    vx = H-sx; vy = sy; vz = sz
    r_sat = np.sqrt(vx**2+vy**2+vz**2)
    y_ang = np.arctan(vz/vx); x_ang = -np.arcsin(vy/r_sat)
    x_idx = (np.abs(x[:]-x_ang)).argmin(); y_idx = (np.abs(y[:]-y_ang)).argmin()
    return x_idx, y_idx

def igualando_shape(b1, b2):
    min_h = min(b1.shape[0], b2.shape[0])
    min_w = min(b1.shape[1], b2.shape[1])
    return b1[:min_h, :min_w], b2[:min_h, :min_w]

# --- LÓGICA DE PLOTEO ---
def generar_mapa_estatico(zona_sel, extent):
    sabueso = GOESDownloader()
    res = sabueso.encontrar_ultima_imagen()
    if not res: return None
    f13, f07, dt = res
    l13 = sabueso.descargar(f13); l07 = sabueso.descargar(f07)
    if not l13 or not l07: return None
    
    try:
        nc13 = Dataset(l13); nc07 = Dataset(l07)
        proj = nc13.variables['goes_imager_projection']
        sat_lon = proj.longitude_of_projection_origin; sat_h = proj.perspective_point_height
        x = nc13.variables['x']; y = nc13.variables['y']
        
        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x, y, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x, y, sat_lon)
        x1, x2 = sorted([ix_min, ix_max]); y1, y2 = sorted([iy_min, iy_max])
        
        d13 = nc13.variables['CMI'][y1:y2, x1:x2] - 273.15
        d07 = nc07.variables['CMI'][y1:y2, x1:x2] - 273.15
        d13, d07 = igualando_shape(d13, d07)
        btd = d13 - d07
        
        riesgo = np.zeros_like(btd)
        riesgo[btd >= 2.0] = 3; riesgo[(btd >= 1.0) & (btd < 2.0)] = 2; riesgo[(btd > 0) & (btd < 1.0)] = 1
        
        fig = plt.figure(figsize=(10, 8))
        try: tiler = cimgt.GoogleTiles(style='street')
        except: tiler = cimgt.OSM()
        ax = plt.axes(projection=tiler.crs)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_image(tiler, 8 if zona_sel == "LIMA" else 6)
        
        cmap = mcolors.ListedColormap(['none', '#00FFFF', '#FFD700', '#FF0000'])
        norm = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap.N)
        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, satellite_height=sat_h)
        x_m = x[:] * sat_h; y_m = y[:] * sat_h
        img_extent = (x_m[x1], x_m[x2], y_m[y2], y_m[y1])
        
        ax.imshow(riesgo, origin='upper', extent=img_extent, transform=geos_crs, cmap=cmap, norm=norm, alpha=0.6, zorder=10)
        
        if os.path.exists(RUTA_DEPTOS):
             ax.add_feature(cfeature.ShapelyFeature(Reader(RUTA_DEPTOS).geometries(), ccrs.PlateCarree()), edgecolor='black', facecolor='none', linewidth=0.5, zorder=20)
        
        local_time = dt - timedelta(hours=5)
        plt.title(f"MONITOREO - {zona_sel}\n{local_time.strftime('%d/%m/%Y %H:%M %p')}", fontweight='bold')
        patches = [Patch(facecolor='#FF0000', label='Niebla (<1km)'), Patch(facecolor='#FFD700', label='Neblina (1-5km)'), Patch(facecolor='#00FFFF', label='Bruma (>5km)')]
        ax.legend(handles=patches, loc='lower left', fontsize=8).set_zorder(30)
        
        output_path = "mapa_temp.png"
        plt.savefig(output_path, bbox_inches='tight', dpi=100)
        plt.close(fig)
        return output_path
    except: return None

def generar_mapa_riesgo_vial(extent):
    sabueso = GOESDownloader()
    res = sabueso.encontrar_ultima_imagen()
    if not res: return None, 0, "Sin datos"
    f13, f07, dt = res
    l13 = sabueso.descargar(f13); l07 = sabueso.descargar(f07)
    
    try:
        nc13 = Dataset(l13); nc07 = Dataset(l07)
        proj = nc13.variables['goes_imager_projection']
        sat_lon = proj.longitude_of_projection_origin; sat_h = proj.perspective_point_height
        x = nc13.variables['x']; y = nc13.variables['y']
        
        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x, y, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x, y, sat_lon)
        x1, x2 = sorted([ix_min, ix_max]); y1, y2 = sorted([iy_min, iy_max])
        
        d13 = nc13.variables['CMI'][y1:y2, x1:x2]; d07 = nc07.variables['CMI'][y1:y2, x1:x2]
        d13, d07 = igualando_shape(d13, d07)
        btd_smooth = gaussian_filter(d13 - d07, sigma=0.8)
        
        km_total = 0; vias_criticas = []
        if os.path.exists(RUTA_RED_VIAL):
            try:
                gdf = gpd.read_file(RUTA_RED_VIAL).to_crs(epsg=4326)
                gdf = gpd.clip(gdf, box(*extent))
                gdf_utm = gdf.to_crs(epsg=32718)
                col_cod = 'cCodRuta' if 'cCodRuta' in gdf.columns else 'RUTA'
                
                for idx, row in gdf.iterrows():
                    c = row.geometry.centroid
                    xi, yi = lonlat2gestoacionario(c.x, c.y, x, y, sat_lon)
                    ix = xi - x1; iy = yi - y1
                    if 0 <= ix < btd_smooth.shape[1] and 0 <= iy < btd_smooth.shape[0]:
                        if btd_smooth[iy, ix] >= 2.0:
                            km_total += gdf_utm.loc[idx].geometry.length / 1000.0
                            nombre = row.get(col_cod, '')
                            if nombre and nombre not in vias_criticas: vias_criticas.append(str(nombre))
            except: pass
                
        fig = plt.figure(figsize=(10, 10))
        try: tiler = cimgt.GoogleTiles(style='street')
        except: tiler = cimgt.OSM()
        ax = plt.axes(projection=tiler.crs)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_image(tiler, 11)
        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, satellite_height=sat_h)
        x_m = x[:] * sat_h; y_m = y[:] * sat_h
        ax.contourf(x_m[x1:x2], y_m[y1:y2], btd_smooth, levels=[2.0, 50], colors=['red'], alpha=0.5, transform=geos_crs, zorder=10)
        
        if 'gdf' in locals():
            ax.add_geometries(gdf.geometry, crs=ccrs.PlateCarree(), facecolor='none', edgecolor='black', linewidth=1, zorder=20)
            
        plt.title("ZONAS CRÍTICAS VIALES", fontweight='bold')
        output_path = "mapa_vial_temp.png"
        plt.savefig(output_path, bbox_inches='tight', dpi=100)
        plt.close(fig)
        return output_path, km_total, ", ".join(vias_criticas)
    except: return None, 0, "Error"

# --- INTERFAZ ---
st.title("🛰️ Sistema SAT Niebla - Tesis")
with st.sidebar:
    st.header("Menú de Control")
    modo = st.selectbox("Módulo:", ["Visualización General", "Alerta Vial (Lima)"])
    if modo == "Visualización General":
        zona = st.selectbox("Zona:", ["LIMA", "PERU", "NORTE", "CENTRO", "SUR"])
        coords = {"LIMA": [-79.5, -75, -13.5, -10], "PERU": [-90, -60, -20, 2.5], "NORTE": [-82, -69, -10, 2.5], "CENTRO": [-80, -68, -16, -7], "SUR": [-78, -68, -19, -13]}
        extent_actual = coords.get(zona)

st.write("---") 
if modo == "Visualización General":
    st.subheader(f"📍 Monitoreo Satelital: {zona}")
    if st.button("🔄 Actualizar Imagen (Tiempo Real)"):
        with st.spinner("Procesando..."):
            img_path = generar_mapa_estatico(zona, extent_actual)
            if img_path: st.image(img_path)
            else: st.error("Error al procesar.")

elif modo == "Alerta Vial (Lima)":
    st.subheader("🚨 Alerta de Riesgo Vial - Lima")
    if st.button("⚠️ Ejecutar Análisis"):
        with st.spinner("Calculando..."):
            img_path, km, vias = generar_mapa_riesgo_vial([-77.8, -76.5, -12.6, -11.4])
            st.metric("Km Afectados", f"{km:.1f} km")
            if img_path: st.image(img_path)
            else: st.error("Error.")