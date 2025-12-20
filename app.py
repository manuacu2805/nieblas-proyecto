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
import cartopy.io.img_tiles as cimgt
import geopandas as gpd
from scipy.ndimage import gaussian_filter
from shapely.geometry import box
import imageio.v2 as imageio
import warnings
import tempfile
import shutil

# --- 1. CONFIGURACIÓN ---
st.set_page_config(page_title="Monitoreo de nieblas - Perú", layout="wide", page_icon="🌫️")
warnings.filterwarnings("ignore")

# --- 2. RUTAS (GITHUB) ---
# Asegúrate que la carpeta en GitHub se llame 'shapes' y tenga los archivos .shp, .shx, .dbf
RUTA_RED_VIAL = 'shapes/red.shp'
RUTA_DEPTOS   = 'shapes/Departamentos.shp'
RUTA_LIMA     = 'shapes/LIMA.shp'

# --- 3. DICCIONARIOS ---
MAPA_CODIGOS = {
    "PE-1NA": "Serpetín de Pasamayo",
    "PE-1N":  "Panamericana Norte",
    "PE-1S":  "Panamericana Sur",
    "PE-22":  "Carretera Central",
    "PE-20A": "Carretera Lima-Canta"
}

MAPA_COLORES = {
    "Panamericana Norte": "darkorange",
    "Serpetín de Pasamayo": "blue",
    "Panamericana Sur": "brown",
    "Carretera Central": "purple",
    "Carretera Lima-Canta": "magenta"
}

# --- 4. CLASE DESCARGA ---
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

    def encontrar_imagen_cercana(self, fecha_objetivo):
        # Busca en un rango de +/- 10 min
        for i in range(2):
            tiempo_check = fecha_objetivo - timedelta(minutes=10 * i)
            files = self.listar_archivos(tiempo_check)
            c13 = [f for f in files if 'M6C13' in f or 'M3C13' in f]
            c07 = [f for f in files if 'M6C07' in f or 'M3C07' in f]
            
            target = tiempo_check.minute
            def match(lst):
                for f in lst:
                    try:
                        # Extrae el minuto del nombre del archivo
                        if abs(target - int(f.split('_s')[-1][9:11])) <= 5: return f
                    except: continue
                return None
            
            f13 = match(c13); f07 = match(c07)
            if f13 and f07: return f13, f07, tiempo_check
        return None, None, None

    def encontrar_ultima_imagen(self):
        ahora_utc = datetime.now(timezone.utc)
        minuto_base = (ahora_utc.minute // 10) * 10
        tiempo_inicio = ahora_utc.replace(minute=minuto_base, second=0, microsecond=0)
        return self.encontrar_imagen_cercana(tiempo_inicio)

    def descargar(self, remote_file, output_dir='DATA'):
        if remote_file is None: return None
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        local = os.path.join(output_dir, remote_file.split('/')[-1])
        if not os.path.exists(local):
            try: self.s3_client.download_file(self.bucket_name, remote_file, local)
            except: return None
        return local

# --- 5. FUNCIONES AUXILIARES ---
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

# --- 6. PROCESAMIENTO Y GRÁFICOS ---

def procesar_datos_imagen(f13, f07, extent, sabueso):
    if f13 is None or f07 is None: return None
    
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
        
        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, satellite_height=sat_h)
        x_m = x[:] * sat_h; y_m = y[:] * sat_h
        img_extent = (x_m[x1], x_m[x2], y_m[y2], y_m[y1])
        
        nc13.close(); nc07.close()
        return btd, img_extent, geos_crs
    except: return None

def generar_plot_base(extent, btd, img_extent, geos_crs, titulo_str, mostrar_vias=False):
    fig = plt.figure(figsize=(10, 10))
    try: tiler = cimgt.GoogleTiles(style='street')
    except: tiler = cimgt.OSM()
    
    ax = plt.axes(projection=tiler.crs)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # ZOOM AJUSTADO: Más alto para evitar pixelado
    nivel_zoom = 10 if mostrar_vias else 8
    ax.add_image(tiler, nivel_zoom)
    
    # 1. VISUALIZACIÓN NIEBLA
    if mostrar_vias:
        # Mapa de peligro (suavizado y solo zonas altas)
        data_plot = gaussian_filter(btd, sigma=0.8)
        # Solo dibujamos contornos rojos sobre las zonas críticas
        ax.contourf(np.linspace(img_extent[0], img_extent[1], btd.shape[1]),
                   np.linspace(img_extent[2], img_extent[3], btd.shape[0])[::-1],
                   data_plot, levels=[2.0, 50], colors=['red'], alpha=0.5, transform=geos_crs, zorder=10)
    else:
        # Clasificación estándar
        riesgo = np.zeros_like(btd)
        riesgo[btd >= 2.0] = 3; riesgo[(btd >= 1.0) & (btd < 2.0)] = 2; riesgo[(btd > 0) & (btd < 1.0)] = 1
        cmap = mcolors.ListedColormap(['none', '#00FFFF', '#FFD700', '#FF0000'])
        norm = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap.N)
        ax.imshow(riesgo, origin='upper', extent=img_extent, transform=geos_crs, cmap=cmap, norm=norm, alpha=0.6, zorder=10)

    # 2. CAPAS GEOGRÁFICAS (DEPARTAMENTOS Y LIMA)
    # Usamos GeoPandas para leer los shapes, es más seguro que Cartopy Reader
    try:
        if os.path.exists(RUTA_DEPTOS):
            deptos = gpd.read_file(RUTA_DEPTOS).to_crs(epsg=4326)
            ax.add_geometries(deptos.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2, zorder=20)
        
        if os.path.exists(RUTA_LIMA):
            lima = gpd.read_file(RUTA_LIMA).to_crs(epsg=4326)
            ax.add_geometries(lima.geometry, ccrs.PlateCarree(), edgecolor='gray', facecolor='none', linewidth=0.8, zorder=21)
    except Exception as e:
        print(f"Error cargando shapes base: {e}")

    # 3. RED VIAL
    vias_detectadas = []
    km_afectados = 0
    
    if mostrar_vias and os.path.exists(RUTA_RED_VIAL):
        try:
            gdf = gpd.read_file(RUTA_RED_VIAL).to_crs(epsg=4326)
            gdf = gpd.clip(gdf, box(*extent))
            
            col_cod = 'cCodRuta' if 'cCodRuta' in gdf.columns else 'RUTA'
            # Mapeo seguro
            gdf['NOMBRE'] = gdf[col_cod].apply(lambda x: MAPA_CODIGOS.get(str(x).strip().upper(), "Otras"))
            
            # Dibujamos las vías OTRAS primero
            otras = gdf[gdf['NOMBRE'] == "Otras"]
            if not otras.empty:
                ax.add_geometries(otras.geometry, ccrs.PlateCarree(), facecolor='none', edgecolor='#444444', linewidth=0.8, alpha=0.7, zorder=25)
            
            # Dibujamos las vías IMPORTANTES encima
            for nombre, color in MAPA_COLORES.items():
                vias = gdf[gdf['NOMBRE'] == nombre]
                if not vias.empty:
                    ax.add_geometries(vias.geometry, ccrs.PlateCarree(), facecolor='none', edgecolor=color, linewidth=2.5, zorder=30)
                    
                    # Simulación simple de detección (si hay niebla roja en todo el mapa)
                    if np.max(btd) > 2.0:
                         vias_detectadas.append(nombre)
                         
        except Exception as e: print(f"Error Red Vial: {e}")

    # 4. EJES Y GRILLAS
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--', zorder=40)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 9, 'color': 'black'}
    gl.ylabel_style = {'size': 9, 'color': 'black'}

    # 5. TÍTULO Y LEYENDA
    plt.title(titulo_str, fontweight='bold', fontsize=12, pad=10)
    
    patches = []
    if mostrar_vias:
        patches.append(Patch(facecolor='red', alpha=0.5, label='Riesgo Alto (>2.0 K)'))
        for n, c in MAPA_COLORES.items():
            patches.append(Patch(edgecolor=c, facecolor='none', linewidth=2, label=n))
        patches.append(Patch(edgecolor='#444444', label='Red Vial Nacional'))
    else:
        patches = [
            Patch(facecolor='#FF0000', label='Niebla (<1km)'), 
            Patch(facecolor='#FFD700', label='Neblina (1-5km)'), 
            Patch(facecolor='#00FFFF', label='Bruma (>5km)')
        ]
    
    ax.legend(handles=patches, loc='lower left' if not mostrar_vias else 'upper right', fontsize=8, framealpha=0.9).set_zorder(50)
    
    output = tempfile.NamedTemporaryFile(suffix='.png', delete=False).name
    plt.savefig(output, bbox_inches='tight', dpi=150) # DPI más alto para mejor calidad
    plt.close(fig)
    return output, km_afectados, list(set(vias_detectadas))

# --- 7. GIF ---
def generar_gif_animado(zona_sel, extent):
    sabueso = GOESDownloader()
    ahora = datetime.now(timezone.utc)
    inicio = ahora - timedelta(hours=3)
    
    frames = []
    
    current = inicio
    while current <= ahora:
        # Aquí estaba el error: Si devuelve None, saltamos al siguiente ciclo
        res = sabueso.encontrar_imagen_cercana(current)
        if res is not None:
            f13, f07, dt = res
            datos = procesar_datos_imagen(f13, f07, extent, sabueso)
            if datos:
                btd, img_ext, geos_crs = datos
                titulo = f"{zona_sel} - {dt.strftime('%H:%M UTC')}"
                img_path, _, _ = generar_plot_base(extent, btd, img_ext, geos_crs, titulo, mostrar_vias=False)
                if img_path:
                    frames.append(imageio.imread(img_path))
        
        current += timedelta(minutes=30)
    
    if not frames: return None
    
    gif_path = "animacion_satelite.gif"
    imageio.mimsave(gif_path, frames, fps=2, loop=0)
    return gif_path

# --- 8. INTERFAZ STREAMLIT ---
st.title("Monitoreo de nieblas - Perú")

st.sidebar.header("Menú de Control")
modulo = st.sidebar.selectbox("Módulo:", ["Dinámica (GIF)", "Mapa Actual", "Alerta Vial (Lima)"])

ZONAS = {
    "LIMA": [-79.5, -75, -13.5, -10],
    "PERU": [-90, -60, -20, 2.5],
    "NORTE": [-82, -69, -10, 2.5],
    "CENTRO": [-80, -68, -16, -7],
    "SUR": [-78, -68, -19, -13]
}

if modulo == "Dinámica (GIF)":
    st.subheader("🎥 Animación Satelital (Últimas 3 horas)")
    zona_gif = st.selectbox("Seleccione Zona:", list(ZONAS.keys()))
    
    if st.button("Generar Animación"):
        with st.spinner("Descargando secuencia... esto puede tardar unos minutos."):
            try:
                gif_file = generar_gif_animado(zona_gif, ZONAS[zona_gif])
                if gif_file:
                    st.image(gif_file, caption=f"Evolución de Niebla - {zona_gif}")
                else:
                    st.warning("No se encontraron suficientes imágenes recientes para crear el GIF.")
            except Exception as e:
                st.error(f"Error al generar GIF: {e}")

elif modulo == "Mapa Actual":
    st.subheader("📍 Monitoreo en Tiempo Real")
    zona_map = st.selectbox("Zona:", list(ZONAS.keys()))
    
    if st.button("Cargar Última Imagen"):
        with st.spinner("Procesando satélite..."):
            sabueso = GOESDownloader()
            res = sabueso.encontrar_ultima_imagen()
            if res:
                f13, f07, dt = res
                datos = procesar_datos_imagen(f13, f07, ZONAS[zona_map], sabueso)
                if datos:
                    btd, ext, crs = datos
                    titulo = f"MONITOREO - {zona_map}\n{dt.strftime('%d/%m/%Y %H:%M UTC')}"
                    img, _, _ = generar_plot_base(ZONAS[zona_map], btd, ext, crs, titulo, mostrar_vias=False)
                    st.image(img)
                else: st.error("Error procesando datos.")
            else: st.error("No hay datos recientes disponibles en NOAA.")

elif modulo == "Alerta Vial (Lima)":
    st.subheader("🚨 Mapa de Peligro Vial - Lima")
    st.info("Analizando intersección de niebla densa con Red Vial Nacional.")
    
    if st.button("Ejecutar Análisis de Riesgo"):
        with st.spinner("Generando mapa de alta resolución..."):
            extent_lima_vial = [-77.8, -76.5, -12.6, -11.4]
            sabueso = GOESDownloader()
            res = sabueso.encontrar_ultima_imagen()
            if res:
                f13, f07, dt = res
                datos = procesar_datos_imagen(f13, f07, extent_lima_vial, sabueso)
                if datos:
                    btd, ext, crs = datos
                    titulo = f"RIESGO VIAL - LIMA\n{dt.strftime('%H:%M UTC')}"
                    img, km, vias = generar_plot_base(extent_lima_vial, btd, ext, crs, titulo, mostrar_vias=True)
                    
                    c1, c2 = st.columns(2)
                    c1.metric("Vías en Riesgo", ", ".join(vias) if vias else "Ninguna")
                    c2.metric("Nivel Alerta", "ALTO" if len(vias)>0 else "BAJO")
                    st.image(img)
            else: st.error("Sin datos.")
