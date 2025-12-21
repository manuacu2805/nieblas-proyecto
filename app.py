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
from shapely.geometry import box
import imageio.v2 as imageio
import warnings
import tempfile
import zipfile
import shutil
from scipy.ndimage import gaussian_filter

# --- 1. CONFIGURACIÓN ---
st.set_page_config(page_title="Monitoreo de Nieblas - Perú", layout="wide", page_icon="🌫️")
warnings.filterwarnings("ignore")

# --- 2. GESTIÓN DE ARCHIVOS ---
# Nota: Si ya tienes la carpeta 'shapes' localmente, el código la usará.
# Si no, intentará descargar de Drive como respaldo.
DRIVE_FILE_ID = '1xR1bv7U654MfqjvyCh8aq0dEaxXTW1cl'
ZIP_NAME = 'red_vial.zip'
EXTRACT_DIR = 'shapes/red_vial_unzipped'

def buscar_shp_red_vial(directorio):
    candidato = None
    max_size = 0
    for root, dirs, files in os.walk(directorio):
        for file in files:
            if file.lower().endswith(".shp"):
                ruta_completa = os.path.join(root, file)
                size = os.path.getsize(ruta_completa)
                if size > max_size:
                    max_size = size
                    candidato = ruta_completa
    return candidato

def preparar_datos():
    if not os.path.exists('shapes'): os.makedirs('shapes')
    if not os.path.exists(EXTRACT_DIR): os.makedirs(EXTRACT_DIR)

    ruta_zip = os.path.join('shapes', ZIP_NAME)

    # Intentar descargar solo si no existe o es muy pequeño (y no tenemos los shapes ya)
    # Si tú subes la carpeta 'shapes' al repositorio, esta parte se saltará automáticamente.
    if not os.path.exists(ruta_zip) or os.path.getsize(ruta_zip) < 1000:
        try:
            # Solo descargamos si NO encontramos ya un shape válido descomprimido
            if not buscar_shp_red_vial(EXTRACT_DIR):
                if os.path.exists(ruta_zip): os.remove(ruta_zip)
                import gdown
                url = f'https://drive.google.com/uc?id={DRIVE_FILE_ID}'
                gdown.download(url, ruta_zip, quiet=False)
        except Exception as e:
            # Si falla la descarga, no es crítico si el usuario ya puso los archivos
            pass

    ruta_shp_red = buscar_shp_red_vial(EXTRACT_DIR)
    if not ruta_shp_red and os.path.exists(ruta_zip):
        try:
            with zipfile.ZipFile(ruta_zip, 'r') as zip_ref:
                zip_ref.extractall(EXTRACT_DIR)
            ruta_shp_red = buscar_shp_red_vial(EXTRACT_DIR)
        except Exception as e:
            return None, None, None, f"Error descomprimiendo: {e}"

    ruta_deptos = None
    ruta_lima = None
    # Buscamos recursivamente en la carpeta shapes
    for root, dirs, files in os.walk('shapes'):
        if 'Departamentos.shp' in files: ruta_deptos = os.path.join(root, 'Departamentos.shp')
        if 'LIMA.shp' in files: ruta_lima = os.path.join(root, 'LIMA.shp')

    return ruta_shp_red, ruta_deptos, ruta_lima, "OK"

RED_PATH, DEPTOS_PATH, LIMA_PATH, STATUS_MSG = preparar_datos()

with st.sidebar:
    st.header("🛠️ Estado de Archivos")
    if RED_PATH: st.success(f"✅ Red Vial: Lista")
    else: st.error(f"❌ Error Red Vial: {STATUS_MSG}")
    
    if DEPTOS_PATH: st.success("✅ Deptos: OK")
    else: st.warning("⚠️ Falta: Departamentos.shp")
    
    if LIMA_PATH: st.success("✅ Lima: OK")
    else: st.warning("⚠️ Falta: LIMA.shp")

# --- 3. DICCIONARIOS ---
MAPA_CODIGOS = {
    "PE-1NA": "Serpetín de Pasamayo",
    "PE-1N":  "Panamericana Norte",
    "PE-1S":  "Panamericana Sur",
    "PE-22":  "Carretera Central",
    "PE-20A": "Carretera Lima-Canta"
}

MAPA_COLORES = {
    "Panamericana Norte": "green",
    "Serpetín de Pasamayo": "blue",
    "Panamericana Sur": "brown",
    "Carretera Central": "purple",
    "Carretera Lima-Canta": "magenta"
}

UMBRAL_ALTO = 2.0
UMBRAL_MEDIO = 1.0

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
        for i in range(2):
            tiempo_check = fecha_objetivo - timedelta(minutes=10 * i)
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
    
    x_idx = (np.abs(x[:] - x_ang)).argmin()
    y_idx = (np.abs(y[:] - y_ang)).argmin()
    return x_idx, y_idx

def igualando_shape(b1, b2):
    min_h = min(b1.shape[0], b2.shape[0])
    min_w = min(b1.shape[1], b2.shape[1])
    return b1[:min_h, :min_w], b2[:min_h, :min_w]

# --- 6. PROCESAMIENTO ---
def procesar_datos_imagen(f13, f07, extent, sabueso):
    if f13 is None or f07 is None: return None
    l13 = sabueso.descargar(f13); l07 = sabueso.descargar(f07)
    if not l13 or not l07: return None
    
    try:
        nc13 = Dataset(l13); nc07 = Dataset(l07)
        proj = nc13.variables['goes_imager_projection']
        sat_lon = proj.longitude_of_projection_origin; sat_h = proj.perspective_point_height
        x = nc13.variables['x']; y = nc13.variables['y']
        
        x_full = x[:]; y_full = y[:]
        
        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x, y, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x, y, sat_lon)
        x1, x2 = sorted([ix_min, ix_max]); y1, y2 = sorted([iy_min, iy_max])
        
        d13 = nc13.variables['CMI'][y1:y2, x1:x2] - 273.15
        d07 = nc07.variables['CMI'][y1:y2, x1:x2] - 273.15
        d13, d07 = igualando_shape(d13, d07)
        btd = d13 - d07
        
        extra_data = {
            'x_full': x_full, 'y_full': y_full, 
            'sat_lon': sat_lon, 
            'x1': x1, 'y1': y1
        }
        
        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, satellite_height=sat_h)
        x_m = x[:] * sat_h; y_m = y[:] * sat_h
        img_extent = (x_m[x1], x_m[x2], y_m[y2], y_m[y1])
        
        nc13.close(); nc07.close()
        return btd, img_extent, geos_crs, extra_data
    except: return None

# --- 7. PLOTEO GENERAL (MODIFICADO: CON LEYENDA Y FECHA) ---
def generar_plot_simple(extent, btd, img_extent, geos_crs, titulo_base, dt_obj):
    fig = plt.figure(figsize=(10, 10))
    try: tiler = cimgt.GoogleTiles(style='street')
    except: tiler = cimgt.OSM()
    
    ax = plt.axes(projection=tiler.crs)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_image(tiler, 8)
    
    riesgo = np.zeros_like(btd)
    riesgo[btd >= UMBRAL_ALTO] = 3
    riesgo[(btd >= UMBRAL_MEDIO) & (btd < UMBRAL_ALTO)] = 2
    riesgo[(btd > 0) & (btd < UMBRAL_MEDIO)] = 1
    
    cmap = mcolors.ListedColormap(['none', '#00FFFF', '#FFD700', '#FF0000'])
    norm = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap.N)
    ax.imshow(riesgo, origin='upper', extent=img_extent, transform=geos_crs, cmap=cmap, norm=norm, alpha=0.6, zorder=10)

    if DEPTOS_PATH:
        try:
            deptos = gpd.read_file(DEPTOS_PATH).to_crs(epsg=4326)
            ax.add_geometries(deptos.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.0, zorder=20)
        except: pass

    # --- CAMBIO 1: FECHA COMPLETA ---
    hora_peru = dt_obj - timedelta(hours=5)
    fecha_str = hora_peru.strftime("%d/%m/%Y")
    
    plt.title(f"{titulo_base}\nFecha: {fecha_str} | {dt_obj.strftime('%H:%M UTC')} | {hora_peru.strftime('%H:%M Local PE')}", fontweight='bold')

    # --- CAMBIO 2: LEYENDA AGREGADA ---
    patches = [
        Patch(facecolor='#FF0000', alpha=0.6, label='Riesgo ALTO (Niebla)'),
        Patch(facecolor='#FFD700', alpha=0.6, label='Riesgo MEDIO (Neblina)'),
        Patch(facecolor='#00FFFF', alpha=0.6, label='Riesgo BAJO (Bruma)')
    ]
    ax.legend(handles=patches, loc='lower right', framealpha=0.9, fontsize=9).set_zorder(100)

    output = tempfile.NamedTemporaryFile(suffix='.png', delete=False).name
    plt.savefig(output, bbox_inches='tight', dpi=100)
    plt.close(fig)
    return output

# --- 8. PLOTEO VIAL (MODIFICADO: CON FECHA) ---
def generar_plot_vial(extent, btd, img_extent, geos_crs, dt_obj, extra_data):
    btd_smooth = gaussian_filter(btd, sigma=0.8)
    
    fig = plt.figure(figsize=(12, 12))
    try: tiler = cimgt.GoogleTiles(style='street')
    except: tiler = cimgt.OSM()
    
    ax = plt.axes(projection=tiler.crs)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_image(tiler, 11, zorder=0)

    # Niebla
    x_len = btd.shape[1]; y_len = btd.shape[0]
    x_grid = np.linspace(img_extent[0], img_extent[1], x_len)
    y_grid = np.linspace(img_extent[2], img_extent[3], y_len)[::-1]

    ax.contourf(x_grid, y_grid, btd_smooth, 
                levels=[0.2, UMBRAL_MEDIO, UMBRAL_ALTO, 50], 
                colors=['#00FFFF', '#FFD700', '#FF0000'], 
                transform=geos_crs, alpha=0.5, zorder=10)

    reporte_vias = {}
    try:
        if RED_PATH and os.path.exists(RED_PATH):
            gdf = gpd.read_file(RED_PATH).to_crs(epsg=4326)
            gdf = gpd.clip(gdf, box(*extent))
            gdf_utm = gdf.to_crs(epsg=32718)
            
            col_cod = 'cCodRuta' if 'cCodRuta' in gdf.columns else 'RUTA'
            
            def traducir(codigo):
                cod = str(codigo).strip().upper()
                return MAPA_CODIGOS.get(cod, "Otras Vías")
            
            gdf['NOMBRE_FINAL'] = gdf[col_cod].apply(traducir)

            # Dibujar OTRAS
            vias_otras = gdf[gdf['NOMBRE_FINAL'] == "Otras Vías"]
            if not vias_otras.empty:
                ax.add_geometries(vias_otras.geometry, crs=ccrs.PlateCarree(),
                                  facecolor='none', edgecolor='#222222', linewidth=0.8, alpha=0.6, zorder=30)

            # Dibujar PRINCIPALES
            for nombre_via, color_fijo in MAPA_COLORES.items():
                vias_filtradas = gdf[gdf['NOMBRE_FINAL'] == nombre_via]
                if not vias_filtradas.empty:
                    ax.add_geometries(vias_filtradas.geometry, crs=ccrs.PlateCarree(),
                                      facecolor='none', edgecolor=color_fijo, linewidth=3, zorder=55)

            # CALCULO
            x_rad = extra_data['x_full']; y_rad = extra_data['y_full']
            sat_lon = extra_data['sat_lon']
            x1_offset = extra_data['x1']; y1_offset = extra_data['y1']
            
            if np.max(btd_smooth) >= UMBRAL_ALTO:
                for idx, row in gdf.iterrows():
                    try:
                        nombre = row['NOMBRE_FINAL']
                        if nombre == "Otras Vías": continue
                        
                        c = row.geometry.centroid
                        xi, yi = lonlat2gestoacionario(c.x, c.y, x_rad, y_rad, sat_lon)
                        idx_x = int(xi - x1_offset)
                        idx_y = int(yi - y1_offset)
                        
                        if 0 <= idx_x < btd_smooth.shape[1] and 0 <= idx_y < btd_smooth.shape[0]:
                            if btd_smooth[idx_y, idx_x] >= UMBRAL_ALTO:
                                km = gdf_utm.loc[idx].geometry.length / 1000.0
                                reporte_vias[nombre] = reporte_vias.get(nombre, 0) + km
                    except: continue
        else:
            st.sidebar.warning("⚠️ No se encontró el SHP de Red Vial.")

    except Exception as e:
        st.sidebar.error(f"Error procesando red vial: {e}")

    # B. CAPAS BASE
    if DEPTOS_PATH:
        try: ax.add_geometries(gpd.read_file(DEPTOS_PATH).to_crs(epsg=4326).geometry, ccrs.PlateCarree(), edgecolor='gray', facecolor='none', linewidth=1.5, zorder=20)
        except: pass
    
    if LIMA_PATH:
        try:
            gdf_lima = gpd.read_file(LIMA_PATH).to_crs(epsg=4326)
            ax.add_geometries(gdf_lima.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=0.3, zorder=21)
            for idx, row in gdf_lima.iterrows():
                nombre_prov = row.get('NOMBPROV') or row.get('PROVINCIAS') or row.get('NOM_PROV')
                if nombre_prov:
                    centroid = row.geometry.centroid
                    if (extent[0] < centroid.x < extent[1]) and (extent[2] < centroid.y < extent[3]):
                        ax.text(centroid.x, centroid.y, nombre_prov, transform=ccrs.PlateCarree(), fontsize=6, color='black', weight='bold', ha='center', va='center', bbox=dict(facecolor='white', alpha=0.5, pad=0.5, edgecolor='none'), zorder=55)
        except: pass

    # ESTÉTICA
    gl = ax.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--', zorder=60)
    gl.top_labels = False; gl.right_labels = False
    
    # --- CAMBIO 1: FECHA COMPLETA AQUÍ TAMBIÉN ---
    local_time = dt_obj - timedelta(hours=5)
    fecha_str = local_time.strftime("%d/%m/%Y")
    
    plt.title(f"MONITOREO DE NIEBLAS IMPACTO VIAL\nFecha: {fecha_str} | Imagen: {dt_obj.strftime('%H:%M UTC')} | Local: {local_time.strftime('%H:%M %p')}", fontweight='bold', fontsize=14, pad=15)

    patches = [
        Patch(facecolor='#FF0000', alpha=0.5, label='Riesgo ALTO (Niebla)'),
        Patch(facecolor='#FFD700', alpha=0.5, label='Riesgo MEDIO (Neblina)'),
        Patch(facecolor='#00FFFF', alpha=0.5, label='Riesgo BAJO (Bruma)')
    ]
    for nombre, color in MAPA_COLORES.items():
        patches.append(Patch(edgecolor=color, facecolor='none', linewidth=3, label=nombre))
    patches.append(Patch(edgecolor='#222222', facecolor='none', linewidth=1.0, label='Otras Vías'))
    
    ax.legend(handles=patches, loc='upper right', framealpha=1, fontsize=10).set_zorder(60)

    # CUADRO DE TEXTO
    top_text = "VÍAS AFECTADAS (Riesgo Alto):\n"
    if reporte_vias:
        for via, km in sorted(reporte_vias.items(), key=lambda x: x[1], reverse=True):
            top_text += f"• {via}: {km:.1f} km\n"
    else:
        top_text += "Ninguna vía principal afectada"
        
    ax.text(0.02, 0.04, top_text, transform=ax.transAxes, fontsize=10, 
            verticalalignment='bottom', bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.5'), zorder=100)

    output = tempfile.NamedTemporaryFile(suffix='.png', delete=False).name
    plt.savefig(output, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return output

# --- 9. GIF ---
def generar_gif_animado(zona_sel, extent):
    sabueso = GOESDownloader()
    ahora = datetime.now(timezone.utc)
    inicio = ahora - timedelta(hours=3)
    frames = []
    current = inicio
    while current <= ahora:
        res = sabueso.encontrar_imagen_cercana(current)
        if res is not None:
            f13, f07, dt = res
            datos = procesar_datos_imagen(f13, f07, extent, sabueso)
            if datos:
                btd, img_ext, geos_crs, _ = datos
                img_path = generar_plot_simple(extent, btd, img_ext, geos_crs, f"{zona_sel}", dt)
                frames.append(imageio.imread(img_path))
        current += timedelta(minutes=30)
    
    if not frames: return None
    gif_path = "animacion_satelite.gif"
    imageio.mimsave(gif_path, frames, fps=2, loop=0)
    return gif_path

# --- 10. INTERFAZ ---
st.title("Monitoreo de nieblas - Perú")
modulo = st.sidebar.selectbox("Módulo:", ["Dinámica - 3hrs(GIF)", "Mapa Actual", "Alerta Vial (Lima)"])

ZONAS = {
    "LIMA": [-79.5, -75, -13.5, -10],
    "PERU": [-90, -60, -20, 2.5],
    "NORTE": [-82, -69, -10, 2.5],
    "CENTRO": [-80, -68, -16, -7],
    "SUR": [-78, -68, -19, -13]
}

if modulo == "Dinámica - 3hrs(GIF)":
    st.subheader("🎥 Animación Satelital (Últimas 3 horas)")
    zona_gif = st.selectbox("Seleccione Zona:", list(ZONAS.keys()))
    if st.button("Generar Animación"):
        with st.spinner("Generando animación..."):
            gif_file = generar_gif_animado(zona_gif, ZONAS[zona_gif])
            if gif_file: st.image(gif_file, caption=f"Evolución - {zona_gif}")
            else: st.warning("Datos insuficientes.")

elif modulo == "Mapa Actual":
    st.subheader("📍 Monitoreo en Tiempo Real")
    zona_map = st.selectbox("Zona:", list(ZONAS.keys()))
    if st.button("Cargar Última Imagen"):
        with st.spinner("Procesando..."):
            sabueso = GOESDownloader()
            res = sabueso.encontrar_ultima_imagen()
            if res:
                f13, f07, dt = res
                datos = procesar_datos_imagen(f13, f07, ZONAS[zona_map], sabueso)
                if datos:
                    btd, ext, crs, _ = datos
                    img = generar_plot_simple(ZONAS[zona_map], btd, ext, crs, f"MONITOREO - {zona_map}", dt)
                    st.image(img)
            else: st.error("No hay datos recientes.")

elif modulo == "Alerta Vial (Lima)":
    st.subheader("🚨 Mapa de Peligro Vial - Lima")
    if st.button("Ejecutar Análisis Vial"):
        with st.spinner("Generando mapa de riesgo vial..."):
            extent_lima_vial = [-77.8, -76.5, -12.6, -11.4]
            sabueso = GOESDownloader()
            res = sabueso.encontrar_ultima_imagen()
            if res:
                f13, f07, dt = res
                datos = procesar_datos_imagen(f13, f07, extent_lima_vial, sabueso)
                if datos:
                    btd, ext, crs, extra_data = datos
                    img_path = generar_plot_vial(extent_lima_vial, btd, ext, crs, dt, extra_data)
                    st.image(img_path)
            else: st.error("Sin datos.")
# --- 11. PIE DE PÁGINA (FOOTER) ---
# Pégalo aquí, al final de todo y pegado a la izquierda:
st.markdown("""
    <hr style='margin-top: 50px; margin-bottom: 10px; border: 0; border-top: 1px solid #eee;'>
    <div style="text-align: center; font-size: 13px; color: #888;">
        <p>
            Elaborado por <b>Manuel Acuña Inga</b><br>
            Lima - Perú 2025<br>
            <i>Ingeniería Meteorológica y Gestión de Riesgos Climáticos - UNALM - CPTA</i>
        </p>
    </div>
    """, unsafe_allow_html=True)
