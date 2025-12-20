%%capture
!pip install s3fs
!pip install netCDF4
!pip install cartopy
!pip install imageio
!pip install boto3

import os
import s3fs
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from datetime import datetime, timedelta
import cartopy, cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
from datetime import datetime, timedelta
import os
import imageio.v2 as imageio
from IPython.display import Image, display

# Clase para descarga de datos
import os
import s3fs
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from datetime import datetime, timedelta
import cartopy, cartopy.crs as ccrs
class GOESDownloader:
    def __init__(self, satelite=19, fecha=None):
        '''
        Constructor de la clase.

        Parámetros:
            - satelite (int or str): El número de satélite GOES, por defecto 16.
            - fecha (str o None): El formato de fecha es YYYYmmddHHMM,
                                  por ejemplo:
                                        - 202401011800
                                        - 202405051250

        Es la función que inicializa la instancia de clase y configura atributos iniciales.

        Ejemplos:
            aws = GOESDownloader(satelite=18, fecha=202405051250)
            aws = GOESDownloader(satelite=18, fecha='202405051250')
            aws = GOESDownloader(satelite='16', fecha='202405051250')
        '''
        self.fs = s3fs.S3FileSystem(anon=True)
        self.bucket = f'noaa-goes{satelite}'
        self.fecha = self.__today() if fecha is None else fecha

    def __today(self):
        """
        Método privado para obtener la fecha actual ajustada a intervalos de 10 minutos,
        considerando el delay con la información satelital presente.

        Returns:
            - str: Fecha en formato %Y%m%d%H%M
        """
        fecha = datetime.now() - timedelta(minutes=12)
        minutos = fecha.minute // 10 * 10
        fecha = fecha.replace(minute=minutos, second=0, microsecond=0)
        return fecha.strftime('%Y%m%d%H%M')

    def query_avaible_product(self, sensor='ABI', producto='CMIP', fecha=None,  **kwarg):
        # Obteniendo filtros en caso de existir
        filters = kwarg.get('filters', [])
        if not isinstance(filters, list):
            filters = [filters]
        filters = [str(x) for x in filters]

        fecha = self.fecha if fecha is None else fecha
        fecha = datetime.strptime(fecha, '%Y%m%d%H%M')
        # Identificando el nivel de producto
        plevel = 'L1b' if producto=='Rad' else 'L2'
        # producto
        if producto == 'GLM':
            sensor = 'GLM'
            producto = 'LCFA'
        else:
            producto += 'F'

        s3_path = f'{self.bucket}/{sensor}-{plevel}-{producto}/{fecha:%Y/%j/%H}'

        try:
            # Listando el bucket de aws de goes
            files = self.fs.ls(s3_path)
            date_patterns = f's{fecha:%Y%j%H%M}'
            files = self.__filter(files, date_patterns, filters)
            return files
        except:
            print('\t[ ERROR ] Sin información disponible')
            print('\t\t ...compruebe su solicitud.')
            return []

    def download(self, s3_path, filename=None, output_dir='./', force=False):
        if filename is None:
            filename = os.path.basename(s3_path)
        filename = os.path.join(output_dir, filename)
        os.makedirs(output_dir, exist_ok=True)
        # Comprobando existencia previa del archivo
        if not force:
            if os.path.isfile(filename):
                # Verifiando pesos de archivo
                awsfile_size = self.fs.info(s3_path)['size']
                localfile_size = os.path.getsize(filename)
                if localfile_size == awsfile_size:
                    print(f'\t[ EXISTE ] El archivo {filename} ya fue descargado correctamente.')
                    return filename
                else:
                    print(f'\t[ ALERTA ] Archivo {filename} corrupto...')
                    self.download(s3_path, filename, output_dir=output_dir, force=True)
                    return filename
        self.fs.get(s3_path, filename)
        print(f'\t[ DESCARGADO ] {filename}')
        return filename

    def download_all(self, filenames, output_dir='./', force=False):
        downloaded_files = []
        if len(filenames) == 0:
            return downloaded_files

        for filename in filenames:
            downloaded_files.append(self.download(filename, output_dir=output_dir, force=force))

        return downloaded_files

    def __filter(self, array, date_pattern, filters):
        from numpy.core.defchararray import find
        array = np.array(array)
        filters = [str(x) for x in filters]

        # Hacer una copia del array original para mantenerlo intacto
        filtered_array = array.copy()

        # Aplicar filtros de fecha
        filtered_array = filtered_array[find(filtered_array, date_pattern) != -1]

        # Filtrando con las coincidencias
        if len(filters)>0:
            mask = np.zeros(len(filtered_array), dtype=bool)
            for filter_element in filters:
                mask |= find(filtered_array, filter_element) != -1
            return filtered_array[mask]
        return filtered_array

    def preview_img(self, filenames, variable, nrow=1, skip=4, **kwargs):
        if not filenames:
            raise ValueError('No hay archivos para dibujar')

        nelementos = len(filenames)
        ncolumn = int(np.ceil(nelementos/nrow))

        # Definiendo figura para los plots
        figure, axes = plt.subplots(nrow, ncolumn, figsize=(ncolumn*5, nrow*5))

        idx = 0
        for i in range(nrow):
            for j in range(ncolumn):
                if idx >= nelementos: continue
                nc = Dataset(filenames[idx])
                data = nc.variables[variable][:]
                # Realizando plot en posición i,j
                img = axes[i,j].imshow(data[::skip,::skip], **kwargs)
                axes[i,j].set_title(os.path.basename(filenames[idx]).split('_')[1:4],
                                    fontsize=7, fontweight='bold')
                axes[i,j].axis('off')
                nc.close()
                idx += 1

        plt.savefig('subplot_imagenes_descargadas.png', dpi=200, bbox_inches='tight', pad_inches=0)

def lonlat2gestoacionario(lon, lat, x, y):
    xscale, xoffset = x.scale_factor, x.add_offset
    yscale, yoffset = y.scale_factor, y.add_offset

    x, y = latlon2xy(lat, lon)
    col = (x - xoffset)/xscale
    lin = (y - yoffset)/yscale
    return  int(lin), int(col)

def latlon2xy(lat, lon):
    req = 6378137 # meters
    invf = 298.257222096
    rpol = 6356752.31414 # meters
    e = 0.0818191910435
    H = 42164160 # meters
    lambda0 = -1.308996939

    # Convert to radians
    latRad = lat * (np.pi/180)
    lonRad = lon * (np.pi/180)

    # geocentric latitude
    Phi_c = np.arctan(((rpol * rpol)/(req * req)) * np.tan(latRad))
    # geocentric distance to the point on the ellipsoid
    rc = rpol/(np.sqrt(1 - ((e * e) * (np.cos(Phi_c) * np.cos(Phi_c)))))
    sx = H - (rc * np.cos(Phi_c) * np.cos(lonRad - lambda0))
    sy = -rc * np.cos(Phi_c) * np.sin(lonRad - lambda0)
    #
    sz = rc * np.sin(Phi_c)

    # x,y
    x = np.arcsin((-sy)/np.sqrt((sx*sx) + (sy*sy) + (sz*sz)))
    y = np.arctan(sz/sx)

    return x, y

#AUTOMATIZACION ULTIMA 3 HORAS (DIFERENCIA DE BANDAS)

import os
import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
from netCDF4 import Dataset
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
from google.colab import drive
import imageio.v2 as imageio
import warnings
from IPython.display import Image, display
import cartopy.io.img_tiles as cimgt

# Filter warnings
warnings.filterwarnings("ignore")

# 1. MOUNT DRIVE
if not os.path.exists('/content/drive'):
    drive.mount('/content/drive')

# --- DOWNLOAD CLASS ---
class GOESDownloader:
    def __init__(self, satelite=19, fecha=None):
        self.satelite = satelite
        self.fecha = fecha
        self.bucket_name = 'noaa-goes19'
        self.s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))

    def query_avaible_product(self, producto='CMIP', filters=None):
        if self.fecha is None: return []
        dt = datetime.strptime(self.fecha, '%Y%m%d%H%M')
        prefix = f"ABI-L2-{producto}F/{dt.strftime('%Y')}/{dt.strftime('%j')}/{dt.strftime('%H')}/"
        try:
            response = self.s3_client.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)
            if 'Contents' not in response: return []
            files = [obj['Key'] for obj in response['Contents']]
            time_str = f"s{dt.strftime('%Y%j%H%M')}"
            filtered = []
            for f in files:
                if time_str in f:
                    if filters:
                        if any(ch in f for ch in filters): filtered.append(f)
                    else: filtered.append(f)
            return filtered
        except: return []

    def download_all(self, file_list, output_dir='DATA'):
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        local_files = []
        for remote in file_list:
            fname = remote.split('/')[-1]
            local_path = os.path.join(output_dir, fname)
            if not os.path.exists(local_path):
                print(f"Descargando {fname}...")
                self.s3_client.download_file(self.bucket_name, remote, local_path)
            local_files.append(local_path)
        return local_files

# --- MATH FUNCTIONS ---
def lonlat2gestoacionario(lon, lat, x, y, lon_origin):
    req = 6378137.0
    rpol = 6356752.31414
    H = 42164160.0
    lon_rad = np.radians(lon)
    lat_rad = np.radians(lat)
    lambda_0 = np.radians(lon_origin)
    phi_c = np.arctan((rpol**2 / req**2) * np.tan(lat_rad))
    r_c = rpol / np.sqrt(1 - (1 - rpol**2 / req**2) * (np.cos(phi_c))**2)
    sx = r_c * np.cos(phi_c) * np.cos(lon_rad - lambda_0)
    sy = -r_c * np.cos(phi_c) * np.sin(lon_rad - lambda_0)
    sz = r_c * np.sin(phi_c)
    vx = H - sx
    vy = sy
    vz = sz
    r_sat = np.sqrt(vx**2 + vy**2 + vz**2)
    y_ang = np.arctan(vz / vx)
    x_ang = -np.arcsin(vy / r_sat)
    x_idx = (np.abs(x[:] - x_ang)).argmin()
    y_idx = (np.abs(y[:] - y_ang)).argmin()
    return x_idx, y_idx

def igualando_shape(*banda):
    minshape = (min(b.shape[0] for b in banda), min(b.shape[1] for b in banda))
    return [b[:minshape[0], :minshape[1]] for b in banda]

# --- GENERATOR FUNCTION (GOOGLE EARTH STYLE) ---
def generar_imagen_unica(date_str, extent, nombre_zona, output_filename):
    print(f"\n[Procesando] {date_str} ...")

    try:
        # 1. DOWNLOAD
        aws = GOESDownloader(satelite=19, fecha=date_str)
        lista_archivos = aws.query_avaible_product(producto='CMIP', filters=['C13', 'C07'])
        if len(lista_archivos) < 2: return False
        archivos_descargados = aws.download_all(lista_archivos, output_dir='DATA')

        banda_13 = Dataset([f for f in archivos_descargados if 'C13' in f][0])
        banda_07 = Dataset([f for f in archivos_descargados if 'C07' in f][0])

        # 2. PROCESSING
        proj_info = banda_13.variables['goes_imager_projection']
        sat_lon = proj_info.longitude_of_projection_origin
        x = banda_13.variables['x']
        y = banda_13.variables['y']

        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x, y, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x, y, sat_lon)
        x1, x2 = sorted([ix_min, ix_max])
        y1, y2 = sorted([iy_min, iy_max])

        data_13 = banda_13.variables['CMI'][y1:y2, x1:x2] - 273.15
        data_07 = banda_07.variables['CMI'][y1:y2, x1:x2] - 273.15
        data_13, data_07 = igualando_shape(data_13, data_07)
        dif_niebla = data_13 - data_07

        # 3. VISUALIZATION WITH GOOGLE EARTH

        # A. Configure Google Tiles (Satellite view)
        google_tiles = cimgt.GoogleTiles(style='street') # or 'street'

        fig = plt.figure(figsize=(12, 10))

        # IMPORTANT: Use Google projection for the base map
        ax = plt.axes(projection=google_tiles.crs)

        # Set extent using PlateCarree
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        # B. Add Google background
        zoom_level = 9 if 'LIMA' in nombre_zona else 8
        ax.add_image(google_tiles, zoom_level)

        # C. Fog Layer (Transparent)
        niebla_masked = np.ma.masked_less(dif_niebla, 0.5)

        # Use transform=ccrs.PlateCarree() because data is in Lat/Lon
        img_fog = ax.imshow(niebla_masked, origin='upper', extent=extent,
                            transform=ccrs.PlateCarree(),
                            cmap='plasma_r', vmin=0, vmax=5,
                            alpha=0.6, # <--- TRANSPARENCIA (0.0 transparente - 1.0 sólido)
                            zorder=10)

        cbar = plt.colorbar(img_fog, orientation='vertical', pad=0.02, shrink=0.7)
        cbar.set_label('Intensidad Niebla (K)', fontsize=10, weight='bold')

        # Borders
        ax.add_feature(cfeature.BORDERS, edgecolor='white', linewidth=0.5)

        # 4. SHAPEFILES

        # Departments (White)
        ruta_deptos = '/content/drive/MyDrive/DEPARTAMENTO/Departamentos.shp'
        try:
            shp_deptos = ShapelyFeature(Reader(ruta_deptos).geometries(), ccrs.PlateCarree(),
                                        edgecolor='white', facecolor='none', linewidth=0.8)
            ax.add_feature(shp_deptos)
        except: pass

        # Provinces Lima (Black + Labels)
        ruta_prov_lima = '/content/drive/MyDrive/PROVINCIAS_LIMA/LIMA.shp'
        try:
            reader_lima = Reader(ruta_prov_lima)
            shp_lima = ShapelyFeature(reader_lima.geometries(), ccrs.PlateCarree(),
                                      edgecolor='black', facecolor='none', linewidth=0.3)
            ax.add_feature(shp_lima)

            for record in reader_lima.records():
                attrs = record.attributes
                nombre_prov = attrs.get('NOMBPROV', attrs.get('PROVINCIAS', ''))
                if nombre_prov:
                    centroid = record.geometry.centroid
                    if (extent[0] < centroid.x < extent[1]) and (extent[2] < centroid.y < extent[3]):
                        ax.text(centroid.x, centroid.y, nombre_prov,
                                transform=ccrs.PlateCarree(),
                                fontsize=6, color='black', weight='bold',
                                ha='center', va='center')
        except: pass

        # Titles and Grids
        dt_obj = datetime.strptime(date_str, '%Y%m%d%H%M')
        dt_local = dt_obj - timedelta(hours=5)

        texto_fecha = dt_obj.strftime('%d/%m/%Y')
        texto_utc = dt_obj.strftime('%H:%M UTC')
        texto_peru = dt_local.strftime('%H:%M HL')

        gl = ax.gridlines(draw_labels=True, color='white', linestyle='--', linewidth=0.5, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 10, 'color': 'black', 'weight': 'bold'}
        gl.ylabel_style = {'size': 10, 'color': 'black', 'weight': 'bold'}

        titulo_completo = f"MONITOREO DE NIEBLA NOCTURNA-{nombre_zona}\n{texto_fecha} | {texto_utc} | {texto_peru}"

        plt.title(titulo_completo, fontsize=11, loc='center', pad=10, weight='bold')
        plt.title(f'GOES-19 (10.3-3.9µm) + Google Earth', fontsize=8, loc='left')

        plt.savefig(output_filename, bbox_inches='tight', dpi=200)
        plt.close(fig)

        banda_13.close()
        banda_07.close()
        return True

    except Exception as e:
        print(f"[Error] {e}")
        return False

# --- AUTOMATION FUNCTION (REAL TIME) ---
def miRGB_animacion():

    # ---------------------------------------------------------
    # 1. TIME CALCULATION (THE BRAIN)
    # ---------------------------------------------------------
    # Get current system time in UTC (Satellites use UTC)
    ahora_utc = datetime.utcnow()

    # Round to the previous exact hour (minute 00)
    fin_utc = ahora_utc.replace(minute=0, second=0, microsecond=0)

    # Calculate start time (3 hours ago)
    inicio_utc = fin_utc - timedelta(hours=3)

    print(f"\n--- CONFIGURACIÓN AUTOMÁTICA (TIEMPO REAL) ---")
    print(f"Hora Actual (UTC):  {ahora_utc.strftime('%H:%M')}")
    print(f"Ventana de Datos:   {inicio_utc.strftime('%H:%M')} --> {fin_utc.strftime('%H:%M')}")

    # ---------------------------------------------------------
    # 2. ZONE SELECTION
    # ---------------------------------------------------------
    print("\n--- SELECCIÓN DE ZONA ---")
    print("1. PERU | 2. NORTE | 3. CENTRO | 4. SUR | 5. LIMA")
    sel = input("Opción (1-5): ")
    if sel == '1': extent, nombre_zona = [-90, -60, -20, 2.5], "PERU"
    elif sel == '2': extent, nombre_zona = [-82, -69, -10, 2.5], "PERU NORTE"
    elif sel == '3': extent, nombre_zona = [-80, -68, -16, -7], "PERU CENTRO"
    elif sel == '4': extent, nombre_zona = [-78, -68, -19, -13], "PERU SUR"
    elif sel == '5': extent, nombre_zona = [-80, -75, -13.5, -10], "LIMA"
    else: extent, nombre_zona = [-90, -60, -20, 2.5], "PERU"

    # Automatic GIF filename
    fecha_archivo = fin_utc.strftime('%Y%m%d_%H%M')
    output_gif = f'NIEBLA_GE_{nombre_zona.replace(" ", "")}_{fecha_archivo}.gif'

    # ---------------------------------------------------------
    # 3. TIME LOOP (THE MOTOR)
    # ---------------------------------------------------------
    intervalo = timedelta(minutes=30)
    current_dt = inicio_utc
    imagenes_temporales = []
    counter = 0

    print(f"\n--- GENERANDO SECUENCIA ---")

    while current_dt <= fin_utc:
        fecha_str = current_dt.strftime('%Y%m%d%H%M')
        temp_name = f"temp_{counter:03d}.png"

        # Call the generator
        if generar_imagen_unica(fecha_str, extent, nombre_zona, temp_name):
            imagenes_temporales.append(temp_name)
            print(f"  [OK] Guardado: {fecha_str}")

        current_dt += intervalo
        counter += 1

    # 4. GIF COMPILATION
    if len(imagenes_temporales) > 0:
        print(f"\nCompilando GIF: {output_gif} ...")
        frames = [imageio.imread(img) for img in imagenes_temporales]
        imageio.mimsave(output_gif, frames, fps=1, loop=0)

        # Cleanup
        for img in imagenes_temporales:
            try: os.remove(img)
            except: pass

        print(f"¡Listo! Visualizando resultado...")
        display(Image(filename=output_gif))
    else:
        print("\n[AVISO] No se encontraron imágenes (posiblemente datos futuros no disponibles aún).")

if __name__ == "__main__":
    miRGB_animacion()



#AUTOMATIZACION 3 ULTIMAS HORAS (MAPA DE NIEBLAS)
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
from cartopy.feature import ShapelyFeature
import cartopy.io.img_tiles as cimgt
from google.colab import drive
import imageio.v2 as imageio
import warnings
from IPython.display import Image, display

# Filtro de advertencias
warnings.filterwarnings("ignore")

# 1. MONTAR DRIVE
if not os.path.exists('/content/drive'):
    drive.mount('/content/drive')

# --- CONFIGURACIÓN DE UMBRALES ---
UMBRAL_ALTO = 2.0  # Rojo (Niebla)
UMBRAL_MEDIO = 1.0 # Amarillo (Neblina)

# --- CLASE DE DESCARGA ---
class GOESDownloader:
    def __init__(self, satelite=19, fecha=None):
        self.satelite = satelite
        self.fecha = fecha
        self.bucket_name = 'noaa-goes19'
        self.s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))

    def query_avaible_product(self, producto='CMIP', filters=None):
        if self.fecha is None: return []
        dt = datetime.strptime(self.fecha, '%Y%m%d%H%M')
        prefix = f"ABI-L2-{producto}F/{dt.strftime('%Y')}/{dt.strftime('%j')}/{dt.strftime('%H')}/"
        try:
            response = self.s3_client.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)
            if 'Contents' not in response: return []
            files = [obj['Key'] for obj in response['Contents']]
            time_str = f"s{dt.strftime('%Y%j%H%M')}"
            filtered = []
            for f in files:
                if time_str in f:
                    if filters:
                        if any(ch in f for ch in filters): filtered.append(f)
                    else: filtered.append(f)
            return filtered
        except: return []

    def download_all(self, file_list, output_dir='DATA'):
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        local_files = []
        for remote in file_list:
            fname = remote.split('/')[-1]
            local_path = os.path.join(output_dir, fname)
            if not os.path.exists(local_path):
                try: self.s3_client.download_file(self.bucket_name, remote, local_path)
                except: continue
            local_files.append(local_path)
        return local_files

# --- FUNCIONES MATEMÁTICAS ---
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

def igualando_shape(*banda):
    minshape = (min(b.shape[0] for b in banda), min(b.shape[1] for b in banda))
    return [b[:minshape[0], :minshape[1]] for b in banda]

# --- GENERADOR DE IMAGEN ÚNICA (CLASIFICADA) ---
def generar_frame_clasificado(date_str, extent, nombre_zona, output_filename, zoom_level):
    try:
        # 1. DESCARGA
        aws = GOESDownloader(satelite=19, fecha=date_str)
        lista = aws.query_avaible_product(producto='CMIP', filters=['C13', 'C07'])
        if len(lista) < 2: return False
        archivos = aws.download_all(lista, output_dir='DATA')

        f13 = next((f for f in archivos if 'C13' in f), None)
        f07 = next((f for f in archivos if 'C07' in f), None)
        if not f13 or not f07: return False

        nc13 = Dataset(f13); nc07 = Dataset(f07)

        # 2. PROCESAMIENTO
        proj = nc13.variables['goes_imager_projection']
        sat_lon = proj.longitude_of_projection_origin
        x = nc13.variables['x']; y = nc13.variables['y']

        # Crop
        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x, y, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x, y, sat_lon)
        x1, x2 = sorted([ix_min, ix_max]); y1, y2 = sorted([iy_min, iy_max])

        d13 = nc13.variables['CMI'][y1:y2, x1:x2] - 273.15
        d07 = nc07.variables['CMI'][y1:y2, x1:x2] - 273.15
        d13, d07 = igualando_shape(d13, d07)
        btd = d13 - d07

        # --- CLASIFICACIÓN ---
        riesgo = np.zeros_like(btd)
        riesgo[btd >= UMBRAL_ALTO] = 3                  # Niebla (Rojo)
        riesgo[(btd >= UMBRAL_MEDIO) & (btd < UMBRAL_ALTO)] = 2 # Neblina (Amarillo)
        riesgo[(btd > 0) & (btd < UMBRAL_MEDIO)] = 1    # Bruma (Celeste)

        # 3. GRAFICAR
        fig = plt.figure(figsize=(10, 8))
        try: tiler = cimgt.GoogleTiles(style='street')
        except: tiler = cimgt.OSM()

        ax = plt.axes(projection=tiler.crs)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_image(tiler, zoom_level) 

        # Colores
        colors = ['none', '#00FFFF', '#FFD700', '#FF0000']
        cmap = mcolors.ListedColormap(colors)
        bounds = [0, 1, 2, 3, 4]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        # Proyección Geostacionaria para imshow
        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, 
                                      satellite_height=proj.perspective_point_height, 
                                      sweep_axis=proj.sweep_angle_axis)
        sat_h = proj.perspective_point_height
        x_m = x[:] * sat_h; y_m = y[:] * sat_h
        img_extent = (x_m[x1], x_m[x2], y_m[y2], y_m[y1])

        ax.imshow(riesgo, origin='upper', extent=img_extent, transform=geos_crs,
                  cmap=cmap, norm=norm, alpha=0.6, zorder=10)

        # Capas geográficas
        ruta_deptos = '/content/drive/MyDrive/DEPARTAMENTO/Departamentos.shp'
        if os.path.exists(ruta_deptos):
            try: ax.add_feature(ShapelyFeature(Reader(ruta_deptos).geometries(), ccrs.PlateCarree(),
                                            edgecolor='black', facecolor='none', linewidth=0.5), zorder=20)
            except: pass
        # Provinces Lima (Black + Labels)
        ruta_prov_lima = '/content/drive/MyDrive/PROVINCIAS_LIMA/LIMA.shp'
        try:
            reader_lima = Reader(ruta_prov_lima)
            shp_lima = ShapelyFeature(reader_lima.geometries(), ccrs.PlateCarree(),
                                      edgecolor='black', facecolor='none', linewidth=0.3)
            ax.add_feature(shp_lima)

            for record in reader_lima.records():
                attrs = record.attributes
                nombre_prov = attrs.get('NOMBPROV', attrs.get('PROVINCIAS', ''))
                if nombre_prov:
                    centroid = record.geometry.centroid
                    if (extent[0] < centroid.x < extent[1]) and (extent[2] < centroid.y < extent[3]):
                        ax.text(centroid.x, centroid.y, nombre_prov,
                                transform=ccrs.PlateCarree(),
                                fontsize=6, color='black', weight='bold',
                                ha='center', va='center')
        except: pass
        # --- NUEVO: EJES DE COORDENADAS ---
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--', zorder=25)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {'size': 8, 'color': 'black', 'weight': 'bold'}
        gl.ylabel_style = {'size': 8, 'color': 'black', 'weight': 'bold'}

        # --- NUEVO: TÍTULO CON UTC Y HL ---
        dt_obj = datetime.strptime(date_str, '%Y%m%d%H%M')
        dt_local = dt_obj - timedelta(hours=5)
        titulo = f"CLASIFICACIÓN DE NIEBLA - {nombre_zona}\n{dt_obj.strftime('%H:%M UTC')}  |  {dt_local.strftime('%H:%M HL')}  |  {dt_local.strftime('%d/%m/%Y')}"
        plt.title(titulo, fontsize=10, fontweight='bold', pad=10)

        # --- NUEVO: LEYENDA CON RANGOS DE VISIBILIDAD ---
        patches = [
            Patch(facecolor='#FF0000', alpha=0.6, label='Niebla (Vis < 1 km)'),
            Patch(facecolor='#FFD700', alpha=0.6, label='Neblina (1 km - 5 km)'),
            Patch(facecolor='#00FFFF', alpha=0.6, label='Bruma (Vis > 5 km)')
        ]
        # Leyenda pequeña abajo a la izquierda
        ax.legend(handles=patches, loc='lower left', prop={'size': 8}, framealpha=0.9).set_zorder(30)

        plt.savefig(output_filename, bbox_inches='tight', dpi=100)
        plt.close(fig)
        nc13.close(); nc07.close()
        return True

    except Exception as e:
        return False

# --- FUNCIÓN PRINCIPAL AUTOMATIZADA ---
def animacion_clasificada_final():
    # 1. TIEMPO
    ahora_utc = datetime.now(timezone.utc)
    fin_utc = ahora_utc.replace(minute=0, second=0, microsecond=0)
    inicio_utc = fin_utc - timedelta(hours=3) 

    print(f"\n--- GENERADOR GIF CLASIFICADO (VISIBILIDAD + COORDENADAS) ---")
    print(f"Ventana (UTC): {inicio_utc.strftime('%H:%M')} -> {fin_utc.strftime('%H:%M')}")

    # 2. ZONA
    print("\n--- SELECCIÓN DE ZONA ---")
    print("1. PERU | 2. NORTE | 3. CENTRO | 4. SUR | 5. LIMA")
    sel = input("Opción (1-5): ")
    
    if sel == '1': extent, zona, zoom = [-90, -60, -20, 2.5], "PERU", 5
    elif sel == '2': extent, zona, zoom = [-82, -69, -10, 2.5], "PERU NORTE", 6
    elif sel == '3': extent, zona, zoom = [-80, -68, -16, -7], "PERU CENTRO", 6
    elif sel == '4': extent, zona, zoom = [-78, -68, -19, -13], "PERU SUR", 7
    elif sel == '5': extent, zona, zoom = [-79.5, -75, -13.5, -10], "LIMA", 8
    else: extent, zona, zoom = [-90, -60, -20, 2.5], "PERU", 5

    output_gif = f'GIF_VISIBILIDAD_{zona.replace(" ", "")}_{fin_utc.strftime("%Y%m%d%H")}.gif'

    # 3. BUCLE
    intervalo = timedelta(minutes=30)
    current = inicio_utc
    frames = []
    
    print("\nGenerando cuadros...")
    while current <= fin_utc:
        f_str = current.strftime('%Y%m%d%H%M')
        f_name = f"temp_vis_{f_str}.png"
        
        if generar_frame_clasificado(f_str, extent, zona, f_name, zoom):
            frames.append(f_name)
            print(f" [OK] {f_str}")
        else:
            print(f" [X]  {f_str}")
        current += intervalo

    # 4. GIF
    if frames:
        print(f"\nCompilando GIF: {output_gif}")
        with imageio.get_writer(output_gif, mode='I', duration=1000, loop=0) as writer:
            for filename in frames:
                image = imageio.imread(filename)
                writer.append_data(image)
        for f in frames:
            try: os.remove(f)
            except: pass
        display(Image(filename=output_gif))
    else:
        print("No se generaron imágenes.")

if __name__ == "__main__":
    animacion_clasificada_final()


#IMAGEN ESTATICA -- TIEMPO REAL- SOLO LIMA - CLASIFICACION DE NIEBLA 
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
from cartopy.feature import ShapelyFeature
import cartopy.io.img_tiles as cimgt
from google.colab import drive
import warnings
from IPython.display import Image, display

# Filtro de advertencias
warnings.filterwarnings("ignore")

# 1. MONTAR DRIVE
if not os.path.exists('/content/drive'):
    drive.mount('/content/drive')

# --- CONFIGURACIÓN ---
UMBRAL_ALTO = 2.0  # Rojo (Niebla)
UMBRAL_MEDIO = 1.0 # Amarillo (Neblina)

# --- CLASE DE DESCARGA INTELIGENTE ---
class GOESDownloader:
    def __init__(self):
        self.s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))
        self.buckets = ['noaa-goes16', 'noaa-goes19']

    def listar_archivos(self, bucket, dt):
        prefix = f"ABI-L2-CMIPF/{dt.strftime('%Y')}/{dt.strftime('%j')}/{dt.strftime('%H')}/"
        try:
            resp = self.s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
            if 'Contents' not in resp: return []
            return [obj['Key'] for obj in resp['Contents']]
        except: return []

    def encontrar_ultima_imagen(self):
        # Busca desde la hora actual UTC hacia atrás
        ahora_utc = datetime.now(timezone.utc)
        minuto_base = (ahora_utc.minute // 10) * 10
        tiempo_inicio = ahora_utc.replace(minute=minuto_base, second=0, microsecond=0)
        
        print(f"--- BUSCANDO ÚLTIMA IMAGEN PARA LIMA ---")
        
        for i in range(12): 
            tiempo_check = tiempo_inicio - timedelta(minutes=10 * i)
            str_hora = tiempo_check.strftime('%H:%M')
            print(f" > Verificando slot {str_hora} UTC...", end=" ")
            
            for bucket in self.buckets:
                files = self.listar_archivos(bucket, tiempo_check)
                c13 = [f for f in files if 'M6C13' in f or 'M3C13' in f]
                c07 = [f for f in files if 'M6C07' in f or 'M3C07' in f]
                
                target_min = tiempo_check.minute
                def match_file(lista):
                    for f in lista:
                        try:
                            m_file = int(f.split('_s')[-1][9:11])
                            if abs(target_min - m_file) <= 5: return f
                        except: continue
                    return None
                
                file13 = match_file(c13)
                file07 = match_file(c07)
                
                if file13 and file07:
                    print(f"¡ENCONTRADO en {bucket}!")
                    return bucket, file13, file07, tiempo_check
            print("...")
        return None, None, None, None

    def descargar(self, bucket, remote_file, output_dir='DATA'):
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        fname = remote_file.split('/')[-1]
        local_path = os.path.join(output_dir, fname)
        if not os.path.exists(local_path):
            # print(f"   -> Descargando: {fname} ...") 
            try: self.s3_client.download_file(bucket, remote_file, local_path)
            except Exception as e: print(f"Error descarga: {e}"); return None
        return local_path

# --- FUNCIONES MATEMÁTICAS ---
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

def igualando_shape(*banda):
    minshape = (min(b.shape[0] for b in banda), min(b.shape[1] for b in banda))
    return [b[:minshape[0], :minshape[1]] for b in banda]

# --- PROGRAMA PRINCIPAL (SOLO LIMA) ---
def generar_mapa_estatico_lima():
    
    # 1. ENCONTRAR Y DESCARGAR
    sabueso = GOESDownloader()
    bucket, r13, r07, dt_img = sabueso.encontrar_ultima_imagen()
    
    if not bucket:
        print("No se encontraron imágenes recientes.")
        return

    l13 = sabueso.descargar(bucket, r13)
    l07 = sabueso.descargar(bucket, r07)
    if not l13 or not l07: return

    # 2. CONFIGURACIÓN FIJA PARA LIMA
    extent = [-79.5, -75, -13.5, -10]
    zona = "LIMA"
    zoom = 8

    try:
        # 3. PROCESAMIENTO
        nc13 = Dataset(l13); nc07 = Dataset(l07)
        proj = nc13.variables['goes_imager_projection']
        sat_lon = proj.longitude_of_projection_origin
        x = nc13.variables['x']; y = nc13.variables['y']

        # Crop
        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x, y, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x, y, sat_lon)
        x1, x2 = sorted([ix_min, ix_max]); y1, y2 = sorted([iy_min, iy_max])

        d13 = nc13.variables['CMI'][y1:y2, x1:x2] - 273.15
        d07 = nc07.variables['CMI'][y1:y2, x1:x2] - 273.15
        d13, d07 = igualando_shape(d13, d07)
        btd = d13 - d07

        # CLASIFICACIÓN
        riesgo = np.zeros_like(btd)
        riesgo[btd >= UMBRAL_ALTO] = 3                  
        riesgo[(btd >= UMBRAL_MEDIO) & (btd < UMBRAL_ALTO)] = 2 
        riesgo[(btd > 0) & (btd < UMBRAL_MEDIO)] = 1    

        # 4. GRAFICAR
        print(f"\nGenerando mapa clasificado para {zona}...")
        fig = plt.figure(figsize=(10, 8))
        try: tiler = cimgt.GoogleTiles(style='street')
        except: tiler = cimgt.OSM()

        ax = plt.axes(projection=tiler.crs)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_image(tiler, zoom) 

        # Colores Clasificación
        colors = ['none', '#00FFFF', '#FFD700', '#FF0000']
        cmap = mcolors.ListedColormap(colors)
        bounds = [0, 1, 2, 3, 4]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, 
                                      satellite_height=proj.perspective_point_height, 
                                      sweep_axis=proj.sweep_angle_axis)
        sat_h = proj.perspective_point_height
        x_m = x[:] * sat_h; y_m = y[:] * sat_h
        img_extent = (x_m[x1], x_m[x2], y_m[y2], y_m[y1])

        ax.imshow(riesgo, origin='upper', extent=img_extent, transform=geos_crs,
                  cmap=cmap, norm=norm, alpha=0.6, zorder=10)

        # Capas geográficas
        ruta_deptos = '/content/drive/MyDrive/DEPARTAMENTO/Departamentos.shp'
        if os.path.exists(ruta_deptos):
            try: ax.add_feature(ShapelyFeature(Reader(ruta_deptos).geometries(), ccrs.PlateCarree(),
                                            edgecolor='black', facecolor='none', linewidth=0.5), zorder=20)
            except: pass
        
        # Ejes
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--', zorder=25)
        gl.top_labels = False; gl.right_labels = False
        gl.xlabel_style = {'size': 8, 'color': 'black', 'weight': 'bold'}
        gl.ylabel_style = {'size': 8, 'color': 'black', 'weight': 'bold'}

        # Título
        dt_local = dt_img - timedelta(hours=5)
        titulo = f"CLASIFICACIÓN DE NIEBLA (TIEMPO REAL) - {zona}\n{dt_img.strftime('%H:%M UTC')}  |  {dt_local.strftime('%H:%M HL')}  |  {dt_local.strftime('%d/%m/%Y')}"
        plt.title(titulo, fontsize=10, fontweight='bold', pad=10)

        # Leyenda
        patches = [
            Patch(facecolor='#FF0000', alpha=0.6, label='Niebla (Vis < 1 km)'),
            Patch(facecolor='#FFD700', alpha=0.6, label='Neblina (1 km - 5 km)'),
            Patch(facecolor='#00FFFF', alpha=0.6, label='Bruma (Vis > 5 km)')
        ]
        ax.legend(handles=patches, loc='lower left', prop={'size': 8}, framealpha=0.9).set_zorder(30)

        # Guardar
        output_filename = f"MAPA_ESTATICO_LIMA_{dt_img.strftime('%Y%m%d%H%M')}.png"
        plt.savefig(output_filename, bbox_inches='tight', dpi=150)
        plt.close(fig)
        
        print(f"¡Imagen generada: {output_filename}")
        display(Image(filename=output_filename))
        
        nc13.close(); nc07.close()

    except Exception as e:
        print(f"Error procesando imagen: {e}")

if __name__ == "__main__":
    generar_mapa_estatico_lima()

#MAPA DE RESGO

# --- 1. INSTALACIÓN ---
try:
    import geopandas as gpd
except ImportError:
    import os
    os.system('pip install geopandas')
    import geopandas as gpd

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
from cartopy.io.img_tiles import GoogleTiles, OSM
from google.colab import drive
import warnings
from scipy.ndimage import gaussian_filter
from shapely.geometry import box

warnings.filterwarnings("ignore")

if not os.path.exists('/content/drive'):
    drive.mount('/content/drive')

# --- 2. CONFIGURACIÓN ---
RUTA_RED_VIAL = '/content/drive/MyDrive/RED_VIAL/red.shp'
RUTA_DEPTOS   = '/content/drive/MyDrive/DEPARTAMENTO/Departamentos.shp'
RUTA_LIMA     = '/content/drive/MyDrive/PROVINCIAS_LIMA/LIMA.shp'

UMBRAL_ALTO = 2.0
UMBRAL_MEDIO = 1.0

# --- 3. DICCIONARIOS DE TRADUCCIÓN Y COLOR ---
# TRADUCCIÓN EXACTA: Código -> Nombre Legible
MAPA_CODIGOS = {
    "PE-1NA": "Serpetín de Pasamayo",
    "PE-1N":  "Panamericana Norte",
    "PE-1S":  "Panamericana Sur",
    "PE-22":  "Carretera Central",
    "PE-20A": "Carretera Lima-Canta"
}

# COLORES FIJOS: Nombre Legible -> Color
MAPA_COLORES = {
    "Panamericana Norte": "darkorange",
    "Serpetín de Pasamayo": "blue",
    "Panamericana Sur": "brown",
    "Carretera Central": "purple",
    "Carretera Lima-Canta": "magenta"
}

# --- 4. CLASE DESCARGA ---
class GOESDownloader:
    def __init__(self):
        self.s3_client = boto3.client('s3', config=Config(signature_version=UNSIGNED))
        self.buckets = ['noaa-goes16', 'noaa-goes19']

    def listar_archivos(self, bucket, dt):
        prefix = f"ABI-L2-CMIPF/{dt.strftime('%Y')}/{dt.strftime('%j')}/{dt.strftime('%H')}/"
        try:
            resp = self.s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
            if 'Contents' not in resp: return []
            return [obj['Key'] for obj in resp['Contents']]
        except: return []

    def encontrar_ultima_imagen(self):
        ahora_utc = datetime.now(timezone.utc)
        minuto_base = (ahora_utc.minute // 10) * 10
        tiempo_inicio = ahora_utc.replace(minute=minuto_base, second=0, microsecond=0)
        print(f"--- BÚSQUEDA (Hora UTC: {ahora_utc.strftime('%H:%M')}) ---")
        for i in range(12): 
            tiempo_check = tiempo_inicio - timedelta(minutes=10 * i)
            str_hora = tiempo_check.strftime('%H:%M')
            print(f" > Verificando {str_hora} UTC...", end=" ")
            for bucket in self.buckets:
                files = self.listar_archivos(bucket, tiempo_check)
                c13 = [f for f in files if 'M6C13' in f or 'M3C13' in f]
                c07 = [f for f in files if 'M6C07' in f or 'M3C07' in f]
                
                target_min = tiempo_check.minute
                def match_file(lista):
                    for f in lista:
                        try:
                            m = int(f.split('_s')[-1][9:11])
                            if abs(target_min - m) <= 5: return f
                        except: continue
                    return None
                file13 = match_file(c13); file07 = match_file(c07)
                if file13 and file07:
                    print(f"¡ENCONTRADO en {bucket}!")
                    return bucket, file13, file07, tiempo_check
            print("Retrocediendo...")
        return None, None, None, None

    def descargar(self, bucket, remote_file, output_dir='DATA'):
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        fname = remote_file.split('/')[-1]
        local_path = os.path.join(output_dir, fname)
        if not os.path.exists(local_path):
            try: self.s3_client.download_file(bucket, remote_file, local_path)
            except: return None
        return local_path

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

def igualando_shape(*banda):
    minshape = (min(b.shape[0] for b in banda), min(b.shape[1] for b in banda))
    return [b[:minshape[0], :minshape[1]] for b in banda]

# --- 6. PROGRAMA PRINCIPAL ---
def main_codigos_exactos():
    print("\n=== MONITOR DE NIEBLA (CÓDIGOS EXACTOS) ===")
    
    # A. DESCARGA
    sabueso = GOESDownloader()
    bucket, r13, r07, dt_img = sabueso.encontrar_ultima_imagen()
    if not bucket: return
    l13 = sabueso.descargar(bucket, r13)
    l07 = sabueso.descargar(bucket, r07)
    if not l13 or not l07: return

    # ZONA LIMA
    extent = [-77.8, -76.5, -12.6, -11.4]
    
    try:
        # B. PROCESAMIENTO
        nc13 = Dataset(l13); nc07 = Dataset(l07)
        proj = nc13.variables['goes_imager_projection']
        sat_h = proj.perspective_point_height
        sat_lon = proj.longitude_of_projection_origin
        sat_sweep = proj.sweep_angle_axis
        geos_crs = ccrs.Geostationary(central_longitude=sat_lon, satellite_height=sat_h, sweep_axis=sat_sweep)

        x_m = nc13.variables['x'][:] * sat_h; y_m = nc13.variables['y'][:] * sat_h
        x_rad = nc13.variables['x'][:]; y_rad = nc13.variables['y'][:]
        
        ix_max, iy_min = lonlat2gestoacionario(extent[0], extent[2], x_rad, y_rad, sat_lon)
        ix_min, iy_max = lonlat2gestoacionario(extent[1], extent[3], x_rad, y_rad, sat_lon)
        x1, x2 = sorted([ix_min, ix_max]); y1, y2 = sorted([iy_min, iy_max])

        d13 = nc13.variables['CMI'][y1:y2, x1:x2]
        d07 = nc07.variables['CMI'][y1:y2, x1:x2]
        d13, d07 = igualando_shape(d13, d07)
        btd = d13 - d07
        btd_smooth = gaussian_filter(btd, sigma=0.8)

        # C. ANÁLISIS VIAL CON TRADUCCIÓN
        print("\n--- ANALIZANDO VÍAS (cCodRuta) ---")
        reporte_vias = {} 
        gdf_lima = None
        
        if os.path.exists(RUTA_RED_VIAL):
            gdf = gpd.read_file(RUTA_RED_VIAL)
            if gdf.crs != "EPSG:4326": gdf = gdf.to_crs(epsg=4326)
            bbox_lima = box(extent[0], extent[2], extent[1], extent[3])
            gdf_lima = gpd.clip(gdf, bbox_lima)
            gdf_utm = gdf_lima.to_crs(epsg=32718) 
            
            # Verificar si existe la columna cCodRuta
            col_codigo = 'cCodRuta'
            if col_codigo not in gdf_lima.columns:
                print(f"[ERROR] No encontré la columna '{col_codigo}' en el Shapefile.")
                print(f"Columnas disponibles: {gdf_lima.columns.tolist()}")
                col_codigo = None # Fallback

            if col_codigo:
                # CREAR COLUMNA TRADUCIDA
                def traducir(codigo):
                    cod = str(codigo).strip().upper()
                    # Mapeo exacto
                    if cod in MAPA_CODIGOS:
                        return MAPA_CODIGOS[cod]
                    return "Otras Vías" # Todo lo demás se agrupa
                
                gdf_lima['NOMBRE_FINAL'] = gdf_lima[col_codigo].apply(traducir)

                # CÁLCULO DE KM
                for idx, row in gdf_lima.iterrows():
                    try:
                        c = row.geometry.centroid
                        xi, yi = lonlat2gestoacionario(c.x, c.y, x_rad, y_rad, sat_lon)
                        idx_x = xi - x1; idx_y = yi - y1
                        
                        if 0 <= idx_x < btd_smooth.shape[1] and 0 <= idx_y < btd_smooth.shape[0]:
                            if btd_smooth[idx_y, idx_x] >= UMBRAL_ALTO:
                                nombre = row['NOMBRE_FINAL']
                                # Solo reportamos las vías importantes del diccionario, el resto se ignora en el reporte numérico
                                if nombre != "Otras Vías":
                                    km = gdf_utm.loc[idx].geometry.length / 1000.0
                                    reporte_vias[nombre] = reporte_vias.get(nombre, 0) + km
                    except: continue

        # D. GRAFICAR
        fig = plt.figure(figsize=(12, 12))
        try: tiler = GoogleTiles(style='street')
        except: tiler = OSM()
        ax = plt.axes(projection=tiler.crs)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_image(tiler, 11, zorder=0)

        # Niebla
        ax.contourf(x_m[x1:x2], y_m[y1:y2], btd_smooth, 
                   levels=[0.2, UMBRAL_MEDIO, UMBRAL_ALTO, 50], 
                   colors=['#00FFFF', '#FFD700', '#FF0000'], 
                   transform=geos_crs, alpha=0.5, zorder=10)

        # --- DIBUJAR VÍAS ---
        if gdf_lima is not None and 'NOMBRE_FINAL' in gdf_lima.columns:
            
            # 1. DIBUJAR OTRAS VÍAS (Fondo Negro Fino)
            vias_otras = gdf_lima[gdf_lima['NOMBRE_FINAL'] == "Otras Vías"]
            if not vias_otras.empty:
                ax.add_geometries(vias_otras.geometry, crs=ccrs.PlateCarree(),
                                  facecolor='none', edgecolor='#222222', linewidth=0.8, alpha=0.6, zorder=45)

            # 2. DIBUJAR VÍAS PRINCIPALES (Con sus colores exactos)
            # Iteramos sobre el diccionario para mantener el orden
            for nombre_via, color_fijo in MAPA_COLORES.items():
                vias_filtradas = gdf_lima[gdf_lima['NOMBRE_FINAL'] == nombre_via]
                if not vias_filtradas.empty:
                    ax.add_geometries(vias_filtradas.geometry, crs=ccrs.PlateCarree(),
                                      facecolor='none', edgecolor=color_fijo, linewidth=3, zorder=55)

        # Deptos y Etiquetas
        if os.path.exists(RUTA_DEPTOS):
            try: ax.add_feature(cfeature.ShapelyFeature(Reader(RUTA_DEPTOS).geometries(), ccrs.PlateCarree()),
                                            edgecolor='gray', facecolor='none', linewidth=1.5, zorder=20)
            except: pass
        ruta_lima = '/content/drive/MyDrive/PROVINCIAS_LIMA/LIMA.shp'
        if os.path.exists(ruta_lima):
            try:
                reader = Reader(ruta_lima)
                ax.add_feature(ShapelyFeature(reader.geometries(), ccrs.PlateCarree(),
                                            edgecolor='gray', facecolor='none', linewidth=1.0), zorder=20)
                for rec in reader.records():
                    n = rec.attributes.get('NOMBPROV') or rec.attributes.get('NOM_PROV')
                    if n:
                        c = rec.geometry.centroid
                        if extent[0] < c.x < extent[1] and extent[2] < c.y < extent[3]:
                            ax.text(c.x, c.y, n, transform=ccrs.PlateCarree(), fontsize=8, weight='bold',
                                    bbox=dict(facecolor='white', alpha=0.6, pad=1, edgecolor='none'), zorder=21)
            except: pass
            
        if os.path.exists(RUTA_LIMA):
            try:
                reader = Reader(RUTA_LIMA)
                for rec in reader.records():
                    n = rec.attributes.get('NOMBPROV') or rec.attributes.get('NOM_PROV')
                    if n:
                        c = rec.geometry.centroid
                        if extent[0] < c.x < extent[1] and extent[2] < c.y < extent[3]:
                            ax.text(c.x, c.y, n, transform=ccrs.PlateCarree(), fontsize=9, weight='bold',
                                    bbox=dict(facecolor='white', alpha=0.7, pad=1, edgecolor='none'), zorder=55)
            except: pass

        # Ejes
        gl = ax.gridlines(draw_labels=True, linewidth=1, color='gray', alpha=0.5, linestyle='--', zorder=60)
        gl.top_labels = False; gl.right_labels = False
        gl.xlabel_style = {'size': 11, 'weight': 'bold'}; gl.ylabel_style = {'size': 11, 'weight': 'bold'}

        # Título
        local_time = dt_img - timedelta(hours=5)
        plt.title(f"MONITOREO DE NIEBLAS IMPACTO VIAL\nImagen: {dt_img.strftime('%H:%M UTC')} | Local: {local_time.strftime('%H:%M %p')}", 
                  fontweight='bold', fontsize=14, pad=15)
        
        # --- LEYENDA (SOLO LO IMPORTANTE) ---
        patches = [
            Patch(facecolor='#FF0000', alpha=0.5, label='Riesgo ALTO (Niebla)'),
            Patch(facecolor='#FFD700', alpha=0.5, label='Riesgo MEDIO (Neblina)'),
            Patch(facecolor='#00FFFF', alpha=0.5, label='Riesgo BAJO (Bruma)')
        ]
        
        # Agregar SOLO las vías que existen en el diccionario MAPA_COLORES
        for nombre, color in MAPA_COLORES.items():
            patches.append(Patch(edgecolor=color, facecolor='none', linewidth=3, label=nombre))

        patches.append(Patch(edgecolor='#222222', facecolor='none', linewidth=1.0, label='Otras Vías'))
        ax.legend(handles=patches, loc='upper right', framealpha=1, fontsize=10).set_zorder(60)
        
        # Cuadro Resumen
        top_text = "VÍAS AFECTADAS (Riesgo Alto):\n"
        if reporte_vias:
            for via, km in sorted(reporte_vias.items(), key=lambda x: x[1], reverse=True):
                top_text += f"• {via}: {km:.1f} km\n"
        else:
            top_text += "Ninguna vía principal afectada"
            
        ax.text(0.02, 0.04, top_text, transform=ax.transAxes, fontsize=10, 
                verticalalignment='bottom', bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.5'), zorder=100)
        
        out = f"Mapa_Tesis_Exacto_{dt_img.strftime('%H%M')}.png"
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"\n¡LISTO! Imagen generada: {out}")
        plt.show()
        nc13.close(); nc07.close()
        
    except Exception as e: print(f"Error procesando: {e}")

if __name__ == "__main__":
    main_codigos_exactos()