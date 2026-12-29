"""Todas las rutas del trabajo, relativas a RAIZ (la carpeta trabajo_lactodata/).

RAIZ sale de la ubicación de este archivo (src/rutas.py → su carpeta padre). Para usar otra copia
de los datos, definir la variable de entorno TRABAJO_LACTODATA_RAIZ con la carpeta raíz.
Ningún otro módulo arma rutas por su cuenta: todos importan de acá.
"""
import os
from pathlib import Path

RAIZ = Path(os.environ.get("TRABAJO_LACTODATA_RAIZ") or Path(__file__).resolve().parents[1]).resolve()

# entradas (no se modifican)
ENTRADA = RAIZ / "datos_entrada"
BASE = ENTRADA / "Conjunto base encolumnado.xlsx"
CORRECCIONES = ENTRADA / "correcciones_clase41.csv"
ADIC = ENTRADA / "adicionales"
ADIC_ANCHA = ADIC / "muestras_ancha.csv"
ADIC_TIPO = ADIC / "adicionales_tipo_muestra.csv"
ADIC_CRUDOS = ADIC / "crudos"
LECHE_CRUDA = RAIZ.parent / "datos" / "leche_cruda.csv"      # leche cruda, industrias ya anonimizadas (IND-nn)
TEMPERATURA = ENTRADA / "temperatura_rafaela.csv"             # NASA POWER T2M diaria de Rafaela
CLIMA = ENTRADA / "clima_rafaela.csv"                         # NASA POWER diaria (descargar_clima.py); no la lee ningún cuaderno de la entrega

# código
SRC = RAIZ / "src"
COMPARTIDO = SRC / "compartido"
EXTRACTOR = COMPARTIDO / "Filtrado_de_Datos_2_ordenado.ipynb"

# resultados (se regeneran con el notebook)
RESULTADOS = RAIZ / "resultados"
EXCEL = RESULTADOS / "excel"
TABLAS = RESULTADOS / "tablas"
MODELOS = RESULTADOS / "modelos"

DOCS = RAIZ / "docs"

# Lista privada de marcas de anonimizar.py: no se publica. Por defecto se busca en datos/, al lado de
# trabajo_lactodata/; si no está, queda vacía.
MARCAS_PRIVADAS = Path(os.environ.get("TRABAJO_LACTODATA_MARCAS") or RAIZ.parent / "datos" / "marcas_privadas.txt")


def preparar():
    """Crea las carpetas de resultados si faltan."""
    for d in (EXCEL, TABLAS, MODELOS):
        d.mkdir(parents=True, exist_ok=True)
