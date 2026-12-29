"""Lectura, corrección y unión de los datos del agrupamiento de la clase 41 (un solo lugar).

Lo usan las secciones 1 a 4 y 6 de trabajo_lactodata.ipynb (vía celdas_clase41.py, revision_excel.py y
categorizar.py). Las rutas salen de rutas.py.

Reglas de lectura (Conjunto base encolumnado.xlsx y muestras_ancha.csv no se modifican):
  - correcciones puntuales de correcciones_clase41.csv (Identificador, campo, antes, despues, motivo;
    despues vacío = valor anulado por error de carga);
  - coma decimal, se toma el valor y no la incertidumbre («+/-»), «< LD» (o «&lt;») = 0;
  - tipeos: «,.» → «,»; «NO DETECTADO» vale 0 por defecto (como «< LD»);
  - quedan fuera del análisis las muestras del conjunto base con humedad + sólidos totales fuera de 100 ± 1
    (si falta alguno de los dos, no se excluyen por esto).

Fuentes de las adicionales (leer_adic). Las adicionales tienen que verse como el conjunto base: los resultados y la familia de las muestras adicionales salen de
«Adicionales encolumnado.xlsx» (resultados/excel/, lo arma adicionales_encolumnado.py; mismas 177 columnas y mismo formato que «Conjunto base
encolumnado.xlsx»: texto con coma decimal, y la humedad en `humedad_derivada_100_menos_solidos` porque en las adicionales se miden sólidos
totales). Las solo adicionales llevan ahí su desc_familia, desc_producto y desc_tipo_muestra, así que `unir` les aplica las mismas
reglas que al conjunto base (FAMILIAS_NO_LACTEAS, queso confirmado por el catálogo). Las filas marcadas `tipo = base` en
`muestras_ancha.csv` no son muestras adicionales y NO entran por las adicionales (criterio adoptado): Adicionales
encolumnado las deja afuera. De esas 1839 filas, 1511 tienen código en el conjunto base y entran por ahí, como cualquier
muestra del conjunto base; las 328 restantes no están en él y no se agregan. Los valores de grasa, proteína, cenizas y humedad de Adicionales encolumnado coinciden con los de la tabla ancha
(donde Adicionales encolumnado tiene valor; lo que la tabla ancha completaba desde el catálogo queda vacío; leer_adic lo verifica). Una familia «sin clasificar» (desc_familia de las que el modelo de adicionales_tipo_muestra no
asigna) NO es SIN_FAMILIA: no se sabe que no sea láctea, y entra como entra en el conjunto base.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

import rutas as R

RUTA_BASE = R.BASE
RUTA_ADIC = R.ADIC_ANCHA
RUTA_CORR = R.CORRECCIONES
RUTA_ADIC_ENC = R.EXCEL / "Adicionales encolumnado.xlsx"
DESC_ADIC = ["desc_familia", "desc_producto", "desc_tipo_muestra", "desc_subtipo", "desc_estado"]

SEMILLA = 42                     # la cátedra pide semilla 42 en todo el trabajo
N_INIT_KMEDIAS = 50              # reinicios de k-medias. Con 10, el k elegido dependía de la semilla (mínimos
                                 # locales del k-medias preliminar); con 50, todas las semillas probadas dan lo mismo
SIN_FAMILIA = "sin familia (solo adicionales)"
ORIGEN = {"humedad": "Resultado Humedad g/ 100g (*)",
          "grasa": "Resultado Materia Grasa g/ 100g (*)_x",
          "proteinas": "Resultado Proteínas g/ 100g (*)",
          "cenizas": "Resultado Cenizas g/ 100g"}
COL_SOLIDOS = "Resultado Sólidos totales g/ 100g_x"
COLUMNAS = list(ORIGEN)
TOL_HUM_SOL = 1.0
SUMA_MAX = 102
# Familias que no son productos lácteos: no entran al agrupamiento (secciones 2, 3 y 4). Con los cuatro análisis, los
# cárnicos (embutidos, queso de cerdo) tienen la composición de un queso de muy alta humedad y caían en el tag QUESO.
# «panificados / otros» incluye la lactosa alimenticia; «base nutricional», fórmulas (de soja, de caseinatos, sustitutos
# lácteos). Las muestras solo adicionales no tienen familia: entran (no se sabe que no sean lácteas).
FAMILIAS_NO_LACTEAS = ("carnicos", "panificados / otros", "agua / hisopado", "base nutricional")


def a_numero(serie):
    """'28,45' · '29,35 +/- 0,09' · '&lt; 0,03' · '54,.34' · 'NO DETECTADO' → número; «< LD» y NO DETECTADO valen 0."""
    t = serie.astype("string").str.replace("&lt;", "<", regex=False).str.replace(",.", ",", regex=False).str.strip()
    bajo_ld = (t.str.startswith("<") | (t.str.upper() == "NO DETECTADO")).fillna(False).astype(bool)
    v = pd.to_numeric(t.str.replace("<", "", regex=False).str.split("+/-", regex=False).str[0]
                      .str.replace(",", ".", regex=False).str.strip(), errors="coerce")
    return v.where(~bajo_ld, 0.0)


def aplicar_correcciones(crudo, correcciones):
    """Aplica la tabla de correcciones sobre una copia; falla si el valor actual no es el 'antes' de la tabla."""
    crudo = crudo.copy()
    for _, c in correcciones.iterrows():
        sel = crudo["Identificador"] == c["Identificador"]
        assert sel.sum() == 1 and str(crudo.loc[sel, c["campo"]].iloc[0]).strip() == c["antes"], f"corrección no aplicable: {c.to_dict()}"
        crudo[c["campo"]] = crudo[c["campo"]].astype(object)
        crudo.loc[sel, c["campo"]] = c["despues"] if pd.notna(c["despues"]) else np.nan
    return crudo


@dataclass
class Base:
    crudo: pd.DataFrame            # corregido, con humedad/grasa/proteinas/cenizas/solidos_base parseados
    crudo_original: pd.DataFrame   # tal cual el xlsx
    correcciones: pd.DataFrame
    excluidas: set                 # Identificadores con humedad + sólidos fuera de 100 ± 1
    celdas_tipeo: dict             # columna → (celdas con «,.», celdas NO DETECTADO)


def leer_base(ruta=RUTA_BASE, ruta_corr=RUTA_CORR):
    crudo_original = pd.read_excel(ruta)
    correcciones = pd.read_csv(ruta_corr, dtype=str, encoding="utf-8-sig")
    crudo = aplicar_correcciones(crudo_original, correcciones)
    for nombre, col in ORIGEN.items():
        crudo[nombre] = a_numero(crudo[col])
    crudo["solidos_base"] = a_numero(crudo[COL_SOLIDOS])
    excluidas = set(crudo.loc[(crudo["humedad"] + crudo["solidos_base"] - 100).abs() > TOL_HUM_SOL, "Identificador"])
    celdas = {}
    for col in crudo.columns:
        if col.startswith("Resultado "):
            t = crudo[col].astype("string").str.strip()
            celdas[col] = (int(t.str.contains(",.", regex=False).fillna(False).sum()),
                           int((t.str.upper() == "NO DETECTADO").fillna(False).sum()))
    return Base(crudo, crudo_original, correcciones, excluidas, celdas)


@lru_cache(maxsize=1)
def _adic_encolumnado(ruta=RUTA_ADIC_ENC):
    cols = ["Identificador"] + DESC_ADIC + ["humedad_derivada_100_menos_solidos"] + \
           [ORIGEN[c] for c in ("grasa", "proteinas", "cenizas")]
    return pd.read_excel(ruta, usecols=cols)


def leer_adic(ruta=RUTA_ADIC):
    """Devuelve (tabla ancha cruda, tabla de las adicionales con los cuatro análisis en g/100 g y la descripción).

    La segunda tabla (Identificador, humedad, grasa, proteinas, cenizas, desc_familia, desc_producto, desc_tipo_muestra) sale
    de Adicionales encolumnado y solo trae los códigos de las muestras adicionales (humedad = 100 − sólidos, proteína con piso 0). Las filas `tipo = base` de la tabla
    ancha no entran por acá (las que tienen código en el conjunto base entran por ahí). Se
    verifica que los valores de Adicionales encolumnado coincidan con los de la tabla ancha."""
    adic_crudo = pd.read_csv(ruta, low_memory=False)
    adic = pd.DataFrame({"Identificador": adic_crudo["codigo"], "humedad": 100 - adic_crudo["solidos"], "grasa": adic_crudo["grasa"],
                       "proteinas": adic_crudo["proteina"].clip(lower=0), "cenizas": adic_crudo["ceniza"]})
    enc = _adic_encolumnado().drop_duplicates("Identificador").set_index("Identificador")
    es_adic = adic["Identificador"].isin(enc.index)
    assert enc.index.isin(adic["Identificador"]).all(), "Adicionales encolumnado tiene códigos que no están en muestras_ancha.csv"
    assert not adic_crudo.loc[~es_adic.to_numpy(), "tipo"].eq("adic").any(), "hay códigos de las muestras adicionales que Adicionales encolumnado no tiene"
    e = enc.reindex(adic.loc[es_adic, "Identificador"])
    valores = pd.DataFrame({"humedad": a_numero(e["humedad_derivada_100_menos_solidos"]), "grasa": a_numero(e[ORIGEN["grasa"]]),
                            "proteinas": a_numero(e[ORIGEN["proteinas"]]).clip(lower=0), "cenizas": a_numero(e[ORIGEN["cenizas"]])})
    for c in COLUMNAS:
        a_, b_ = adic.loc[es_adic, c].to_numpy(dtype=float), valores[c].to_numpy(dtype=float)
        ambos = ~np.isnan(a_) & ~np.isnan(b_)
        # donde las dos fuentes tienen valor, es el mismo; Adicionales encolumnado puede tener huecos que la tabla ancha no
        assert np.allclose(a_[ambos], b_[ambos], atol=0.006), f"Adicionales encolumnado y muestras_ancha.csv no coinciden en {c}"
        assert not (np.isnan(a_) & ~np.isnan(b_)).any(), f"Adicionales encolumnado tiene un valor de {c} que la tabla ancha no tiene"
    adic = adic[es_adic].reset_index(drop=True)
    adic[COLUMNAS] = valores[COLUMNAS].to_numpy()          # solo lo medido en las adicionales (el conjunto base manda: el catálogo ya lo tiene)
    for c in DESC_ADIC:
        adic[c] = e[c].to_numpy()
    return adic_crudo, adic


def unir(cbase, adic, extra=()):
    """Regla del proyecto: el conjunto base manda; las adicionales solo completan huecos; las muestras solo adicionales se agregan con su familia, producto
    y tipo de muestra de Adicionales encolumnado. extra: otras columnas desc_* de las adicionales que se conservan en las solo adicionales
    (p. ej. desc_subtipo y desc_estado, para elegir los cortes por estado).
    Devuelve (todas, completado por análisis)."""
    unidas = cbase.merge(adic[["Identificador"] + COLUMNAS], on="Identificador", how="left", suffixes=("", "_adic"))
    completado = {}
    for col in COLUMNAS:
        completado[col] = int((unidas[col].isna() & unidas[f"{col}_adic"].notna()).sum())
        unidas[col] = unidas[col].fillna(unidas[f"{col}_adic"])
    completa_antes = cbase[COLUMNAS].notna().all(axis=1).values   # el merge conserva el orden del conjunto base (código único)
    unidas["origen"] = np.where(~completa_antes & unidas[COLUMNAS].notna().all(axis=1), "base completada con las adicionales", "base")
    unidas = unidas.drop(columns=[f"{c}_adic" for c in COLUMNAS])
    solo_adic = adic[~adic["Identificador"].isin(cbase["Identificador"])].copy()
    solo_adic["desc_familia"] = solo_adic["desc_familia"].fillna(SIN_FAMILIA) if "desc_familia" in solo_adic else SIN_FAMILIA
    for c in ("desc_producto", "desc_tipo_muestra"):
        if c not in solo_adic:
            solo_adic[c] = np.nan
    solo_adic["origen"] = "solo adicionales"
    solo_adic = solo_adic[["Identificador", "desc_familia", "desc_producto", "desc_tipo_muestra", "origen"] + COLUMNAS + list(extra)]
    return pd.concat([unidas, solo_adic], ignore_index=True), completado


# ---------------------------------------------------------------- nombres y tags de los grupos
# Cada regla de nombrar tiene su tag: corto, estable (sale del centroide, no del número de cluster) y legible.
TAGS = {"líquido (leche fluida / suero)": "LIQUIDO",
        "alta humedad": "ALTA_HUMEDAD",
        "semiduro graso (tipo queso)": "QUESO",
        "pastoso tipo dulce de leche": "DDL",
        "polvo de proteína muy alta": "PROT_ALTA",
        "polvo graso (tipo leche entera)": "POLVO_GRASO",
        "polvo magro (suero / concentrado)": "POLVO_MAGRO"}


def nombrar(cen):
    # la regla de queso va antes que la de alta humedad: un queso graso con humedad cerca de 50 es QUESO
    if cen["humedad"] > 70: return "líquido (leche fluida / suero)"
    if 35 < cen["humedad"] <= 65 and cen["grasa"] > 15: return "semiduro graso (tipo queso)"
    if cen["humedad"] > 50: return "alta humedad"
    if cen["humedad"] > 15: return "pastoso tipo dulce de leche"
    if cen["proteinas"] > 70: return "polvo de proteína muy alta"
    if cen["grasa"] > 15: return "polvo graso (tipo leche entera)"
    return "polvo magro (suero / concentrado)"


def etiquetar(centros):
    """centros: DataFrame (una fila por cluster, en orden 0..K-1) con las cuatro columnas en g/100 g.
    Devuelve (nombres, tags, repetidos): dicts cluster → nombre y cluster → tag. Si dos clusters caen en la misma
    regla, se desambiguan con sufijo _2, _3... ordenados por humedad y grasa del centroide (no por número de cluster)."""
    base = {j: nombrar(centros.iloc[j]) for j in range(len(centros))}
    nombres, tags, repetidos = {}, {}, []
    for n in dict.fromkeys(base.values()):
        js = sorted([j for j in base if base[j] == n], key=lambda j: (centros.iloc[j]["humedad"], centros.iloc[j]["grasa"]))
        if len(js) > 1:
            repetidos.append(TAGS[n])
        for i, j in enumerate(js):
            nombres[j] = n if i == 0 else f"{n} {i + 1}"
            tags[j] = TAGS[n] if i == 0 else f"{TAGS[n]}_{i + 1}"
    return nombres, tags, repetidos
