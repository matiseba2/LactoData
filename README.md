# LactoData

Calidad y composición de productos lácteos · UNRaf 2026.

## Datos

Los análisis de productos lácteos son registros anonimizados, una fila por muestra, con su descripción y los
resultados de composición que tenga (humedad, grasa, proteínas, cenizas y otros):

- **Conjunto base:** 16 347 muestras.
- **Muestras adicionales:** 15 821 muestras con el mismo formato. 13 742 no están en el conjunto base; las otras 2 079
  sí están y solo completan datos que faltan.
- **Conjunto ampliado:** el conjunto base más las muestras adicionales, en total 30 089 muestras.

Aparte, el trabajo usa mediciones de leche cruda de tambo y la temperatura diaria de Rafaela.

## Anonimización

Los datos se anonimizaron antes de publicarlos:

- Las empresas figuran como IND-nn y las marcas están codificadas.
- Los números de envío, lote, partida, orden, acta, artículo y demás identificadores que se detectaron, también dentro de
  las descripciones, se reemplazaron por códigos. Un mismo identificador lleva siempre el mismo código.
- Los números de remito de la leche cruda se quitaron.
- Los resultados de los análisis y las fechas no se modificaron.

Los códigos no tienen significado propio y las equivalencias no se publican. El reemplazo no cambió los resultados del
trabajo.

## Qué hay

- `trabajo_lactodata/notebook_general.ipynb`: el cuaderno general, ya ejecutado (8 partes, con todas las salidas).
  GitHub lo muestra directamente.
- `trabajo_lactodata/README.md`: los cuadernos, el método y los resultados principales.
- `trabajo_lactodata/app_prediccion.py` y `trabajo_lactodata/app_arbol.py`: las dos apps de Streamlit.
- `trabajo_lactodata/resultados/modelos/`: los modelos ya entrenados que usan las apps.
- `datos/` y `_archivo/`: datos de leche cruda y su diccionario de columnas, que leen los cuadernos (tienen que quedar
  al lado de `trabajo_lactodata/`).

## Apps

| App | En línea |
|---|---|
| Predicciones: deslactosado UAT y tipo de muestra (`app_prediccion.py`) | <https://lactodata.streamlit.app/> |
| Árbol de decisión: familia y subtipo de una muestra (`app_arbol.py`) | <https://lactodata2.streamlit.app/> |

Están publicadas en Streamlit Community Cloud desde este repositorio; las dependencias salen de `requirements.txt`
(solo lo que usan las apps, con las versiones con que se guardaron los modelos).

Para correrlas en la computadora, desde `trabajo_lactodata/`:

```
pip install -r ../requirements.txt
streamlit run app_prediccion.py
streamlit run app_arbol.py
```

## Volver a ejecutar el cuaderno

1. Python 3.12 y `pip install -r requirements-notebook.txt`.
2. Desde `trabajo_lactodata/`:
   `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebook_general.ipynb`
   (tarda unos 30 minutos; los resultados se escriben en `trabajo_lactodata/resultados/`).

Todo el trabajo usa la semilla 42.

No se publican los archivos de origen sin anonimizar. Solo hacen falta para volver a armar las planillas de muestras
adicionales, que ya vienen armadas en `trabajo_lactodata/resultados/excel/`.
