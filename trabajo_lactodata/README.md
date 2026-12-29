# trabajo_lactodata

Agrupamiento, reglas de asociación y modelos supervisados sobre la composición de productos lácteos y de leche cruda.
El trabajo completo, ejecutado y con salidas, está en `notebook_general.ipynb`. Los comandos de este archivo se
ejecutan desde esta carpeta.

## Datos

Los análisis de productos lácteos son registros anonimizados, una fila por muestra, con su descripción y los
resultados que tenga:

- **Conjunto base:** 16 347 muestras, `datos_entrada/Conjunto base encolumnado.xlsx`.
- **Muestras adicionales:** 15 821 muestras con las mismas columnas y algunas más,
  `resultados/excel/Adicionales encolumnado.xlsx`. De esas, 13 742 no están en el conjunto base
  (`resultados/excel/Adicionales encolumnado - solo nuevas.xlsx`) y las otras 2 079 sí están.
- **Conjunto ampliado:** el conjunto base más las muestras adicionales, en total 30 089 muestras. El conjunto base
  manda: en una muestra que ya está en él, las adicionales solo completan datos que faltan.

`datos_entrada/adicionales/muestras_ancha.csv` es la tabla de las muestras adicionales con un valor por análisis. Tiene
17 660 filas: las 15 821 muestras adicionales (columna `tipo` = `adic`) y 1 839 filas con `tipo` = `base`, que no se usan
como adicionales. De esas 1 839, 1 511 están en el conjunto base y se leen desde ahí; las otras 328 no están en él y no
entran (90 de ellas tienen los cuatro análisis).

El resto de las entradas:

- `datos_entrada/adicionales/adicionales_tipo_muestra.csv`: familia y tipo de las muestras adicionales, asignados
  automáticamente (un modelo o reglas sobre la descripción), sin revisión manual.
- `datos_entrada/correcciones_clase41.csv`: correcciones puntuales de errores de carga.
- `datos_entrada/temperatura_rafaela.csv`: temperatura diaria de Rafaela (NASA POWER).
- `../datos/leche_cruda.csv`: mediciones de leche cruda de tambo.

Las empresas figuran como IND-nn, las marcas están codificadas y los números de envío, lote y otros identificadores se
reemplazaron por códigos.

## Apps

```
pip install -r ../requirements.txt
streamlit run app_prediccion.py
streamlit run app_arbol.py
```

- `app_prediccion.py`: días de espera para que una leche UAT quede deslactosada y tipo de una muestra según lo que se
  le midió. Usa `resultados/modelos/deslactosado_uat.joblib` y `resultados/modelos/prediccion_tipo.joblib`.
- `app_arbol.py`: familia y subtipo de una muestra con el árbol de decisión en cascada. Usa
  `resultados/modelos/arbol_decision.joblib`.

## Volver a ejecutar

Con Python 3.12 y `pip install -r ../requirements-notebook.txt`:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebook_general.ipynb
```

Cada cuaderno también se puede ejecutar por separado. Primero `trabajo_lactodata.ipynb`, porque varios de los otros
leen sus resultados. Las tablas, gráficos y modelos que no vienen en el repositorio se generan dentro de `resultados/`.

Los .ipynb no se editan a mano: los genera su `build_*.py` a partir del código de `src/`. Volver a generar un cuaderno
borra las salidas guardadas.

Las planillas de muestras adicionales ya vienen armadas y se leen como están (`REGENERAR_ADIC = False`). Volver a
armarlas requiere los archivos de origen sin anonimizar, que no se publican.

## Cuadernos

Los ocho primeros son las partes del cuaderno general (`build_notebook_general.py`).

| cuaderno (lo arma) | qué responde | resultado principal |
|---|---|---|
| `trabajo_lactodata.ipynb` (`build_notebook.py`) | agrupamiento y reglas de asociación (Parte I) | k-medias con 5 grupos; silueta 0,854 en el conjunto base y 0,835 en el ampliado |
| `comparacion_numerico_categorico.ipynb` (`build_comparacion_num_cat.py`) | k-medias con números contra k-modas con categorías (Parte II) | las categorías no reemplazan a los números (Rand ajustado 0,12 y 0,33) |
| `regresion_ciclo_leche_cruda.ipynb` (`build_regresion_ciclo_leche.py`) | ciclo anual de la proteína y la grasa de la leche cruda (Parte III) | baja el error del promedio semanal 28 % en proteína y 26 % en grasa |
| `logistica_calidad_leche_cruda.ipynb` (`build_logistica_calidad_leche.py`) | riesgo de superar los umbrales de células somáticas y bacterias (Parte IV) | AUC 0,69 y 0,58; explica la estación, no el calor |
| `prediccion_tipo.ipynb` (`build_prediccion_tipo.py`) | tipo de una muestra según lo que se le midió (Parte V) | familia acertada en el 79 %; con probabilidad ≥ 0,8 decide el 65 % con 95 % de acierto |
| `prediccion_deslactosado.ipynb` (`build_prediccion_deslactosado.py`) | días de espera para que la leche UAT quede deslactosada (Parte VI) | orden de magnitud (86 lotes), no predictor operativo |
| `arbol_decision.ipynb` (`build_arbol_decision.py`) | árbol de decisión en cascada: familia y subtipo (Parte VII) | familia acertada en el 89 %; familia y subtipo en el 65 % |
| `temperatura_leche_cruda.ipynb` (`build_temperatura_leche_cruda.py`) | leche cruda contra la temperatura (Parte VIII) | con más calor, menos grasa, proteína y sólidos totales |
| `prueba_mejoras_clustering.ipynb` (`build_prueba_mejoras.py`) | outliers por consenso, métricas y subtipos del dulce de leche | adoptado en el agrupamiento |
| `prueba_clustering_quesos.ipynb` (`build_prueba_quesos.py`) | ¿aparecen tipos de queso al agrupar? | los cortes de humedad del Código Alimentario coinciden mejor con el rótulo |
| `prueba_clustering_polvos.ipynb` (`build_prueba_polvos.py`) | agrupamiento de los polvos en base seca | el k-medias reconoce los tipos de polvo; adoptado |
| `prueba_clustering_todas_hg.ipynb` (`build_prueba_todas_hg.py`) | ¿alcanzan humedad y grasa para separar las familias? | separan clases físicas, no todas las familias |
| `prueba_ddl_repostero.ipynb` (`build_prueba_ddl_repostero.py`) | ¿se puede reconocer el dulce de leche repostero? | sí, con una regla supervisada |
| `prueba_subtipo_ddl.ipynb` (`build_prueba_subtipo_ddl.py`) | proponer el subtipo de los dulces de leche que no lo traen | regresión logística, exactitud balanceada 0,86 en clientes no vistos |

Las ideas principales y los límites están en `conclusiones_generales.md`.

## Método del agrupamiento

1. Solo productos lácteos y muestras con humedad, grasa, proteínas y cenizas.
2. Los quesos que confirma la descripción van por una rama propia, con las clases de humedad del Código Alimentario.
3. Outliers por consenso de tres métodos, dentro de cada grupo de un k-medias preliminar.
4. k-medias final, con k elegido por silueta (50 reinicios).
5. Segundo nivel por familia: subtipos del dulce de leche (regresión logística) y de los polvos (reglas y k-medias en
   base seca).

Los cortes para pasar los análisis a categorías están explicados en `docs/cortes_categorias.md`.

## Código

- `src/`: módulos que usan los cuadernos y las apps; `src/rutas.py` define todas las rutas (la carpeta raíz se puede
  cambiar con la variable de entorno `TRABAJO_LACTODATA_RAIZ`).
- `src/compartido/`: lectura del catálogo, anonimización y extracción de datos de la descripción. La lista de marcas que
  usa la anonimización no se publica; sin ella el trabajo se ejecuta igual.
