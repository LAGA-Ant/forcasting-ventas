# Proyecto de Machine Learning

Estructura inicial para explorar datos, entrenar modelos y servir una interfaz con Streamlit.

## Estructura

- `data/raw/`: datos originales, sin modificar.
- `data/processed/`: datos limpios o transformados.
- `notebooks/`: exploración y experimentos en Jupyter.
- `models/`: modelos entrenados y artefactos locales.
- `src/`: código reutilizable para procesamiento y entrenamiento.
- `app/`: aplicación de Streamlit.
- `docs/`: documentación del proyecto.
- `tests/`: pruebas automatizadas.

## Ejecutar la aplicación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
