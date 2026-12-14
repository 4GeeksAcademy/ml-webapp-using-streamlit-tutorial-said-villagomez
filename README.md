# Detector de URLs spam con Streamlit

Aplicación web que clasifica una URL como spam o no spam usando un modelo SVM entrenado en el proyecto anterior de NLP.

🔗 **App en línea:** https://url-spam-detector-said.onrender.com

> Está en el plan gratuito de Render: si lleva un rato sin visitas, la primera carga puede tardar cerca de un minuto.

## Cómo funciona
1. El usuario pega una URL.
2. Se limpia igual que en el entrenamiento: minúsculas, segmentación por no-letras, lematización y eliminación de stopwords.
3. Un pipeline guardado (TF-IDF + SVM con kernel RBF, `C=1`, `gamma=0.1`, `class_weight="balanced"`) predice si es spam y muestra el puntaje de decisión.

## Modelo
- Entrenado con ~2,400 URLs únicas (tras eliminar 630 duplicados).
- Resultados en test (clase spam): precision 0.69, recall 0.71, F1 0.70.
- Limitación: muchas URLs spam provienen de newsletters concretas, por lo que puede fallar con dominios que no ha visto.
- Archivo: `models/svm_url_spam_rbf_C1_gamma0.1_balanced_42.sav`.

## Estructura
- `src/app.py`: aplicación de Streamlit.
- `models/`: modelo entrenado.
- `requirements.txt` y `.python-version`: dependencias y versión de Python fijadas para el despliegue.

## Ejecutar en local
```
pip install -r requirements.txt
streamlit run src/app.py
```

## Despliegue en Render
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run src/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`

## Recursos utilizados
- Lecciones del módulo de despliegue con Streamlit y Render (4Geeks Academy).
- Documentación de Streamlit: https://docs.streamlit.io/
- Documentación de Render, versión de Python: https://render.com/docs/python-version
- Documentación de scikit-learn y NLTK.