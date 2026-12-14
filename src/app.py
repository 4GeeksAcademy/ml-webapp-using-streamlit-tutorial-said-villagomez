import re
from pathlib import Path
from pickle import load

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------
# Configuración de la página
# ---------------------------------------------------------------
st.set_page_config(page_title="Detector de URLs spam", page_icon="🔎")

# Ruta del modelo, relativa a este archivo (funciona en Codespaces y en Render)
RUTA_MODELO = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "svm_url_spam_rbf_C1_gamma0.1_balanced_42.sav"
)

# Tokens típicos de cualquier URL que no aportan información (igual que en el entrenamiento)
EXTRA_STOPWORDS = {"http", "https", "www", "com", "html", "htm"}


# ---------------------------------------------------------------
# Recursos que se cargan UNA sola vez (cache_resource)
# Streamlit re-ejecuta el script en cada interacción, así que sin
# caché estaríamos recargando el modelo en cada clic.
# ---------------------------------------------------------------
@st.cache_resource
def preparar_nltk():
    # Descarga los diccionarios de NLTK si el servidor no los tiene todavía
    nltk.download("wordnet", quiet=True)
    nltk.download("stopwords", quiet=True)
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english")) | EXTRA_STOPWORDS
    return lemmatizer, stop_words


@st.cache_resource
def cargar_modelo():
    # El archivo guardado es el Pipeline completo: TF-IDF + SVM
    with open(RUTA_MODELO, "rb") as f:
        return load(f)


lemmatizer, stop_words = preparar_nltk()
modelo = cargar_modelo()


def preprocesar_url(url):
    """Misma limpieza que se usó para entrenar el modelo."""
    url = url.lower()
    tokens = re.split(r"[^a-z]+", url)                      # segmentar por no-letras
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t]  # lematizar
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


# ---------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------
st.title("🔎 Detector de URLs spam")
st.markdown(
    "Pega una URL y un modelo **SVM** entrenado con enlaces etiquetados como "
    "spam o no spam te dirá a qué grupo se parece."
)

EJEMPLOS = {
    "(escribe tu propia URL)": "",
    "Noticia": "https://www.nytimes.com/2020/06/coronavirus-reopening-map",
    "Gestión de suscripción": "https://newsletter.substack.com/manage/unsubscribe",
    "YouTube": "https://www.youtube.com/watch?v=abc123",
}

ejemplo = st.selectbox("Prueba con un ejemplo:", list(EJEMPLOS.keys()))
url = st.text_input("URL a analizar:", value=EJEMPLOS[ejemplo])

if st.button("Analizar"):
    if not url.strip():
        st.warning("Escribe o elige una URL primero.")
    else:
        texto = preprocesar_url(url)
        if not texto:
            st.warning("La URL no contiene palabras útiles para el modelo.")
        else:
            prediccion = int(modelo.predict([texto])[0])
            # Distancia al hiperplano: >0 se inclina a spam, <0 a no spam
            puntaje = float(modelo.decision_function([texto])[0])

            if prediccion == 1:
                st.error("🚨 Probablemente **SPAM**")
            else:
                st.success("✅ Probablemente **NO es spam**")

            st.write(f"Puntaje de decisión: `{puntaje:.2f}` (mayor a 0 = spam)")
            with st.expander("¿Qué vio el modelo?"):
                st.write("Palabras tras la limpieza:", texto)

with st.sidebar:
    st.header("Sobre el modelo")
    st.markdown(
        "- Pipeline TF-IDF + SVM (kernel RBF, `C=1`, `gamma=0.1`, `class_weight=balanced`)\n"
        "- F1 de spam en test: **0.70** (recall 0.71, precision 0.69)\n"
        "- Entrenado con ~2,400 URLs, muchas de newsletters concretas, por lo que "
        "puede fallar con dominios que no ha visto."
    )