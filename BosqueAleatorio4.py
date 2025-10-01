import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import io
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. CARGA Y PREPARACIÓN DE DATOS (VERSIÓN MEJORADA)
# ==============================================================================
@st.cache_data
def load_and_prepare_data(uploaded_file):
    """
    Carga y limpia los datos de un archivo Excel cargado por el usuario.
    Ahora acepta TODOS los materiales presentes en el archivo.
    """
    if uploaded_file is None:
        return None, None, None, "No se ha cargado ningún archivo."

    try:
        # Lee el archivo Excel, especificando que la coma es el separador decimal.
        df = pd.read_excel(uploaded_file, decimal=',')
    except Exception as e:
        return None, None, None, f"Error al leer el archivo: {e}. Asegúrate de que es un Excel válido."

    # Limpieza de nombres de columnas y datos
    df.columns = df.columns.str.strip()
    df['Material'] = df['Material'].str.strip().str.capitalize()

    # --- LÍNEAS MODIFICADAS ---
    # Ya no filtramos por una lista específica de materiales. Usaremos todos los que vengan en el archivo.
    # La variable se renombra de 'df_citricos' a 'df_modelo' para mayor claridad.
    df_modelo = df.copy()

    # Se actualiza el mensaje de error para ser más genérico.
    if df_modelo.empty:
        return None, None, None, "El archivo no contiene filas de datos válidas después de la limpieza inicial."
    # --- FIN DE LAS LÍNEAS MODIFICADAS ---

    # Definir las características (variables de entrada) y el objetivo (lo que queremos predecir)
    features = ['Tiempo (min)', 'Temperatura (°C)', 'Relación m/w']
    target = 'Eficiencia'

    # Validar que todas las columnas necesarias existan
    required_cols = features + [target, 'Material']
    if not all(col in df.columns for col in required_cols):
        missing_cols = [col for col in required_cols if col not in df.columns]
        return None, None, None, f"Faltan las siguientes columnas en el archivo: {', '.join(missing_cols)}"

    # Eliminar filas donde falten valores en las columnas clave para el modelo
    df_modelo.dropna(subset=required_cols, inplace=True)
    if df_modelo.empty:
        return None, None, None, "No hay datos suficientes para entrenar el modelo después de eliminar filas con valores nulos."

    X = df_modelo[features]
    y = df_modelo[target]

    return X, y, features, None # Devolvemos None para el mensaje de error

# ==============================================================================
# 2. ENTRENAMIENTO DEL MODELO (Sin cambios)
# ==============================================================================
@st.cache_resource
def train_model(X, y):
    """Entrena un modelo Random Forest Regressor con los datos proporcionados."""
    model = RandomForestRegressor(n_estimators=100, random_state=42, oob_score=True, max_depth=None)
    model.fit(X, y)
    return model

# ==============================================================================
# 3. INTERFAZ DE LA APLICACIÓN (Sin cambios)
# ==============================================================================

# --- Título y Configuración ---
st.set_page_config(page_title="Predictor de Rendimiento", page_icon="🌿", layout="wide")
st.title("🌿 Predictor de Rendimiento de Aceite Esencial")

# --- Barra Lateral para Carga de Archivo ---
st.sidebar.header("1. Cargar Datos")
uploaded_file = st.sidebar.file_uploader(
    "Carga tu archivo Excel",
    type=["xlsx", "xls"],
    help="El archivo debe contener las columnas: Material, Tiempo (min), Temperatura (°C), Relación m/w, Eficiencia."
)

# --- Lógica principal: solo se ejecuta si se carga un archivo ---
if uploaded_file is not None:
    # --- Carga de datos y entrenamiento del modelo ---
    X_train, y_train, feature_names, error_message = load_and_prepare_data(uploaded_file)

    if error_message:
        st.error(error_message)
    else:
        model = train_model(X_train, y_train)

        # --- Barra Lateral para Entradas del Usuario ---
        st.sidebar.header("2. Parámetros del Proceso")
        st.sidebar.markdown("Introduce las condiciones de tu experimento:")
        tiempo = st.sidebar.slider('Tiempo de extracción (minutos)', 15, 240, 90, 5)
        temperatura = st.sidebar.slider('Temperatura (°C)', 50, 120, 100, 1)
        relacion_mw = st.sidebar.number_input(
            'Relación materia/agua (m/w)', 0.0, 2.0, 0.25, 0.01,
            help="Indica la proporción entre la masa de la materia prima y el volumen de agua. Ej: 0.25 para 250g/1L."
        )
        gramos_materia = st.sidebar.number_input('Cantidad de materia prima (gramos)', 0.0, 10000.0, 250.0, 10.0)

        # --- Creación de las Pestañas ---
        tab1, tab2 = st.tabs(["🔮 Predictor", "⚙️ Detalles del Modelo"])

        # --- Contenido de la Pestaña 1: Predictor ---
        with tab1:
            st.header("Realiza una Nueva Predicción")

            if st.button('✨ Predecir Rendimiento', type="primary"):
                input_data = pd.DataFrame({
                    'Tiempo (min)': [tiempo],
                    'Temperatura (°C)': [temperatura],
                    'Relación m/w': [relacion_mw]
                })

                eficiencia_predicha = model.predict(input_data)
                cantidad_aceite_predicha = eficiencia_predicha[0] * gramos_materia if gramos_materia > 0 else 0

                st.markdown("---")
                st.subheader("📈 Resultados de la Predicción")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        label="Eficiencia de Extracción Estimada",
                        value=f"{eficiencia_predicha[0] * 100:.2f} %",
                        help="La eficiencia es la relación (cantidad de aceite / masa de materia prima)."
                    )
                with col2:
                    st.metric(
                        label=f"Cantidad de Aceite Estimada (para {gramos_materia} g)",
                        value=f"{cantidad_aceite_predicha:.2f} mL"
                    )

                st.success("¡Predicción completada!")

                st.markdown("---")
                st.subheader("🔬 Importancia de las Variables")

                importances = model.feature_importances_
                feature_importance_df = pd.DataFrame({'Variable': feature_names, 'Importancia': importances})
                feature_importance_df = feature_importance_df.sort_values(by='Importancia', ascending=False)

                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(x='Importancia', y='Variable', data=feature_importance_df, palette='viridis', ax=ax)
                ax.set_title('Importancia de las Variables en la Predicción', fontsize=16)
                st.pyplot(fig)
            else:
                st.info("Ajusta los parámetros en la barra lateral y haz clic en 'Predecir Rendimiento'.")

        # --- Contenido de la Pestaña 2: Hiperparámetros ---
        with tab2:
            st.header("Configuración del Modelo `RandomForestRegressor`")
            st.markdown("Estos son los parámetros del modelo entrenado con tus datos.")

            params_dict = model.get_params()
            params_df = pd.DataFrame.from_dict(params_dict, orient='index', columns=['Valor'])
            params_df.index.name = "Hiperparámetro"
            st.dataframe(params_df, use_container_width=True)
            st.info("Estos parámetros definen la arquitectura y el comportamiento del modelo.")

            st.markdown("---")
            st.header("Análisis de la Profundidad de los Árboles")
            st.markdown("Como no se limitó la profundidad (`max_depth=None`), los árboles crecieron hasta su máximo posible. Aquí puedes ver la distribución de sus profundidades finales.")

            tree_depths = [estimator.tree_.max_depth for estimator in model.estimators_]

            col1, col2, col3 = st.columns(3)
            col1.metric("Profundidad Máxima", f"{max(tree_depths)}")
            col2.metric("Profundidad Mínima", f"{min(tree_depths)}")
            col3.metric("Profundidad Promedio", f"{np.mean(tree_depths):.2f}")

            fig_hist, ax_hist = plt.subplots()
            sns.histplot(data=tree_depths, kde=True, ax=ax_hist, bins=max(tree_depths) - min(tree_depths) + 1)
            ax_hist.set_title("Distribución de la Profundidad de los Árboles en el Bosque")
            ax_hist.set_xlabel("Profundidad del Árbol")
            ax_hist.set_ylabel("Frecuencia (Nº de Árboles)")
            st.pyplot(fig_hist)

else:
    # --- Mensaje inicial si no hay archivo ---
    st.info("👋 ¡Bienvenido! Por favor, carga un archivo Excel en la barra lateral para comenzar.")
    st.markdown("""
        **El archivo debe tener el siguiente formato:**
        - Una hoja con los datos.
        - Columnas requeridas: `Material`, `Tiempo (min)`, `Temperatura (°C)`, `Relación m/w`, `Eficiencia`.
        - El separador de decimales debe ser la coma (`,`).
    """)

# --- Disclaimer ---
st.markdown("---")