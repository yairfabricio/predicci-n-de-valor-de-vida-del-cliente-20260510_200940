# %% [markdown]
# # Análisis Avanzado de Clientes Telco: De Datos a Dólares
#
# ## Objetivo Estratégico Comercial
#
# En el competitivo sector de las telecomunicaciones, no todos los clientes son iguales. El desafío no es solo adquirir nuevos clientes, sino **maximizar el valor y la longevidad de la base de clientes existente**. Una estrategia reactiva, que espera a que un cliente decida irse, es costosa e ineficiente.
#
# Este análisis implementa un modelo proactivo de **Predicción de Valor de Vida del Cliente (LTV)** y **Optimización de Ofertas**. Nuestro objetivo es doble:
#
# 1.  **Identificar y Cuantificar el Valor del Cliente:** Construiremos un modelo de Machine Learning para predecir el valor económico (`Total Revenue`) que cada cliente representa, permitiéndonos enfocar los recursos en los segmentos más rentables.
#
# 2.  **Segmentación Inteligente y Asignación de Ofertas:** Segmentaremos a los clientes en una matriz de **Valor vs. Riesgo de Fuga**. Basado en este segmento, un sistema automatizado asignará la **"Próxima Mejor Oferta"** para cada cliente, con el fin de:
#     *   **Retener** a clientes valiosos en riesgo.
#     *   **Maximizar ingresos** de clientes leales a través de ventas cruzadas (cross-selling) y ventas adicionales (up-selling).
#     *   **Minimizar costos** en clientes de bajo valor.
#
# Este enfoque transformará los datos en una herramienta de crecimiento, permitiendo a los equipos de marketing y ventas tomar decisiones personalizadas y basadas en datos para impulsar la rentabilidad y la lealtad del cliente.

# %%
# ############## 1. Configuración del Entorno e Importación de Librerías ##############

# Librerías para manipulación y análisis de datos
import pandas as pd
import numpy as np

# Librerías para visualización
import matplotlib.pyplot as plt
import seaborn as sns

# Librerías de Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb

# Utilidades del sistema operativo
import os

# Configuración de estilo para los gráficos
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print("Librerías importadas y entorno configurado.")

# %% [markdown]
# ## 2. Carga y Preparación de Datos
#
# El primer paso es cargar nuestro conjunto de datos. Realizaremos una limpieza y preprocesamiento básicos para asegurar la calidad de los datos que alimentarán nuestro modelo. Esto incluye:
#
# *   Cargar los datos desde la ruta especificada.
# *   Convertir columnas a los tipos de datos correctos (por ejemplo, `Total Charges` a numérico).
# *   Seleccionar las características relevantes para nuestro modelo de predicción de valor.
# *   Codificar variables categóricas para que el modelo pueda interpretarlas.

# %%
# ############## 2. Carga y Preparación de Datos ##############

# Crear directorios para los resultados si no existen
os.makedirs('../insight', exist_ok=True)
os.makedirs('../reports', exist_ok=True)

# Cargar el dataset usando la ruta relativa OBLIGATORIA
try:
    df = pd.read_csv('../files/Telco_customer_churn_services.csv')
    print("Dataset cargado exitosamente.")
    print("Dimensiones del dataset:", df.shape)
except FileNotFoundError:
    print("Error: El archivo '../files/Telco_customer_churn_services.csv' no fue encontrado.")
    print("Asegúrese de que la ruta del archivo es correcta.")
    # Creamos un dataframe vacío para que el resto del script no falle
    df = pd.DataFrame()

if not df.empty:
    # Vistazo inicial a los datos
    print("\nPrimeras 5 filas del dataset:")
    print(df.head())

    # Preprocesamiento
    # La columna 'Total Charges' puede tener espacios en blanco para clientes nuevos,
    # lo que la convierte en tipo 'object'. La convertimos a numérico.
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    # Llenamos los valores nulos resultantes (clientes con tenure=0) con 0
    df['Total Charges'].fillna(0, inplace=True)

    # Definir la variable objetivo y las características
    # OBJETIVO: Predecir 'Total Revenue', que es nuestro proxy directo del valor del cliente.
    # Una mayor 'Total Revenue' implica mayor rentabilidad.
    TARGET = 'Total Revenue'

    # Excluimos variables de ID, contadores y aquellas que son componentes directos del target
    # para evitar fuga de datos (data leakage).
    features_to_drop = [
        'Customer ID', 'Count', 'Quarter',
        'Total Refunds', 'Total Extra Data Charges', 'Total Long Distance Charges',
        'Total Charges' # Total Charges es casi un duplicado de Total Revenue
    ]
    df_model = df.drop(columns=features_to_drop)

    # Identificar columnas categóricas y numéricas
    categorical_features = df_model.select_dtypes(include=['object']).columns
    numerical_features = df_model.select_dtypes(include=np.number).columns.drop(TARGET)

    # Codificar variables categóricas
    for col in categorical_features:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])

    print("\nPreprocesamiento completado. Variables categóricas codificadas.")
    print("Columnas usadas como características:", df_model.columns.drop(TARGET).tolist())

# %% [markdown]
# ## 3. Modelo de Predicción de Valor del Cliente (LTV Proxy)
#
# ### Impacto en la Rentabilidad
# La variable `Total Revenue` es el indicador más directo del valor económico que un cliente ha generado hasta la fecha. Al predecir el potencial de ingresos futuros de cada cliente, podemos:
# *   **Priorizar esfuerzos:** Enfocar las campañas de marketing y retención en los clientes con mayor potencial de ingresos.
# *   **Justificar inversiones:** Decidir cuánto invertir en retener a un cliente específico basándonos en su valor predicho.
# *   **Identificar oportunidades de crecimiento:** Clientes con ciertas características que predicen un alto valor pueden ser la base para crear nuevos perfiles de "cliente ideal".
#
# Entrenaremos un modelo `LightGBM`, conocido por su alta eficiencia y precisión, para predecir el `Total Revenue` basándonos en los servicios contratados, la demografía y el comportamiento del cliente.

# %%
# ############## 3. Entrenamiento del Modelo de Predicción de Valor ##############

if not df.empty:
    X = df_model.drop(TARGET, axis=1)
    y = df_model[TARGET]

    # Dividir los datos en conjuntos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Inicializar y entrenar el modelo LightGBM Regressor
    print("Entrenando el modelo de predicción de valor del cliente (LTV)...")
    lgbm = lgb.LGBMRegressor(random_state=42)
    lgbm.fit(X_train, y_train)

    # Realizar predicciones en el conjunto de prueba
    y_pred = lgbm.predict(X_test)

    # Evaluar el rendimiento del modelo
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\nEntrenamiento completado.")
    print(f"R-cuadrado (R2) del modelo: {r2:.4f}")
    print(f"Raíz del Error Cuadrático Medio (RMSE): ${rmse:.2f}")

    # Generar predicciones para TODO el dataset para la segmentación
    df['Predicted_Value'] = lgbm.predict(X)
    print("\nPredicción de valor generada para todos los clientes.")

# %% [markdown]
# ## 4. Segmentación Estratégica y Sistema de "Próxima Mejor Oferta"
#
# Con el valor de cada cliente predicho, ahora los clasificamos en una matriz de **Valor vs. Riesgo**.
#
# *   **Eje de Valor:** Se basa en nuestra predicción de `Predicted_Value`. Los clientes por encima de la mediana se consideran de "Alto Valor", y los que están por debajo, de "Bajo Valor".
# *   **Eje de Riesgo:** Usamos la columna `Contract` como un proxy clave del riesgo de fuga. Los clientes con contrato "Month-to-Month" son inherentemente más volátiles y se clasifican como de "Alto Riesgo". Aquellos con contratos anuales o bianuales son de "Bajo Riesgo".
#
# Esto nos da 4 segmentos estratégicos. Para cada uno, definimos una **"Próxima Mejor Oferta"** automatizada para maximizar el resultado comercial.

# %%
# ############## 4. Implementación de Segmentación y Lógica de Ofertas ##############

if not df.empty:
    # 1. Definir el segmento de VALOR
    value_threshold = df['Predicted_Value'].median()
    df['Value_Segment'] = np.where(df['Predicted_Value'] >= value_threshold, 'Alto Valor', 'Bajo Valor')

    # 2. Definir el segmento de RIESGO
    df['Risk_Segment'] = np.where(df['Contract'] == 'Month-to-Month', 'Alto Riesgo', 'Bajo Riesgo')

    # 3. Crear el segmento estratégico combinado
    df['Strategic_Segment'] = df['Value_Segment'] + ' - ' + df['Risk_Segment']

    # 4. Definir la lógica de la "Próxima Mejor Oferta"
    def assign_next_best_offer(segment):
        if segment == 'Alto Valor - Alto Riesgo':
            return 'Oferta Retención Premium: 20% Desc. x Contrato Anual'
        elif segment == 'Alto Valor - Bajo Riesgo':
            return 'Oferta Upsell: Añadir Soporte Premium por $5/mes'
        elif segment == 'Bajo Valor - Alto Riesgo':
            return 'Oferta Retención Básica: 1 mes de Streaming Music gratis'
        elif segment == 'Bajo Valor - Bajo Riesgo':
            return 'Oferta Fidelización: Agradecimiento y Monitoreo'
        else:
            return 'Sin oferta'

    # Aplicar la lógica al dataframe
    df['Next_Best_Offer'] = df['Strategic_Segment'].apply(assign_next_best_offer)

    print("Segmentación estratégica y asignación de ofertas completadas.")
    print("\nResumen de la segmentación:")
    print(df[['Customer ID', 'Predicted_Value', 'Strategic_Segment', 'Next_Best_Offer']].head())

# %% [markdown]
# ## 5. Visualización del Impacto de Negocio
#
# Los modelos y los datos solo son útiles si comunican un mensaje claro y accionable. Los siguientes gráficos están diseñados para el equipo de negocio:
#
# 1.  **Distribución de Clientes por Segmento:** Muestra cuántos clientes caen en cada uno de nuestros 4 cuadrantes estratégicos. Esto ayuda a dimensionar el tamaño de la oportunidad o el riesgo en cada grupo.
# 2.  **Potencial de Ingresos por Segmento:** Visualiza el valor económico total (suma del `Predicted_Value`) que reside en cada segmento. Esto responde a la pregunta: "¿Dónde debemos enfocar nuestros recursos para obtener el mayor impacto financiero?".

# %%
# ############## 5. Creación de Gráficos de Negocio ##############

if not df.empty:
    # Gráfico 1: Distribución de Clientes por Segmento Estratégico
    plt.figure(figsize=(12, 7))
    ax1 = sns.countplot(
        data=df,
        y='Strategic_Segment',
        order=df['Strategic_Segment'].value_counts().index,
        palette='viridis'
    )
    ax1.set_title('Distribución de Clientes por Segmento de Valor y Riesgo', fontsize=16, weight='bold')
    ax1.set_xlabel('Número de Clientes', fontsize=12)
    ax1.set_ylabel('Segmento Estratégico', fontsize=12)
    
    # Añadir etiquetas con el número de clientes
    for p in ax1.patches:
        width = p.get_width()
        plt.text(width + 50, p.get_y() + p.get_height()/2, f'{int(width)}', va='center')

    plt.tight_layout()
    plt.savefig('../insight/grafico_1_distribucion_segmentos.png')
    plt.close()
    print("Gráfico 1 ('distribucion_segmentos.png') guardado en la carpeta '../insight'.")

    # Gráfico 2: Potencial de Ingresos (Valor Predicho Acumulado) por Segmento
    revenue_by_segment = df.groupby('Strategic_Segment')['Predicted_Value'].sum().sort_values(ascending=False)
    
    plt.figure(figsize=(12, 7))
    ax2 = sns.barplot(
        x=revenue_by_segment.values,
        y=revenue_by_segment.index,
        palette='plasma'
    )
    ax2.set_title('Potencial de Ingresos Totales por Segmento Estratégico', fontsize=16, weight='bold')
    ax2.set_xlabel('Ingresos Totales Predichos (en millones)', fontsize=12)
    ax2.set_ylabel('Segmento Estratégico', fontsize=12)
    
    # Formatear el eje X para mostrar en millones
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1_000_000:.1f}M'))
    
    # Añadir etiquetas
    for i, v in enumerate(revenue_by_segment.values):
        ax2.text(v + 100000, i, f'${v/1_000_000:.2f}M', color='black', va='center')

    plt.tight_layout()
    plt.savefig('../insight/grafico_2_potencial_ingresos.png')
    plt.close()
    print("Gráfico 2 ('potencial_ingresos.png') guardado en la carpeta '../insight'.")

# %% [markdown]
# ## 6. Resumen de Resultados y Próximos Pasos
#
# Este análisis ha generado un sistema accionable para la gestión del valor del cliente. Los resultados clave se resumen a continuación y se guardan en un informe para su distribución.
#
# **Próximos Pasos Recomendados:**
#
# *   **Integración con CRM:** Implementar la lógica de "Próxima Mejor Oferta" en el sistema CRM para que los agentes de ventas y marketing tengan esta información en tiempo real.
# *   **Pruebas A/B:** Lanzar las ofertas recomendadas a un subconjunto de cada segmento y comparar su rendimiento (tasa de aceptación, retención) contra un grupo de control.
# *   **Re-entrenamiento del Modelo:** El comportamiento del cliente cambia. El modelo debe ser re-entrenado periódicamente (ej. trimestralmente) con datos frescos para mantener su precisión.

# %%
# ############## 6. Generación de Informe de Resultados ##############

if not df.empty:
    # Preparar el contenido del informe
    report_path = '../reports/resultados.txt'
    
    total_customers = len(df)
    high_value_high_risk = df[df['Strategic_Segment'] == 'Alto Valor - Alto Riesgo']
    high_value_low_risk = df[df['Strategic_Segment'] == 'Alto Valor - Bajo Riesgo']

    num_hv_hr = len(high_value_high_risk)
    revenue_hv_hr = high_value_high_risk['Predicted_Value'].sum()
    
    num_hv_lr = len(high_value_low_risk)
    revenue_hv_lr = high_value_low_risk['Predicted_Value'].sum()

    report_content = f"""
    #################################################################
    #    INFORME DE RESULTADOS: ANÁLISIS DE VALOR Y RIESGO DE CLIENTES    #
    #################################################################

    Fecha del Análisis: {pd.Timestamp.now().strftime('%Y-%m-%d')}

    ---
    RESUMEN EJECUTIVO
    ---
    Este análisis ha segmentado a un total de {total_customers} clientes en cuatro cuadrantes estratégicos
    basados en su valor predicho y su riesgo de fuga. El objetivo es asignar
    proactivamente la mejor oferta para maximizar la retención y los ingresos.

    ---
    HALLAZGOS CLAVE Y OPORTUNIDADES
    ---

    1. SEGMENTO PRIORITARIO (RETENCIÓN): 'Alto Valor - Alto Riesgo'
       - Número de Clientes: {num_hv_hr} ({num_hv_hr/total_customers:.2%})
       - Valor en Riesgo (Ingresos Predichos): ${revenue_hv_hr:,.2f}
       - **ACCIÓN RECOMENDADA:** Desplegar la campaña "{assign_next_best_offer('Alto Valor - Alto Riesgo')}"
         de forma inmediata para asegurar este valioso segmento de ingresos.

    2. SEGMENTO DE CRECIMIENTO (UPSELL): 'Alto Valor - Bajo Riesgo'
       - Número de Clientes: {num_hv_lr} ({num_hv_lr/total_customers:.2%})
       - Base de Ingresos Sólida: ${revenue_hv_lr:,.2f}
       - **ACCIÓN RECOMENDADA:** Iniciar campañas de venta cruzada y adicional con la oferta
         "{assign_next_best_offer('Alto Valor - Bajo Riesgo')}" para aumentar el ARPU (Ingreso Promedio por Usuario).

    ---
    PRÓXIMOS PASOS
    ---
    - Integrar las etiquetas de 'Strategic_Segment' y 'Next_Best_Offer' en el CRM.
    - Lanzar pruebas piloto de las campañas de oferta recomendadas.
    - Monitorizar la tasa de conversión y el impacto en la tasa de abandono (churn).
    """

    # Guardar el informe en un archivo de texto con codificación UTF-8
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        print(f"Informe de resultados guardado exitosamente en '{report_path}'.")
    except Exception as e:
        print(f"Error al guardar el informe: {e}")
else:
    print("El script no pudo ejecutarse completamente porque el dataset inicial no se cargó.")

# %%
print("Análisis completado.")