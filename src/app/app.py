import os
from io import BytesIO
from datetime import datetime
import boto3
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text

# Configuración de propiedades generales de la app
st.set_page_config(page_title="Sales Forecast MVP", layout="wide")

# Configuración de S3
BUCKET = os.getenv("S3_BUCKET", "itam-analytics-luis")

# Parámetros para la conexión con la BD creada en AWS RDS
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# Separación en S3 de los pronósticos y las exportaciones de la app
FORECAST_PREFIX = os.getenv("S3_PREFIX", "Proyecto-parcial/forecasts")
EXPORT_PREFIX = os.getenv("S3_EXPORT_PREFIX", "Proyecto-parcial/exports")

# Diccionarios para renombrar columnas con nombres entendibles para el usuario
PRODUCT_COLUMNS_DISPLAY = {
    "shop_id": "ID Tienda",
    "item_id": "ID Producto",
    "item_cnt_month_pred": "Ventas pronosticadas próximo mes",
    "item_cnt_month_lag_1": "Ventas hace 1 mes",
    "item_cnt_month_lag_2": "Ventas hace 2 meses",
    "item_cnt_month_lag_3": "Ventas hace 3 meses",
    "item_cnt_month_lag_12": "Ventas hace 12 meses",
}

CATEGORY_COLUMNS_DISPLAY = {
    "shop_id": "ID Tienda",
    "item_category_id": "ID Categoría",
    "cat_cnt_month_pred": "Ventas pronosticadas próximo mes",
    "cat_cnt_month_lag_1": "Ventas hace 1 mes",
    "cat_cnt_month_lag_2": "Ventas hace 2 meses",
    "cat_cnt_month_lag_3": "Ventas hace 3 meses",
    "cat_cnt_month_lag_12": "Ventas hace 12 meses",
}

FEEDBACK_COLUMNS_DISPLAY = {
    "id": "ID Caso",
    "shop_id": "ID Tienda",
    "item_category_id": "ID Categoría",
    "item_id": "ID Producto",
    "comment": "Comentario",
    "created_at": "Fecha de registro",
}

# Recursos cacheados
@st.cache_resource
def get_s3_client():
    """Crea y devuelve un cliente de Amazon S3.

    Returns:
        Cliente boto3 configurado para interactuar con Amazon S3.
    """
    return boto3.client("s3")


@st.cache_resource
def get_engine():
    """Crear el engine de conexión a PostgreSQL en Amazon RDS.

    La conexión se construye a partir de variables de entorno
    como host, puerto, nombre de base, usuario y contraseña.

    Returns:
        Engine de SQLAlchemy para conectarse a PostgreSQL.
        Si faltan variables críticas de conexión, regresa None.
    """
    if not DB_HOST or not DB_PASSWORD:
        return None

    url = (
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    return create_engine(url)


# Utilidades de S3
@st.cache_data(ttl=3600)  # Cache por 1 hora (3600 segundos), no re-descarga en cada re-run
def read_parquet_from_s3(key: str) -> pd.DataFrame:
    """Leer un archivo Parquet almacenado en Amazon S3.

    Args:
        key: Ruta interna del archivo dentro del bucket de S3.

    Returns:
        DataFrame con la información contenida en el archivo Parquet.
    """
    s3 = get_s3_client()
    obj = s3.get_object(Bucket=BUCKET, Key=key)
    return pd.read_parquet(BytesIO(obj["Body"].read()))


@st.cache_data(ttl=3600)  # Cache por 1 hora (3600 segundos), no re-descarga en cada re-run
def load_products_forecast() -> pd.DataFrame:
    """Cargar los pronósticos de ventas a nivel producto desde Amazon S3.

    La función lee el archivo final de pronósticos por producto,
    realiza una copia del DataFrame y convierte a numéricas las
    columnas relevantes para asegurar consistencia en métricas,
    filtros y visualizaciones.

    Returns:
        DataFrame con pronósticos de ventas por producto y tienda,
        incluyendo variables históricas tipo lag y el forecast del
        siguiente mes.
    """
    key = f"{FORECAST_PREFIX}/products/final_prods.parquet"
    df = read_parquet_from_s3(key).copy()

    numeric_cols = [
        "shop_id",
        "item_id",
        "item_cnt_month_pred",
        "item_cnt_month_lag_1",
        "item_cnt_month_lag_2",
        "item_cnt_month_lag_3",
        "item_cnt_month_lag_12",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") 

    return df


@st.cache_data(ttl=3600)
def load_categories_forecast() -> pd.DataFrame:
    """Cargar los pronósticos de ventas a nivel categoría desde Amazon S3.

    La función lee el archivo final de pronósticos por categoría,
    realiza una copia del DataFrame y convierte a numéricas las
    columnas relevantes para asegurar consistencia en métricas,
    filtros y visualizaciones.

    Returns:
        DataFrame con pronósticos de ventas por categoría y tienda,
        incluyendo variables históricas tipo lag y el forecast del
        siguiente mes.
    """
    key = f"{FORECAST_PREFIX}/categories/final_cate.parquet"
    df = read_parquet_from_s3(key).copy()

    numeric_cols = [
        "shop_id",
        "item_category_id",
        "cat_cnt_month_pred",
        "cat_cnt_month_lag_1",
        "cat_cnt_month_lag_2",
        "cat_cnt_month_lag_3",
        "cat_cnt_month_lag_12",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def upload_csv_to_s3(df: pd.DataFrame, key: str) -> str:
    """Exportar un DataFrame a formato CSV y guardarlo en Amazon S3.

    Args:
        df: DataFrame que se desea exportar.
        key: Ruta destino del archivo dentro del bucket de S3.

    Returns:
        URI en formato s3:// del archivo generado y almacenado en S3.
    """
    s3 = get_s3_client()
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    s3.put_object(
        Bucket=BUCKET,
        Key=key,
        Body=csv_bytes,
        ContentType="text/csv"
    )
    return f"s3://{BUCKET}/{key}"

def init_feedback_table():
    """Crear la tabla de feedback de negocio en PostgreSQL si no existe.

    La tabla business_feedback almacena observaciones del negocio
    asociadas a tienda, categoría y producto, junto con el comentario
    capturado y la fecha de registro.

    Returns:
        True si la tabla existe o se creó correctamente.
        False si no fue posible establecer conexión con la base de datos.
    """
    engine = get_engine()
    if engine is None:
        return False

    # Crea la tabla de feedback si todavía no existe
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS business_feedback (
                id SERIAL PRIMARY KEY,
                shop_id INTEGER,
                item_category_id INTEGER,
                item_id INTEGER,
                comment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """))
    return True


def test_db_connection():
    """Probar la conexión a la base de datos PostgreSQL.

    La función ejecuta una consulta para validar que la app
    puede conectarse correctamente a Amazon RDS.

    Returns:
        True si la conexión fue exitosa.
        False si no se pudo crear la conexión a la base de datos.
    """
    engine = get_engine()
    if engine is None:
        return False

    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True


def save_feedback(shop_id, item_category_id, item_id, comment):
    """Guardar una observación de un producto en la tabla de feedback.

    Args:
        shop_id: Identificador de la tienda asociada al comentario.
        item_category_id: Identificador de la categoría asociada al comentario.
        item_id: Identificador del producto reportado.
        comment: Comentario capturado desde la aplicación.

    Returns:
        True si el registro se guardó correctamente en la base de datos.
        False si no fue posible establecer conexión con la base.
    """
    # Obtiene el engine de conexión a la base de datos
    engine = get_engine()
    if engine is None:
        return False

    # Asegura que la tabla exista antes de insertar información
    init_feedback_table()

    # Inserta un nuevo registro de feedback en la tabla
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO business_feedback (
                    shop_id, item_category_id, item_id, comment
                )
                VALUES (
                    :shop_id, :item_category_id, :item_id, :comment
                )
            """),
            {
                "shop_id": int(shop_id) if pd.notna(shop_id) else None,
                "item_category_id": int(item_category_id) if pd.notna(item_category_id) else None,
                "item_id": int(item_id) if pd.notna(item_id) else None,
                "comment": str(comment),
            },
        )
    return True


def load_feedback() -> pd.DataFrame:
    """Cargar el histórico de feedback de negocio desde PostgreSQL.

    La función consulta la tabla business_feedback y devuelve
    las observaciones ordenadas de la más reciente a la más antigua.

    Returns:
        DataFrame con el histórico de observaciones registradas por negocio.
        Si no hay conexión disponible, regresa un DataFrame vacío.
    """
    engine = get_engine()
    if engine is None:
        return pd.DataFrame()

    # Asegura que la tabla exista antes de consultar la información
    init_feedback_table()

    # Consulta el histórico de feedback, ordenado del más reciente al más antiguo
    query = text("""
        SELECT
            id,
            shop_id,
            item_category_id,
            item_id,
            comment,
            created_at
        FROM business_feedback
        ORDER BY created_at DESC
    """)

    # Ejecuta la consulta y convierte el resultado a DataFrame
    with engine.connect() as conn:
        result = conn.execute(query)
        rows = result.fetchall()
        columns = result.keys()

    return pd.DataFrame(rows, columns=columns)


# Título y subtítulo de la app
st.title("Pronóstico de Ventas 1C Company")
st.write("Interfaz de negocio para visualizar pronósticos, exportar resultados y dar seguimiento a productos con problemas")

# Carga de los datos y, en caso de falla, muestra error controlado
try:
    df_products = load_products_forecast()
    df_categories = load_categories_forecast()
except Exception as e:
    st.error(f"No se pudieron cargar las predicciones desde S3: {e}")
    st.stop()


# Definición de los nombres de las pestañas
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Resumen ejecutivo",
    "Pronóstico por producto",
    "Pronóstico por categoría",
    "Explorar pronósticos",
    "Exportar pronósticos",
    "Feedback de negocio",
    "Productos con problemas"
])


# Pestaña "Resumen ejecutivo"
with tab1:
    st.subheader("Resumen ejecutivo")

    # Conteo del número de tiendas, productos y categorías
    total_shops = df_products["shop_id"].nunique()
    total_products = df_products["item_id"].nunique()
    total_categories = df_categories["item_category_id"].nunique()

    # Suma todos los pronósticos de producto
    total_forecast = df_products["item_cnt_month_pred"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de tiendas", int(total_shops))
    c2.metric("Total de productos", f"{total_products:,.0f}")
    c3.metric("Número de categorías", int(total_categories))
    c4.metric("Número de ventas esperadas para el próximo mes", f"{total_forecast:,.0f}")

    st.markdown("---")

    # Selección de las categorías con mayor pronóstico de ventas
    st.write("### Categorías con mayores ventas pronosticadas")
    top_categories = (
        df_categories.groupby("item_category_id", as_index=False)["cat_cnt_month_pred"]
        .sum()
        .sort_values("cat_cnt_month_pred", ascending=False)
        .head(10)
    )

    # Renombra columnas para mostrar una tabla entendible para usuarios de negocio
    top_categories_display = top_categories.rename(columns={
        "item_category_id": "ID Categoría",
        "cat_cnt_month_pred": "Ventas pronosticadas próximo mes"
    })
    st.dataframe(top_categories_display, use_container_width=True)

    # Renombra columnas del DataFrame usado en la gráfica
    top_categories_chart = top_categories.rename(columns={
        "item_category_id": "ID Categoría",
        "cat_cnt_month_pred": "Ventas pronosticadas próximo mes"
    })

    # Gráfica de barras para visualizar las categorías con mayor pronóstico
    fig_top_cat = px.bar(
        top_categories_chart,
        x="ID Categoría",
        y="Ventas pronosticadas próximo mes",
        title="Gráfico de las categorías con mayores ventas pronosticadas",
        template="plotly_white",
    )
    st.plotly_chart(fig_top_cat, use_container_width=True, key="top_categories_chart")

    # Selección de los productos con mayor pronóstico de ventas
    st.write("### Productos con mayores ventas pronosticadas")
    top_products = (
        df_products.sort_values("item_cnt_month_pred", ascending=False)
        .head(20)[[
            "shop_id", "item_id", "item_cnt_month_pred",
            "item_cnt_month_lag_1", "item_cnt_month_lag_2",
            "item_cnt_month_lag_3", "item_cnt_month_lag_12"
        ]]
    )

    # Renombra columnas para mostrar una tabla entendible para usuarios de negocio
    top_products_display = top_products.rename(columns=PRODUCT_COLUMNS_DISPLAY)
    st.dataframe(top_products_display, use_container_width=True)


# Pestaña "Pronóstico por producto"
with tab2:
    st.subheader("Pronóstico por producto")

    # Lista ordenada de tiendas disponibles para consulta
    shops = sorted(df_products["shop_id"].dropna().unique().tolist())

    # Selector para que el usuario elija una tienda
    selected_shop = st.selectbox("Selecciona un ID Tienda", shops, key="prod_shop")

    # Filtra únicamente los productos de la tienda elegida
    filtered_products = df_products[df_products["shop_id"] == selected_shop].copy()

    # Lista ordenada de productos disponibles dentro de la tienda seleccionada
    items = sorted(filtered_products["item_id"].dropna().unique().tolist())

    # Selector para que el usuario elija un producto específico
    selected_item = st.selectbox("Selecciona un ID Producto", items, key="prod_item")

    # Filtra la fila correspondiente al producto seleccionado
    selected_row = filtered_products[filtered_products["item_id"] == selected_item].head(1)

    if not selected_row.empty:
        # Extrae la fila como una serie para facilitar el acceso a cada columna
        row = selected_row.iloc[0]

        # Muestra métricas con nombres entendibles para el usuario
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Ventas hace 1 mes", f"{row['item_cnt_month_lag_1']:,.0f}")
        c2.metric("Ventas hace 2 meses", f"{row['item_cnt_month_lag_2']:,.0f}")
        c3.metric("Ventas hace 3 meses", f"{row['item_cnt_month_lag_3']:,.0f}")
        c4.metric("Ventas hace 12 meses", f"{row['item_cnt_month_lag_12']:,.0f}")
        c5.metric("Ventas pronosticadas próximo mes", f"{row['item_cnt_month_pred']:,.0f}")

        # Construye un DataFrame auxiliar para comparar histórico vs forecast en una gráfica
        plot_df = pd.DataFrame({
            "Periodo": [
                "Ventas hace 12 meses",
                "Ventas hace 3 meses",
                "Ventas hace 2 meses",
                "Ventas hace 1 mes",
                "Ventas pronosticadas próximo mes"
            ],
            "Ventas": [
                row["item_cnt_month_lag_12"],
                row["item_cnt_month_lag_3"],
                row["item_cnt_month_lag_2"],
                row["item_cnt_month_lag_1"],
                row["item_cnt_month_pred"],
            ]
        })

        # Gráfica para que negocio compare rápidamente el forecast contra los últimos valores observados
        st.write("### Comparación del pronóstico contra historial reciente")
        fig_prod = px.bar(
            plot_df,
            x="Periodo",
            y="Ventas",
            title="Histórico reciente vs pronóstico",
            template="plotly_white"
        )
        st.plotly_chart(
            fig_prod,
            use_container_width=True,
            key=f"product_chart_{selected_shop}_{selected_item}"
        )

        # Muestra el detalle completo del registro consultado con nonmbres entendibles para el usuario
        st.write("### Detalle del registro")
        selected_row_display = selected_row.rename(columns=PRODUCT_COLUMNS_DISPLAY)
        st.dataframe(selected_row_display, use_container_width=True)
    else:
        # Mensaje en caso de que no exista información para la selección hecha
        st.info("No se encontró información para ese producto.")


# Pestaña "Pronóstico por categoría"
with tab3:
    st.subheader("Pronóstico por categoría")

    # Lista ordenada de tiendas disponibles en la tabla de categorías
    shops_cat = sorted(df_categories["shop_id"].dropna().unique().tolist())

    # Selector de tienda para el análisis por categoría
    selected_shop_cat = st.selectbox("Selecciona un ID Tienda", shops_cat, key="cat_shop")

    # Filtra únicamente las categorías de la tienda seleccionada
    filtered_categories = df_categories[df_categories["shop_id"] == selected_shop_cat].copy()

    # Lista ordenada de categorías disponibles dentro de la tienda
    categories = sorted(filtered_categories["item_category_id"].dropna().unique().tolist())

    # Selector para que el usuario elija una categoría específica
    selected_category = st.selectbox("Selecciona un ID Categoría", categories, key="cat_id")

    # Filtra la fila correspondiente a la categoría seleccionada
    selected_cat_row = filtered_categories[
        filtered_categories["item_category_id"] == selected_category
    ].head(1)

    if not selected_cat_row.empty:
        # Extrae la fila como serie para facilitar el acceso a los valores
        row = selected_cat_row.iloc[0]

        # Muestra métricas con nombres entendibles para el usuario
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Ventas hace 1 mes", f"{row['cat_cnt_month_lag_1']:,.0f}")
        c2.metric("Ventas hace 2 meses", f"{row['cat_cnt_month_lag_2']:,.0f}")
        c3.metric("Ventas hace 3 meses", f"{row['cat_cnt_month_lag_3']:,.0f}")
        c4.metric("Ventas hace 12 meses", f"{row['cat_cnt_month_lag_12']:,.0f}")
        c5.metric("Ventas pronosticadas próximo mes", f"{row['cat_cnt_month_pred']:,.0f}")

        # Construye un DataFrame auxiliar para la gráfica comparativa
        plot_df = pd.DataFrame({
            "Periodo": [
                "Ventas hace 12 meses",
                "Ventas hace 3 meses",
                "Ventas hace 2 meses",
                "Ventas hace 1 mes",
                "Ventas pronosticadas próximo mes"
            ],
            "Ventas": [
                row["cat_cnt_month_lag_12"],
                row["cat_cnt_month_lag_3"],
                row["cat_cnt_month_lag_2"],
                row["cat_cnt_month_lag_1"],
                row["cat_cnt_month_pred"],
            ]
        })

        # Gráfica de barras para comparar el forecast de la categoría contra el historial reciente
        st.write("### Comparación del pronóstico contra historial reciente")
        fig_cat = px.bar(
            plot_df,
            x="Periodo",
            y="Ventas",
            title="Histórico reciente vs pronóstico",
            template="plotly_white"
        )
        st.plotly_chart(
            fig_cat,
            use_container_width=True,
            key=f"category_chart_{selected_shop_cat}_{selected_category}"
        )

        # Muestra el detalle completo del registro consultado con nombres entendibles para el usuario
        st.write("### Detalle del registro")
        selected_cat_row_display = selected_cat_row.rename(columns=CATEGORY_COLUMNS_DISPLAY)
        st.dataframe(selected_cat_row_display, use_container_width=True)
    else:
        # Mensaje en caso de que no exista información para la categoría elegida
        st.info("No se encontró información para esa categoría.")


# Pestaña "Explorar pronósticos"
with tab4:
    st.subheader("Explorar pronósticos")

    # Permite seleccionar varias tiendas para generar cortes flexibles de información
    bi_shop = st.multiselect(
        "Filtrar por ID Tienda",
        sorted(df_products["shop_id"].dropna().unique().tolist()),
        default=[]
    )

    # Obtiene el valor mínimo y máximo del pronóstico para construir el slider de rango
    min_forecast = float(df_products["item_cnt_month_pred"].min())
    max_forecast = float(df_products["item_cnt_month_pred"].max())

    # Slider para filtrar productos según el nivel de pronóstico
    forecast_range = st.slider(
        "Rango de ventas pronosticadas para el próximo mes",
        min_value=min_forecast,
        max_value=max_forecast,
        value=(min_forecast, max_forecast)
    )

    # Permite definir cuántos productos mostrar en la tabla final
    top_n = st.selectbox("Número máximo de productos a mostrar", [20, 50, 100, 200], index=1)

    # Se parte del DataFrame completo de productos
    bi_df = df_products.copy()

    # Si el usuario seleccionó tiendas, se filtran únicamente esas tiendas
    if bi_shop:
        bi_df = bi_df[bi_df["shop_id"].isin(bi_shop)]

    # Filtra también por el rango de forecast seleccionado en el slider
    bi_df = bi_df[
        (bi_df["item_cnt_month_pred"] >= forecast_range[0]) &
        (bi_df["item_cnt_month_pred"] <= forecast_range[1])
    ]

    # KPIs del subconjunto filtrado para apoyar análisis de negocio
    st.write("### KPIs del corte seleccionado")
    c1, c2, c3 = st.columns(3)
    c1.metric("Productos en corte", f"{len(bi_df):,.0f}")
    c2.metric("Ventas pronosticadas totales", f"{bi_df['item_cnt_month_pred'].sum():,.0f}")
    c3.metric(
        "Promedio de ventas pronosticadas",
        f"{bi_df['item_cnt_month_pred'].mean():,.2f}" if len(bi_df) > 0 else "0.00"
    )

    # Tabla ordenada de mayor a menor pronóstico
    st.write("### Detalle del corte seleccionado")
    bi_display = bi_df.sort_values("item_cnt_month_pred", ascending=False).head(top_n)
    bi_display_renamed = bi_display.rename(columns=PRODUCT_COLUMNS_DISPLAY)
    st.dataframe(bi_display_renamed, use_container_width=True)

    # Botón para descargar el corte filtrado en formato CSV
    st.download_button(
        label="Descargar tabla en CSV",
        data=bi_display_renamed.to_csv(index=False).encode("utf-8"),
        file_name="exploracion_bi.csv",
        mime="text/csv"
    )


# Pestaña "Exportar pronósticos"
with tab5:
    st.subheader("Exportar pronósticos")

    # Permite elegir el nivel al que se quiere generar el archivo para negocio
    export_level = st.radio(
        "Nivel de exportación",
        ["Categoría", "Tienda", "Catálogo completo"],
        horizontal=True
    )

    # Inicializa un DataFrame vacío que después se llenará según la selección del usuario
    export_df = pd.DataFrame()

    if export_level == "Categoría":
        # En esta opción, el usuario elige primero una tienda
        shop_export = st.selectbox(
            "ID Tienda para exportación",
            sorted(df_categories["shop_id"].dropna().unique().tolist()),
            key="export_shop_cat"
        )

        # Después elige una categoría disponible dentro de esa tienda
        category_export = st.selectbox(
            "ID Categoría para exportación",
            sorted(
                df_categories[df_categories["shop_id"] == shop_export]["item_category_id"]
                .dropna()
                .unique()
                .tolist()
            ),
            key="export_cat"
        )

        # Se filtran los registros correspondientes a la tienda y categoría elegidas
        export_df = df_categories[
            (df_categories["shop_id"] == shop_export) &
            (df_categories["item_category_id"] == category_export)
        ].copy()

    elif export_level == "Tienda":
        # En esta opción, el usuario exporta todos los productos de una tienda
        shop_export = st.selectbox(
            "ID Tienda para exportación",
            sorted(df_products["shop_id"].dropna().unique().tolist()),
            key="export_shop_prod"
        )

        export_df = df_products[df_products["shop_id"] == shop_export].copy()

    else:
        # En esta opción, se exporta el catálogo completo de productos
        export_df = df_products.copy()

    # Vista previa del archivo antes de generarlo
    st.write("### Vista previa del archivo a exportar")
    if export_level == "Categoría":
        export_df_display = export_df.rename(columns=CATEGORY_COLUMNS_DISPLAY)
    else:
        export_df_display = export_df.rename(columns=PRODUCT_COLUMNS_DISPLAY)

    st.dataframe(export_df_display.head(50), use_container_width=True)

    # El archivo se genera únicamente cuando el usuario oprime el botón BORRAR
    if st.button("Generar archivo para Finanzas"):
        try:
            # Se agrega timestamp al nombre para que cada exportación sea única y no se sobrescriba
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            export_name = f"forecast_export_{timestamp}.csv"
            export_key = f"{EXPORT_PREFIX}/{export_name}"

            # Se sube el archivo original a Amazon S3
            s3_uri = upload_csv_to_s3(export_df, export_key)

            # Mensaje de éxito y despliegue de la ruta en S3
            st.success("Archivo generado y guardado en Amazon S3.")
            st.write(f"Ruta S3: {s3_uri}")

            # Además de guardarse en S3, también se ofrece descarga directa al usuario con nombres entendibles para el usuario
            st.download_button(
                label="Descargar archivo generado",
                data=export_df_display.to_csv(index=False).encode("utf-8"),
                file_name=export_name,
                mime="text/csv"
            )

        except Exception as e:
            # En caso de falla, se muestra un mensaje de error controlado
            st.error(f"No se pudo generar el archivo: {e}")


# Pestaña "Feedback de negocio"
with tab6:
    st.subheader("Feedback de negocio")
    st.write("Registra observaciones del negocio sobre productos con comportamiento atípico o pronósticos inconsistentes")

    # Botón para validar si la app logra conectarse correctamente a Amazon RDS
    if st.button("Probar conexión con RDS"):
        try:
            ok = test_db_connection()
            if ok:
                st.success("Conexión exitosa con Amazon RDS.")
            else:
                st.error("No se pudo conectar: faltan variables de entorno.")
        except Exception as e:
            st.error(f"No se pudo conectar a RDS: {e}")

    # Selector de la tienda donde se detectó el problema
    shop_fb = st.selectbox(
        "ID Tienda",
        sorted(df_products["shop_id"].dropna().unique().tolist()),
        key="fb_shop"
    )

    # Obtiene las categorías disponibles para la tienda seleccionada
    categories_for_shop = sorted(
        df_categories[df_categories["shop_id"] == shop_fb]["item_category_id"]
        .dropna()
        .unique()
        .tolist()
    )

    # Selector de la categoría asociada al problema
    item_category_fb = st.selectbox(
        "ID Categoría",
        categories_for_shop,
        key="fb_category"
    )

    # Obtiene los productos disponibles para la tienda seleccionada
    items_for_shop = sorted(
        df_products[df_products["shop_id"] == shop_fb]["item_id"]
        .dropna()
        .unique()
        .tolist()
    )

    # Selector del producto específico reportado por negocio
    item_fb = st.selectbox(
        "ID Producto",
        items_for_shop,
        key="fb_item"
    )

    # Caja de texto para capturar la observación del negocio
    comment = st.text_area("Comentario del producto")

    # Guarda el feedback en la base de datos
    if st.button("Guardar feedback en RDS"):
        try:
            ok = save_feedback(
                shop_id=shop_fb,
                item_category_id=item_category_fb,
                item_id=item_fb,
                comment=comment
            )
            if ok:
                st.success("Feedback guardado correctamente en Amazon RDS.")
            else:
                st.error("No se guardó el feedback.")
        except Exception as e:
            st.error(f"No se pudo guardar el feedback: {e}")


# Pestaña "Productos con problemas"
with tab7:
    st.subheader("Productos con problemas")
    st.write("Listado histórico de observaciones capturadas en el negocio")

    try:
        # Carga el histórico de feedback desde la base de datos
        feedback_df = load_feedback()

        if feedback_df.empty:
            # Mensaje en caso de que todavía no haya registros guardados
            st.info("Aún no hay feedback registrado.")
        else:
            # Muestra el número total de casos reportados
            st.metric("Casos reportados", len(feedback_df))

            # Renombra columnas para mostrar nombres más entendibles para el usuario
            feedback_df_display = feedback_df.rename(columns=FEEDBACK_COLUMNS_DISPLAY)
            st.dataframe(feedback_df_display, use_container_width=True)

            # Permite descargar el histórico completo de observaciones en CSV
            st.download_button(
                label="Descargar histórico de observaciones",
                data=feedback_df_display.to_csv(index=False).encode("utf-8"),
                file_name="productos_con_problemas.csv",
                mime="text/csv"
            )

    except Exception as e:
        # Mensaje de error controlado si falla la carga del histórico
        st.error(f"No se pudo cargar el histórico de feedback: {e}")