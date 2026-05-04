import pandas as pd
import numpy as np
from itertools import product
import logging
import os
import argparse

# Configuración de Logging para CloudWatch
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def preprocess_1c_business_context(input_path, output_path):
    """
    Realiza el preprocesamiento de datos de ventas.

    Esta función prepara el dataset de "1C Company" (predicción de ventas) realizando 
    limpieza de outliers, creación de una matriz exhaustiva de tiempo-tienda-artículo, 
    agregación mensual y generación de variables de retardo (lags).

    El flujo principal consiste en:
    1. **Carga y Limpieza**: Filtra registros con precios o cantidades inválidas y elimina 
       outliers basados en el percentil 99.9.
    2. **Creación de Matriz**: Genera todas las combinaciones posibles de tiendas y 
       artículos para cada mes para evitar el sesgo de datos faltantes.
    3. **Agregación**: Sumariza las ventas diarias a totales mensuales.
    4. **Feature Engineering (Lags)**: Crea variables desplazadas en el tiempo (1, 2, 3 y 12 meses)
       para capturar tendencias y estacionalidad.
    5. **Filtrado Final**: Elimina los primeros 12 meses para asegurar que todos los registros 
       tengan datos de lags completos.

    Args:
        input_path (str): Ruta local (montada por SageMaker) donde se encuentran los 
            archivos CSV de entrada (ej. 'sales_train.csv').
        output_path (str): Ruta local donde se guardará el archivo procesado en formato Parquet.

    Returns:
        None: La función no retorna un valor, guarda el resultado directamente en el disco.

    Raises:
        FileNotFoundError: Si 'sales_train.csv' no se encuentra en el input_path.
        KeyError: Si faltan columnas esenciales en el archivo de entrada.
    """
    logger.info(f"Cargando datos desde: {input_path}")
    
    sales = pd.read_csv(os.path.join(input_path, 'sales_train.csv'), 
                        usecols=['date_block_num', 'shop_id', 'item_id', 'item_price', 'item_cnt_day'])
    
    sales = sales[(sales.item_cnt_day > 0) & (sales.item_price > 0.1)]
    q_limit = sales['item_cnt_day'].quantile(0.999)
    sales = sales[sales.item_cnt_day < q_limit]
    logger.info(f"Límite de outliers definido en {q_limit} unidades.")

    matrix = []
    for i in range(34):
        cur_sales = sales[sales.date_block_num == i]
        matrix.append(np.array(list(product([i], cur_sales.shop_id.unique(), cur_sales.item_id.unique())), dtype='int16'))
    
    matrix = pd.DataFrame(np.vstack(matrix), columns=['date_block_num', 'shop_id', 'item_id'])

    group = sales.groupby(['date_block_num', 'shop_id', 'item_id']).agg({
        'item_cnt_day': 'sum',
        'item_price': 'mean'
    }).reset_index()
    group.columns = ['date_block_num', 'shop_id', 'item_id', 'item_cnt_month', 'item_price_mean']

    matrix = pd.merge(matrix, group, on=['date_block_num', 'shop_id', 'item_id'], how='left')
    matrix['item_cnt_month'] = matrix['item_cnt_month'].fillna(0).astype(np.float32)
    matrix['item_price_mean'] = matrix.groupby('item_id')['item_price_mean'].transform(lambda x: x.fillna(x.mean())).fillna(0)

    def add_lags(df, lags, col):
        """
        Genera características de retraso (lags) para una columna específica.

        Esta función crea nuevas columnas que representan el valor de una variable en pasos de tiempo anteriores. 
        Para lograrlo, desplaza el índice temporal (`date_block_num`) hacia adelante y realiza un 
        cruce (merge) con el DataFrame original. Esto permite que una fila del mes 'X' contenga 
        datos del mes 'X-i'.

        Args:
        df (pd.DataFrame): El DataFrame original que debe contener las columnas 
            ['date_block_num', 'shop_id', 'item_id'] y la columna objetivo.
        lags (list of int): Lista de periodos de tiempo hacia atrás que se desean 
            generar (ej. [1, 2, 3, 12]).
        col (str): El nombre de la columna sobre la cual se calcularán los retrasos 
            (ej. 'item_cnt_month').

        Returns:
        pd.DataFrame: Un nuevo DataFrame que incluye las columnas originales más las 
            nuevas columnas de lag denominadas '{col}_lag_{i}'. Los valores faltantes 
            resultantes del desplazamiento se rellenan con 0.
        """
        for i in lags:
            shifted = df[['date_block_num', 'shop_id', 'item_id', col]].copy()
            shifted.columns = ['date_block_num', 'shop_id', 'item_id', f'{col}_lag_{i}']
            shifted['date_block_num'] += i
            df = pd.merge(df, shifted, on=['date_block_num', 'shop_id', 'item_id'], how='left')
            df[f'{col}_lag_{i}'] = df[f'{col}_lag_{i}'].fillna(0).astype(np.float32)
        return df

    matrix = add_lags(matrix, [1, 2, 3, 12], 'item_cnt_month')
    matrix = add_lags(matrix, [1, 12], 'item_price_mean')

    matrix['month'] = matrix['date_block_num'] % 12
    matrix.drop(['item_price_mean'], axis=1, inplace=True)
    matrix = matrix[matrix.date_block_num >= 12].reset_index(drop=True)

    output_file = os.path.join(output_path, 'dataset_final_1c.parquet')
    matrix.to_parquet(output_file, index=False)
    logger.info(f"Procesamiento completado. Archivo guardado en: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-data', type=str, default='/opt/ml/processing/input')
    parser.add_argument('--output-data', type=str, default='/opt/ml/processing/output')
    logger.info(f"Argumentos de preprocessing.py recibidos correctamente")
    args = parser.parse_args()
    logger.info(f"Llamando la función preprocess_1c_business_context")
    preprocess_1c_business_context(args.input_data, args.output_data)