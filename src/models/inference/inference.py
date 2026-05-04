import os
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
import io
import logging

# Configuración de Logging para monitoreo en CloudWatch
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def model_fn(model_dir):
    """
    Carga el modelo XGBoost desde el directorio de artefactos.
    SageMaker invoca esta función una sola vez cuando el contenedor se pone en marcha.

    Args:
        model_dir (str): Ruta al directorio que contiene el archivo 'xgboost-model.pkl'.

    Returns:
        xgb.Booster: El objeto del modelo XGBoost cargado y listo para predecir.
    """
    
    model_path = os.path.join(model_dir, 'xgboost-model.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    logger.info("Modelo XGBoost cargado exitosamente.")
    return model

def input_fn(request_body, request_content_type):
    """
    Convierte un archivo Parquet a una DMatrix de XGBoost, 
    asegurando que las columnas coincidan con las utilizadas en el entrenamiento.

    Args:
        request_body (bytes): El cuerpo de la petición en formato binario.
        request_content_type (str): El tipo MIME de la petición. 
            Debe ser 'application/x-parquet'.

    Returns:
        tuple: Una tupla (xgb.DMatrix, pd.DataFrame) que contiene las 
            características para el modelo y los IDs originales para el post-proceso.

    Raises:
        ValueError: Si el tipo de contenido no es 'application/x-parquet'.
    """
    if request_content_type == 'application/x-parquet':
        try:
            parquet_test = pd.read_parquet(io.BytesIO(request_body), engine='pyarrow')
            logger.info(f"Parquet cargado. Filas: {len(parquet_test)}. Columnas: {parquet_test.columns.tolist()}")

            feature_cols = [
                'date_block_num', 'shop_id', 'item_id', 'item_cnt_month_lag_1', 
                'item_cnt_month_lag_2', 'item_cnt_month_lag_3', 'item_cnt_month_lag_12', 
                'item_price_mean_lag_1', 'item_price_mean_lag_12', 'month'
            ]
            ids = parquet_test[['shop_id', 'item_id']].copy()
            
            features = xgb.DMatrix(parquet_test[feature_cols])
            return (features, ids)
        except Exception as e:
            logger.error(f"Error procesando Parquet: {str(e)}")
            raise e
    else:
        raise ValueError(f"Content type {request_content_type} no soportado. Use application/x-parquet")

def predict_fn(input_data, model):
    """
    Aplica el modelo sobre los datos de entrada y ejecuta una lógica de redondeo.
    Realiza la inferencia y aplica una regla de negocio específica: si la parte 
    decimal de la predicción es superior a 0.55, se redondea al alza (techo), 
    de lo contrario se redondea a la baja (suelo).

    Args:
        input_data (tuple): Tupla generada por `input_fn` (DMatrix, IDs).
        model (xgb.Booster): El modelo cargado por `model_fn`.

    Returns:
        pd.DataFrame: Un DataFrame con las columnas ['shop_id', 'item_id'] 
            y la nueva predicción redondeada 'item_cnt_month_pred'.
    """
    dmatrix, ids = input_data
    preds = model.predict(dmatrix)
    
    def custom_round(x):
        """
        Esta función decide si un número decimal debe subir al entero superior o 
        bajar al inferior. Se utiliza para ajustar las predicciones de ventas 
        (item_cnt_month) basándose en una política de negocio conservadora.

        Regla:
        - Si la parte decimal es > 0.55: Redondea hacia arriba (ceil).
        - Si la parte decimal es <= 0.55: Redondea hacia abajo (floor).

        Args:
        x (float): El valor numérico (predicción del modelo) a redondear.

        Returns:
        int: El valor redondeado al entero más cercano según el umbral.
        """
        decimal_part = x - np.floor(x)
        return np.ceil(x) if decimal_part > 0.55 else np.floor(x)
    
    v_round = np.vectorize(custom_round)
    ids['item_cnt_month_pred'] = v_round(preds).astype(int)
    return ids

def output_fn(prediction_df, content_type):
    """
    Guarda el resultado de la inferencia en parquet.

    Args:
        prediction_df (pd.DataFrame): El DataFrame resultante de `predict_fn`.
        content_type (str): El tipo de contenido solicitado para la respuesta.

    Returns:
        bytes: El DataFrame serializado en formato Parquet (binario).
    """
    buffer = io.BytesIO()
    prediction_df.to_parquet(buffer, index=False, engine='pyarrow')
    return buffer.getvalue()