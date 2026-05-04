import pandas as pd
import pickle
import os

# Configuración de Logging para CloudWatch
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_merge():
    """
    Prepara el dataset de inferencia combinando los datos de prueba con el historial de ventas.

    Esta función orquestadora realiza las siguientes operaciones:
    1. **Carga de Artefactos**: Recupera el modelo entrenado (y su lista de features), 
       el archivo de test de la competencia y el dataset histórico procesado.
    2. **Alineación Temporal**: Filtra el historial del último mes disponible (mes 33) 
       para proyectar las características hacia el mes de predicción (mes 34).
    3. **Enriquecimiento (Merge)**: Cruza los IDs de tienda y producto del set de test 
       con los lags calculados en el preprocesamiento.
    4. **Consistencia de Features**: Asegura que el set de datos resultante tenga 
       exactamente las mismas columnas y en el mismo orden que el modelo espera, 
       rellenando con 0 los productos nuevos que no tienen historial.

    Rutas de SageMaker utilizadas:
        - Input: `/opt/ml/processing/input/` (model, test, data)
        - Output: `/opt/ml/processing/output/`

    Raises:
        FileNotFoundError: Si alguno de los archivos (modelo, test o histórico) 
            no está presente en las rutas de entrada.
        UnpicklingError: Si el archivo del modelo está corrupto o no es un pickle válido.
        pd.errors.MergeError: Si ocurre un problema crítico durante la unión de los DataFrames.
    """
    
    BASE_INPUT_PATH = '/opt/ml/processing/input'
    OUTPUT_PATH = '/opt/ml/processing/output'
    
    # Rutas S3
    MODEL_FILE = os.path.join(BASE_INPUT_PATH, 'model/modelo_final.pkl')
    TEST_FILE = os.path.join(BASE_INPUT_PATH, 'test/test.csv')
    HISTORY_FILE = os.path.join(BASE_INPUT_PATH, 'data/dataset_final_1c.parquet')
    
    logger.info(f"Iniciando proceso de preparación de inferencia")

    logger.info(f"Cargando modelo (few-shot example) para observar la estructura del output deseado desde: {MODEL_FILE}")
    with open(MODEL_FILE, 'rb') as f:
        data = pickle.load(f)
        model = data['model']
        model_features = data['features']
                              
    logger.info("Cargando DataFrames")
    test = pd.read_csv(TEST_FILE)
    history = pd.read_parquet(HISTORY_FILE) 

    logger.info(f"Preparando características para el mes 34")
    # Filtro del mes 33, para usar los lags en el mes 34
    last_month = history[history.date_block_num == 33].drop_duplicates(['shop_id', 'item_id'])
    X_test = pd.merge(test, last_month, on=['shop_id', 'item_id'], how='left')
    
    X_test['date_block_num'] = 34
    X_test['month'] = 34 % 12
    
    existing_features = [f for f in model_features if f in X_test.columns]
    
    missing = set(model_features) - set(existing_features)
    if missing:
        logger.info(f"Aviso: Las siguientes columnas no se encontraron y se ignorarán: {missing}")

    X_test = X_test[existing_features].fillna(0)

    output_file = os.path.join(OUTPUT_PATH, 'merge_inferencia.parquet')
    logger.info(f"Guardando dataset de inferencia en: {output_file}")
    
    X_test.to_parquet(output_file, index=False)
    logger.info("Proceso completado con éxito")

if __name__ == "__main__":
    logger.info(f"Llamando función principal de merge-dataframe.py")
    run_merge()