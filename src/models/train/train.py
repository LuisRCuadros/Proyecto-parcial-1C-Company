import argparse
import os
import pandas as pd
import xgboost as xgb
import logging
import pickle

# Configuración de Logging para CloudWatch
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train():
    """
    Orquesta el proceso de entrenamiento del modelo XGBoost dentro de un contenedor de SageMaker.

    La función sigue el flujo estándar de un 'Training Job':
    1. **Parsing de Argumentos**: Lee las rutas de archivos de datos y los hiperparámetros 
       enviados desde el Estimador de SageMaker (vía CLI o variables de entorno).
    2. **Carga de Datos**: Escanea el canal de entrenamiento ('train') y concatena todos 
       los archivos Parquet encontrados para formar el set de entrenamiento.
    3. **Preparación de Features**: Separa la variable objetivo (`item_cnt_month`) de los 
       predictores y construye una `xgb.DMatrix` para optimizar el rendimiento.
    4. **Entrenamiento**: Ejecuta el algoritmo de Gradient Boosting con una configuración 
       de regresión (RMSE) y parámetros ajustados por búsqueda aleatoria (Random Search).
    5. **Serialización**: Guarda el objeto del modelo entrenado en la ruta especificada por 
       SageMaker para que sea subido automáticamente a S3 como un 'model.tar.gz'.

    Hiperparámetros configurados:
        - max_depth: Profundidad máxima del árbol (controla el overfitting).
        - learning_rate (eta): Paso de actualización de los pesos.
        - n_estimators: Número de iteraciones o rondas de boosting.
        - subsample/colsample_bytree: Fracción de datos/columnas para boosting estocástico.

    Rutas críticas:
        - --train: Directorio de entrada montado desde S3 (`SM_CHANNEL_TRAIN`).
        - --model-dir: Directorio de salida para el artefacto final (`SM_MODEL_DIR`).

    Raises:
        ValueError: Si el canal de entrenamiento está vacío o no contiene archivos Parquet.
        xgb.core.XGBoostError: Si ocurre un error durante la optimización del modelo.
    """
    parser = argparse.ArgumentParser()

    # Parámetros de SageMaker
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    
    # Hiperparámetros
    parser.add_argument('--max_depth', type=int, default=10)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--n_estimators', type=int, default=1000)
    parser.add_argument('--min_child_weight', type=int, default=100)
    parser.add_argument('--subsample', type=float, default=0.8)
    parser.add_argument('--colsample_bytree', type=float, default=0.7)

    args, _ = parser.parse_known_args()

    logger.info(f"Cargando datos desde: {args.train}")
    input_files = [os.path.join(args.train, f) for f in os.listdir(args.train) if f.endswith('.parquet')]
    sales_train = pd.concat([pd.read_parquet(f) for f in input_files])
    
    # Separación de target
    y = sales_train['item_cnt_month']
    X = sales_train.drop(['item_cnt_month'], axis=1)

    # Configuración de XGBoost
    params = {
        'max_depth': args.max_depth,
        'eta': args.learning_rate,
        'min_child_weight': args.min_child_weight,
        'subsample': args.subsample,
        'colsample_bytree': args.colsample_bytree,
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse'
    }

    logger.info("Iniciando entrenamiento con parámetros obtenidos con Random Search")
    dtrain = xgb.DMatrix(X, label=y)
    
    # Entrenamiento del modelo
    bst = xgb.train(params, dtrain, num_boost_round=args.n_estimators)

    # Almacena el modelo
    model_location = os.path.join(args.model_dir, 'xgboost-model.pkl')
    with open(model_location, 'wb') as f:
        pickle.dump(bst, f)
    logger.info(f"Modelo guardado exitosamente en: {model_location}")

if __name__ == '__main__':
    logger.info(f"Llamando función principal del train.py")
    train()