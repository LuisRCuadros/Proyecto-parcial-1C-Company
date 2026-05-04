# 1C Sales Forecast: Minimum Viable Product (MVP)

| Atributo | Detalle |
|----------|---------|
| **Cliente** | 1C Company |
| **Equipo** | Diana Arroyo / Luis Cuadros |
| **URL App** | http://sales-fo-alb-bad3zb0cn06z-1900444597.us-east-1.elb.amazonaws.com/ |
| **Versión** | `v1.0` |

---

## 1. Descripción del Proyecto
Este producto de datos transforma un pipeline de MLOps en una herramienta de toma de decisiones para los equipos de planeación, finanzas y operaciones de **1C Company**. El objetivo es permitir que stakeholders no técnicos consulten pronósticos de ventas sin necesidad de interactuar con Jupyter Notebooks o la consola de SageMaker.

---
## 2. Estructura del Repositorio

```text
├── artifacts/
│	└── modelo_final.pkl				# Modelo XGBoost entrenado
│	infrastructure/         			# Infraestructura como Código (IaC)
│   └── ecs-fargate-app.yaml			        # CloudFormation: ECS, Fargate, ECR, Load Balancer
├── src/                    			        # Código fuente del Producto de Datos
│   ├── app/                			        # Aplicación de Streamlit
│   │   ├── app.py         				# Punto de entrada de la UI
│   │   └── config.toml     			        # Configuración de streamlit
│   ├── data/						# Dataset de entrenamiento y prueba
│	│	├── sales_train.csv       		# Punto de entrada de la UI
│	│	└── test.csv	               	        # Scripts de ETL y limpieza de datos
│   └── models/						# Modelo ML
│		├── inference
│		│	└── inference.py 		# Script para inferencia
│		├── preprocessing
│		│	├── build_and_push.sh  		# Script para construir y subir una imagen Docker a ECR.
│		│	├── Dockerfile			# Imagen Docker
│		│	├──	merge-dataframe.py 	# Prepara el dataset de pruebas en el formato necesario para hacer inferencia.
│		│ 	└── preprocessing.py 		# Prepara el dataset de entrenamiento para ser usado por XGBoost.
│		├── train
│		│	└── train.py   			# Script de entrenamiento		
│		└── orchestation.ipynb     		# Notebook de orquestación de los modelos de ML.
├── docs/                 				# Diagramas de arquitectura y ERD para el README
├── docker/                 			        # Archivos para la construcción de imágenes
│   └── Dockerfile          			        # Definición del contenedor para ECR
├── requirements.txt        			        # Dependencias de Python
├── reporte.pdf		              		        # Reporte detallado del POC solicitado
└── README.md               			        # Documento ejecutivo principal
```
---

## 3. Arquitectura de la Solución
La solución se diseñó siguiendo una arquitectura de microservicios en la nube, priorizando la persistencia de datos y la baja latencia de consulta solicitada por los stakeholders.

### Diagrama de Arquitectura
![Diagrama de Arquitectura](docs/AWS.png)
*(Referencia: Archivo `arquitectura.drawio` incluido en el repositorio)*.

### Componentes de AWS Utilizados
* **Amazon ECS (Fargate):** Orquestación del contenedor de la aplicación Streamlit, garantizando que el servicio esté disponible en una URL pública.
* **Amazon ECR:** Repositorio para la imagen de Docker del MVP.
* **Amazon RDS (PostgreSQL):** Base de datos relacional para almacenar catálogos, metadatos y el feedback del negocio.
* **Amazon S3:** Almacenamiento de archivos de datos, modelos serializados y artefactos de entrenamiento.
* **AWS Glue & Athena:** Gestión del catálogo de datos y consultas sobre el Data Lake.
* **AWS Secrets Manager:** Gestión segura de credenciales para la conexión de la app con RDS.
* **AWS CloudFormation:** Despliegue automatizado de la infraestructura persistente.
* **AWS CloudWatch:** Almacenamiento de logs del preprocesamiento, entrenamiento, inferencia y despliegue de la aplicación.
---

## 4. Modelo de Datos (ERD)
Para cumplir con los requisitos de ciberseguridad, los datos no se almacenan dentro de la aplicación de cómputo, sino en tablas persistentes dentro de RDS.

![Diagrama Entidad-Relación](docs/ERD.png)
*(Referencia: Archivo `erd.drawio` que detalla primary keys, foreign keys y tipos de datos)*.

---

## 5. Funcionalidades del Producto
Basado en la **Voz del Cliente**, la aplicación ofrece:
1.  **Pronóstico de Temporada:** Filtrado por categoría y tienda con respuesta en segundos.
2.  **Generación de Reportes:** Botón para exportar pronósticos mensuales que el Director de Finanzas puede utilizar.
3.  **Evaluación Científica:** Comparativa de predicciones vs. *Ground Truth* y métricas de error (KPIs) comparadas contra un baseline naive.
4.  **Captura de Feedback:** Interfaz para que los analistas registren observaciones en texto sobre productos con anomalías, almacenadas en RDS para su posterior análisis por el equipo de ML.
---

## 6. Estrategia de Inferencia
Para optimizar costos y latencia, el equipo decidió utilizar:
* **Pre-cómputo de pronósticos en S3/RDS**
* *Justificación:* Se tomó la decisión de hacer un Batch Transform y almacenar el pronóstico en un parquet de S3 porque la aplicación de negocio no requiere que las predicciones se hagan en tiempo real. Adicionalmente, para garantizar una experiencia de usuario de alta velocidad (baja latencia), reducir los costos operativos mensuales eliminando la necesidad de endpoints de inferencia persistentes, y asegurar la integridad de los datos solicitada por las áreas de auditoría y finanzas de 1C Company.
---

## 7. Consideraciones de Costo y Operación
* **Costo Estimado:** El costo operativo mensual se estima en 80 USD, basado principalmente en el tiempo de ejecución de Fargate y el almacenamiento en RDS.
* **Mantenimiento:** Se incluyen logs de CloudWatch para monitorear el estado del endpoint y los tiempos de respuesta del sistema.
---

## 8. Proof of Concept
El presente Proof of Concept (POC) surge como una respuesta estratégica a la necesidad de 1C Company de accionar el uso de datos dentro de su estructura operativa. Tras el desarrollo exitoso de un pipeline de MLOps prototipo, el reto actual consiste en realizar la transición de un "modelo funcional" a un Producto de Datos desplegado que sea verdaderamente útil para los departamentos de planeación, finanzas y operaciones.
* [Reporte del POC](docs/reporte.pdf)
---

## 9. Uso de Herramientas de IA
* **Herramienta:** [Chat GPT - GPT-5.3].
* **Uso:** Se utilizó como apoyo para depuración, revisión de código, estructuración de texto técnico y redacción de documentación. Su uso se enfocó principalmente en facilitar la clarificación de errores de despliegue, la configuración de infraestructura y algunos ajustes de la interfaz.
* **Originalidad:** El diseño de la arquitectura, la integración entre servicios, la configuración de despliegue, las pruebas de funcionamiento y el ajuste final de la aplicación fueron realizadas y validadas por el equipo. En ese sentido, la IA se utilizó como una herramienta de apoyo y consulta, pero no sustituyó el trabajo de diseño e implementación del trabajo entregado.

---
## 10. Aplicación de Streamlit
El link de la aplicación con URL pública se encuentra abajo. Al hacer click, es muy probable que el navegador intente hacer la conexión por HTTPS(443). Por lo anterior, a la liga del navegador hay que quitarle la "s" del HTTPS, para que la conexión se realice por HTTP(80).

* [Aplicación Streamlit 1C](http://sales-fo-alb-bad3zb0cn06z-1900444597.us-east-1.elb.amazonaws.com/)
---


## 111. Tour del Producto (Video)
El link del video con el recorrido de la aplicación en el enlace de abajo.

[![Video Tour del Producto](https://img.youtube.com/vi/AeAEXgtWO7s/0.jpg)](https://www.youtube.com/watch?v=AeAEXgtWO7s)
