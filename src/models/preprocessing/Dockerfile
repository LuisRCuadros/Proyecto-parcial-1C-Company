FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=TRUE

RUN pip install --no-cache-dir \
    more-itertools==11.0.2 \
    pandas==2.3.3 \
    numpy==2.3.2 \
    pyarrow==22.0.0 \
    boto3==1.42.97 \
    s3fs==0.4.2 \
    fastparquet==2026.3.0 \
    scikit-learn==1.7.2 \
    xgboost==3.1.3  
    
WORKDIR /opt/ml/processing/input/code

ENTRYPOINT ["python3"]