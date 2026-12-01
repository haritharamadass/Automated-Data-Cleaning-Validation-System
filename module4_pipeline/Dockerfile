FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY module1_profiling/ ./module1_profiling/
COPY module2_cleaning/ ./module2_cleaning/
COPY module3_validation/ ./module3_validation/
COPY module4_pipeline/ ./module4_pipeline/

ENTRYPOINT ["python", "module4_pipeline/pipeline.py"]