FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY artifacts/ ./artifacts/
COPY eda_output/ ./eda_output/

ENV PYTHONPATH=/app/src
EXPOSE 5050

CMD ["python3", "dashboard/app.py"]
