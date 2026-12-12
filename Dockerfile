FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    CHURN_OUTPUT_DIR=/output

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY churn_analysis.py .
COPY app.py .

EXPOSE 80

CMD ["sh", "-c", "gunicorn -k uvicorn_worker.UvicornWorker --workers 1 app:app --bind 0.0.0.0:${PORT:-80}"]
