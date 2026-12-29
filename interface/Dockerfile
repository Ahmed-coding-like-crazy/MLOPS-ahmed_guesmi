# Image de l'interface web qui interroge l'API
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY interface.py .

ENV API_URL=http://api:8000
EXPOSE 8501
CMD ["streamlit", "run", "interface.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
