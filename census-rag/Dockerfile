# Lightweight Python base image for Streamlit serving.
FROM python:3.11-slim

# Application files live here.
WORKDIR /app

# Disable .pyc generation and enable unbuffered logs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install dependencies first to maximize Docker layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project source code.
COPY . .

# Streamlit default port.
EXPOSE 8501

# Start dashboard.
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]