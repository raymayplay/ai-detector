FROM python:3.12-slim

# ffmpeg/ffprobe are needed to read video metadata and extract frames.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=10000
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd --create-home appuser && mkdir -p uploads data && chown -R appuser /app
USER appuser

EXPOSE 10000
# One worker keeps memory low on free plans; threads handle parallel requests.
# Deep scans can take 30-90 s, hence the long timeout.
CMD gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 300 app:app
