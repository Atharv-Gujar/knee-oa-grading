@
FROM python:3.13-slim

WORKDIR /app

# Install cv2 dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

ENV OA_DEV=0
# Provide OA_API_KEY at runtime

CMD [uvicorn, app.api:app, --host, 0.0.0.0, --port, 8000]
@
