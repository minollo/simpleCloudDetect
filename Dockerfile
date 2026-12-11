FROM python:3.11-slim
WORKDIR /app
COPY native384/requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt && useradd -m -u 1000 appuser && mkdir /config && chown appuser /config
COPY detect.py main.py start_services.sh ./
COPY alpaca/ alpaca/
COPY templates/ templates/
COPY native384/preprocess.py native384/classes.txt native384/sky.onnx native384/
RUN chmod +x start_services.sh
USER appuser
ENV CONFIG_FILE=/config/alpaca_config.json
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:%s/api/v1/safetymonitor/%s/connected' % (os.getenv('ALPACA_PORT','11111'),os.getenv('ALPACA_DEVICE_NUMBER','0')),timeout=8)"
CMD ["./start_services.sh"]
