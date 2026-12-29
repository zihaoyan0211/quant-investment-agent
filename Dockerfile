FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && groupadd -g 10001 quant && useradd -u 10001 -g quant -m quant && mkdir /state && chown quant:quant /state
COPY pyproject.toml README.md ./
COPY quant_ai ./quant_ai
COPY migrations ./migrations
COPY alembic.ini ./
COPY deploy ./deploy
RUN pip install --no-cache-dir '.[market,features,ml,backtest,portfolio,research,research-optuna,agent,dashboard,production,financial]'
USER quant
CMD ["uvicorn","quant_ai.production.api:create_app","--factory","--host","0.0.0.0","--port","8090","--workers","1"]
