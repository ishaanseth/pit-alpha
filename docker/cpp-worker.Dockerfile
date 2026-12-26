FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
      g++ \
      libgomp1 \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src
COPY cpp ./cpp
COPY gold ./gold

RUN pip install --no-cache-dir --upgrade pip pybind11 && \
    pip install --no-cache-dir ".[gcp]" && \
    PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))") && \
    PYB_INC=$(python3 -c "import pybind11; print(pybind11.get_include())") && \
    EXT_SFX=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))") && \
    SITE_DIR=$(python3 -c "import site; print(site.getsitepackages()[0])") && \
    g++ -O3 -std=c++20 -fopenmp -shared -fPIC \
      -I"$PY_INC" -I"$PYB_INC" \
      cpp/src/pit_alpha_core.cpp \
      -o "$SITE_DIR/pit_alpha_core$EXT_SFX" && \
    python3 -c "import numpy as np; from pit_alpha.backtest.engine import BacktestConfig, run_backtest; rng=np.random.default_rng(7); s=rng.uniform(-1,1,(60,20)); r=rng.normal(0,0.01,(60,20)); c=BacktestConfig(21,10.0,0.2,1); a=run_backtest(s,r,c,backend='numpy'); b=run_backtest(s,r,c,backend='cpp'); err=float(np.max(np.abs(a.net_returns-b.net_returns))); assert err<=1e-9, f'Parity err {err}'; print('C++20 build-time parity OK:', err)"

ENTRYPOINT ["pit"]
CMD ["--help"]
