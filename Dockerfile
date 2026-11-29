# FukuiMap web app — works on Hugging Face Spaces (Docker SDK), Render, Fly.io or any Docker host.
FROM python:3.12-slim

ARG XTB_VERSION=6.7.1
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl xz-utils libxrender1 libxext6 \
 && curl -fsSL "https://github.com/grimme-lab/xtb/releases/download/v${XTB_VERSION}/xtb-${XTB_VERSION}-linux-x86_64.tar.xz" \
    | tar -xJ -C /opt \
 && ln -s /opt/xtb-dist/bin/xtb /usr/local/bin/xtb \
 && apt-get purge -y curl xz-utils && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 app
WORKDIR /home/app/fukuimap
COPY --chown=app:app . .
RUN pip install --no-cache-dir ".[app,dft]"

USER app
ENV OMP_NUM_THREADS=1 OMP_STACKSIZE=1G PYTHONUNBUFFERED=1
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
