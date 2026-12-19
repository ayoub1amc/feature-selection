FROM rocker/r-ver:4.4.1

# Python + librairies système nécessaires aux packages R
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip \
    libcurl4-openssl-dev libssl-dev libxml2-dev libfontconfig1-dev \
    libfreetype6-dev libharfbuzz-dev libfribidi-dev libpng-dev libtiff-dev libjpeg-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python (environnement isolé)
COPY requirements.txt .
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
ENV RETICULATE_PYTHON=/opt/venv/bin/python

# Packages R
RUN Rscript -e 'pk <- c("shiny","bslib","ggplot2","dplyr","tidyr","DT","jsonlite","reticulate"); install.packages(pk, Ncpus = 2); for (p in pk) library(p, character.only = TRUE)'

# Application
# libpython partagée : requise par reticulate
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev \
    && rm -rf /var/lib/apt/lists/*

COPY app.R optimizer_engine.py ./

EXPOSE 3838
CMD ["R", "-e", "shiny::runApp('/app', host = '0.0.0.0', port = 3838)"]
