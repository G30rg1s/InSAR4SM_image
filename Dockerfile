FROM continuumio/miniconda3:25.3.1-1

WORKDIR /app

COPY conda-compass-linux-64.lock /tmp/environment.lock

RUN conda create --yes \
    --name insar4sm_compass \
    --file /tmp/environment.lock \
    && conda clean --all --yes \
    && rm /tmp/environment.lock

COPY . /app/

ENV InSAR4SM_HOME=/app \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN mkdir -p /data

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "insar4sm_compass"]

CMD ["python", "--version"]
