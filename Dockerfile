FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY data data
COPY scripts scripts
# Downloads the pinned embedding model, shrinks it to int8 (about 120 MB) and checks the stored vectors against it.
RUN python scripts/build_index.py --check

COPY static static
COPY sim sim
# some hosts run the container as a non-root user
RUN mkdir -p var && chmod 777 var

EXPOSE 8080
CMD ["sh", "scripts/start.sh"]
