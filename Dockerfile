# Notebook environment only. The model is NOT in here: Ollama runs on the host.
FROM python:3.12-slim

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The container runs as your host user (see docker-compose.yml), which has no
# home directory inside the image, so point HOME at a writable place.
ENV HOME=/tmp
WORKDIR /work

# Listens on 127.0.0.1 only. Jupyter prints a login token in the logs.
CMD ["jupyter", "lab", "--ip=127.0.0.1", "--port=8888", "--no-browser"]
