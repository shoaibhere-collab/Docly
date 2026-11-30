# Docly — Document AI RAG Chatbot
#
# The pinned dependencies require Python 3.15 wheels, so the deployable unit is
# this image rather than a "pip install -r requirements.txt" buildpack.
#
#   docker build -t docly .
#   docker run --rm -p 8501:8501 -e GEMINI_API_KEY="your-key" docly
#   # open http://127.0.0.1:8501

FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # The embedding model is cached here so a restart does not re-download 90 MB.
    HF_HOME=/home/app/.cache/huggingface \
    PORT=8501

WORKDIR /app

# Two commands, both with --no-deps, exactly as the README explains: langchain-core
# -> langsmith -> zstandard has no Python 3.15 wheel, and resolution fails without it.
COPY requirements.txt ./
RUN pip install --only-binary=:all: --no-deps langchain-core==1.8.4 \
 && pip install --only-binary=:all: --no-deps -r requirements.txt

COPY . .

# Run as an unprivileged user that owns the app folder: uploads are written into
# documents/ at runtime, so the folder must be writable.
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /home/app/.cache/huggingface \
 && chown -R app:app /app /home/app/.cache
USER app

EXPOSE 8501

# Render/Railway/Fly inject PORT; locally it defaults to 8501.
CMD ["sh", "-c", "streamlit run src/ui.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
