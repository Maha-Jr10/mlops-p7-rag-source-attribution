# Demo image: FastAPI backend + the static attribution UI on port 8000.
FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install "sentence-transformers>=3.0" numpy scipy pandas pyyaml fastapi uvicorn
COPY pyproject.toml params.yaml ./
COPY src ./src
COPY data/corpus ./data/corpus
COPY data/questions ./data/questions
COPY reports/results/attributions.json ./reports/results/attributions.json
COPY app ./app
RUN pip install -e . \
 && python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
