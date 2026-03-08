# Semantic Search System

This project implements a semantic search system with a semantic caching layer.

## Technologies
- FastAPI
- Sentence Transformers
- FAISS
- Docker

## Run locally

pip install -r requirements.txt
uvicorn app.main:app --reload

## Docker

docker build -t semantic-search .
docker run -p 8000:8000 semantic-search

## API Docs

http://localhost:8000/docs
