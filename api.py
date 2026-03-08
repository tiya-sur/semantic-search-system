from fastapi import FastAPI
from pydantic import BaseModel

from embeddings import EmbeddingManager
from clustering import FuzzyClusterer
from semantic_cache import SemanticCache
from search_engine import SearchEngine

app = FastAPI()

# Initialize components
embedder = EmbeddingManager()
docs = embedder.load_dataset()
embeddings = embedder.generate_embeddings()
index = embedder.build_faiss_index()

clusterer = FuzzyClusterer(embeddings)
k = clusterer.find_optimal_clusters()
clusterer.train(k)

search_engine = SearchEngine(index, docs)

cache = SemanticCache(threshold=0.85)


class QueryRequest(BaseModel):
    query: str


@app.get("/")
def home():
    return {"message": "API working"}


@app.post("/query")
def query(req: QueryRequest):

    query = req.query

    query_embedding = embedder.model.encode([query])[0]

    cache_result = cache.lookup(query_embedding)

    if cache_result:
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": cache_result["matched_query"],
            "similarity_score": cache_result["similarity_score"],
            "result": cache_result["result"],
            "dominant_cluster": cache_result["cluster"]
        }

    result = search_engine.search(query_embedding)

    cluster = clusterer.get_dominant_cluster(query_embedding)

    cache.add(query, query_embedding, result, cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": int(cluster)
    }


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared"}