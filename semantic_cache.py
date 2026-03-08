import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SemanticCache:

    def __init__(self, threshold=0.85):

        self.threshold = threshold

        self.cache = []

        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, query_embedding):

        if len(self.cache) == 0:
            self.miss_count += 1
            return None

        embeddings = np.array([c["embedding"] for c in self.cache])

        sims = cosine_similarity([query_embedding], embeddings)[0]

        best_idx = sims.argmax()
        best_score = sims[best_idx]

        if best_score > self.threshold:

            self.hit_count += 1
            return {
                "matched_query": self.cache[best_idx]["query"],
                "result": self.cache[best_idx]["result"],
                "similarity_score": float(best_score),
                "cluster": self.cache[best_idx]["cluster"]
            }

        self.miss_count += 1
        return None

    def add(self, query, embedding, result, cluster):

        self.cache.append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })

    def stats(self):

        total = self.hit_count + self.miss_count

        return {
            "total_entries": len(self.cache),
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": self.hit_count / total if total else 0
        }

    def clear(self):

        self.cache = []
        self.hit_count = 0
        self.miss_count = 0