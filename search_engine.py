import numpy as np
import faiss

class SearchEngine:

    def __init__(self, index, documents):

        self.index = index
        self.documents = documents

    def search(self, query_embedding, k=3):

        query_embedding = query_embedding.reshape(1, -1)

        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, k)

        results = [self.documents[i] for i in indices[0]]

        return results[0]