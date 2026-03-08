import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import faiss

class EmbeddingManager:

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def load_dataset(self):

        # remove noisy components
        dataset = fetch_20newsgroups(
            subset='all',
            remove=('headers', 'footers', 'quotes')
        )

        self.documents = dataset.data
        self.labels = dataset.target

        return self.documents

    def generate_embeddings(self):

        self.embeddings = self.model.encode(
            self.documents,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return self.embeddings

    def build_faiss_index(self):

        dim = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(self.embeddings)

        self.index.add(self.embeddings)

        return self.index