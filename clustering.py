import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

class FuzzyClusterer:

    def __init__(self, embeddings):
        self.embeddings = embeddings

    def find_optimal_clusters(self):

        scores = []

        for k in range(5, 30, 5):

            gmm = GaussianMixture(n_components=k, covariance_type='full')
            labels = gmm.fit_predict(self.embeddings)

            score = silhouette_score(self.embeddings, labels)

            scores.append((k, score))

        best_k = max(scores, key=lambda x: x[1])[0]

        return best_k

    def train(self, k):

        self.gmm = GaussianMixture(n_components=k)

        self.gmm.fit(self.embeddings)

        self.cluster_probs = self.gmm.predict_proba(self.embeddings)

        return self.cluster_probs

    def get_dominant_cluster(self, vector):

        prob = self.gmm.predict_proba([vector])[0]

        return prob.argmax()