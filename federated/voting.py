import numpy as np

class LinearScoreVoting:
    def score(self, client, peer_metrics):
        scores = {}
        for j, Pj in peer_metrics.items():
            trust = client.trust.get(j, 1.0)
            W = np.array([client.W[k] for k in Pj.keys()])
            P = np.array(list(Pj.values()))
            scores[j] = trust * (W @ P)
        return scores

    def rank(self, scores):
        return sorted(scores, key=scores.get, reverse=True)
