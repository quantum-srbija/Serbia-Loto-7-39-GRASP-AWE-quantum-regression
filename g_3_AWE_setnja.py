# https://graphsinspace.net
# https://tigraphs.pmf.uns.ac.rs

# AWE
# (različiti načini šetnje + Word2Vec/Doc2Vec)

# GRASP + kvantna regresija, deterministički, strukturno
# Varijanta: AWE – Anonymous Walk Embeddings (šetnje po strukturi, Word2Vec na tipovima)

# Loto pipeline (embedding 39 čvorova → kvantna regresija → jedna kombinacija)
# pipeline (čvor → embedding → kvantna regresija)
# daje vektor po čvoru

"""
Graphs in Space: Graph Embeddings for Machine Learning on Complex Data
AWE (Anonymous Walk Embeddings): šetnje se pretvaraju u anonimne (0,1,0,2,...),
broji se učestalost tipova po čvoru; SVD ili histogram daje k-dim embedding.
"""


"""
AWE (Anonymous Walk Embeddings):

Graf iz ko-okarence matrice, težine na granama.

Šetnje: za svaki čvor AWE_NUM_WALKS=80 šetnji dužine 
AWE_WALK_LENGTH=5, težinsko nasumično (seed=39).

Anonimizacija: šetnja [7,12,7,33,…] → (0,1,0,2,…) 
(indeks prvog pojavljivanja) (39×broj_tipova). (1..39, 0..broj_tipova)

Histogram: 
po čvoru broj po tipu anonimne šetnje → matrica (39 × broj_tipova). (1..39, 0..broj_tipova)

SVD: ako ima više tipova od k, 
uzimaju se prve k komponenti; 
ako manje, dopunjuje se nulama. 
Zatim normalizacija u [0, π].
"""


import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd

from itertools import combinations
from collections import defaultdict

from qiskit_machine_learning.utils import algorithm_globals
from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit.quantum_info import Statevector, Pauli

import networkx as nx

CSV_PATH = "/Users/4c/Desktop/GHQ/data/loto7hh_4580_k21.csv"

df = pd.read_csv(CSV_PATH)
print()
print(df)
print()

SEED = 39
np.random.seed(SEED)
algorithm_globals.random_seed = SEED

EMBED_DIM = 3    # dimenzija embeddinga
MAX_EPOCHS = 20  # dovoljan broj iteracija
LR = 0.2         # learning rate (step size)
FD_EPS = 1e-3    # finite difference epsilon (za numeričku derivaciju)


AWE_WALK_LENGTH = 5  # dužina šetnje za AWE
AWE_NUM_WALKS = 80   # broj šetnji po čvoru za AWE


def load_draws(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path, encoding="utf-8")
    expected_cols = [f"Num{i}" for i in range(1, 8)]
    for c in expected_cols:
        if c not in df.columns:
            raise ValueError(f"Nedostaje kolona {c} u CSV fajlu.")
    draws = []
    for _, row in df.iterrows():
        nums = [int(row[f"Num{i}"]) for i in range(1, 8)]
        nums_sorted = sorted(nums)
        draws.append(nums_sorted)
    return draws


def compute_cooccurrence_matrix(draws):
    M = np.zeros((40, 40), dtype=np.int64)
    for draw in draws:
        for i_idx in range(len(draw)):
            for j_idx in range(i_idx + 1, len(draw)):
                a = draw[i_idx]
                b = draw[j_idx]
                M[a, b] += 1
                M[b, a] += 1
    return M


def _walk_to_anonymous(walk):
    first_occurrence = {}
    anon = []
    for node in walk:
        if node not in first_occurrence:
            first_occurrence[node] = len(first_occurrence)
        anon.append(first_occurrence[node])
    return tuple(anon)


def compute_awe_embeddings(M, k=EMBED_DIM):
    G = nx.Graph()
    for i in range(1, 40):
        G.add_node(i)
    for i in range(1, 40):
        for j in range(i + 1, 40):
            if M[i, j] > 0:
                G.add_edge(i, j, weight=float(M[i, j]))
    nodes = list(range(1, 40))
    all_types = set()
    node_counts = defaultdict(lambda: defaultdict(int))
    for _ in range(AWE_NUM_WALKS):
        for start in nodes:
            walk = [start]
            curr = start
            for _ in range(AWE_WALK_LENGTH - 1):
                neighbors = list(G.neighbors(curr))
                if not neighbors:
                    break
                wts = np.array([G[curr][nb].get("weight", 1.0) for nb in neighbors], dtype=float)
                wts /= wts.sum()
                idx = np.random.choice(len(neighbors), p=wts)
                curr = neighbors[int(idx)]
                walk.append(curr)
            atype = _walk_to_anonymous(walk)
            all_types.add(atype)
            node_counts[start][atype] += 1
    type_list = sorted(all_types)
    n_types = len(type_list)
    type_idx = {t: i for i, t in enumerate(type_list)}
    H = np.zeros((39, max(n_types, k)), dtype=float)
    for i in range(1, 40):
        for t, cnt in node_counts[i].items():
            H[i - 1, type_idx[t]] = cnt
    if n_types >= k:
        U, S, _ = np.linalg.svd(H[:, :n_types], full_matrices=False)
        n_comp = min(k, len(S))
        emb = U[:, :n_comp] * np.sqrt(np.maximum(S[:n_comp], 1e-12))
        if n_comp < k:
            emb = np.hstack([emb, np.tile(emb[:, -1:], (1, k - n_comp))])
    else:
        emb = np.hstack([H[:, :n_types], np.zeros((39, k - n_types))])
        emb = emb[:, :k]
    for d in range(k):
        col = emb[:, d]
        min_v, max_v = col.min(), col.max()
        if max_v - min_v > 0:
            emb[:, d] = (col - min_v) / (max_v - min_v) * np.pi
        else:
            emb[:, d] = 0.0
    return emb


def structural_target_from_graph(M):
    degrees = M.sum(axis=1)
    deg_sub = degrees[1:40].astype(float)
    min_v = deg_sub.min()
    max_v = deg_sub.max()
    if max_v - min_v > 0:
        deg_sub = (deg_sub - min_v) / (max_v - min_v)
    else:
        deg_sub = np.zeros_like(deg_sub)
    return deg_sub


class QuantumRegressor:
    def __init__(self, num_features: int):
        self.num_features = num_features
        self.feature_map = ZZFeatureMap(feature_dimension=num_features, reps=1)
        self.ansatz = TwoLocal(
            num_qubits=num_features,
            rotation_blocks="ry",
            entanglement_blocks="cz",
            reps=1,
            insert_barriers=False,
        )
        self.observable = Pauli("Z" * num_features)
        self.num_params = len(self.ansatz.parameters)
        self.theta = np.zeros(self.num_params, dtype=float)
        self.base_circuit = self.feature_map.compose(self.ansatz)

    def _predict_single(self, x_vec, theta_vec):
        param_bind = {}
        for p, val in zip(self.feature_map.parameters, x_vec):
            param_bind[p] = float(val)
        for p, val in zip(self.ansatz.parameters, theta_vec):
            param_bind[p] = float(val)
        bound = self.base_circuit.assign_parameters(param_bind, inplace=False)
        sv = Statevector.from_instruction(bound)
        exp = np.real(sv.expectation_value(self.observable))
        n = self.num_features
        norm_exp = (exp + n) / (2.0 * n)
        return float(norm_exp)

    def predict(self, X):
        preds = [self._predict_single(x, self.theta) for x in X]
        return np.array(preds, dtype=float)

    def _loss(self, theta_vec, X, y):
        preds = [self._predict_single(x, theta_vec) for x in X]
        preds = np.array(preds, dtype=float)
        diff = preds - y
        return float(np.mean(diff * diff))

    def fit(self, X, y, epochs=MAX_EPOCHS, lr=LR, fd_eps=FD_EPS):
        theta = self.theta.copy()
        for _ in range(epochs):
            grad = np.zeros_like(theta)
            for j in range(len(theta)):
                orig = theta[j]
                theta[j] = orig + fd_eps
                loss_plus = self._loss(theta, X, y)
                theta[j] = orig - fd_eps
                loss_minus = self._loss(theta, X, y)
                theta[j] = orig
                grad[j] = (loss_plus - loss_minus) / (2.0 * fd_eps)
            theta = theta - lr * grad
        self.theta = theta


def greedy_best_combo(pred_scores, M):
    order = sorted(range(1, 40), key=lambda i: pred_scores[i], reverse=True)
    chosen = [order[0]]
    while len(chosen) < 7:
        best_candidate = None
        best_value = None
        for cand in order:
            if cand in chosen:
                continue
            value = pred_scores[cand]
            for c in chosen:
                value += M[cand, c]
            if best_value is None or value > best_value:
                best_value = value
                best_candidate = cand
        chosen.append(best_candidate)
    chosen.sort()
    return tuple(chosen)


def main():
    draws = load_draws()
    M = compute_cooccurrence_matrix(draws)
    emb = compute_awe_embeddings(M, k=EMBED_DIM)

    x_train = emb
    y_train = structural_target_from_graph(M)

    qreg = QuantumRegressor(num_features=EMBED_DIM)
    qreg.fit(x_train, y_train)

    y_pred = qreg.predict(x_train)
    pred_scores = {i: float(y_pred[i - 1]) for i in range(1, 40)}
    best_combo = greedy_best_combo(pred_scores, M)

    print()
    print("Predikcija (AWE + kvantna regresija, deterministički, strukturno):")
    print(best_combo)
    print()
    print("Score:", pred_scores[best_combo[0]])
    print()
    """
    Predikcija (AWE + kvantna regresija, deterministički, strukturno):
    (8, 11, x, y, z, 34, 37)

    Score: 0.49931883228504254
    """


if __name__ == "__main__":
    main()

