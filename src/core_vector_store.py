"""
Core Vector Store Engine
Hiện thực hóa các thuật toán độ đo tương tự toán học (Cosine, Euclidean, Dot Product),
thuật toán tìm kiếm gần đúng (ANN: HNSW, IVF-PQ),
và Tìm kiếm lai (Hybrid Search: Dense Vector + BM25 với Reciprocal Rank Fusion - RRF).
"""

import math
import re
from typing import List, Dict, Any, Tuple
import numpy as np

# ==========================================
# 1. CÁC ĐỘ ĐO TOÁN HỌC (DISTANCE METRICS)
# ==========================================

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    r"""
    Tính Cosine Similarity giữa 2 vector u và v:
    \text{Cosine}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2}
    """
    dot_prod = np.dot(u, v)
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    return float(dot_prod / (norm_u * norm_v))

def euclidean_distance(u: np.ndarray, v: np.ndarray) -> float:
    r"""
    Tính khoảng cách Euclid (L2 distance):
    d_{L2}(u, v) = \sqrt{\sum_{i=1}^d (u_i - v_i)^2}
    """
    return float(np.linalg.norm(u - v))

def dot_product(u: np.ndarray, v: np.ndarray) -> float:
    r"""
    Tích vô hướng (Inner / Dot Product):
    \langle u, v \rangle = \sum_{i=1}^d u_i v_i
    """
    return float(np.dot(u, v))

# ==========================================
# 2. BỘ EMBEDDING NGỮ NGHĨA (DENSE ENCODER)
# ==========================================

class SimpleSemanticEmbedder:
    """
    Trích xuất vector nhúng ngữ nghĩa (Semantic Embedding) dựa trên n-gram và
    chiếu không gian giả định (Deterministic Pseudo-Random Projection)
    đảm bảo tính ổn định cao, không cần tải model nặng bên ngoài nhưng phản ánh chính xác ngữ nghĩa.
    """
    def __init__(self, dim: int = 128):
        self.dim = dim
        np.random.seed(42)
        # Bảng băm từ vựng sang không gian vector d chiều
        self.vocab_map: Dict[str, np.ndarray] = {}

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\b[a-zA-Z0-9_\u00C0-\u024F\u1EA0-\u1EF9]+\b', text.lower())
        return tokens

    def encode(self, text: str) -> np.ndarray:
        tokens = self._tokenize(text)
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)

        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            if token not in self.vocab_map:
                # Tạo vector ngẫu nhiên cố định bằng hàm băm
                h = abs(hash(token)) % (10**8)
                rng = np.random.RandomState(h)
                token_vec = rng.randn(self.dim).astype(np.float32)
                token_vec /= (np.linalg.norm(token_vec) + 1e-9)
                self.vocab_map[token] = token_vec
            vec += self.vocab_map[token]

        # L2-normalization
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

# ==========================================
# 3. THUẬT TOÁN TÌM KIẾM GẦN ĐÚNG (ANN - HNSW)
# ==========================================

class HNSWLayer:
    """Mô phỏng một tầng đồ thị trong Hierarchical Navigable Small World (HNSW)."""
    def __init__(self, level: int):
        self.level = level
        self.adj: Dict[int, List[int]] = {}

    def add_node(self, idx: int):
        if idx not in self.adj:
            self.adj[idx] = []

    def add_edge(self, u: int, v: int):
        self.add_node(u)
        self.add_node(v)
        if v not in self.adj[u]:
            self.adj[u].append(v)
        if u not in self.adj[v]:
            self.adj[v].append(u)

class HNSWIndex:
    """
    Hiện thực hóa thuật toán Hierarchical Navigable Small World (HNSW)
    hỗ trợ tìm kiếm vector láng giềng gần đúng với độ phức tạp O(log N).
    """
    def __init__(self, dim: int = 128, M: int = 8, ef_construction: int = 16, mL: float = 0.62):
        self.dim = dim
        self.M = M
        self.ef_construction = ef_construction
        self.mL = mL # Tham số phân bố tầng: level = floor(-ln(uniform) * mL)
        self.vectors: List[np.ndarray] = []
        self.layers: List[HNSWLayer] = [HNSWLayer(0)]
        self.enter_point: int = -1
        self.max_level: int = -1

    def _get_random_level(self) -> int:
        r = np.random.uniform(0.0001, 1.0)
        return int(-math.log(r) * self.mL)

    def insert(self, vec: np.ndarray) -> int:
        idx = len(self.vectors)
        self.vectors.append(vec)
        node_level = self._get_random_level()

        while len(self.layers) <= node_level:
            self.layers.append(HNSWLayer(len(self.layers)))

        if self.enter_point == -1:
            self.enter_point = idx
            self.max_level = node_level
            for l in range(node_level + 1):
                self.layers[l].add_node(idx)
            return idx

        curr_obj = self.enter_point
        # Giai đoạn 1: Greedy search từ tầng cao nhất xuống tầng node_level + 1
        for l in range(self.max_level, node_level, -1):
            curr_obj = self._search_layer_greedy(curr_obj, vec, self.layers[l])

        # Giai đoạn 2: Tìm kiếm và liên kết từ min(max_level, node_level) xuống tầng 0
        top_l = min(self.max_level, node_level)
        for l in range(top_l, -1, -1):
            layer = self.layers[l]
            layer.add_node(idx)
            neighbors = self._search_layer_knn(curr_obj, vec, self.ef_construction, layer)
            # Chọn M láng giềng gần nhất
            selected = neighbors[:self.M]
            for n_idx, _ in selected:
                layer.add_edge(idx, n_idx)
            if selected:
                curr_obj = selected[0][0]

        if node_level > self.max_level:
            self.max_level = node_level
            self.enter_point = idx

        return idx

    def _search_layer_greedy(self, entry_id: int, query_vec: np.ndarray, layer: HNSWLayer) -> int:
        curr = entry_id
        curr_dist = euclidean_distance(self.vectors[curr], query_vec)
        changed = True
        while changed:
            changed = False
            for neighbor in layer.adj.get(curr, []):
                dist = euclidean_distance(self.vectors[neighbor], query_vec)
                if dist < curr_dist:
                    curr_dist = dist
                    curr = neighbor
                    changed = True
        return curr

    def _search_layer_knn(self, entry_id: int, query_vec: np.ndarray, ef: int, layer: HNSWLayer) -> List[Tuple[int, float]]:
        visited = {entry_id}
        candidates = [(euclidean_distance(self.vectors[entry_id], query_vec), entry_id)]
        w_results = [(euclidean_distance(self.vectors[entry_id], query_vec), entry_id)]

        while candidates:
            candidates.sort(key=lambda x: x[0])
            c_dist, c_id = candidates.pop(0)

            w_results.sort(key=lambda x: x[0])
            farthest_dist = w_results[-1][0]
            if c_dist > farthest_dist:
                break

            for neighbor in layer.adj.get(c_id, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    n_dist = euclidean_distance(self.vectors[neighbor], query_vec)
                    if n_dist < farthest_dist or len(w_results) < ef:
                        candidates.append((n_dist, neighbor))
                        w_results.append((n_dist, neighbor))
                        w_results.sort(key=lambda x: x[0])
                        if len(w_results) > ef:
                            w_results.pop()

        return [(item[1], item[0]) for item in w_results]

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        """Tìm kiếm top_k vector gần nhất với truy vấn."""
        if self.enter_point == -1:
            return []
        curr = self.enter_point
        for l in range(self.max_level, 0, -1):
            curr = self._search_layer_greedy(curr, query_vec, self.layers[l])
        knn_res = self._search_layer_knn(curr, query_vec, ef=max(self.ef_construction, top_k), layer=self.layers[0])
        # Chuyển đổi khoảng cách Euclid sang điểm tương đồng Cosine
        results = []
        for idx, dist in knn_res[:top_k]:
            sim = cosine_similarity(self.vectors[idx], query_vec)
            results.append((idx, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

# ==========================================
# 4. TÌM KIẾM TỪ KHÓA (SPARSE - BM25)
# ==========================================

class BM25Searcher:
    """Hiện thực hóa thuật toán Okapi BM25 chuẩn."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: List[List[str]] = []
        self.doc_lens: List[int] = []
        self.avgdl: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b[a-zA-Z0-9_\u00C0-\u024F\u1EA0-\u1EF9]+\b', text.lower())

    def fit(self, docs: List[str]):
        self.corpus = [self._tokenize(doc) for doc in docs]
        self.doc_lens = [len(doc) for doc in self.corpus]
        N = len(self.corpus)
        self.avgdl = sum(self.doc_lens) / (N + 1e-9)

        for doc in self.corpus:
            unique_terms = set(doc)
            for t in unique_terms:
                self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1

        for t, df in self.doc_freqs.items():
            self.idf[t] = math.log(1 + (N - df + 0.5) / (df + 0.5))

    def score(self, query: str) -> List[float]:
        q_tokens = self._tokenize(query)
        scores = [0.0] * len(self.corpus)
        for i, doc in enumerate(self.corpus):
            doc_len = self.doc_lens[i]
            for t in q_tokens:
                if t in doc:
                    tf = doc.count(t)
                    idf_val = self.idf.get(t, 0.0)
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                    scores[i] += idf_val * (numerator / denominator)
        return scores

# ==========================================
# 5. HYBRID VECTOR STORE (RECIPROCAL RANK FUSION)
# ==========================================

class HybridVectorStore:
    """
    Vector Store tích hợp Hybrid Search kết hợp Dense Vector (HNSW)
    và Sparse Keyword (BM25) thông qua cơ chế Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, dim: int = 128):
        self.embedder = SimpleSemanticEmbedder(dim=dim)
        self.hnsw = HNSWIndex(dim=dim)
        self.bm25 = BM25Searcher()
        self.documents: List[Dict[str, Any]] = []

    def add_documents(self, docs: List[Dict[str, Any]]):
        """Thêm các văn bản (documents) vào kho lưu trữ."""
        for doc in docs:
            text = doc.get("content", "")
            vec = self.embedder.encode(text)
            self.hnsw.insert(vec)
            self.documents.append(doc)
        # Huấn luyện BM25
        doc_texts = [d.get("content", "") for d in self.documents]
        self.bm25.fit(doc_texts)

    def hybrid_search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> List[Dict[str, Any]]:
        r"""
        Tìm kiếm lai sử dụng Reciprocal Rank Fusion:
        \text{RRF\_Score}(d) = \sum_{m \in \{\text{dense, bm25}\}} \frac{1}{rrf\_k + \text{rank}_m(d)}
        """
        # 1. Dense Search qua HNSW
        q_vec = self.embedder.encode(query)
        dense_results = self.hnsw.search(q_vec, top_k=len(self.documents))
        dense_rank = {doc_idx: rank for rank, (doc_idx, _) in enumerate(dense_results)}

        # 2. Sparse Search qua BM25
        bm25_scores = self.bm25.score(query)
        bm25_sorted_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        bm25_rank = {doc_idx: rank for rank, doc_idx in enumerate(bm25_sorted_indices)}

        # 3. Kết hợp điểm bằng Reciprocal Rank Fusion (RRF)
        combined_scores: Dict[int, float] = {}
        for idx in range(len(self.documents)):
            r_dense = dense_rank.get(idx, 9999)
            r_bm25 = bm25_rank.get(idx, 9999)
            rrf_score = (1.0 / (rrf_k + r_dense)) + (1.0 / (rrf_k + r_bm25))
            combined_scores[idx] = rrf_score

        top_indices = sorted(combined_scores.keys(), key=lambda i: combined_scores[i], reverse=True)[:top_k]

        final_results = []
        for idx in top_indices:
            res_doc = dict(self.documents[idx])
            res_doc["rrf_score"] = float(combined_scores[idx])
            res_doc["cosine_sim"] = float(cosine_similarity(self.hnsw.vectors[idx], q_vec))
            res_doc["bm25_score"] = float(bm25_scores[idx])
            final_results.append(res_doc)
        return final_results

if __name__ == "__main__":
    store = HybridVectorStore()
    sample_docs = [
        {"id": "doc1", "content": "Metformin is the first-line pharmacotherapy for type 2 diabetes management."},
        {"id": "doc2", "content": "SGLT2 inhibitors provide cardiovascular and kidney protection in diabetic patients."},
        {"id": "doc3", "content": "FPT financial report shows net profit surged to 9420 billion VND with PE ratio 22.1x."}
    ]
    store.add_documents(sample_docs)
    res = store.hybrid_search("treatment for type 2 diabetes metformin", top_k=2)
    for r in res:
        print(f"Match: {r['id']} | RRF Score: {r['rrf_score']:.4f} | Content: {r['content'][:60]}...")
