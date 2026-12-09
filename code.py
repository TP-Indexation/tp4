"""TP4 : Ranking BM25, comparaison avec TF-IDF / Booléen AND et évaluation."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
from scipy.stats import spearmanr

# ==============================================================================
# Fonctions réutilisées du TP3 (prétraitement, index inversé, TF-IDF, Booléen)
# ==============================================================================

STOPWORDS = {
    "the", "a", "an", "and", "or", "not", "is", "are", "was", "were",
    "in", "on", "at", "to", "for", "of", "by", "with", "as", "from",
    "that", "this", "it", "its", "be", "can", "their", "over", "into",
    "more", "than", "such", "how", "between", "according", "beyond", "given",
    "many", "like", "using", "used", "use", "uses",
}


def doc_sort_key(doc_id):
    """Clé de tri naturelle pour les identifiants de documents (D1, D2, ..., D30)."""
    return (int(doc_id[1:]) if doc_id[1:].isdigit() else 0, doc_id)


def charger_docs(chemin):
    """Charge un corpus TSV (DocID<TAB>texte) dans un dictionnaire {doc_id: texte}."""
    documents = {}
    with open(chemin, "r", encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                doc_id, texte = ligne.split("\t", maxsplit=1)
                documents[doc_id] = texte
    return documents


def charger_queries(chemin):
    """Charge queries.tsv (QueryID<TAB>texte) dans un dictionnaire {qid: texte}."""
    return charger_docs(chemin)


def charger_qrels(chemin):
    """Charge qrels.tsv (QueryID<TAB>DocID<TAB>Grade) dans {qid: {doc_id: int}}."""
    qrels = defaultdict(dict)
    with open(chemin, "r", encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                qid, doc_id, grade = ligne.split("\t")
                qrels[qid][doc_id] = int(grade)
    return dict(qrels)


def normalize_token(token):
    """Normalisation morphologique légère (pluriels réguliers)."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("xes", "ches", "shes", "sses")) and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def preprocess(text, use_stemming=False, remove_stopwords=True):
    """Pipeline : minuscules, tokenisation alphanumérique, stopwords et stemming optionnels."""
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if use_stemming:
        tokens = [normalize_token(t) for t in tokens]
    return tokens


def construire_index_enrichi(documents, use_stemming=False, remove_stopwords=True):
    """
    Construit l'index inversé enrichi :
    {terme: {"df": int, "postings": {doc_id: {"tf": int}}}}
    """
    index_inverse = defaultdict(lambda: {"df": 0, "postings": {}})
    for doc_id, texte in documents.items():
        term_counts = Counter(preprocess(texte, use_stemming=use_stemming, remove_stopwords=remove_stopwords))
        for terme, tf in term_counts.items():
            index_inverse[terme]["postings"][doc_id] = {"tf": tf}
            index_inverse[terme]["df"] += 1
    return dict(index_inverse)


def calculer_idf(terme, index_inverse, N):
    """IDF classique du TP3 : log10(N / df_t)."""
    entry = index_inverse.get(terme)
    if not entry or entry["df"] == 0:
        return 0.0
    return math.log10(N / entry["df"])


def poids_tfidf(terme, doc_id, index_inverse, N):
    """Poids TF-IDF (1 + log10(tf)) * IDF(t) pour un document."""
    entry = index_inverse.get(terme)
    if not entry:
        return 0.0
    tf = entry["postings"].get(doc_id, {}).get("tf", 0)
    if tf <= 0:
        return 0.0
    return (1.0 + math.log10(tf)) * calculer_idf(terme, index_inverse, N)


def document_vector(doc_id, vocabulary, index_inverse, N):
    """Vecteur TF-IDF d'un document dans l'espace du vocabulaire."""
    return [poids_tfidf(terme, doc_id, index_inverse, N) for terme in vocabulary]


def query_vector(query, vocabulary, index_inverse, N, use_stemming=False):
    """Vecteur TF-IDF d'une requête."""
    q_counts = Counter(preprocess(query, use_stemming=use_stemming))
    return [
        (1.0 + math.log10(q_counts[t])) * calculer_idf(t, index_inverse, N)
        if q_counts.get(t, 0) > 0 else 0.0
        for t in vocabulary
    ]


def cosine_similarity(v1, v2):
    """Similarité cosinus entre deux vecteurs."""
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def search(query, documents, index_inverse, vocabulary, N, k=5, doc_vectors=None):
    """Recherche vectorielle TF-IDF + cosinus ; retourne [(doc_id, score, texte), ...]."""
    q_vec = query_vector(query, vocabulary, index_inverse, N)
    if doc_vectors is None:
        doc_vectors = {d: document_vector(d, vocabulary, index_inverse, N) for d in documents}
    scored = []
    for doc_id, d_vec in doc_vectors.items():
        score = cosine_similarity(q_vec, d_vec)
        if score > 0.0:
            scored.append((doc_id, score, documents[doc_id]))
    scored.sort(key=lambda x: (-x[1], doc_sort_key(x[0])))
    return scored[:k]


def boolean_and_search(query, index_inverse):
    """Recherche booléenne AND par intersection des postings lists, triée par DocID."""
    terms = preprocess(query)
    if not terms:
        return []
    postings_sets = [
        set(index_inverse.get(t, {}).get("postings", {}).keys())
        for t in terms
    ]
    return sorted(set.intersection(*postings_sets), key=doc_sort_key)


# ==============================================================================
# Exercices 1, 2, 3 : Statistiques, IDF BM25 et Ranking BM25 term-at-a-time
# ==============================================================================

def construire_stats(documents, use_stemming=False, remove_stopwords=True):
    """
    Calcule doc_len (nombre de termes indexés après prétraitement) et avgdl.
    Structure : {doc_id: int}, float.
    """
    doc_len = {
        doc_id: len(preprocess(texte, use_stemming=use_stemming, remove_stopwords=remove_stopwords))
        for doc_id, texte in documents.items()
    }
    avgdl = sum(doc_len.values()) / len(doc_len) if doc_len else 0.0
    return doc_len, avgdl


def idf_bm25(terme, index_inverse, N):
    """IDF BM25 variante Lucene (toujours positive) : ln(1 + (N - df + 0.5) / (df + 0.5))."""
    entry = index_inverse.get(terme)
    if not entry:
        return 0.0
    df = entry["df"]
    return math.log(1.0 + (N - df + 0.5) / (df + 0.5))


def idf_rsj(terme, index_inverse, N):
    """IDF originale de Robertson-Spärck Jones : ln((N - df + 0.5) / (df + 0.5))."""
    entry = index_inverse.get(terme)
    if not entry:
        return 0.0
    df = entry["df"]
    return math.log((N - df + 0.5) / (df + 0.5))


def _bm25_accumulate(query_term_weights, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75):
    """
    Cœur du calcul BM25 (approche term-at-a-time) :
    ne parcourt que les postings lists des termes de la requête.
    Retourne (scores, contributions, visited_docs).
    """
    scores = {}
    contributions = defaultdict(dict)
    visited_docs = set()

    for t, weight in query_term_weights.items():
        if t not in index_inverse:
            continue
        idf = idf_bm25(t, index_inverse, N)
        for doc_id, info in index_inverse[t]["postings"].items():
            visited_docs.add(doc_id)
            tf = info["tf"]
            K = k1 * (1.0 - b + b * (doc_len[doc_id] / avgdl))
            tf_sat = (tf * (k1 + 1.0)) / (tf + K) if (tf + K) > 0 else 0.0
            contrib = weight * idf * tf_sat
            scores[doc_id] = scores.get(doc_id, 0.0) + contrib
            contributions[doc_id][t] = contributions[doc_id].get(t, 0.0) + contrib

    return scores, contributions, visited_docs


def bm25_search_detailed(query, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=5,
                         documents=None, remove_stopwords=True, extra_weights=None):
    """
    Recherche BM25 complète retournant les résultats Top-k, les contributions par terme
    et le nombre de documents visités.
    Choix : les termes uniques de la requête sont pris en compte une seule fois
    (dict.fromkeys), conformément à la somme sur t in Q.
    """
    q_terms = list(dict.fromkeys(preprocess(query, remove_stopwords=remove_stopwords)))
    term_weights = {t: 1.0 for t in q_terms}
    if extra_weights:
        for t, w in extra_weights.items():
            if t not in term_weights:
                term_weights[t] = w

    scores, contributions, visited_docs = _bm25_accumulate(
        term_weights, index_inverse, doc_len, avgdl, N, k1=k1, b=b
    )
    ranked = sorted(scores.items(), key=lambda x: (-x[1], doc_sort_key(x[0])))[:k]
    results = [
        (rank, doc_id, score, documents[doc_id] if documents else "")
        for rank, (doc_id, score) in enumerate(ranked, start=1)
    ]
    return results, contributions, len(visited_docs)


def bm25_search(query, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=5, documents=None):
    """Interface demandée à l'exercice 3 : retourne [(Rank, DocID, Score, Document), ...]."""
    results, _, _ = bm25_search_detailed(
        query, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=k, documents=documents
    )
    return results


# ==============================================================================
# Exercice 9 : Métriques d'évaluation (implémentation manuelle)
# ==============================================================================

def _relevant_set(qrels_q):
    """Ensemble des DocID pertinents (grade >= 1)."""
    return {doc_id for doc_id, grade in qrels_q.items() if grade >= 1}


def precision_at_k(ranking, qrels_q, k):
    """Précision au rang k : |{pertinents dans top-k}| / k."""
    if k <= 0:
        return 0.0
    rel = _relevant_set(qrels_q)
    hits = sum(1 for doc_id in ranking[:k] if doc_id in rel)
    return hits / k


def recall_at_k(ranking, qrels_q, k):
    """Rappel au rang k : |{pertinents dans top-k}| / |Rel|."""
    rel = _relevant_set(qrels_q)
    if not rel:
        return 0.0
    hits = sum(1 for doc_id in ranking[:k] if doc_id in rel)
    return hits / len(rel)


def average_precision(ranking, qrels_q):
    """Précision moyenne (AP) sur le classement fourni."""
    rel = _relevant_set(qrels_q)
    if not rel:
        return 0.0
    hits = 0
    total = 0.0
    for i, doc_id in enumerate(ranking, start=1):
        if doc_id in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def ndcg_at_k(ranking, qrels_q, k):
    """Gain cumulé normalisé nDCG@k = DCG@k / IDCG@k."""
    def dcg(grades):
        return sum(g / math.log2(i + 1) for i, g in enumerate(grades, start=1))

    dcg_k = dcg([qrels_q.get(doc_id, 0) for doc_id in ranking[:k]])
    ideal_grades = sorted(qrels_q.values(), reverse=True)[:k]
    idcg_k = dcg(ideal_grades)
    if idcg_k == 0.0:
        return 0.0
    return dcg_k / idcg_k


def evaluate_model(queries, qrels, rank_fn, k=5):
    """Évalue un modèle sur un ensemble de requêtes et retourne (P@k, R@k, MAP, nDCG@k, détails)."""
    per_query = {}
    for qid, q_text in queries.items():
        ranking = rank_fn(q_text)
        qq = qrels.get(qid, {})
        per_query[qid] = {
            "P@k": precision_at_k(ranking, qq, k),
            "R@k": recall_at_k(ranking, qq, k),
            "AP": average_precision(ranking, qq),
            "nDCG@k": ndcg_at_k(ranking, qq, k),
        }
    n_q = len(queries)
    return (
        sum(v["P@k"] for v in per_query.values()) / n_q,
        sum(v["R@k"] for v in per_query.values()) / n_q,
        sum(v["AP"] for v in per_query.values()) / n_q,
        sum(v["nDCG@k"] for v in per_query.values()) / n_q,
        per_query,
    )


# ==============================================================================
# Exécution des exercices 1 à 11
# ==============================================================================

def ex1_stats(documents):
    print("=== EXERCICE 1 : Statistiques de longueur ===")
    doc_len, avgdl = construire_stats(documents)
    N = len(documents)
    sorted_asc = sorted(doc_len.items(), key=lambda x: (x[1], doc_sort_key(x[0])))
    print("5 documents les plus courts :", sorted_asc[:5])
    print("5 documents les plus longs  :", sorted_asc[-5:][::-1])
    print(f"N = {N}, avgdl = {avgdl:.4f}\n")
    return doc_len, avgdl, N


def ex2_idf(index_inverse, N):
    print("=== EXERCICE 2 : Comparaison des IDF ===")
    sample_terms = ["information", "retrieval", "search", "bm25", "vector", "blockchain"]
    print(f"{'Terme':<15} {'DF':<4} {'IDF TF-IDF':<12} {'IDF BM25':<12} {'IDF RSJ':<12}")
    for t in sample_terms:
        df = index_inverse.get(t, {}).get("df", 0)
        print(
            f"{t:<15} {df:<4} "
            f"{calculer_idf(t, index_inverse, N):<12.4f} "
            f"{idf_bm25(t, index_inverse, N):<12.4f} "
            f"{idf_rsj(t, index_inverse, N):<12.4f}"
        )
    print()


def ex3_bm25_postings(documents, index_inverse, doc_len, avgdl, N, queries_tp3):
    print("=== EXERCICE 3 : Score BM25 & documents visités ===")
    vocabulary = sorted(index_inverse.keys())
    doc_vectors = {d: document_vector(d, vocabulary, index_inverse, N) for d in documents}
    print(f"{'Requête':<32} {'Visités BM25':<15} {'Visités Cosinus'}")
    for q in queries_tp3:
        _, _, visited_bm25 = bm25_search_detailed(q, index_inverse, doc_len, avgdl, N, k=5, documents=documents)
        print(f"{q:<32} {visited_bm25:<15} {N}")
    print()
    return vocabulary, doc_vectors


def ex4_course_test():
    print("=== EXERCICE 4 : Validation sur le mini-corpus du cours ===")
    mini_docs = {
        "D1": "information retrieval systems",
        "D2": "information retrieval models vector",
        "D3": "boolean retrieval model",
        "D4": "vector space model information",
    }
    mini_idx = construire_index_enrichi(mini_docs, use_stemming=False, remove_stopwords=False)
    mini_len, mini_avgdl = construire_stats(mini_docs, use_stemming=False, remove_stopwords=False)
    mini_N = len(mini_docs)
    q = "information retrieval model"

    results, contribs, _ = bm25_search_detailed(
        q, mini_idx, mini_len, mini_avgdl, mini_N, k1=1.2, b=0.75, k=4,
        documents=mini_docs, remove_stopwords=False
    )

    expected = {"D3": 1.1150, "D4": 0.9919, "D1": 0.7576, "D2": 0.6740}
    print(f"avgdl = {mini_avgdl:.4f}")
    for rank, doc_id, score, _ in results:
        print(f"  Rang {rank} : {doc_id} -> {score:.4f} (attendu {expected[doc_id]:.4f})")
        assert abs(score - expected[doc_id]) < 1e-3, f"Écart sur {doc_id}: {score}"

    K_D3 = 1.2 * (0.25 + 0.75 * mini_len["D3"] / mini_avgdl)
    print(f"Détail D3 : avgdl={mini_avgdl:.4f}, K_D3={K_D3:.4f}")
    for t in preprocess(q, remove_stopwords=False):
        print(f"  {t:<12} IDF={idf_bm25(t, mini_idx, mini_N):.4f} | contrib={contribs['D3'].get(t, 0.0):.4f}")

    # Comparaison avec rank_bm25 (BM25Okapi)
    tokenized_corpus = [preprocess(mini_docs[d], remove_stopwords=False) for d in ("D1", "D2", "D3", "D4")]
    bm25_lib = BM25Okapi(tokenized_corpus, k1=1.2, b=0.75)
    lib_scores = bm25_lib.get_scores(preprocess(q, remove_stopwords=False))
    print("Comparaison rank_bm25 (BM25Okapi) :", {f"D{i+1}": round(float(s), 4) for i, s in enumerate(lib_scores)})
    print("Test automatique Exercice 4 : SUCCÈS\n")


def ex5_tf_saturation(documents, index_inverse, doc_len, avgdl, N, out_dir):
    print("=== EXERCICE 5 : Saturation du TF (paramètre k1) ===")
    target_docs = ("D26", "D27", "D28")
    k1_values = [0, 0.5, 1.2, 2, 10]
    b = 0.75
    idf = idf_bm25("blockchain", index_inverse, N)

    for k1 in k1_values:
        print(f"k1 = {k1} (b = {b})")
        for d in target_docs:
            tf = index_inverse["blockchain"]["postings"][d]["tf"]
            K = k1 * (1.0 - b + b * (doc_len[d] / avgdl))
            tf_sat = (tf * (k1 + 1.0)) / (tf + K) if (tf + K) > 0 else 0.0
            score = idf * tf_sat
            print(f"  {d} (tf={tf:<2}, len={doc_len[d]}): TF_sat={tf_sat:.4f}, score={score:.4f}")

    # Tracé graphique (pour longueur = 12)
    tf_range = list(range(0, 31))
    L = doc_len["D26"]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    for idx, k1 in enumerate(k1_values):
        K = k1 * (1.0 - b + b * (L / avgdl))
        y = [0.0 if tf == 0 else (tf * (k1 + 1.0)) / (tf + K) for tf in tf_range]
        ax.plot(tf_range, y, label=f"BM25 k1={k1}", color=colors[idx])
        ax.axhline(k1 + 1, linestyle="--", alpha=0.5, color=colors[idx])

    y_tfidf = [0.0 if tf == 0 else 1.0 + math.log10(tf) for tf in tf_range]
    ax.plot(tf_range, y_tfidf, "k-.", linewidth=2, label="TP3 TF brut (1 + log10 tf)")
    ax.set_title("Saturation du TF : BM25 vs TF logarithmique (TP3)")
    ax.set_xlabel("tf")
    ax.set_ylabel("Composante TF")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ex5_tf_saturation.png", dpi=150)
    plt.close(fig)
    print("Graphique sauvegardé : ex5_tf_saturation.png\n")


def ex6_length_norm(index_inverse, doc_len, avgdl, N, out_dir):
    print("=== EXERCICE 6 : Normalisation de longueur (paramètre b) ===")
    b_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    k1 = 1.2
    idf = idf_bm25("blockchain", index_inverse, N)
    ratios = []

    print(f"{'b':<6} {'K_court':<9} {'TF_court':<9} {'Score_c':<9} {'K_long':<9} {'TF_long':<9} {'Score_l':<9} {'rho(b)'}")
    for b in b_values:
        stats = {}
        for d in ("D29", "D30"):
            tf = index_inverse["blockchain"]["postings"][d]["tf"]
            K = k1 * (1.0 - b + b * (doc_len[d] / avgdl))
            tf_sat = (tf * (k1 + 1.0)) / (tf + K)
            stats[d] = (K, tf_sat, idf * tf_sat)
        rho = stats["D29"][2] / stats["D30"][2]
        ratios.append(rho)
        print(
            f"{b:<6.2f} {stats['D29'][0]:<9.4f} {stats['D29'][1]:<9.4f} {stats['D29'][2]:<9.4f} "
            f"{stats['D30'][0]:<9.4f} {stats['D30'][1]:<9.4f} {stats['D30'][2]:<9.4f} {rho:.4f}"
        )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(b_values, ratios, marker="o", linewidth=2)
    ax.set_title("Ratio score(D_court) / score(D_long) en fonction de b")
    ax.set_xlabel("Paramètre b")
    ax.set_ylabel("rho(b) = score(D29) / score(D30)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ex6_length_norm.png", dpi=150)
    plt.close(fig)
    print("Graphique sauvegardé : ex6_length_norm.png\n")


def ex7_compare_tfidf_bm25(documents, index_inverse, vocabulary, doc_vectors, doc_len, avgdl, N, queries_tp3):
    print("=== EXERCICE 7 : BM25 vs TF-IDF + cosinus ===")
    all_docs_sorted = sorted(documents.keys(), key=doc_sort_key)

    def full_rank_map(scored_list):
        scores = {d: s for d, s in scored_list}
        ordered = sorted(all_docs_sorted, key=lambda d: (-scores.get(d, 0.0), doc_sort_key(d)))
        return {d: rank for rank, d in enumerate(ordered, start=1)}

    max_shift = (-1, None, None, None, None)
    for q in queries_tp3:
        tfidf_all = search(q, documents, index_inverse, vocabulary, N, k=N, doc_vectors=doc_vectors)
        bm25_all = bm25_search(q, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N, documents=documents)

        print(f"Query > {q}")
        print(f"{'Rank':<5}| {'TF-IDF cosinus':<20}| {'BM25 (k1=1.2, b=0.75)'}")
        print("-----+---------------------+----------------------")
        for r in range(1, 6):
            left = f"{tfidf_all[r-1][0]:<3} {tfidf_all[r-1][1]:.4f}" if r <= len(tfidf_all) else "-"
            right = f"{bm25_all[r-1][1]:<3} {bm25_all[r-1][2]:.4f}" if r <= len(bm25_all) else "-"
            print(f"{r:<5}| {left:<20}| {right}")

        top5_tfidf = {d for d, _, _ in tfidf_all[:5]}
        top5_bm25 = {d for _, d, _, _ in bm25_all[:5]}
        scores_tfidf = {d: s for d, s, _ in tfidf_all}
        scores_bm25 = {d: s for _, d, s, _ in bm25_all}
        ranks_tfidf = full_rank_map(scores_tfidf.items())
        ranks_bm25 = full_rank_map(scores_bm25.items())
        # Passage des scores bruts à spearmanr pour gérer correctement les ex-aequo (score 0)
        rho, _ = spearmanr(
            [scores_tfidf.get(d, 0.0) for d in all_docs_sorted],
            [scores_bm25.get(d, 0.0) for d in all_docs_sorted],
        )
        print(f"Documents communs Top-5 : {len(top5_tfidf & top5_bm25)} | Spearman rho = {rho:.4f}\n")

        for d in top5_tfidf | top5_bm25:
            diff = abs(ranks_tfidf[d] - ranks_bm25[d])
            if diff > max_shift[0]:
                max_shift = (diff, q, d, ranks_tfidf[d], ranks_bm25[d])

    diff, q, d, r_tf, r_bm = max_shift
    print(f"Plus grand changement de rang : {d} sur '{q}' (TF-IDF rang {r_tf} -> BM25 rang {r_bm}, len={doc_len[d]})\n")


def ex9_metrics_and_eval(documents, index_inverse, vocabulary, doc_vectors, doc_len, avgdl, N, queries, qrels):
    print("=== EXERCICE 9 : Test unitaire métriques & évaluation des 3 modèles ===")
    qrels_test = {"A": 2, "B": 2, "C": 1, "D": 1}
    ranking_test = ["A", "X", "C", "B", "Y"]
    p5 = precision_at_k(ranking_test, qrels_test, 5)
    r5 = recall_at_k(ranking_test, qrels_test, 5)
    ap = average_precision(ranking_test, qrels_test)
    ndcg5 = ndcg_at_k(ranking_test, qrels_test, 5)
    print(f"Test unitaire -> P@5={p5:.4f}, R@5={r5:.4f}, AP={ap:.4f}, nDCG@5={ndcg5:.4f}")
    assert abs(p5 - 0.6000) < 1e-4
    assert abs(r5 - 0.7500) < 1e-4
    assert abs(ap - 0.6042) < 1e-4
    assert abs(ndcg5 - 0.8017) < 1e-4
    print("Test unitaire Exercice 9 : SUCCÈS\n")

    models = {
        "Booléen AND": lambda q: boolean_and_search(q, index_inverse),
        "TF-IDF + cosinus": lambda q: [d for d, _, _ in search(q, documents, index_inverse, vocabulary, N, k=N, doc_vectors=doc_vectors)],
        "BM25 (1.2 ; 0.75)": lambda q: [d for _, d, _, _ in bm25_search(q, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N)],
    }

    print(f"{'Modèle':<20} {'P@5':<8} {'R@5':<8} {'MAP':<8} {'nDCG@5':<8}")
    print("-" * 55)
    per_model_details = {}
    for name, fn in models.items():
        p, r, m, n, details = evaluate_model(queries, qrels, fn, k=5)
        per_model_details[name] = details
        print(f"{name:<20} {p:<8.4f} {r:<8.4f} {m:<8.4f} {n:<8.4f}")

    print("\nDétail AP par requête (TF-IDF vs BM25) :")
    for qid, q_text in queries.items():
        ap_tf = per_model_details["TF-IDF + cosinus"][qid]["AP"]
        ap_bm = per_model_details["BM25 (1.2 ; 0.75)"][qid]["AP"]
        print(f"  {qid} ({q_text:<28}) : TF-IDF AP={ap_tf:.4f} | BM25 AP={ap_bm:.4f}")
    print()


def ex10_grid_search(index_inverse, doc_len, avgdl, N, queries, qrels, out_dir):
    print("=== EXERCICE 10 : Optimisation (k1, b) par recherche en grille ===")
    k1_grid = [0.5, 0.8, 1.2, 1.6, 2.0]
    b_grid = [0.0, 0.25, 0.5, 0.75, 1.0]

    def map_for_subset(q_sub, k1, b):
        _, _, m, _, _ = evaluate_model(
            q_sub, qrels,
            lambda q: [d for _, d, _, _ in bm25_search(q, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=N)],
            k=5,
        )
        return m

    matrix = [[map_for_subset(queries, k1, b) for b in b_grid] for k1 in k1_grid]

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(b_grid)), [str(b) for b in b_grid])
    ax.set_yticks(range(len(k1_grid)), [str(k1) for k1 in k1_grid])
    ax.set_xlabel("Paramètre b")
    ax.set_ylabel("Paramètre k1")
    ax.set_title("MAP sur les 8 requêtes selon (k1, b)")
    flat_vals = [v for row in matrix for v in row]
    mid = (min(flat_vals) + max(flat_vals)) / 2.0
    for i in range(len(k1_grid)):
        for j in range(len(b_grid)):
            val = matrix[i][j]
            txt_color = "white" if val > mid else "black"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=txt_color, fontsize=8)
    fig.colorbar(im, ax=ax, label="MAP")
    fig.tight_layout()
    fig.savefig(out_dir / "ex10_grid_search_heatmap.png", dpi=150)
    plt.close(fig)
    print("Graphique sauvegardé : ex10_grid_search_heatmap.png")

    q_ids = list(queries.keys())
    q_train = {qid: queries[qid] for qid in q_ids[:5]}
    q_test = {qid: queries[qid] for qid in q_ids[5:]}

    best_pair = max(
        ((k1, b) for k1 in k1_grid for b in b_grid),
        key=lambda kb: map_for_subset(q_train, kb[0], kb[1]),
    )
    print(f"Meilleur couple sur Q_app (Q1..Q5) : k1={best_pair[0]}, b={best_pair[1]}")
    print(f"{'Configuration':<24} {'MAP apprentissage':<20} {'MAP test'}")
    print("-" * 56)
    for label, (k1, b) in [("Défaut (1.2 ; 0.75)", (1.2, 0.75)), (f"Meilleur {best_pair}", best_pair)]:
        print(f"{label:<24} {map_for_subset(q_train, k1, b):<20.4f} {map_for_subset(q_test, k1, b):.4f}")
    print()


def ex11_prf(documents, index_inverse, doc_len, avgdl, N, queries, qrels):
    print("=== EXERCICE 11 (bonus) : Pseudo-relevance feedback ===")

    def prf_rank(q_text, alpha=0.5, m=3, e=5):
        top_m = bm25_search(q_text, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=m)
        F = [doc_id for _, doc_id, _, _ in top_m]
        q_terms = set(preprocess(q_text))
        term_scores = defaultdict(float)
        for doc_id in F:
            for t in set(preprocess(documents[doc_id])):
                if t not in q_terms:
                    term_scores[t] += poids_tfidf(t, doc_id, index_inverse, N)
        E = [t for t, _ in sorted(term_scores.items(), key=lambda x: (-x[1], x[0]))[:e]]
        results, _, _ = bm25_search_detailed(
            q_text, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N,
            extra_weights={t: alpha for t in E}
        )
        return [d for _, d, _, _ in results], E

    _, _, map_base, _, det_base = evaluate_model(
        queries, qrels,
        lambda q: [d for _, d, _, _ in bm25_search(q, index_inverse, doc_len, avgdl, N, k1=1.2, b=0.75, k=N)],
        k=5,
    )
    expanded_terms = {}
    _, _, map_prf, _, det_prf = evaluate_model(
        queries, qrels,
        lambda q: (res := prf_rank(q), expanded_terms.setdefault(q, res[1]))[0][0],
        k=5,
    )
    print(f"MAP sans expansion : {map_base:.4f} | MAP avec PRF : {map_prf:.4f}")
    for qid, q_text in queries.items():
        print(f"  {qid} ({q_text:<28}) | AP {det_base[qid]['AP']:.4f} -> {det_prf[qid]['AP']:.4f} | E = {expanded_terms[q_text]}")
    print()


# ==============================================================================
# Exercice 12 : Moteur interactif FIGL SEARCH ENGINE V3
# ==============================================================================

def interactive_engine(documents, index_inverse, vocabulary, doc_vectors, doc_len, avgdl, queries, qrels):
    """Moteur de recherche interactif avec choix du modèle, de k, de (k1, b) et :eval."""
    N = len(documents)
    model_id = 2  # 1: TF-IDF cosinus, 2: BM25, 3: Booléen AND
    k = 5
    k1, b = 1.2, 0.75

    print("=" * 40)
    print(" FIGL SEARCH ENGINE V3")
    print("=" * 40)
    print(f"Documents indexed : {N}")
    print(f"Vocabulary size   : {len(vocabulary)}")
    print(f"avgdl             : {avgdl:.4f}")
    print("Model : [1] TF-IDF cosinus [2] BM25 [3] Booléen AND")
    print("Commandes : :model 2 :k 5 :params 1.2 0.75 :eval :quit")
    print("-" * 40)

    while True:
        try:
            raw = input("Query > ").strip()
        except EOFError:
            break
        if not raw:
            continue
        if raw in {":quit", "quit", "exit"}:
            break

        if raw.startswith(":"):
            parts = raw.split()
            cmd = parts[0]
            if cmd == ":model" and len(parts) == 2 and parts[1] in {"1", "2", "3"}:
                model_id = int(parts[1])
                print(f"Modèle actif : {model_id}")
            elif cmd == ":k" and len(parts) == 2 and parts[1] in {"3", "5", "10"}:
                k = int(parts[1])
                print(f"Top-k fixé à {k}")
            elif cmd == ":params" and len(parts) == 3:
                k1, b = float(parts[1]), float(parts[2])
                print(f"Paramètres BM25 : k1={k1}, b={b}")
            elif cmd == ":eval":
                if model_id == 1:
                    fn = lambda q: [d for d, _, _ in search(q, documents, index_inverse, vocabulary, N, k=N, doc_vectors=doc_vectors)]
                elif model_id == 2:
                    fn = lambda q: [d for _, d, _, _ in bm25_search(q, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=N)]
                else:
                    fn = lambda q: boolean_and_search(q, index_inverse)
                p5, _, map_val, ndcg5, _ = evaluate_model(queries, qrels, fn, k=5)
                print(f"Eval (modèle {model_id}) -> P@5={p5:.4f} | MAP={map_val:.4f} | nDCG@5={ndcg5:.4f}")
            else:
                print("Commande invalide. Commandes : :model 1|2|3, :k 3|5|10, :params k1 b, :eval, :quit")
            continue

        if model_id == 1:
            res = search(raw, documents, index_inverse, vocabulary, N, k=k, doc_vectors=doc_vectors)
            if not res:
                print("Aucun document correspondant.")
            for rank, (doc_id, score, text) in enumerate(res, start=1):
                print(f"{rank}. {doc_id}  score = {score:.4f}")
                print(f"   {text}")
        elif model_id == 2:
            res, contribs, _ = bm25_search_detailed(
                raw, index_inverse, doc_len, avgdl, N, k1=k1, b=b, k=k, documents=documents
            )
            if not res:
                print("Aucun document correspondant.")
            q_terms = list(dict.fromkeys(preprocess(raw)))
            for rank, doc_id, score, text in res:
                terms_str = " | ".join(
                    f"{t}: {contribs[doc_id].get(t, 0.0):.2f}"
                    for t in q_terms if contribs[doc_id].get(t, 0.0) > 0
                )
                print(f"{rank}. {doc_id}  score = {score:.4f}")
                print(f"   {text}")
                print(f"   [{terms_str}]")
        else:
            docs_and = boolean_and_search(raw, index_inverse)[:k]
            if not docs_and:
                print("Aucun document correspondant.")
            for rank, doc_id in enumerate(docs_and, start=1):
                print(f"{rank}. {doc_id}")
                print(f"   {documents[doc_id]}")
        print("-" * 40)


def main():
    parser = argparse.ArgumentParser(description="TP4 : BM25 et évaluation")
    parser.add_argument("--no-interactive", action="store_true", help="Ne pas lancer le moteur interactif")
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    documents = charger_docs(base_dir / "documents.tsv")
    queries = charger_queries(base_dir / "queries.tsv")
    qrels = charger_qrels(base_dir / "qrels.tsv")
    queries_tp3 = [queries[f"Q{i}"] for i in range(1, 6)]

    index_inverse = construire_index_enrichi(documents)
    doc_len, avgdl, N = ex1_stats(documents)
    ex2_idf(index_inverse, N)
    vocabulary, doc_vectors = ex3_bm25_postings(documents, index_inverse, doc_len, avgdl, N, queries_tp3)
    ex4_course_test()
    ex5_tf_saturation(documents, index_inverse, doc_len, avgdl, N, base_dir)
    ex6_length_norm(index_inverse, doc_len, avgdl, N, base_dir)
    ex7_compare_tfidf_bm25(documents, index_inverse, vocabulary, doc_vectors, doc_len, avgdl, N, queries_tp3)
    ex9_metrics_and_eval(documents, index_inverse, vocabulary, doc_vectors, doc_len, avgdl, N, queries, qrels)
    ex10_grid_search(index_inverse, doc_len, avgdl, N, queries, qrels, base_dir)
    ex11_prf(documents, index_inverse, doc_len, avgdl, N, queries, qrels)

    if not args.no_interactive:
        interactive_engine(documents, index_inverse, vocabulary, doc_vectors, doc_len, avgdl, queries, qrels)


if __name__ == "__main__":
    main()
