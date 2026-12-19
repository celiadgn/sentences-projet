# -*- coding: utf-8 -*-
"""
BE 2 - Recherche d'information dans la littérature scientifique
MOD 7.2 (Introduction à la science des données)

Moteur de recherche : pour une requête (un article), on doit retrouver les 5 articles
qu'elle cite parmi ~30 candidats (5 positifs + ~25 négatifs tirés au hasard).

Le script suit les sections du sujet (BE_CS2.ipynb). Chaque bloc "# %%" peut être
exécuté séparément dans Spyder ou VS Code, comme une cellule de notebook.

Fichiers attendus, à côté de ce script :
    BE2_moteur_recherche.py
    dataset_BE2/
        corpus.jsonl
        queries.jsonl
        valid.tsv
        sample_submission.csv    (modèle de soumission Kaggle : RowId, query-id, corpus-id, score)
    embeddings/                  (facultatif : recalculés automatiquement s'ils manquent)
        emb_corpus.npy           embeddings all-MiniLM-L6-v2 des articles (titre + résumé)
        emb_queries.npy          embeddings all-MiniLM-L6-v2 des requêtes (titre)
        ids_embeddings.pkl       ordre des identifiants des deux tableaux
    Stop-words-en.txt            (facultatif : liste de mots-outils du cours, sinon celle de gensim)

Fichiers créés par le script : embeddings/ (si absents), models/ (modèle LDA),
results/ (figures et prédictions sur le jeu de test, un fichier csv par moteur)

Bibliothèques : numpy, pandas, matplotlib, scikit-learn, networkx, scipy,
                sentence-transformers, gensim

Code repris des supports du cours (J. Velcin) :
    - BE_CS2.ipynb (sujet)          : imports, print_feats
    - TD1_M2_HN (sac de mots)       : CountVectorizer, TfidfVectorizer, cosinus
    - Mistral (embeddings + RAG)    : similarité cosinus entre plongements, sauvegarde des vecteurs
    - topic_model_gensim.ipynb      : toute la partie LDA (section 6)
    - slides analyse-graphes        : degrés, densité, loi de puissance, PageRank, HITS
    - slides données textuelles     : précision, rappel, F-mesure, AUC

@author: dejea (et le groupe)
"""

# %% Setup and Import Libraries  (code fourni dans le sujet)

import json
import numpy as np
import networkx as nx
from collections import defaultdict, Counter
from typing import Dict, List, Tuple
import os
import pickle
from sklearn.feature_extraction.text import CountVectorizer

import warnings
warnings.filterwarnings('ignore')

# For embeddings and similarity computation
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

np.random.seed(42)

from scipy.sparse import find, csr_matrix
import matplotlib.pyplot as plt
import pandas as pd
from scipy.linalg import norm

# des options permettent de limiter (ou non) le nombre de lignes/colonnes affichées
# par exemple :
# pd.set_option('display.max_rows', None)
pd.set_option('display.width', 200)          # tableaux affichés sur une seule ligne dans le terminal
pd.set_option('display.max_columns', 10)

# cette fonction permet d'afficher une "jolie" représentation du vecteur v
# ARGS :
#   v : le vecteur à afficher (par ex. une ligne de la matrice X)
#   features : le vocabulaire
#   top_n : le nombre de mots maximum à afficher
def print_feats(v, features, top_n = 30):
    _, ids, values = find(v)
    feats = [(ids[i], values[i], features[ids[i]]) for i in range(len(list(ids)))]
    top_feats = sorted(feats, key=lambda x: x[1], reverse=True)[0:top_n]
    return pd.DataFrame({"word" : [t[2] for t in top_feats], "value": [t[1] for t in top_feats]})


# %% 1. Chargement et prise en main des données

def load_corpus(file_path: str) -> Dict[str, Dict]:
    """
    Load corpus data from JSONL file.
    Returns dictionary mapping document IDs to document data.
    """
    corpus = {}
    with open(file_path, encoding='utf-8') as f:
        for line in f:
            doc = json.loads(line)
            corpus[doc['_id']] = doc
    return corpus


def load_queries(file_path: str) -> Dict[str, Dict]:
    """
    Load query data from JSONL file.
    Returns dictionary mapping query IDs to query data.
    """
    queries = {}
    with open(file_path, encoding='utf-8') as f:
        for line in f:
            q = json.loads(line)
            queries[q['_id']] = q
    return queries


def load_qrels(file_path: str) -> Dict[str, Dict[str, int]]:
    """
    Load relevance judgments from TSV file.
    Returns dictionary mapping query IDs to candidate relevance scores.
    """
    qrels = defaultdict(dict)
    with open(file_path, encoding='utf-8') as f:
        next(f)  # saute l'en-tête "query-id corpus-id score"
        for line in f:
            q_id, doc_id, score = line.split()
            qrels[q_id][doc_id] = int(score)
    return qrels

# Load the dataset
DOSSIER = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DOSSIER, 'dataset_BE2')

# dossier où sont enregistrées les figures (créé s'il n'existe pas)
os.makedirs(os.path.join(DOSSIER, "results"), exist_ok=True)

corpus = load_corpus(os.path.join(DATA_DIR, 'corpus.jsonl'))
queries = load_queries(os.path.join(DATA_DIR, 'queries.jsonl'))
qrels_valid = load_qrels(os.path.join(DATA_DIR, 'valid.tsv'))


print(f"Loaded {len(corpus)} documents in corpus, {len(queries)} queries, relevance for {len(qrels_valid)} queries")


# %% 2. Exploration des données et premier encodage

# Partie 2 essai 1 Colombe
# ---------- Statistiques simples ----------
# Nombre total de paires requête / document
nb_paires = sum(len(cands) for cands in qrels_valid.values())
print(f"Nombre de paires requête / document : {nb_paires}")

# Proportion de documents pertinents par requête
prop_pos = [sum(cands.values()) / len(cands) for cands in qrels_valid.values()]
nb_cands = [len(cands) for cands in qrels_valid.values()]

print(f"Candidats par requête : {np.mean(nb_cands):.1f} en moyenne (min {min(nb_cands)}, max {max(nb_cands)})")
print(f"Proportion de pertinents : {np.mean(prop_pos):.3f} en moyenne (min {min(prop_pos):.3f}, max {max(prop_pos):.3f})")

q_id = next(iter(qrels_valid))
#print("Champs d'une requête :", queries[q_id].keys())                 # _id, text, metadata
#print("Champs d'un document :", corpus[next(iter(corpus))].keys())    # _id, title, text, metadata
print("\nRequête :", queries[q_id]['text'])

positifs = [d for d, s in qrels_valid[q_id].items() if s == 1]
negatifs = [d for d, s in qrels_valid[q_id].items() if s == 0]

print("Candidats POSITIFS :")
for d in positifs[:3]:
    print("  +", corpus[d]['title'])

print("Candidats NÉGATIFS :")
for d in negatifs[:3]:
    print("  -", corpus[d]['title'])

# Partie 2 premier encodage Colombe

doc_ids = list(corpus.keys())
titres = [corpus[d]['title'] for d in doc_ids]

#print("Nombre de titres :", len(titres))
#print("Premier titre :", titres[0])

# on crée le vectoriseur avec ses paramètres par défaut comme dit dans la consigne
Vectoriseur = CountVectorizer()
Vectoriseur.fit(titres)
vocab = Vectoriseur.get_feature_names_out()


# on obtient les mots présents dans les titres des articles
# on obtient que des nombres qui doivent être rangés les premiers si on affiche de 0 à 20,
# donc on regarde 1980 à 2000. On obtient bien les mots qui commencent par b et on voit que certains sont rares comme basmati.
print("Taille du vocabulaire :", len(vocab))
print("Quelques mots du vocabulaire :", vocab[1980:2000])


#on veut avoir les mots les plus répétés donc on construit la matrice qui compte les occurences
#25 657 lignes, une par document ;
#20 075 colonnes, une par mot du vocabulaire ;au format csr_matrix, c'est-à-dire une matrice creuse.
# on veut une matrice creuse car elle est très peu remplie (la plupart des valeurs sont nulles)
# donc on stocke uniquement les non nulles

X = Vectoriseur.transform(titres)

print("Dimensions de la matrice :", X.shape)


# taux de remplissage de la matrice creuse : on obtient 0,000465 soit 0,0465 % de cases non nulles
# (239 746 cases non nulles sur 25 657 x 20 075)
print("Taux de remplissage :", X.nnz / (X.shape[0] * X.shape[1]))

#on affiche le premier vecteur: en fait pas vraiment lisible
#print("Titre :", titres[0])
#print("Vecteur :", X[0])

# d'où l'affichage avec print_feats (un exemple suffit)
for i in range(1):
    print("Titre :", titres[i])
    print(print_feats(X[i], vocab))

# Distribution des mots les plus fréquents : somme des occurrences par colonne
counts = np.asarray(X.sum(axis=0)).ravel()

top_n = 20
nb = print_feats(counts, vocab, top_n=top_n)

plt.figure(figsize=(12, 6))
plt.barh(nb["word"][::-1], nb["value"][::-1], color="#2563eb")

plt.xlabel("Nombre d'occurrences")
plt.ylabel("Termes")
plt.title(f"Top {top_n} des mots les plus fréquents")
plt.grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "top_words.png"), dpi=300)
plt.close()

# Avec les paramètres par défaut, les mots les plus fréquents sont des mots-outils (of, for, and...) :
# c'est la loi de Zipf vue en cours. D'où la suppression des mots-outils dans la suite.


# %% 3. Comparaison de documents et premier moteur de recherche

# Cosinus entre deux titres (cf. TD1) : il ne dépend que des mots en commun
print("Cosinus titre 0 / titre 1 :", cosine_similarity(X[0], X[1])[0, 0])

# On refait le vectoriseur en retirant les mots-outils anglais (cf. TD1 : stop_words="english")
Vectoriseur = CountVectorizer(stop_words='english')
Vectoriseur.fit(titres)
vocab = Vectoriseur.get_feature_names_out()
X = Vectoriseur.transform(titres)

# Petit moteur de recherche par mots-clés :
#   1. construire le vecteur requête dans le même vocabulaire que le corpus (transform)
#   2. calculer le cosinus entre la requête et tous les documents
#   3. trier et afficher les 10 premiers
requete = ["I want to learn about machine learning and data science."]

requete_vect = Vectoriseur.transform(requete)
#print(print_feats(requete_vect[0], vocab))

# on calcule les 25 657 cosinus en un seul appel (plus rapide qu'une boucle sur les documents)
scores = cosine_similarity(requete_vect, X)[0]
ordre = np.argsort(-scores)

print("\nRequête :", requete[0])
for i in range(5):
    k = ordre[i]
    print(f"Document {k} : {titres[k]} (score : {scores[k]:.3f})")


# Test sur une vraie requête, d'abord avec les titres puis avec les résumés
q_test = '78495383450e02c5fe817e408726134b3084905d'
requete = queries[q_test]['text']
positifs = [d for d, s in qrels_valid[q_test].items() if s == 1]

text = [corpus[d]['text'] for d in doc_ids]
Vectoriseur_text = CountVectorizer(stop_words='english')
Vectoriseur_text.fit(text)
Y = Vectoriseur_text.transform(text)

for nom, vect, matrice in [("titres", Vectoriseur, X), ("résumés", Vectoriseur_text, Y)]:
    print(f"\nRequête : {requete}  (recherche dans les {nom})")
    scores = cosine_similarity(vect.transform([requete]), matrice)[0]
    ordre = np.argsort(-scores)
    for i in range(5):
        k = ordre[i]
        if doc_ids[k] in positifs:
            test = '[+]'
        else:
            test = '[-]'
        print(f" {test} Document {k} : {titres[k]} (score : {scores[k]:.3f})")

print("\nCandidats POSITIFS de cette requête :")
for d in positifs:
    print("  +", corpus[d]['title'])
# Sur tout le corpus, aucun positif n'apparaît dans le top 5 : chercher parmi 25 657 articles
# est beaucoup plus dur que de trier les ~30 candidats fournis (ce qui est la vraie tâche).


# %% 4. Utiliser un meilleur encodeur de documents (représentation dense)

MODELE = 'all-MiniLM-L6-v2'          # modèle rapide conseillé par l'énoncé

# ---------- Emplacement des embeddings ----------
# Les embeddings sont rangés dans le dossier embeddings/, à côté de ce script :
#     embeddings/emb_corpus.npy    -> tableau (25657, 384) : un vecteur par article du corpus
#     embeddings/emb_queries.npy   -> tableau (1000, 384)  : un vecteur par requête
#     embeddings/ids_embeddings.pkl -> ordre des identifiants (doc_ids, q_ids) des deux tableaux
# Si ces 3 fichiers sont présents, ils sont simplement rechargés (pas de recalcul).
# Sinon, ils sont calculés avec le modèle MODELE (quelques minutes) puis enregistrés ici.
DOSSIER_EMB = os.path.join(DOSSIER, "embeddings")
FICHIER_EMB_CORPUS  = os.path.join(DOSSIER_EMB, "emb_corpus.npy")
FICHIER_EMB_QUERIES = os.path.join(DOSSIER_EMB, "emb_queries.npy")
FICHIER_IDS         = os.path.join(DOSSIER_EMB, "ids_embeddings.pkl")

q_ids = list(queries.keys())

# ---------- Texte utilisé pour chaque article : titre + résumé ----------
def texte_document(d):
    titre = corpus[d]['title'] or ""
    resume = corpus[d]['text'] or ""
    return titre + ". " + resume

# Pour une requête : on n'a que son titre (aucune requête n'est dans le corpus)
def texte_requete(q):
    return queries[q]['text'] or ""

# ---------- Calcul (seulement si pas déjà fait), puis sauvegarde (comme dans le notebook Mistral) ----------
# On vérifie que les TROIS fichiers existent (embeddings du corpus, des requêtes, et ordre des identifiants)
deja_calcules = (os.path.exists(FICHIER_EMB_CORPUS)
                 and os.path.exists(FICHIER_EMB_QUERIES)
                 and os.path.exists(FICHIER_IDS))

if deja_calcules:
    print("Embeddings trouvés dans", DOSSIER_EMB, "→ chargement, pas de recalcul")
else:
    print("Embeddings introuvables dans", DOSSIER_EMB, "→ calcul (quelques minutes)")
    os.makedirs(DOSSIER_EMB, exist_ok=True)
    model = SentenceTransformer(MODELE)

    print("Encodage du corpus (peut prendre plusieurs minutes)...")
    emb_corpus = model.encode(
        [texte_document(d) for d in doc_ids],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True     # vecteurs de longueur 1 → cosinus = produit scalaire
    )

    print("Encodage des requêtes...")
    emb_queries = model.encode(
        [texte_requete(q) for q in q_ids],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    np.save(FICHIER_EMB_CORPUS, emb_corpus)
    np.save(FICHIER_EMB_QUERIES, emb_queries)
    with open(FICHIER_IDS, "wb") as f:
        pickle.dump({"doc_ids": doc_ids, "q_ids": q_ids}, f)

    print("Sauvegardé ! Forme des embeddings du corpus :", emb_corpus.shape)

# ---------- Chargement ----------
emb_corpus = np.load(FICHIER_EMB_CORPUS)
emb_queries = np.load(FICHIER_EMB_QUERIES)
with open(FICHIER_IDS, "rb") as f:
    ids = pickle.load(f)

# Vérification : l'ordre des articles doit être le même qu'à la sauvegarde
assert ids["doc_ids"] == doc_ids, "L'ordre des documents a changé !"

# Annuaires : identifiant → numéro de ligne
id2idx = {d: i for i, d in enumerate(ids["doc_ids"])}
q2idx  = {q: i for i, q in enumerate(ids["q_ids"])}

print("Embeddings corpus :", emb_corpus.shape, "/ requêtes :", emb_queries.shape)   # (25657, 384) / (1000, 384)


# %% 5.1 Nouveau moteur de recherche (dense)
# Même algorithme que le moteur classique mais dans l'espace des embeddings :
#   1. représenter la requête dans le même espace que les documents
#   2. calculer cos(q, d) pour chaque candidat d
#   3. trier les candidats par score décroissant
from sklearn.metrics import roc_auc_score, roc_curve

def scores_dense(q_id, candidats):
    """Score d'appariement S(q, c) = cosinus entre la requête et chaque candidat."""
    q_vec = emb_queries[q2idx[q_id]].reshape(1, -1)
    lignes = [id2idx[d] for d in candidats]
    D = emb_corpus[lignes]
    return cosine_similarity(q_vec, D)[0]

def moteur_dense(q_id):
    """Trie les candidats d'une requête, du plus pertinent au moins pertinent."""
    candidats = list(qrels_valid[q_id].keys())
    scores = scores_dense(q_id, candidats)
    ordre = np.argsort(-scores)
    resultats = []
    for k in ordre:
        resultats.append((candidats[k], scores[k]))
    return resultats


# %% 5.2 Exemples de résultats
def afficher_resultats(q_id, top=10, k=5):
    pertinence = qrels_valid[q_id]
    resultats = moteur_dense(q_id)
    nb_pos = sum(pertinence.values())

    vp_k = 0
    for d, s in resultats[:k]:
        vp_k = vp_k + pertinence[d]

    print("=" * 100)
    print(f"Requête : {queries[q_id]['text']}")
    print(f"{len(resultats)} candidats, {nb_pos} pertinents -> {vp_k}/{k} pertinents dans le top {k}")
    print("-" * 100)
    rang = 1
    for d, s in resultats[:top]:
        if pertinence[d] == 1:
            signe = "[+]"
        else:
            signe = "[-]"
        print(f"{rang:2d}. {signe} {s:.3f}  {corpus[d]['title'][:85]}")
        if rang == k:
            print("    " + "- " * 20 + f"(fin du top {k})")
        rang = rang + 1

exemples = list(qrels_valid.keys())[:2]
for q_id in exemples:
    afficher_resultats(q_id)


# %% 5.3 Évaluation sur toutes les requêtes
# Mesures du cours :
#   - précision P = VP / (VP + FP) -> parmi les k documents retournés, combien sont pertinents
#   - rappel    R = VP / (VP + FN) -> parmi les documents pertinents, combien sont retournés
#   - F-mesure  F = 2PR / (P + R)
#   - AUC : aire sous la courbe ROC (taux de vrais positifs en fonction du taux de faux positifs).
#     0.5 = hasard, 1 = classement parfait. Elle évalue tout le classement, sans choisir de seuil.
# P, R et F dépendent du nombre k de documents "retournés" : on prend k = 5 (on cherche 5 citations).
# Les mesures sont calculées pour chaque requête puis moyennées.

def evaluer(score_fn, nom, k=5):
    """
    score_fn(q_id, candidats) -> scores S(q, c) des candidats (plus grand = plus pertinent)
    Renvoie les mesures moyennes et la liste des AUC par requête.
    """
    rng = np.random.default_rng(42)
    liste_auc, liste_p, liste_r, liste_f = [], [], [], []

    for q_id, pertinence in qrels_valid.items():
        candidats = list(pertinence.keys())
        # Dans valid.tsv les positifs sont écrits en premier : on mélange les candidats pour
        # qu'en cas d'égalité de score, l'ordre du fichier n'avantage pas les positifs.
        melange = rng.permutation(len(candidats))
        candidats = [candidats[i] for i in melange]

        y = np.array([pertinence[d] for d in candidats])
        s = np.array(score_fn(q_id, candidats))

        liste_auc.append(roc_auc_score(y, s))

        top = np.argsort(-s, kind="stable")[:k]
        vp = y[top].sum()
        p = vp / k
        r = vp / y.sum()
        if vp > 0:
            f = 2 * p * r / (p + r)
        else:
            f = 0.0
        liste_p.append(p)
        liste_r.append(r)
        liste_f.append(f)

    mesures = pd.Series({"AUC": np.mean(liste_auc), f"P@{k}": np.mean(liste_p),
                         f"R@{k}": np.mean(liste_r), f"F@{k}": np.mean(liste_f)}, name=nom)
    return mesures, liste_auc


# ---------- Moteurs creux (TD1), évalués avec le même protocole ----------
from sklearn.feature_extraction.text import TfidfVectorizer

textes_docs = [texte_document(d) for d in doc_ids]          # titre + résumé

def fabrique_scores_creux(vectoriseur):
    vectoriseur.fit(textes_docs)
    X_docs = vectoriseur.transform(textes_docs)             # calculé une seule fois pour tout le corpus
    def score_fn(q_id, candidats):
        q_vec = vectoriseur.transform([texte_requete(q_id)])
        lignes = [id2idx[d] for d in candidats]
        return cosine_similarity(q_vec, X_docs[lignes])[0]
    return score_fn

moteurs = {
    "Creux TF": fabrique_scores_creux(CountVectorizer(stop_words="english")),
    "Creux TF-IDF": fabrique_scores_creux(TfidfVectorizer(stop_words="english")),
    f"Dense {MODELE}": scores_dense,
}

tableau = []
auc_par_requete = {}
for nom, fn in moteurs.items():
    mesures, liste_auc = evaluer(fn, nom)
    tableau.append(mesures)
    auc_par_requete[nom] = liste_auc

resultats_eval = pd.DataFrame(tableau)
print(resultats_eval.round(4))

# ---------- Visualisations (une figure par graphique) ----------
# (a) Courbe ROC pour une requête exemple
q_ex = exemples[0]
cands = list(qrels_valid[q_ex].keys())
y_ex = np.array([qrels_valid[q_ex][d] for d in cands])

styles = ["-", "--", "-"]       # TF-IDF en pointillés : sa courbe se superpose souvent à celle de TF
plt.figure(figsize=(6, 5))
i = 0
for nom, fn in moteurs.items():
    s_ex = fn(q_ex, cands)
    fpr, tpr, _ = roc_curve(y_ex, s_ex)
    plt.plot(fpr, tpr, linewidth=2, linestyle=styles[i], label=f"{nom} (AUC={roc_auc_score(y_ex, s_ex):.2f})")
    i = i + 1
plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="hasard")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs")
plt.title("Courbe ROC pour une requête exemple")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "roc_exemple.png"), dpi=300)
plt.close()

# (b) Distribution de l'AUC par requête (histogrammes en contour pour qu'ils restent lisibles)
plt.figure(figsize=(7, 5))
for nom in moteurs:
    plt.hist(auc_par_requete[nom], bins=20, range=(0, 1), histtype="step", linewidth=2, label=nom)
plt.xlabel("AUC par requête")
plt.ylabel("Nombre de requêtes")
plt.title("Distribution de l'AUC sur les requêtes de valid.tsv")
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "auc_distribution.png"), dpi=300)
plt.close()



# %% 6. Intermède : exploration avec des modèles thématiques (LDA)
# Code repris du notebook du cours topic_model_gensim.ipynb, appliqué aux résumés du corpus
# au lieu du texte de Dune.

from gensim import corpora
import gensim
from gensim.models.ldamodel import LdaModel
import logging
from gensim.utils import simple_preprocess

# ---------- Prétraitement des données ----------
doc_set = textes_docs                 # titre + résumé de chaque article

# fonction qui génère les listes de mots (token) à partir des textes
def sent_to_words(sentences):
    for sentence in sentences:
        yield(simple_preprocess(str(sentence), deacc=True))  # deacc=True removes punctuations

# on construit le corpus
data_words = list(sent_to_words(doc_set))

# nombre total de documents
ndocs = len(data_words)
#print(ndocs)

# Chargement d'une liste de mots-outils maison (fichier du cours) ;
# à défaut, on prend la liste de mots-outils anglais fournie par gensim
if os.path.exists(os.path.join(DOSSIER, "Stop-words-en.txt")):
    with open(os.path.join(DOSSIER, "Stop-words-en.txt")) as f:
        stopwords = [line.strip() for line in f.readlines()]
else:
    from gensim.parsing.preprocessing import STOPWORDS
    stopwords = list(STOPWORDS)
stopwords = set(stopwords)            # recherche plus rapide dans un ensemble que dans une liste

def remove_stopwords(texts):
    return [[word for word in simple_preprocess(str(doc)) if word not in stopwords] for doc in texts]

# on retire les mots-outils
data_words_nostops = remove_stopwords(data_words)
#print(data_words_nostops[:2])

# création du dictionnaire
dico = corpora.Dictionary(data_words_nostops)

# ce qui permet par ex. de filtrer le vocabulaire
dico.filter_extremes(no_below=10)

# matrice Term Document Frequency
# (appelée bow_corpus ici pour ne pas écraser la variable corpus qui contient nos articles)
bow_corpus = [dico.doc2bow(text) for text in data_words_nostops]

# taille du dictionnaire
print("Taille du dictionnaire :", len(dico))

# ---------- Apprentissage du modèle ----------
# On fixe arbitrairement le nombre de thématiques souhaitées.
ntopics = 20

# ce flag permet de générer ou non un nouveau modèle LDA
temp_file = os.path.join(DOSSIER, "models", "model_BE2_" + str(ntopics))
generate_lda = not os.path.exists(temp_file)

if generate_lda:
    print("generate new LDA model (quelques minutes)")
    # le cours active les messages détaillés de gensim (level=logging.INFO) : désactivé ici car très verbeux
    #logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)
    # le cours utilise passes=100 sur un seul livre ; sur 25 657 résumés on se limite à 5 passes
    ldamodel = LdaModel(bow_corpus, num_topics=ntopics, id2word = dico,
                        passes=5, random_state=100, per_word_topics=True)
    os.makedirs(os.path.join(DOSSIER, "models"), exist_ok=True)
    ldamodel.save(temp_file)
else:
    ldamodel = LdaModel.load(temp_file)

pwz = ldamodel.get_topics()
#print("On peut récupérer la matrice stockant p(w|z):", pwz.shape)    # (ntopics, taille du dictionnaire)

# show_topics permet d'afficher les mots directement
print("\nThèmes LDA (10 mots les plus probables) :")
for numero, mots in ldamodel.show_topics(num_topics=ntopics, num_words=10, formatted=False):
    print(f"Thème {numero:2d} :", ", ".join([m for m, p in mots]))

# On calcule la liste des thématiques principales pour les documents (fonction du cours).
def get_main_topic(ldamodel, corpus):
    list_t = []
    for i, row in enumerate(ldamodel[corpus]):
        row = sorted(row[0], key=lambda x: (x[1]), reverse=True)
        for j, (topic_num, _) in enumerate(row):
            if j == 0:  # => dominant topic
                list_t.append(topic_num)
            else:
                break
    return list_t

df_dominant_topic = get_main_topic(ldamodel, bow_corpus)

plt.figure(figsize=(8, 3.5))
plt.bar(range(ntopics), np.bincount(df_dominant_topic, minlength=ntopics))
plt.xticks(range(ntopics))
plt.xlabel("Thème principal")
plt.ylabel("Nombre d'articles")
plt.title("Nombre d'articles par thème principal (LDA)")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "dominant_topics.png"), dpi=300)
plt.close()

# Les thèmes aident-ils à reconnaître une citation ?
# On compare, sur valid.tsv, la part des paires (requête, candidat) qui ont le même thème principal.
theme_doc = dict(zip(doc_ids, df_dominant_topic))

requetes_valid = list(qrels_valid.keys())
bow_requetes = [dico.doc2bow(mots) for mots in remove_stopwords([texte_requete(q) for q in requetes_valid])]
theme_requete = dict(zip(requetes_valid, get_main_topic(ldamodel, bow_requetes)))

meme_theme_pos, meme_theme_neg = [], []
for q, cands in qrels_valid.items():
    for d, s in cands.items():
        meme = (theme_requete[q] == theme_doc[d])
        if s == 1:
            meme_theme_pos.append(meme)
        else:
            meme_theme_neg.append(meme)
print(f"Même thème principal : {np.mean(meme_theme_pos):.1%} des positifs, {np.mean(meme_theme_neg):.1%} des négatifs")


# %% 7. Construction du graphe de citations
# Graphe ORIENTÉ : un arc u -> v signifie « l'article u cite l'article v ».
# On combine les deux champs de métadonnées, pour le corpus ET pour les requêtes :
#   - metadata['references'] de u : articles cités par u   -> arcs u -> v
#   - metadata['cited_by']   de u : articles qui citent u  -> arcs w -> u
# Ces informations sont fournies par l'énoncé, y compris pour les requêtes du jeu de test.
G = nx.DiGraph()
for source in (corpus, queries):
    for u, article in source.items():
        meta = article.get("metadata", {})
        G.add_node(u)
        for v in meta.get("references", []):
            if v != u:
                G.add_edge(u, v)
        for w in meta.get("cited_by", []):
            if w != u:
                G.add_edge(w, u)

def titre(u):
    """Titre d'un noeud (beaucoup d'articles cités ne sont pas dans le corpus)."""
    if u in corpus:
        return corpus[u]["title"]
    if u in queries:
        return queries[u]["text"]
    return "(article hors corpus)"

#print("Graphe construit :", G.number_of_nodes(), "noeuds,", G.number_of_edges(), "arcs")


# %% 7.2 Indicateurs élémentaires (cours : ordre, taille, densité, degrés entrant / sortant)
n = G.number_of_nodes()
m = G.number_of_edges()

deg_in = []      # nombre de fois où l'article est cité
deg_out = []     # nombre de références de l'article
for u in G.nodes():
    deg_in.append(G.in_degree(u))
    deg_out.append(G.out_degree(u))
deg_in = np.array(deg_in)
deg_out = np.array(deg_out)

nb_dans_corpus = 0
for u in G.nodes():
    if u in corpus:
        nb_dans_corpus = nb_dans_corpus + 1

print(f"Nombre de noeuds : {n}  (dont {nb_dans_corpus} dans le corpus)")
print(f"Nombre d'arcs    : {m}")
print(f"Densité          : {nx.density(G):.2e}  (graphe très creux)")
print(f"Degré entrant    : moyenne {deg_in.mean():.2f}, variance {deg_in.var():.1f}, max {deg_in.max()}")
print(f"Degré sortant    : moyenne {deg_out.mean():.2f}, variance {deg_out.var():.1f}, max {deg_out.max()}")

# Distribution des degrés entrants en échelle log-log : une loi de puissance (cours) apparaît
# comme une droite : quelques articles très cités, beaucoup d'articles peu cités.
valeurs, effectifs = np.unique(deg_in[deg_in > 0], return_counts=True)
plt.figure(figsize=(6, 4))
plt.loglog(valeurs, effectifs, "o", markersize=3)
plt.xlabel("Degré entrant (nombre de citations)")
plt.ylabel("Nombre d'articles")
plt.title("Distribution des degrés entrants")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "deg_in_distribution.png"), dpi=300)
plt.close()


# %% 7.3 Centralité : quels articles sont les plus influents ?
# Mesures du cours :
#   - degré entrant : nombre brut de citations (mesure très locale) ;
#   - PageRank      : un article est important s'il est cité par des articles eux-mêmes importants
#                     (+ téléportation, paramètre alpha = 0.85) ;
#   - HITS          : score d'autorité (cité par de bons "hubs") et score de hub (cite de bonnes autorités).
# L'intermédiarité et la proximité demandent de calculer tous les plus courts chemins :
# impossible en temps raisonnable sur 2,8 millions de noeuds, on ne les calcule pas.
centralite_degre = nx.in_degree_centrality(G)
pagerank = nx.pagerank(G, alpha=0.85)
try:
    hubs, autorites = nx.hits(G, max_iter=200)
except nx.PowerIterationFailedConvergence:
    print("HITS n'a pas convergé : on ne l'affiche pas")
    autorites = None

def top_k(mesure, k=10):
    return sorted(mesure, key=mesure.get, reverse=True)[:k]

tableau_centralite = pd.DataFrame()
tableau_centralite["Top degré entrant"] = [titre(u)[:55] for u in top_k(centralite_degre)]
tableau_centralite["Top PageRank"] = [titre(u)[:55] for u in top_k(pagerank)]
if autorites is not None:
    tableau_centralite["Top autorité HITS"] = [titre(u)[:55] for u in top_k(autorites)]
print(tableau_centralite)

# Comparaison simple des classements : nombre d'articles communs aux top 100
top_degre = set(top_k(centralite_degre, 100))
top_pagerank = set(top_k(pagerank, 100))
print("Articles communs aux top 100 degré / PageRank :", len(top_degre & top_pagerank), "/ 100")
if autorites is not None:
    top_autorite = set(top_k(autorites, 100))
    print("Articles communs aux top 100 degré / HITS     :", len(top_degre & top_autorite), "/ 100")


# %% 8.1 Construire des meilleures représentations pour les noeuds
# Idée du sujet : décrire un article à la fois par son texte et par ceux de ses voisins
# (articles qu'il cite et articles qui le citent), via une moyenne pondérée par alpha :
#     v'(u) = (1 - alpha) * v(u) + alpha * moyenne des v(x) pour x voisin de u
# alpha = 0 : embedding textuel seul (section 5) ; alpha = 1 : uniquement les voisins.

def voisins_corpus(u):
    """Numéros de ligne (dans emb_corpus) des voisins de u qui ont un embedding."""
    if u not in G:
        return []
    voisins = set(G.successors(u)) | set(G.predecessors(u))
    lignes = []
    for x in voisins:
        if x in id2idx:
            lignes.append(id2idx[x])
    return lignes

# Moyenne des embeddings des voisins, calculée une fois pour chaque article du corpus
moy_voisins = np.zeros(emb_corpus.shape)
nb_avec_voisin = 0
for u in doc_ids:
    lignes = voisins_corpus(u)
    if len(lignes) > 0:
        moy_voisins[id2idx[u]] = emb_corpus[lignes].mean(axis=0)
        nb_avec_voisin = nb_avec_voisin + 1
#print("Articles du corpus ayant au moins un voisin :", nb_avec_voisin, "/", len(doc_ids))   # 19 225 / 25 657

def melanger(v, moyenne, alpha):
    """Moyenne pondérée entre le vecteur d'un article et celui de ses voisins, renormalisée."""
    if not np.any(moyenne):          # pas de voisin : on garde l'embedding textuel
        return v
    w = (1 - alpha) * v + alpha * moyenne
    return w / np.linalg.norm(w)

def vecteur_requete_lisse(q_id, alpha):
    """Même lissage pour une requête (titre + ses références et ses citants)."""
    v = emb_queries[q2idx[q_id]]
    lignes = voisins_corpus(q_id)
    if len(lignes) == 0:
        return v
    return melanger(v, emb_corpus[lignes].mean(axis=0), alpha)

def fabrique_score_voisins(alpha):
    def score_fn(q_id, candidats):
        vq = vecteur_requete_lisse(q_id, alpha)
        scores = []
        for c in candidats:
            vc = melanger(emb_corpus[id2idx[c]], moy_voisins[id2idx[c]], alpha)
            scores.append(np.dot(vq, vc))      # vecteurs de norme 1 : produit scalaire = cosinus
        return np.array(scores)
    return score_fn

# Signal structurel le plus direct : y a-t-il un arc entre la requête et le candidat ?
def score_lien_direct(q_id, candidats):
    scores = []
    for c in candidats:
        if G.has_edge(q_id, c) or G.has_edge(c, q_id):
            scores.append(1.0)
        else:
            scores.append(0.0)
    return np.array(scores)


# %% 8.2 Ces représentations améliorent-elles le moteur ?
# (a) Choix du poids alpha : AUC moyenne sur valid.tsv pour quelques valeurs
alphas = [0, 0.25, 0.5, 0.75, 1]
auc_alpha = []
for a in alphas:
    mesures, _ = evaluer(fabrique_score_voisins(a), f"alpha={a}")
    auc_alpha.append(mesures["AUC"])
ALPHA = alphas[int(np.argmax(auc_alpha))]
print("AUC selon alpha :")
for a, auc in zip(alphas, auc_alpha):
    print(f"   alpha = {a:<5} AUC = {auc:.4f}")
print("-> alpha retenu =", ALPHA)

# (b) Moteur final : les candidats directement reliés à la requête passent devant (score + 1),
#     les autres sont départagés par le cosinus des représentations enrichies par les voisins.
score_voisins = fabrique_score_voisins(ALPHA)

def score_final(q_id, candidats):
    return score_lien_direct(q_id, candidats) + score_voisins(q_id, candidats)

moteurs_structure = {
    "Structure : lien direct seul": score_lien_direct,
    f"Dense + voisins (alpha={ALPHA})": score_voisins,
    "Final : lien direct + dense + voisins": score_final,
}
for nom, fn in moteurs_structure.items():
    mesures, liste_auc = evaluer(fn, nom)
    tableau.append(mesures)
    auc_par_requete[nom] = liste_auc

# Tableau récapitulatif : moteurs de la section 5 + moteurs utilisant la structure
recap = pd.DataFrame(tableau)
print(recap.round(4))

# ---------- Graphiques pour le rapport (une figure par graphique) ----------
# (a) Effet du poids alpha
plt.figure(figsize=(6, 4))
plt.plot(alphas, auc_alpha, "o-")
plt.xlabel("alpha (poids des voisins)")
plt.ylabel("AUC moyenne")
plt.title("Effet de la moyenne sur les voisins")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "effet_alpha.png"), dpi=300)
plt.close()

# (b) Comparaison des moteurs sur les 4 mesures
ax = recap[["AUC", "P@5", "R@5", "F@5"]].plot.barh(figsize=(9, 5))
ax.set_xlim(0, 1)
ax.set_title("Comparaison des moteurs (valid.tsv)")
ax.invert_yaxis()
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)   # légende sous le graphique
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "comparaison_moteurs.png"), dpi=300)
plt.close()

# (c) Dispersion de l'AUC selon les requêtes
plt.figure(figsize=(9, 5))
plt.boxplot([auc_par_requete[nom] for nom in recap.index], vert=False)
plt.yticks(range(1, len(recap) + 1), list(recap.index))
plt.gca().invert_yaxis()
plt.xlabel("AUC par requête")
plt.title("Dispersion de l'AUC selon les requêtes (valid.tsv)")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "results", "dispersion_auc.png"), dpi=300)
plt.close()


# %% 11. Prédictions sur le jeu de test (Kaggle)
# sample_submission.csv : modèle de soumission fourni sur Kaggle (colonnes RowId, query-id, corpus-id, score),
# avec les 8 978 paires du jeu de test (300 requêtes absentes de valid.tsv, ~30 candidats chacune).
# Comme dans valid.tsv, la colonne score vaut 1 (pertinent) ou 0 (non pertinent) :
# pour chaque requête, les 5 candidats les mieux classés par le moteur valent 1, les autres 0.
# On écrit un fichier par moteur dans results/ ; le fichier soumis sur Kaggle est pred_final.csv.
FICHIER_MODELE = os.path.join(DATA_DIR, "sample_submission.csv")

modele_soumission = pd.read_csv(FICHIER_MODELE, dtype=str)
print(modele_soumission["query-id"].nunique(), "requêtes de test,", len(modele_soumission), "paires")

def predire_test(score_fn, k=5):
    """Renvoie le modèle de soumission avec la colonne score remplie par des 0 et des 1."""
    etiquettes = {}
    for q_id, groupe in modele_soumission.groupby("query-id", sort=False):
        candidats = list(groupe["corpus-id"])
        scores = np.array(score_fn(q_id, candidats))
        ordre = np.argsort(-scores, kind="stable")
        for rang in range(len(ordre)):
            c = candidats[ordre[rang]]
            if rang < k:
                etiquettes[(q_id, c)] = 1
            else:
                etiquettes[(q_id, c)] = 0

    predictions = modele_soumission.copy()
    scores_test = []
    for q_id, c in zip(modele_soumission["query-id"], modele_soumission["corpus-id"]):
        scores_test.append(etiquettes[(q_id, c)])
    predictions["score"] = scores_test         # même RowId et même ordre de lignes que sample_submission.csv
    return predictions

moteurs_test = [
    ("pred_creux_tf.csv", moteurs["Creux TF"]),
    ("pred_creux_tfidf.csv", moteurs["Creux TF-IDF"]),
    ("pred_dense.csv", scores_dense),
    ("pred_lien_direct.csv", score_lien_direct),
    ("pred_dense_voisins.csv", score_voisins),
    ("pred_final.csv", score_final),
]
for fichier, fn in moteurs_test:
    predictions = predire_test(fn)
    predictions.to_csv(os.path.join(DOSSIER, "results", fichier), index=False)
    print("Fichier écrit : results/" + fichier)
