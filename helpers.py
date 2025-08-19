# Function to calculate coherence
import gensim.corpora as corpora
from gensim.models.coherencemodel import CoherenceModel
from sklearn.metrics.pairwise import cosine_similarity
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
import numpy as np
import os
import re
import pandas as pd
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
from collections import Counter
from matplotlib import pyplot as plt


 # Calculate Coherence
def calc_coherence(topic_model, embedding_model, texts, topn=10):
   # Tokenize with the same analyzer BERTopic used to build c-TF-IDF
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    vectorizer = topic_model.vectorizer_model
    analyzer = vectorizer.build_analyzer()
    tokens = [analyzer(doc) for doc in texts]

    # Gensim corpus
    dictionary = corpora.Dictionary(tokens)
    corpus = [dictionary.doc2bow(toks) for toks in tokens]

    # List of top-n words per topic (exclude topic -1)
    topic_ids = [t for t in topic_model.get_topics().keys() if t != -1]
    topics = {t: [w for w, _ in topic_model.get_topic(t)[:topn]] for t in topic_ids}
    # Filter out empty topic word lists
    valid_topics = [words for words in topics.values() if len(words) > 0]

    cm = CoherenceModel(
        topics=valid_topics,
        texts=tokens,
        corpus=corpus,
        dictionary=dictionary,
        coherence="c_v",
        window_size=110,
        processes=1,
    )
    return float(cm.get_coherence())

# Calculate diversity
def calc_diversity(topic_model):
    tops = topic_model.get_topics()
    topic_words = [
        [word for word, _ in words[:10]]
        for topic_id, words in tops.items()
        if topic_id != -1 and len(words) > 0
    ]
    total_words = len(topic_words) * 10
    unique_words = set(word for words in topic_words for word in words)
    return  len(unique_words) / total_words

# Function to closer inspect params
def run_params(cleaned_texts, embeddings,embedding_model, umap_params=None, hdbscan_params=None,title=None):
    umap_params = umap_params or {
        "random_state": 42
    }

    hdbscan_params = hdbscan_params or {
        "min_cluster_size": 15,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
        "prediction_data": True
    }

    umap_model = UMAP(**umap_params)
    hdbscan_model = HDBSCAN(**hdbscan_params)

    topic_model = BERTopic(
        umap_model=umap_model, 
        hdbscan_model=hdbscan_model, 
        embedding_model=embedding_model, 
        calculate_probabilities=True
        )

    topics, probs = topic_model.fit_transform(cleaned_texts, embeddings)

    # Outputs to compare
    topic_info = topic_model.get_topic_info()
    reduced_embeddings = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric='cosine').fit_transform(embeddings)
    fig_docs   = topic_model.visualize_documents(cleaned_texts, reduced_embeddings = reduced_embeddings, hide_annotations = True, title = f"{title}")
    fig_barchart = topic_model.visualize_barchart(top_n_topics=12, n_words=8, title = f"{title}")
    fig_topics   = topic_model.visualize_topics(title = f"{title}")

    return {
        "model": topic_model,
        "topics": topics,
        "topic_info": topic_info,
        "fig_docs": fig_docs,
        "fig_barchart": fig_barchart,
        "fig_topics": fig_topics,
    }