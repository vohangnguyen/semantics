from sentence_transformers import SentenceTransformer
import torch.nn.functional as F


# 1. Modell laden
# Dieses Modell wandelt Texte in Zahlenvektoren um.
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# 2. Beispieltexte, in denen gesucht werden soll
texts = [
    "This product contains sugar, calories and food additives.",
    "The company reports its annual tax payments.",
    "Supplier information and origin of raw materials."
]


def run_semantics(query):
    # 3. Suchanfrage und Texte in eine gemeinsame Liste packen
    # Die Query steht an Position 0.
    # Die restlichen Einträge sind die Texte, mit denen verglichen wird.
    all_texts = [query] + texts

    # 4. Alle Texte in Embeddings umwandeln
    # Embeddings sind Zahlenvektoren, die die Bedeutung eines Textes darstellen.
    embeddings = model.encode(
        all_texts,
        convert_to_tensor=True
    )

    # 5. Query-Embedding herausnehmen
    # embeddings[0] gehört zur Suchanfrage.
    query_embedding = embeddings[0]

    # 6. Text-Embeddings herausnehmen
    # embeddings[1:] gehört zu den Beispieltexten.
    text_embeddings = embeddings[1:]

    # 7. Query-Embedding in die passende Form bringen
    # Das ist nötig, damit PyTorch es mit mehreren Text-Embeddings vergleichen kann.
    query_embedding = query_embedding.unsqueeze(0)

    # 8. Ähnlichkeit zwischen Query und jedem Text berechnen
    # Cosine Similarity ergibt pro Text einen Score.
    scores = F.cosine_similarity(
        query_embedding,
        text_embeddings
    )

    # 9. Ergebnisse vorbereiten
    results = []

    # 10. Jeden Text mit seinem Score ausgeben
    for text, score in zip(texts, scores):
        score_as_float = float(score)
        rounded_score = round(score_as_float, 3)

        line = f"{rounded_score}  {text}"

        print(line)
        results.append(line)

    # 11. Ergebnisse zurückgeben
    return results