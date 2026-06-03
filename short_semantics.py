from sentence_transformers import SentenceTransformer
import torch.nn.functional as F

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

texts = [
  "This product contains sugar, calories and food additives.",
  "The company reports its annual tax payments.",
  "Supplier information and origin of raw materials."
]

def short_run_semantics(query):
    emb = model.encode([query] + texts, convert_to_tensor=True)
    scores = F.cosine_similarity(emb[0].unsqueeze(0), emb[1:])

    results = []
    for text, score in zip(texts, scores):
        line = f"{round(float(score), 3)}  {text}"
        print(line)
        results.append(line)

    return results
