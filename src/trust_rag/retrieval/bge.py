"""BGE's question instruction belongs to the encoder, independent of search."""
MODEL = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEncoder:
    def __init__(self, batch_size=16, device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MODEL, device=device)
        self.batch_size = batch_size

    def encode(self, texts: list[str], *, is_query: bool):
        if is_query:
            texts = [PREFIX + text for text in texts]
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
