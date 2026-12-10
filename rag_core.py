import uuid
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq


class ShopRAGSystem:
    def __init__(self, embed_model: str = "BAAI/bge-small-en-v1.5"):
        self.embed_model_name = embed_model
        self.encoder = SentenceTransformer(embed_model)
        self.chroma_client = chromadb.Client()
        self.collection = None
        self.records_df = None

    def ingest_file(self, file_source) -> pd.DataFrame:
        """Step 1: Load JSON or CSV dataset and clean missing/duplicate rows."""
        if isinstance(file_source, str):
            df = pd.read_json(file_source) if file_source.endswith(".json") else pd.read_csv(file_source)
        else:
            df = pd.read_json(file_source) if file_source.name.endswith(".json") else pd.read_csv(file_source)

        df.dropna(how="all", inplace=True)
        df.drop_duplicates(inplace=True)
        df.fillna("N/A", inplace=True)
        df.reset_index(drop=True, inplace=True)
        self.records_df = df
        return df

    def index_in_chromadb(self, df: pd.DataFrame):
        """Step 2, 3 & 4: Convert rows into chunks, generate BGE embeddings, and store in ChromaDB."""
        collection_name = f"kb_{uuid.uuid4().hex[:8]}"
        self.collection = self.chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        docs, ids, metadatas = [], [], []
        for idx, row in df.iterrows():
            formatted_row = " | ".join([f"{col.upper()}: {row[col]}" for col in df.columns])
            docs.append(formatted_row)
            ids.append(f"doc_{idx + 1}")
            metadatas.append({"row_num": int(idx + 1)})

        vectors = self.encoder.encode(
            docs,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).tolist()

        self.collection.add(
            ids=ids,
            documents=docs,
            embeddings=vectors,
            metadatas=metadatas
        )

    def search_context(self, user_query: str, top_k: int = 3):
        """Step 5: Retrieve top-k records from ChromaDB with cosine similarity scores."""
        if self.collection is None:
            raise RuntimeError("ChromaDB collection is not initialized.")

        # BGE models perform best with the retrieval query instruction prefix
        prefixed_query = f"Represent this sentence for searching relevant passages: {user_query}"
        q_embedding = self.encoder.encode(
            [prefixed_query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).tolist()

        count = self.collection.count()
        k = min(top_k, count)
        results = self.collection.query(
            query_embeddings=q_embedding,
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_items = []
        for doc_text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            # Chroma cosine distance = 1 - cosine_similarity
            cosine_sim = round(float(1.0 - dist), 4)
            retrieved_items.append({
                "row_num": meta["row_num"],
                "similarity": cosine_sim,
                "content": doc_text
            })
        return retrieved_items

    def generate_answer(
        self,
        user_query: str,
        context_items: list,
        api_key: str,
        model_id: str = "openai/gpt-oss-120b",
        threshold: float = 0.45
    ) -> str:
        """Step 6 & 7: Strict context-only answer generation using Groq LLM."""
        if not api_key:
            return "Configuration Error: Please provide your Groq API Key in the sidebar or .env file."

        if not context_items or context_items[0]["similarity"] < threshold:
            return "I could not find this information in the provided dataset."

        context_str = "\n\n".join(
            [f"[Entry #{item['row_num']} | Score: {item['similarity']}]\n{item['content']}" for item in context_items]
        )

        system_instruction = (
            "You are a strict dataset-grounded support assistant. "
            "Answer using only the retrieved context. "
            'If the context does not contain the answer, say: "I could not find this information in the provided dataset." '
            "Do not invent facts, extrapolate, or rely on outside knowledge. "
            "Always cite the matching entry number like [Entry #X]."
        )

        prompt = f"""Retrieved Knowledge Base Context:
{context_str}

Customer Question:
{user_query}

Strict Grounded Response:"""

        groq_client = Groq(api_key=api_key)
        completion = groq_client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=512
        )
        return completion.choices[0].message.content.strip()