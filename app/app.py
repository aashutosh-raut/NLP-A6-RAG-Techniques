import os
import json
from pathlib import Path

import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from openai import OpenAI

STUDENT_ID = "st126438"
CHAPTER_NUM = 8
CHAPTER_TITLE = f"Chapter {CHAPTER_NUM}"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENERATOR_MODEL_NAME = "gpt-4o-mini"
TOP_K = 4

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY)

@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)

@st.cache_data
def load_artifacts():
    contextualized_path = ARTIFACT_DIR / f"contextualized_chunks_{STUDENT_ID}_chapter_{CHAPTER_NUM}.json"
    original_path = ARTIFACT_DIR / f"naive_chunks_{STUDENT_ID}_chapter_{CHAPTER_NUM}.json"
    embeddings_path = ARTIFACT_DIR / f"contextual_chunk_embeddings_{STUDENT_ID}_chapter_{CHAPTER_NUM}.npy"

    with open(contextualized_path, "r", encoding="utf-8") as f:
        contextualized = json.load(f)

    with open(original_path, "r", encoding="utf-8") as f:
        original = json.load(f)

    emb = np.load(embeddings_path)
    return original, contextualized, emb

def call_openai(prompt):
    response = client.chat.completions.create(
        model=GENERATOR_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a careful academic assistant. Answer only from the provided context."
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        temperature=0.0,
        max_tokens=250,
    )
    return response.choices[0].message.content.strip()

def retrieve_top_k_contextual(query, original_chunks, contextualized_chunks, contextual_embeddings, model, k=4):
    q_emb = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")[0]

    scores = contextual_embeddings @ q_emb
    order = np.argsort(scores)[::-1][:k]

    return [
        {
            "rank": rank + 1,
            "chunk_id": int(idx),
            "score": float(scores[idx]),
            "chunk_text": original_chunks[idx],
            "contextualized_chunk_text": contextualized_chunks[idx],
        }
        for rank, idx in enumerate(order)
    ]

def build_generation_prompt(question, retrieved_chunks):
    blocks = []
    for item in retrieved_chunks:
        blocks.append(
            f"[Chunk {item['chunk_id']} | score={item['score']:.4f}]\n{item['contextualized_chunk_text']}"
        )
    context_text = "\n\n".join(blocks)

    return f"""
You are answering questions about "{CHAPTER_TITLE}" using retrieved source chunks.

Question:
{question}

Retrieved context:
{context_text}

Instructions:
- Answer only from the retrieved context.
- Keep the answer concise but accurate.
- If the retrieved context is insufficient, say so clearly.
"""

st.set_page_config(page_title="A6 Contextual Retrieval Chatbot", layout="wide")
st.title("A6 — Contextual Retrieval Chatbot")
st.caption("Ask questions about the assigned textbook chapter.")

if not OPENAI_API_KEY:
    st.warning("Please set OPENAI_API_KEY before using the app.")

embedder = load_embedder()
original_chunks, contextualized_chunks, contextual_embeddings = load_artifacts()

question = st.text_input("Enter your question")

if question:
    retrieved = retrieve_top_k_contextual(
        question,
        original_chunks,
        contextualized_chunks,
        contextual_embeddings,
        embedder,
        k=TOP_K
    )

    if OPENAI_API_KEY:
        answer = call_openai(build_generation_prompt(question, retrieved))
        st.subheader("Generated Answer")
        st.write(answer)
    else:
        st.stop()

    st.subheader("Source Chunk Used")
    best = retrieved[0]
    st.markdown(
        f"**Chunk ID:** {best['chunk_id']}  \n"
        f"**Similarity score:** {best['score']:.4f}"
    )
    # st.code(best["chunk_text"])
    st.text_area("Chunk Text", best["chunk_text"], height=250)