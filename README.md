# A6 — Naive RAG vs Contextual Retrieval

## Student Information

**Student ID:** st126438  
**Course:** NLP 2026  
**Assignment:** A6 — Retrieval Augmented Generation Techniques  

---

# Project Overview

This project compares two retrieval approaches for question answering over a textbook chapter:

- **Naive RAG**
- **Contextual Retrieval**

The system retrieves relevant text chunks from **Chapter 8** of the textbook and uses a language model to generate answers based on the retrieved context.

The experiment evaluates the two approaches using **ROUGE metrics** and demonstrates their behavior through a **Streamlit chatbot application**.

## Features

- Implements **Naive Retrieval-Augmented Generation (RAG)**
- Implements **Contextual Retrieval with enriched chunk representations**
- Uses **Sentence Transformers (all-MiniLM-L6-v2)** for embeddings
- Generates answers using **GPT-4o-mini**
- Evaluates results using **ROUGE metrics**
- Provides an interactive **Streamlit chatbot interface**

---

# Methods

## 1. Naive RAG

The naive approach:

- Splits the chapter text into chunks
- Computes embeddings for each chunk
- Retrieves the **top-k chunks using cosine similarity**
- Generates answers using the retrieved text

This method uses the **raw chunk text directly for embedding and retrieval**.

---

## 2. Contextual Retrieval

Contextual Retrieval improves retrieval by augmenting each chunk with additional context before embedding.

### Steps

1. Original chunks are enriched with surrounding context  
2. Embeddings are generated for these contextualized chunks  
3. Retrieval is performed using these contextual embeddings  
4. The retrieved context is used to generate answers  

This method can improve retrieval for **more complex questions** by providing **richer semantic representations**.

---

## How the System Works

1. The textbook chapter is split into overlapping chunks.
2. Each chunk is embedded using a sentence-transformer model.
3. For contextual retrieval, chunks are enriched with additional context before embedding.
4. When a user asks a question:
   - The query is embedded
   - The most similar chunks are retrieved using cosine similarity
5. The retrieved context is passed to the language model to generate an answer.
6. The system returns:
   - Generated answer
   - Retrieved source chunk
   - Similarity score

# Evaluation

Both methods were evaluated on **20 question-answer pairs generated from Chapter 8**.

### Evaluation Metrics

- ROUGE-1
- ROUGE-2
- ROUGE-L

---

# Results

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|------|------|------|------|
| Naive RAG | 0.2455 | 0.1449 | 0.2196 |
| Contextual Retrieval | 0.2170 | 0.1090 | 0.1920 |

---

# Analysis

Naive RAG slightly outperformed Contextual Retrieval in this experiment.

One possible reason is that many questions in the dataset are **short factual questions where the answer appears directly within a single chunk**. In such cases, simple chunk retrieval is sufficient.

Contextual Retrieval may provide advantages for **more complex questions requiring broader context**, but in this dataset the additional context sometimes altered the embedding representation and retrieval ranking.

Overall, **both methods successfully retrieved relevant information and produced correct answers for most questions**.

---

# Streamlit Chatbot

A **Streamlit application** is included to demonstrate the contextual retrieval system.

The chatbot:

- Accepts user questions about **Chapter 8**
- Retrieves the most relevant chunks using **contextual embeddings**
- Generates an answer using the retrieved context
- Displays the **source chunk and similarity score**

### Run the App

```bash
streamlit run app/app.py
```

### Repository Structure
```
A6/
│
├── README.md
├── requirements.txt
│
├── st126438_A6_Naive_RAG_vs_Contextual_Retrieval.ipynb
│
├── app/
│ └── app.py
│
├── artifacts/
│ ├── naive_chunks_st126438_chapter_8.json
│ ├── contextualized_chunks_st126438_chapter_8.json
│ ├── contextual_chunk_embeddings_st126438_chapter_8.npy
│ └── qa_pairs_st126438_chapter_8.json
│
├── answer/
│ └── response-st126438-chapter-8.json
│
├── data/
│ └── chapter_8.pdf
│
├── results/
│ ├── Question_1_part_1.png
│ ├── Question_1_part_2.png
│ ├── Question_2.png
│ ├── Question_3.png
│ ├── Question_4.png
│ └── demo_video.mp4
│
└── .gitignore

```

### Requirements
```
Main dependencies:

Python 3.11

sentence-transformers

numpy

streamlit

openai

evaluate

pandas
```

### Install dependencies:
```
pip install -r requirements.txt 
```
API Key Setup

The application requires an OpenAI API key.

Set the environment variable before running the app.

Windows
```
set OPENAI_API_KEY=your_key_here

```

Linux / Mac
```
export OPENAI_API_KEY=your_key_here

```

### Streamlit Demo

Below are example interactions with the Streamlit chatbot.

### Question 1 — What is a Transformer?

![Transformer Question Part 1](results/Question_1_part_1.png)

![Transformer Question Part 2](results/Question_1_part_2.png)

---

### Question 2 — What is Multi-head Attention?

![Multi-head Attention](results/Question_2.png)

---

### Question 3 — How are token positions encoded in transformers?

![Positional Encoding](results/Question_3.png)

---

### Question 4 — What is the role of softmax in a transformer?

![Softmax](results/Question_4.png)

### Demo Video

A short video demonstrating the Streamlit chatbot is available in the `results/demo_video.mp4` file.

### Conclusion

This project demonstrates how retrieval strategies influence RAG system performance.

While contextual retrieval can provide richer representations, simple chunk retrieval may still perform well for factual question answering tasks.


---

# Future Improvements

Possible improvements to the system include:

- Adding **hybrid retrieval (BM25 + embeddings)**
- Using **reranking models** for better chunk selection
- Evaluating with additional metrics such as **BERTScore**
- Supporting **multiple chapters or full textbook retrieval**
- Deploying the Streamlit app online