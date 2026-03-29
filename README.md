# AI-BANKING-STATEMENT-ANALYZER
An intelligent RAG-based banking assistant using LangChain and Gemini 3.1
# 🏦 AI Banking Statement Analyzer (RAG)

This project is an intelligent financial assistant that uses **Retrieval-Augmented Generation (RAG)** to analyze PDF bank statements. Built with **LangChain** and **Google Gemini 3.1**, it can answer complex questions about your transactions with high precision.

## ✨ Key Features
- **Smart Retrieval:** Uses ChromaDB and HuggingFace Embeddings to find specific data.
- **Large Transaction Detection:** Optimized to find high-value transactions (e.g., >$3,000) by tuning k-neighbors.
- **Automated Analysis:** Extracts dates, descriptions, and amounts from PDF tables.

## 🛠️ Tech Stack
- **LLM:** Google Gemini 2.5/3.1 Flash
- **Orchestration:** LangChain (LCEL)
- **Vector Store:** ChromaDB
- **Embeddings:** HuggingFace `all-mpnet-base-v2`

## 🚀 How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   python app.py --file your_statement.pdf --key YOUR_GEMINI_API_KEY
