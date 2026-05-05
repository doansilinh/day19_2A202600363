# Hybrid GraphRAG System

A high-performance Retrieval-Augmented Generation (RAG) system that combines **Knowledge Graphs (NetworkX)** with **Vector Search (FAISS)** to provide superior multi-hop reasoning and structural context.

## 🚀 Key Features

- **Hybrid Retrieval**: Combines semantic vector search (Flat RAG) with graph-based traversal (GraphRAG).
- **Intelligent Entity Linking**: Uses FAISS embeddings to match query entities to graph nodes, even with minor naming variations.
- **Advanced Graph Traversal**:
  - **2-Hop Expansion**: Captures deep relationships beyond direct neighbors.
  - **Centrality-based Pruning**: Prioritizes the most "important" nodes using Degree Centrality to optimize the context window.
  - **Super-node Protection**: Automatically prunes highly-connected nodes (like common locations) to prevent context flooding.
- **Global Search Fallback**: Automatically handles aggregation queries (e.g., "List all...") by falling back to a global centrality-based context.
- **Token Tracking**: Real-time token usage reporting directly from OpenAI API responses.

## 📁 Project Structure

```text
├── data/
│   ├── corpus.txt          # Source text corpus
│   └── triples.json        # Extracted Knowledge Graph (JSON format)
├── src/
│   ├── flat_rag.py         # Standard Vector RAG implementation
│   ├── graph_rag.py        # Advanced GraphRAG engine
│   └── indexing.py         # Triple extraction & Graph indexing pipeline
├── main.py                 # CLI interface for single queries
├── evaluate.py             # Benchmark & Evaluation script (20 questions)
├── .env                    # Environment variables (OpenAI API Key)
└── requirements.txt        # Project dependencies
```

## 🛠️ Setup & Installation

1. **Clone the repository** and navigate to the project directory.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment**:
   Create a `.env` file in the root directory and add your OpenAI API key:
   ```text
   OPENAI_API_KEY=your_api_key_here
   ```

## 📈 Usage

### 1. Indexing the Knowledge Graph
If you need to re-extract triples from the corpus:
```bash
$env:PYTHONPATH="."; python src/indexing.py
```

### 2. Single Query
Run a query using both RAG systems:
```bash
$env:PYTHONPATH="."; python main.py --query "Who succeeded Steve Jobs as CEO of Apple?" --type both
```

### 3. Running Benchmarks
Evaluate performance across 20 strategic questions:
```bash
python evaluate.py
```
Results will be saved to `reports/comparison_table_20.csv` and a graph visualization to `visuals/graph_viz.png`.

## 🧪 Evaluation Methodology

The system is evaluated on:
- **Multi-hop reasoning**: Ability to link entities (e.g., Company -> Founder -> Product).
- **Aggregations**: Listing all entities matching a specific criteria.
- **Ambiguity Handling**: Resolving coreferences (he, it, the company).
- **Efficiency**: Comparison of execution time and token consumption.

---
*Developed as part of the VinAI Advanced RAG Lab.*
