import os
import argparse
from src.flat_rag import FlatRAG
from src.graph_rag import GraphRAG
from dotenv import load_dotenv

# Ensure logs are visible
import sys

load_dotenv()

def main():
    parser = argparse.ArgumentParser(description="GraphRAG (NodeRAG) vs FlatRAG (LangChain + ChromaDB)")
    parser.add_argument("--query", type=str, required=True, help="Question to ask")
    parser.add_argument("--type", type=str, choices=["flat", "graph", "both"], default="both")
    args = parser.parse_args()

    corpus_path = "data/corpus.txt"
    triples_path = "data/triples.json"
    
    if args.type in ["flat", "both"]:
        print("\n" + "="*50)
        print("--- [EXECUTING FLAT RAG] LangChain + ChromaDB ---")
        print("="*50)
        try:
            flat = FlatRAG(corpus_path)
            answer = flat.query(args.query)
            print(f"\n[FLAT RAG ANSWER]: {answer}")
        except Exception as e:
            print(f"\n[FLAT RAG ERROR]: {e}")

    if args.type in ["graph", "both"]:
        print("\n" + "="*50)
        print("--- [EXECUTING GRAPH RAG] NodeRAG + NetworkX ---")
        print("="*50)
        try:
            # Initialize GraphRAG
            print("Initializing GraphRAG engine...")
            graph = GraphRAG(triples_path=triples_path)
            
            print("Running GraphRAG query...")
            answer = graph.query(args.query)
            print(f"\n[GRAPH RAG ANSWER]: {answer}")
            
            # Generate viz for evidence
            viz_path = "visuals/graph_viz.png"
            if not os.path.exists(viz_path):
                print(f"Generating graph visualization at {viz_path}...")
                graph.visualize_graph(viz_path)
        except Exception as e:
            print(f"\n[GRAPH RAG ERROR]: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*50)
    print("--- PROCESS COMPLETED ---")
    print("="*50)

if __name__ == "__main__":
    main()
