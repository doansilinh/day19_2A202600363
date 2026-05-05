import os
import json
import networkx as nx
import numpy as np
import faiss
import matplotlib.pyplot as plt
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

class GraphRAG:
    def __init__(self, triples_path):
        self.triples_path = triples_path
        self.nx_graph = nx.MultiDiGraph()
        self.triples = []
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.node_index = None
        self.node_list = []
        
        if os.path.exists(triples_path):
            self.load_triples(triples_path)
            self._build_node_index()

    def load_triples(self, path):
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    if len(item) == 3:
                        s, r, o = item
                        self.triples.append((s, r, o))
                        self.nx_graph.add_edge(s, o, relation=r)
        else:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip().strip("() ")
                    if line:
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) == 3:
                            s, r, o = parts
                            self.triples.append((s, r, o))
                            self.nx_graph.add_edge(s, o, relation=r)

    def _build_node_index(self):
        """Create a FAISS index for all nodes in the graph."""
        self.node_list = list(self.nx_graph.nodes())
        if not self.node_list:
            return
            
        print(f"Building node index for {len(self.node_list)} nodes...")
        node_embeddings = self.embeddings.embed_documents([str(n) for n in self.node_list])
        node_embeddings = np.array(node_embeddings).astype('float32')
        
        dimension = node_embeddings.shape[1]
        self.node_index = faiss.IndexFlatL2(dimension)
        self.node_index.add(node_embeddings)
        print("Node index built successfully.")

    def _extract_entities_llm(self, query):
        """Use LLM to extract potential entities with coreference resolution."""
        prompt = f"""
        Extract the main entities (companies, people, products, locations) from this query.
        IMPORTANT: Resolve any coreferences (e.g., "it", "they", "ông ấy") to their likely entity names.
        Return ONLY a comma-separated list of normalized entity names.
        
        Query: {query}
        Entities:"""
        
        try:
            response = self.llm.invoke(prompt)
            extracted = [e.strip() for e in response.content.split(",")]
            return [e for e in extracted if e]
        except:
            return []

    def _find_seed_nodes_hybrid(self, extracted_entities, threshold=0.4):
        """Find nodes in graph using both semantic search and fuzzy matching."""
        matched_nodes = set()
        
        if not self.node_index or not extracted_entities:
            return list(matched_nodes)

        # 1. Semantic Search via FAISS
        query_embeddings = self.embeddings.embed_documents(extracted_entities)
        query_embeddings = np.array(query_embeddings).astype('float32')
        
        D, I = self.node_index.search(query_embeddings, k=3) # Top 3 per entity
        
        for i, entity in enumerate(extracted_entities):
            for dist, idx in zip(D[i], I[i]):
                if dist < threshold: # Distance threshold for L2
                    matched_nodes.add(self.node_list[idx])
        
        # 2. String matching fallback
        for ent in extracted_entities:
            for node in self.node_list:
                if ent.lower() in str(node).lower() or str(node).lower() in ent.lower():
                    matched_nodes.add(node)
                    
        return list(matched_nodes)

    def query(self, question, flat_rag_instance=None):
        if not self.nx_graph.edges():
            return "GraphRAG is not operational (no data)."

        # 1. Detect if it's a Global/Aggregation Question
        global_keywords = ["list all", "how many", "every", "all companies", "founder", "which companies"]
        is_global = any(k in question.lower() for k in global_keywords)

        # 2. Entity Extraction & Seeding
        extracted = self._extract_entities_llm(question)
        matched_entities = self._find_seed_nodes_hybrid(extracted)
        
        context_triples = set()
        MAX_TRIPLES = 80
        centrality = nx.degree_centrality(self.nx_graph)

        if is_global or not matched_entities:
            # Global Search Mode: Use top central nodes as context
            top_nodes = sorted(self.node_list, key=lambda n: centrality.get(n, 0), reverse=True)[:30]
            for node in top_nodes:
                for u, v, d in self.nx_graph.edges(node, data=True):
                    context_triples.add(f"({u}, {d['relation']}, {v})")
                if len(context_triples) > MAX_TRIPLES: break
        else:
            # Local Search Mode: 2-hop traversal
            subgraph_nodes = set(matched_entities)
            hop1_nodes = set()
            for node in matched_entities:
                if node in self.nx_graph:
                    hop1_nodes.update(self.nx_graph.neighbors(node))
                    hop1_nodes.update(self.nx_graph.predecessors(node))
            subgraph_nodes.update(hop1_nodes)
            
            hop2_nodes = set()
            for node in hop1_nodes:
                if node in self.nx_graph:
                    hop2_nodes.update(self.nx_graph.neighbors(node))
                    hop2_nodes.update(self.nx_graph.predecessors(node))
            subgraph_nodes.update(hop2_nodes)
            
            sorted_nodes = sorted(list(subgraph_nodes), key=lambda n: centrality.get(n, 0), reverse=True)
            for node in sorted_nodes:
                if len(context_triples) >= MAX_TRIPLES: break
                if node in self.nx_graph:
                    for u, v, d in self.nx_graph.edges(node, data=True):
                        if v in subgraph_nodes:
                            context_triples.add(f"({u}, {d['relation']}, {v})")
                    for u, v, d in self.nx_graph.in_edges(node, data=True):
                        if u in subgraph_nodes:
                            context_triples.add(f"({u}, {d['relation']}, {v})")

        context_str = "\n".join(list(context_triples))
        
        # 3. Hybrid RAG Fallback: Add Flat RAG context if available
        flat_context = ""
        if flat_rag_instance:
            flat_results = flat_rag_instance.retrieve(question, k=3)
            flat_context = "\n".join([f"- {res}" for res in flat_results])

        # 4. Final Answer Generation
        prompt = f"""
        Answer the following question using the provided Knowledge Graph Triples and Textual Context.
        
        Knowledge Graph Context:
        {context_str if context_str else "No relevant triples found."}
        
        Textual Context (Flat RAG):
        {flat_context if flat_context else "No textual context provided."}
        
        Instructions:
        1. Prioritize information from the triples for structural facts.
        2. Use the textual context to fill in missing details or dates.
        3. If you can't find the answer in either, say: 'I don't have enough information to answer this question.'
        4. Follow relationship chains (e.g., A is founder of B, B is headquartered in C).
        5. Be concise and professional.
        
        Question: {question}
        Answer:"""
        
        response = self.llm.invoke(prompt)
        
        # Get actual token usage from response
        tokens = 0
        if hasattr(response, 'usage_metadata'):
            tokens = response.usage_metadata.get('total_tokens', 0)
        elif 'token_usage' in response.response_metadata:
            tokens = response.response_metadata['token_usage'].get('total_tokens', 0)
            
        return response.content, tokens

    def visualize_graph(self, output_path="visuals/graph_viz.png"):
        if not self.nx_graph.edges(): return
        
        plt.figure(figsize=(20, 12))
        # Use a subset for clarity
        nodes_to_show = list(self.nx_graph.nodes())[:50]
        subgraph = self.nx_graph.subgraph(nodes_to_show)
        
        # Color logic: Year nodes get Gold, others get LightBlue
        node_colors = []
        for node in subgraph.nodes():
            if str(node).isdigit() and len(str(node)) == 4:
                node_colors.append("gold") # Year nodes
            else:
                node_colors.append("lightskyblue")
        
        # Layout with more spacing
        pos = nx.spring_layout(subgraph, k=1.2, iterations=50)
        
        # Draw nodes
        nx.draw_networkx_nodes(subgraph, pos, node_color=node_colors, node_size=3000, alpha=0.9)
        
        # Draw labels
        nx.draw_networkx_labels(subgraph, pos, font_size=9, font_weight='bold', 
                               bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.5))
        
        # Draw edges as STRAIGHT LINES (removed connectionstyle)
        nx.draw_networkx_edges(subgraph, pos, width=1.5, alpha=0.5, edge_color="gray", 
                              arrowsize=15, arrowstyle='-|>')
        
        # Edge labels
        edge_labels = {(u, v): d['relation'] for u, v, d in subgraph.edges(data=True)}
        nx.draw_networkx_edge_labels(subgraph, pos, edge_labels=edge_labels, font_size=7, font_color='red')
        
        plt.title("Tech Company Knowledge Graph (Straight Edges)", fontsize=20)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        print(f"Visualization with straight edges saved to {output_path}")

if __name__ == "__main__":
    pass
