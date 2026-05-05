import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

class FlatRAG:
    def __init__(self, corpus_path):
        self.corpus_path = corpus_path
        
        if not os.getenv("OPENAI_API_KEY"):
            self.llm = None
            self.embeddings = None
            self.vector_store = None
            print("WARNING: OPENAI_API_KEY not found.")
            return

        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = self._build_index()

    def _build_index(self):
        print(f"Building FAISS index from {self.corpus_path}")
        if not os.path.exists(self.corpus_path):
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        
        if not texts:
            texts = ["No data found in corpus."]

        vector_store = FAISS.from_texts(
            texts=texts, 
            embedding=self.embeddings
        )
        return vector_store

    def retrieve(self, question, k=3):
        if not self.vector_store:
            return []
        docs = self.vector_store.similarity_search(question, k=k)
        return [d.page_content for d in docs]

    def query(self, question):
        if not self.vector_store:
            return "FlatRAG is not operational.", 0
            
        # 1. Retrieval
        docs = self.vector_store.similarity_search(question, k=3)
        context = "\n".join([d.page_content for d in docs])
        
        # 2. Manual Prompting
        prompt = f"""
        Answer the following question based only on the provided context.
        If the context does not provide enough information to answer the question, say exactly: 'I don't have enough information to answer this question.'
        
        Context:
        {context}
        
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

if __name__ == "__main__":
    pass
