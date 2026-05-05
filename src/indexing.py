import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class Indexer:
    def __init__(self):
        self.client = self._get_client()

    def _get_client(self):
        try:
            return OpenAI()
        except Exception:
            return None

    def extract_triples(self, text):
        if not self.client:
            return []
            
        prompt = f"""
        Extract EVERY possible entity-relation-entity triple from the following text. 
        Aim for maximum coverage of facts.
        
        Guidelines:
        1. Coreference Resolution: Resolve ALL pronouns (he, she, it, they, "ông", "bà", "họ") to their full entity names.
        2. Normalization: Use consistent, formal names for entities (e.g., "Apple Inc." instead of "Apple").
        3. Detail: Extract specific facts like founding dates, HQ locations, CEOs, acquisitions, and product names.
        4. Atomic Triples: Break down complex sentences into multiple simple (S, R, O) triples.
        
        Example: "Apple was founded by Steve Jobs in 1976" -> 
        [["Apple Inc.", "FOUNDED_BY", "Steve Jobs"], ["Apple Inc.", "FOUNDED_IN", "1976"]]
        
        Format the output as a JSON list of lists: [["Subject", "Relation", "Object"], ...]
        Text: {text}
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={ "type": "json_object" }
            )
            content = json.loads(response.choices[0].message.content)
            # Support both {"triples": [...]} and just list output if LLM returns it
            if isinstance(content, dict):
                # Try common keys
                for key in ["triples", "entities", "data"]:
                    if key in content:
                        return content[key]
                # If it's a dict but no obvious key, check if first value is a list
                first_val = next(iter(content.values()), None)
                if isinstance(first_val, list):
                    return first_val
            return content
        except Exception as e:
            print(f"Error: {e}")
            return []

    def process_corpus(self, input_path, output_path):
        if not os.path.exists(input_path):
            print(f"Input {input_path} not found.")
            return

        with open(input_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        all_triples = []
        for i, line in enumerate(lines):
            print(f"Indexing line {i+1}/{len(lines)}...")
            triples = self.extract_triples(line)
            all_triples.extend(triples)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_triples, f, indent=4, ensure_ascii=False)
        print(f"Saved {len(all_triples)} triples to {output_path}")

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    indexer = Indexer()
    indexer.process_corpus("data/corpus.txt", "data/triples.json")
