"""
Enhanced Vector Store with Multimodal Support - FULLY FIXED v3
"""

import uuid
from typing import List, Dict, Any, Optional
import chromadb
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import torch
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


class ConversationMemory:
    """Simple conversation memory system"""
    
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.history = []
    
    def add_exchange(self, query: str, response: str, context: List[str] = None):
        self.history.append({
            'query': query,
            'response': response,
            'context': context or []
        })
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_recent_context(self, n: int = 3) -> str:
        recent = self.history[-n:] if len(self.history) > 0 else []
        context_parts = []
        for exchange in recent:
            context_parts.append(f"Q: {exchange['query']}")
            context_parts.append(f"A: {exchange['response'][:200]}...")
        return "\n".join(context_parts)
    
    def clear(self):
        self.history = []


class MultimodalVectorStore:
    """
    Advanced vector store with full compatibility
    """
    
    def __init__(self,
                 collection_name: str = "multimodal_docs",
                 persist_directory: str = "./vector_db_multimodal",
                 text_model: str = "all-MiniLM-L6-v2",
                 clip_model: str = "openai/clip-vit-base-patch32"):
        
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        self.text_collection = self.client.get_or_create_collection(
            name=f"{collection_name}_text"
        )
        self.image_collection = self.client.get_or_create_collection(
            name=f"{collection_name}_images"
        )
        self.table_collection = self.client.get_or_create_collection(
            name=f"{collection_name}_tables"
        )
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.text_embedder = SentenceTransformer(text_model)
        else:
            self.text_embedder = None
        
        if CLIP_AVAILABLE:
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.clip_model = CLIPModel.from_pretrained(clip_model).to(self.device)
                self.clip_processor = CLIPProcessor.from_pretrained(clip_model)
                self.clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model)
            except:
                self.clip_model = None
        else:
            self.clip_model = None
    
    def add_document(self, text: str, metadata: Dict[str, Any] = None, doc_id: str = None) -> str:
        """Add single document"""
        if not doc_id:
            doc_id = str(uuid.uuid4())
        
        if not metadata:
            metadata = {}
        
        if self.text_embedder:
            embedding = self.text_embedder.encode(text).tolist()
        elif self.clip_model:
            embedding = self._embed_text_with_clip(text)
        else:
            raise ValueError("No embedder available")
        
        self.text_collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata]
        )
        
        return doc_id
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None, ids: List[str] = None) -> List[str]:
        """Add multiple documents"""
        if not ids:
            ids = [str(uuid.uuid4()) for _ in texts]
        
        if not metadatas:
            metadatas = [{} for _ in texts]
        
        if self.text_embedder:
            embeddings = self.text_embedder.encode(texts, show_progress_bar=True).tolist()
        elif self.clip_model:
            embeddings = [self._embed_text_with_clip(text) for text in texts]
        else:
            raise ValueError("No embedder available")
        
        self.text_collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        return ids
    
    def query(self, query: str, n_results: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Query with n_results parameter (backward compatibility)"""
        return self.search(query, top_k=n_results)
    
    def search(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search with top_k parameter"""
        if self.text_embedder:
            query_embedding = self.text_embedder.encode(query)
        elif self.clip_model:
            query_embedding = self._embed_text_with_clip(query)
        else:
            raise ValueError("No embedder available")
        
        query_embedding_list = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
        
        results = self.text_collection.query(
            query_embeddings=[query_embedding_list],
            n_results=top_k
        )
        
        return self._format_results(results)
    
    def add_text_chunks(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """Add text chunks"""
        if not chunks:
            return []
        
        texts = [chunk['text'] for chunk in chunks]
        metadatas = [chunk.get('metadata', {}) for chunk in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]
        
        if self.text_embedder:
            embeddings = self.text_embedder.encode(texts, show_progress_bar=True).tolist()
        else:
            embeddings = [self._embed_text_with_clip(text) for text in texts]
        
        self.text_collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        return ids
    
    def _embed_text_with_clip(self, text: str) -> np.ndarray:
        """Generate text embedding using CLIP"""
        inputs = self.clip_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=77)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            features = self.clip_model.get_text_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        
        return features.cpu().numpy().flatten()
    
    def _format_results(self, raw_results: Dict) -> List[Dict[str, Any]]:
        """Format ChromaDB results"""
        if not raw_results['ids'] or not raw_results['ids'][0]:
            return []
        
        results = []
        for i in range(len(raw_results['ids'][0])):
            doc_text = raw_results['documents'][0][i] if raw_results['documents'] else ''
            distance = raw_results['distances'][0][i] if raw_results['distances'] else 0.0
            
            result = {
                'id': raw_results['ids'][0][i],
                'text': doc_text,
                'document': doc_text,
                'content': doc_text,
                'metadata': raw_results['metadatas'][0][i] if raw_results['metadatas'] else {},
                'distance': distance,
                'score': 1.0 - distance
            }
            results.append(result)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics"""
        return {
            'text_count': self.text_collection.count(),
            'image_count': self.image_collection.count(),
            'table_count': self.table_collection.count(),
            'total': self.text_collection.count() + self.image_collection.count() + self.table_collection.count()
        }
    
    def get_all_documents(self) -> List[str]:
        """Get all documents"""
        try:
            results = self.text_collection.get()
            return results['documents'] if results and 'documents' in results else []
        except:
            return []
    
    def clear(self):
        """Clear all collections"""
        try:
            collection_names = [
                self.text_collection.name,
                self.image_collection.name,
                self.table_collection.name
            ]
            
            for name in collection_names:
                try:
                    self.client.delete_collection(name)
                except:
                    pass
            
            # Recreate
            self.text_collection = self.client.get_or_create_collection(
                name=collection_names[0]
            )
            self.image_collection = self.client.get_or_create_collection(
                name=collection_names[1]
            )
            self.table_collection = self.client.get_or_create_collection(
                name=collection_names[2]
            )
            
        except Exception as e:
            print(f"⚠️ Clear error: {e}")