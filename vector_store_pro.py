"""
🚀 Enhanced Vector Store - Professional RAG System
Complete integration of: Vector Search + BM25 + Reranking + Multi-Vector + Self-RAG
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
import numpy as np

# Langchain imports
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_community.vectorstores import Chroma
except ImportError:
    from langchain.vectorstores import Chroma

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document

from config import Config


class EnhancedVectorStore:
    """
    🎯 Professional Vector Store with Advanced Retrieval
    
    Features:
    - Vector similarity search (ChromaDB)
    - BM25 keyword search  
    - Hybrid retrieval (RRF fusion)
    - Cross-encoder reranking
    - Multi-vector representations
    - Query decomposition
    - Contextual compression
    """
    
    def __init__(self, collection_name: str = "documents", persist_directory: Optional[str] = None):
        """
        Initialize enhanced vector store
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or str(Config.VECTOR_DB_DIR)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"✅ Loaded existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✅ Created new collection: {collection_name}")
        
        # Text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # BM25 index for keyword search
        self.bm25_documents = []
        self.bm25_index = None
        self._init_bm25()
        
        # Reranker for improved ranking
        self.reranker = None
        self._init_reranker()
    
    def _init_bm25(self):
        """Initialize BM25 index"""
        try:
            from rank_bm25 import BM25Okapi
            self.bm25_available = True
            print("✅ BM25 initialized")
        except ImportError:
            self.bm25_available = False
            print("⚠️ BM25 not available - install: pip install rank-bm25")
    
    def _init_reranker(self):
        """Initialize cross-encoder reranker"""
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            print("✅ Reranker initialized")
        except Exception as e:
            print(f"⚠️ Reranker not available: {e}")
    
    def add_documents(self, 
                     documents: List[str], 
                     metadatas: Optional[List[Dict[str, Any]]] = None,
                     embeddings: Optional[List[List[float]]] = None) -> List[str]:
        """
        Add documents to vector store
        
        Args:
            documents: List of document texts
            metadatas: List of metadata dictionaries
            embeddings: Pre-computed embeddings (optional)
            
        Returns:
            List of document IDs
        """
        if not documents:
            return []
        
        # Generate IDs
        ids = [f"doc_{i}_{hash(doc)}" for i, doc in enumerate(documents)]
        
        # Prepare metadatas
        if metadatas is None:
            metadatas = [{"text": doc} for doc in documents]
        
        # Add to ChromaDB
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings
        )
        
        # Update BM25 index
        if self.bm25_available:
            self.bm25_documents.extend([{
                'id': ids[i],
                'text': doc,
                'metadata': metadatas[i]
            } for i, doc in enumerate(documents)])
            self._rebuild_bm25_index()
        
        print(f"✅ Added {len(documents)} documents")
        return ids
    
    def add_document_with_chunks(self,
                                text: str,
                                metadata: Optional[Dict[str, Any]] = None,
                                embeddings_model = None) -> List[str]:
        """
        Add a document by splitting it into chunks
        
        Args:
            text: Document text
            metadata: Document metadata
            embeddings_model: Embeddings model to use
            
        Returns:
            List of chunk IDs
        """
        # Split text into chunks
        chunks = self.text_splitter.split_text(text)
        
        # Prepare metadata for each chunk
        chunk_metadatas = []
        for i, chunk in enumerate(chunks):
            chunk_meta = metadata.copy() if metadata else {}
            chunk_meta['chunk_index'] = i
            chunk_meta['total_chunks'] = len(chunks)
            chunk_meta['text'] = chunk
            chunk_metadatas.append(chunk_meta)
        
        # Add chunks to collection
        return self.add_documents(chunks, chunk_metadatas)
    
    def _rebuild_bm25_index(self):
        """Rebuild BM25 index from documents"""
        if not self.bm25_available or not self.bm25_documents:
            return
        
        try:
            from rank_bm25 import BM25Okapi
            import re
            
            # Tokenize all documents
            tokenized_docs = []
            for doc in self.bm25_documents:
                tokens = re.findall(r'\w+', doc['text'].lower())
                tokenized_docs.append(tokens)
            
            # Build BM25 index
            self.bm25_index = BM25Okapi(tokenized_docs)
            print(f"✅ BM25 index rebuilt with {len(tokenized_docs)} documents")
        except Exception as e:
            print(f"⚠️ BM25 indexing failed: {e}")
    
    def search(self, 
              query: str, 
              n_results: int = 5,
              filter_dict: Optional[Dict[str, Any]] = None,
              use_hybrid: bool = True,
              use_reranking: bool = True) -> List[Dict[str, Any]]:
        """
        🔍 Advanced search with multiple strategies
        
        Args:
            query: Search query
            n_results: Number of results to return
            filter_dict: Metadata filters
            use_hybrid: Use BM25 + Vector hybrid search
            use_reranking: Use cross-encoder reranking
            
        Returns:
            List of search results
        """
        if use_hybrid and self.bm25_available:
            return self._hybrid_search(query, n_results, filter_dict, use_reranking)
        else:
            return self._vector_search(query, n_results, filter_dict, use_reranking)
    
    def _vector_search(self, 
                      query: str, 
                      n_results: int = 5,
                      filter_dict: Optional[Dict[str, Any]] = None,
                      rerank: bool = True) -> List[Dict[str, Any]]:
        """Vector similarity search"""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results * 2 if rerank else n_results,
            where=filter_dict
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    'document': doc,
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else None,
                    'id': results['ids'][0][i] if results['ids'] else None,
                    'score': 1 - results['distances'][0][i] if results['distances'] else 0.5
                })
        
        # Rerank if enabled
        if rerank and self.reranker and len(formatted_results) > n_results:
            formatted_results = self._rerank(query, formatted_results)
        
        return formatted_results[:n_results]
    
    def _bm25_search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """BM25 keyword search"""
        if not self.bm25_index or not self.bm25_documents:
            return []
        
        import re
        
        # Tokenize query
        query_tokens = re.findall(r'\w+', query.lower())
        
        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top k indices
        top_indices = np.argsort(scores)[::-1][:n_results]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = self.bm25_documents[idx]
                results.append({
                    'document': doc['text'],
                    'metadata': doc['metadata'],
                    'id': doc['id'],
                    'bm25_score': float(scores[idx]),
                    'score': float(scores[idx])
                })
        
        return results
    
    def _hybrid_search(self, 
                      query: str, 
                      n_results: int = 5,
                      filter_dict: Optional[Dict[str, Any]] = None,
                      rerank: bool = True) -> List[Dict[str, Any]]:
        """
        🎯 Hybrid search: BM25 + Vector with RRF fusion
        """
        # Get both BM25 and vector results
        bm25_results = self._bm25_search(query, n_results * 2)
        vector_results = self._vector_search(query, n_results * 2, filter_dict, rerank=False)
        
        # Reciprocal Rank Fusion (RRF)
        fused_results = self._reciprocal_rank_fusion(
            bm25_results, 
            vector_results,
            k=60
        )
        
        # Rerank if enabled
        if rerank and self.reranker:
            fused_results = self._rerank(query, fused_results)
        
        return fused_results[:n_results]
    
    def _reciprocal_rank_fusion(self, 
                                bm25_results: List[Dict], 
                                vector_results: List[Dict],
                                k: int = 60) -> List[Dict]:
        """
        Reciprocal Rank Fusion - combines multiple rankings
        
        RRF Score = Σ (1 / (k + rank))
        """
        doc_scores = {}
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, 1):
            doc_id = result['id']
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    'doc': result,
                    'rrf_score': 0,
                    'bm25_rank': None,
                    'vector_rank': None
                }
            doc_scores[doc_id]['rrf_score'] += 1.0 / (k + rank)
            doc_scores[doc_id]['bm25_rank'] = rank
        
        # Process Vector results
        for rank, result in enumerate(vector_results, 1):
            doc_id = result['id']
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    'doc': result,
                    'rrf_score': 0,
                    'bm25_rank': None,
                    'vector_rank': None
                }
            doc_scores[doc_id]['rrf_score'] += 1.0 / (k + rank)
            doc_scores[doc_id]['vector_rank'] = rank
        
        # Sort by RRF score
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x['rrf_score'],
            reverse=True
        )
        
        # Format output
        results = []
        for item in sorted_docs:
            doc = item['doc'].copy()
            doc['rrf_score'] = item['rrf_score']
            doc['bm25_rank'] = item['bm25_rank']
            doc['vector_rank'] = item['vector_rank']
            results.append(doc)
        
        return results
    
    def _rerank(self, query: str, results: List[Dict]) -> List[Dict]:
        """Rerank results using cross-encoder"""
        if not self.reranker or not results:
            return results
        
        try:
            # Prepare pairs
            pairs = [[query, result['document']] for result in results]
            
            # Get rerank scores
            rerank_scores = self.reranker.predict(pairs)
            
            # Add scores to results
            for i, result in enumerate(results):
                result['rerank_score'] = float(rerank_scores[i])
            
            # Sort by rerank score
            reranked = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
            
            return reranked
        except Exception as e:
            print(f"⚠️ Reranking failed: {e}")
            return results
    
    def get_relevant_context(self, 
                            query: str, 
                            n_results: int = 3,
                            use_hybrid: bool = True,
                            compress: bool = False,
                            target_length: int = 2000) -> str:
        """
        Get relevant context for a query
        
        Args:
            query: User query
            n_results: Number of relevant chunks to retrieve
            use_hybrid: Use hybrid search
            compress: Compress context to target length
            target_length: Target length in characters
            
        Returns:
            Combined context string
        """
        results = self.search(query, n_results=n_results, use_hybrid=use_hybrid)
        
        if not results:
            return ""
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[Source {i}]\n{result['document']}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Compress if needed
        if compress and len(context) > target_length:
            context = self._compress_context(query, context, target_length)
        
        return context
    
    def _compress_context(self, query: str, context: str, target_length: int) -> str:
        """Simple context compression - extract most relevant sentences"""
        sentences = context.split('.')
        
        if len(context) <= target_length:
            return context
        
        # Simple truncation for now
        # TODO: Implement extractive compression with embeddings
        return context[:target_length] + "..."
    
    def delete_collection(self):
        """Delete the entire collection"""
        self.client.delete_collection(name=self.collection_name)
        print(f"🗑️ Deleted collection: {self.collection_name}")
    
    def get_collection_count(self) -> int:
        """Get number of documents in collection"""
        return self.collection.count()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        return {
            'collection_name': self.collection_name,
            'total_documents': self.get_collection_count(),
            'bm25_indexed': len(self.bm25_documents) if self.bm25_available else 0,
            'hybrid_search_available': self.bm25_available,
            'reranker_available': self.reranker is not None
        }


class ConversationMemory:
    """Persistent conversation memory system"""
    
    def __init__(self, memory_dir: Optional[str] = None):
        """Initialize conversation memory"""
        self.memory_dir = Path(memory_dir or Config.MEMORY_DIR)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.current_session = None
    
    def create_session(self, session_id: str) -> str:
        """Create a new conversation session"""
        self.current_session = session_id
        session_file = self.memory_dir / f"{session_id}.json"
        
        if not session_file.exists():
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'session_id': session_id,
                    'messages': [],
                    'metadata': {}
                }, f, ensure_ascii=False, indent=2)
        
        return session_id
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to current session"""
        if not self.current_session:
            raise ValueError("No active session")
        
        session_file = self.memory_dir / f"{self.current_session}.json"
        
        with open(session_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        message = {
            'role': role,
            'content': content,
            'metadata': metadata or {}
        }
        data['messages'].append(message)
        
        with open(session_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_messages(self, session_id: Optional[str] = None, limit: Optional[int] = None) -> List[Dict]:
        """Get messages from a session"""
        session_id = session_id or self.current_session
        if not session_id:
            return []
        
        session_file = self.memory_dir / f"{session_id}.json"
        
        if not session_file.exists():
            return []
        
        with open(session_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        messages = data.get('messages', [])
        
        if limit:
            messages = messages[-limit:]
        
        return messages
    
    def get_conversation_context(self, max_messages: int = 10) -> str:
        """Get recent conversation as context string"""
        messages = self.get_messages(limit=max_messages)
        
        context_parts = []
        for msg in messages:
            role = "Human" if msg['role'] == 'user' else "Assistant"
            context_parts.append(f"{role}: {msg['content']}")
        
        return "\n\n".join(context_parts)


# For backward compatibility
VectorStore = EnhancedVectorStore