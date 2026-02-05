"""
🔍 Advanced Hybrid Retrieval System - FULLY FIXED VERSION
Combines BM25 (keyword) + Vector Search (semantic) + Reranking
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import re

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("⚠️ Warning: rank-bm25 not installed. Run: pip install rank-bm25")

try:
    from sentence_transformers import CrossEncoder
    CROSSENCODER_AVAILABLE = True
except ImportError:
    CROSSENCODER_AVAILABLE = False
    print("⚠️ Warning: CrossEncoder not available")


class HybridRetriever:
    """
    Advanced hybrid retrieval combining multiple search methods
    """
    
    def __init__(self, vector_store=None):
        """
        Initialize hybrid retriever
        
        Args:
            vector_store: VectorStore instance for semantic search
        """
        self.vector_store = vector_store
        self.bm25_index = None
        self.documents = []
        self.document_ids = []
        self.metadatas = []
        
        # Initialize reranker if available
        if CROSSENCODER_AVAILABLE:
            try:
                # Using a lightweight cross-encoder model
                self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
                self.reranker_available = True
            except Exception as e:
                print(f"⚠️ Reranker initialization failed: {e}")
                self.reranker_available = False
        else:
            self.reranker_available = False
    
    def index_documents(self, 
                       documents: List[str], 
                       doc_ids: List[str] = None,
                       metadatas: List[Dict] = None):
        """
        Index documents for BM25 search
        
        Args:
            documents: List of document texts
            doc_ids: List of document IDs
            metadatas: List of metadata dicts
        """
        self.documents = documents
        self.document_ids = doc_ids or [f"doc_{i}" for i in range(len(documents))]
        self.metadatas = metadatas or [{} for _ in documents]
        
        if BM25_AVAILABLE and documents:
            # Tokenize documents for BM25
            tokenized_docs = [self._tokenize(doc) for doc in documents]
            self.bm25_index = BM25Okapi(tokenized_docs)
            print(f"✅ Indexed {len(documents)} documents for BM25 search")
        else:
            print("⚠️ BM25 not available or no documents to index")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        # Convert to lowercase and split on non-alphanumeric
        tokens = re.findall(r'\w+', text.lower())
        return tokens
    
    def hybrid_search(self, 
                     query: str, 
                     top_k: int = 10,
                     bm25_weight: float = 0.4,
                     vector_weight: float = 0.6,
                     rerank: bool = True) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining BM25 and vector search
        
        Args:
            query: Search query
            top_k: Number of results to return
            bm25_weight: Weight for BM25 scores (0-1)
            vector_weight: Weight for vector scores (0-1)
            rerank: Whether to rerank results with cross-encoder
            
        Returns:
            List of search results with scores and metadata
        """
        results = []
        
        # Step 1: BM25 Search (keyword-based)
        bm25_results = self._bm25_search(query, top_k * 2) if BM25_AVAILABLE else []
        
        # Step 2: Vector Search (semantic)
        vector_results = self._vector_search(query, top_k * 2) if self.vector_store else []
        
        # Step 3: Reciprocal Rank Fusion (RRF)
        if bm25_results and vector_results:
            results = self._reciprocal_rank_fusion(
                bm25_results, 
                vector_results,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
                k=top_k * 2
            )
        elif bm25_results:
            results = bm25_results
        elif vector_results:
            results = vector_results
        
        # Step 4: Reranking with CrossEncoder (optional but recommended)
        if rerank and self.reranker_available and results:
            results = self._rerank_results(query, results, top_k=top_k)
        else:
            results = results[:top_k]
        
        return results
    
    def _bm25_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """BM25 keyword search"""
        if not self.bm25_index or not self.documents:
            return []
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # Get top k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include docs with positive score
                results.append({
                    'document': self.documents[idx],
                    'doc_id': self.document_ids[idx],
                    'metadata': self.metadatas[idx],
                    'bm25_score': float(scores[idx]),
                    'search_method': 'bm25'
                })
        
        return results
    
    def _vector_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Vector similarity search"""
        if not self.vector_store:
            return []
        
        # Try both n_results and top_k for compatibility
        try:
            results = self.vector_store.search(query, top_k=top_k)
        except:
            try:
                results = self.vector_store.search(query, n_results=top_k)
            except:
                return []
        
        # Format results
        formatted_results = []
        for result in results:
            # Convert distance to similarity score (1 - distance for cosine)
            similarity = 1.0 - (result.get('distance', 0) if result.get('distance') else 0)
            
            formatted_results.append({
                'document': result.get('document', result.get('text', result.get('content', ''))),
                'doc_id': result.get('id', ''),
                'metadata': result.get('metadata', {}),
                'vector_score': float(similarity),
                'search_method': 'vector'
            })
        
        return formatted_results
    
    def _reciprocal_rank_fusion(self, 
                                bm25_results: List[Dict], 
                                vector_results: List[Dict],
                                bm25_weight: float = 0.5,
                                vector_weight: float = 0.5,
                                k: int = 60) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion (RRF) - combines rankings from multiple sources
        
        RRF Score = Σ (weight / (k + rank))
        
        Args:
            bm25_results: Results from BM25 search
            vector_results: Results from vector search
            bm25_weight: Weight for BM25 scores
            vector_weight: Weight for vector scores
            k: Constant for RRF (usually 60)
            
        Returns:
            Fused and ranked results
        """
        # Create doc_id to full result mapping
        all_docs = {}
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, 1):
            doc_id = result['doc_id']
            if doc_id not in all_docs:
                all_docs[doc_id] = result.copy()
                all_docs[doc_id]['rrf_score'] = 0
            all_docs[doc_id]['rrf_score'] += bm25_weight / (k + rank)
            all_docs[doc_id]['bm25_rank'] = rank
        
        # Process Vector results
        for rank, result in enumerate(vector_results, 1):
            doc_id = result['doc_id']
            if doc_id not in all_docs:
                all_docs[doc_id] = result.copy()
                all_docs[doc_id]['rrf_score'] = 0
            all_docs[doc_id]['rrf_score'] += vector_weight / (k + rank)
            all_docs[doc_id]['vector_rank'] = rank
        
        # Sort by RRF score
        ranked_results = sorted(
            all_docs.values(),
            key=lambda x: x['rrf_score'],
            reverse=True
        )
        
        return ranked_results
    
    def _rerank_results(self, 
                       query: str, 
                       results: List[Dict], 
                       top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Rerank results using cross-encoder
        
        Args:
            query: Original query
            results: Initial results to rerank
            top_k: Number of top results to return
            
        Returns:
            Reranked results
        """
        if not self.reranker_available or not results:
            return results[:top_k]
        
        try:
            # Prepare query-document pairs
            pairs = [[query, r['document']] for r in results]
            
            # Get reranking scores
            rerank_scores = self.reranker.predict(pairs)
            
            # Add rerank scores to results
            for i, result in enumerate(results):
                result['rerank_score'] = float(rerank_scores[i])
            
            # Sort by rerank score
            reranked = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
            
            return reranked[:top_k]
        
        except Exception as e:
            print(f"⚠️ Reranking failed: {e}")
            return results[:top_k]


class QueryDecomposer:
    """
    Decomposes complex queries into simpler sub-queries
    """
    
    def __init__(self, ai_engine=None):
        """
        Initialize query decomposer
        
        Args:
            ai_engine: AI engine instance for generating sub-queries (optional)
        """
        self.ai_engine = ai_engine
    
    def decompose(self, query: str, max_subqueries: int = 4) -> List[str]:
        """
        Break complex query into simpler sub-queries
        
        Args:
            query: Complex user query
            max_subqueries: Maximum number of sub-queries
            
        Returns:
            List of sub-queries
        """
        # Detect if query is complex enough to decompose
        if not self._is_complex_query(query):
            return [query]  # Return original if simple
        
        # If no AI engine, return original query
        if not self.ai_engine:
            return [query]
        
        prompt = f"""Break this complex question into {max_subqueries} simpler, focused sub-questions that together would answer the main question.

Main Question: {query}

Return ONLY the sub-questions, one per line, numbered 1-{max_subqueries}.
Each sub-question should be specific and answerable independently.

Sub-questions:"""
        
        try:
            response = self.ai_engine.chat(
                message=prompt,
                system_prompt="You are an expert at analyzing and decomposing complex questions.",
                temperature=0.3
            )
            
            # Parse sub-queries from response
            sub_queries = self._parse_subqueries(response)
            
            # Include original query as well
            all_queries = [query] + sub_queries
            
            return all_queries[:max_subqueries + 1]
        
        except Exception as e:
            print(f"⚠️ Query decomposition failed: {e}")
            return [query]
    
    def _is_complex_query(self, query: str) -> bool:
        """Check if query is complex enough to decompose"""
        # Simple heuristics
        complexity_indicators = [
            len(query.split()) > 15,  # Long query
            'and' in query.lower(),
            'compare' in query.lower(),
            'difference between' in query.lower(),
            'how' in query.lower() and 'why' in query.lower(),
            query.count('?') > 1,  # Multiple questions
        ]
        
        return sum(complexity_indicators) >= 2
    
    def _parse_subqueries(self, response: str) -> List[str]:
        """Parse sub-queries from AI response"""
        lines = response.strip().split('\n')
        sub_queries = []
        
        for line in lines:
            # Remove numbering (1., 2., etc.)
            line = re.sub(r'^\d+[\.\)]\s*', '', line.strip())
            
            # Remove markdown formatting
            line = re.sub(r'^\*+\s*|\*+$', '', line)
            
            if line and len(line) > 10:  # Valid sub-query
                sub_queries.append(line)
        
        return sub_queries


class ContextualCompressor:
    """
    Compresses retrieved context to keep only relevant parts
    """
    
    def __init__(self, ai_engine=None):
        """
        Initialize contextual compressor
        
        Args:
            ai_engine: AI engine for intelligent compression (optional)
        """
        self.ai_engine = ai_engine
    
    def compress(self, 
                query: str, 
                documents: List[str], 
                target_length: int = 2000,
                method: str = 'extractive') -> str:
        """
        Compress documents to keep only relevant parts
        
        Args:
            query: User query
            documents: List of retrieved documents
            target_length: Target length in characters
            method: 'extractive' or 'abstractive'
            
        Returns:
            Compressed context
        """
        if method == 'extractive':
            return self._extractive_compression(query, documents, target_length)
        elif method == 'abstractive' and self.ai_engine:
            return self._abstractive_compression(query, documents, target_length)
        else:
            # Fallback: simple truncation
            combined = "\n\n".join(documents)
            return combined[:target_length]
    
    def _extractive_compression(self, 
                               query: str, 
                               documents: List[str], 
                               target_length: int) -> str:
        """Extract most relevant sentences"""
        try:
            from sentence_transformers import SentenceTransformer, util
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
        except:
            # Fallback to simple compression
            combined = "\n\n".join(documents)
            return combined[:target_length]
        
        # Split into sentences
        all_sentences = []
        for doc in documents:
            sentences = [s.strip() for s in doc.split('.') if len(s.strip()) > 20]
            all_sentences.extend(sentences)
        
        if not all_sentences:
            return ""
        
        # Embed query and sentences
        query_embedding = embedder.encode(query, convert_to_tensor=True)
        sentence_embeddings = embedder.encode(all_sentences, convert_to_tensor=True)
        
        # Calculate similarities
        similarities = util.cos_sim(query_embedding, sentence_embeddings)[0]
        
        # Sort by similarity
        ranked_indices = similarities.argsort(descending=True)
        
        # Select top sentences until target length
        compressed_parts = []
        current_length = 0
        
        for idx in ranked_indices:
            sentence = all_sentences[idx]
            if current_length + len(sentence) <= target_length:
                compressed_parts.append(sentence)
                current_length += len(sentence)
            else:
                break
        
        return ". ".join(compressed_parts) + "."
    
    def _abstractive_compression(self, 
                                query: str, 
                                documents: List[str], 
                                target_length: int) -> str:
        """AI-powered abstractive compression"""
        if not self.ai_engine:
            combined = "\n\n".join(documents)
            return combined[:target_length]
        
        combined_docs = "\n\n".join(documents)
        
        prompt = f"""Given this query: "{query}"

Extract and summarize ONLY the parts of the following text that are relevant to answering the query.
Keep it under {target_length} characters while preserving key information.

Text:
{combined_docs[:4000]}  # Limit input

Relevant Summary:"""
        
        try:
            response = self.ai_engine.chat(
                message=prompt,
                system_prompt="You are an expert at extracting relevant information.",
                temperature=0.2,
                max_tokens=target_length // 3
            )
            return response
        except:
            return combined_docs[:target_length]


# Helper function for easy usage
def create_hybrid_retriever(vector_store=None):
    """
    Create a hybrid retriever instance
    
    Args:
        vector_store: VectorStore instance
        
    Returns:
        HybridRetriever instance
    """
    return HybridRetriever(vector_store=vector_store)