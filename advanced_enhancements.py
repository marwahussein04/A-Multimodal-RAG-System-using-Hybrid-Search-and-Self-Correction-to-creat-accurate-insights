"""
🎯 Advanced Enhancements for VerifAI
تحسينات متقدمة: Query Rewriting, Multi-Query, Citations, Explanations
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from collections import defaultdict
import re


class QueryEnhancer:
    """
    Query enhancement system for better retrieval
    نظام تحسين الاستعلامات لنتائج أفضل
    """
    
    def __init__(self, ai_engine):
        """
        Initialize query enhancer
        
        Args:
            ai_engine: AI engine for query processing
        """
        self.ai_engine = ai_engine
        self.query_history = []
    
    def rewrite_query(self, query: str, context: str = "") -> str:
        """
        Rewrite query for better retrieval
        
        Args:
            query: Original query
            context: Optional conversation context
            
        Returns:
            Rewritten query
        """
        prompt = f"""Rewrite this query to be more specific and searchable for document retrieval.

Original Query: {query}
{f"Context: {context}" if context else ""}

Requirements:
- Make it more specific
- Add relevant keywords
- Keep it concise (1-2 sentences)
- Focus on key concepts

Rewritten Query:"""
        
        try:
            rewritten = self.ai_engine.chat(
                message=prompt,
                system_prompt="You are a query optimization expert. Rewrite queries for better document search.",
                temperature=0.3,
                max_tokens=150
            ).strip()
            
            self.query_history.append({
                'original': query,
                'rewritten': rewritten,
                'timestamp': datetime.now()
            })
            
            return rewritten
        except:
            return query
    
    def generate_multi_queries(self, query: str, n_queries: int = 3) -> List[str]:
        """
        Generate multiple query variants
        
        Args:
            query: Original query
            n_queries: Number of variants to generate
            
        Returns:
            List of query variants
        """
        prompt = f"""Generate {n_queries} different ways to ask this question for document search.

Original Question: {query}

Requirements:
- Each variant should focus on different aspects
- Use different keywords and phrasings
- Keep each variant concise
- Make them complementary

Generate {n_queries} query variants (one per line):"""
        
        try:
            response = self.ai_engine.chat(
                message=prompt,
                system_prompt="You generate diverse query formulations for better search coverage.",
                temperature=0.7,
                max_tokens=200
            )
            
            queries = [q.strip() for q in response.split('\n') if q.strip()]
            # Remove numbering if present
            queries = [re.sub(r'^\d+[\.\)]\s*', '', q) for q in queries]
            
            return queries[:n_queries]
        except:
            return [query]
    
    def expand_query_with_synonyms(self, query: str) -> str:
        """
        Expand query with synonyms and related terms
        
        Args:
            query: Original query
            
        Returns:
            Expanded query
        """
        prompt = f"""Expand this query with relevant synonyms and related terms:

Query: {query}

Add 3-5 relevant synonyms or related terms that would help find relevant documents.
Format: original query + (synonym1, synonym2, related_term1)

Expanded Query:"""
        
        try:
            expanded = self.ai_engine.chat(
                message=prompt,
                system_prompt="You expand queries with synonyms for better search.",
                temperature=0.4,
                max_tokens=100
            ).strip()
            
            return expanded
        except:
            return query


class SourceCitationSystem:
    """
    Automatic source citation system
    نظام الاستشهاد التلقائي بالمصادر
    """
    
    def __init__(self, ai_engine):
        """
        Initialize citation system
        
        Args:
            ai_engine: AI engine
        """
        self.ai_engine = ai_engine
        self.citation_style = "numbered"  # numbered, author-date, footnote
    
    def add_citations(self, 
                     answer: str, 
                     documents: List[Dict],
                     style: str = "numbered") -> str:
        """
        Add citations to answer
        
        Args:
            answer: Generated answer
            documents: Source documents
            style: Citation style (numbered, author-date, footnote)
            
        Returns:
            Answer with citations
        """
        if not documents:
            return answer
        
        # Build citations list
        citations = self._build_citations_list(documents, style)
        
        # Add citations to answer
        if style == "numbered":
            answer = self._add_numbered_citations(answer, documents)
        elif style == "author-date":
            answer = self._add_author_date_citations(answer, documents)
        elif style == "footnote":
            answer = self._add_footnote_citations(answer, documents)
        
        # Append citations list
        answer += "\n\n" + citations
        
        return answer
    
    def _build_citations_list(self, documents: List[Dict], style: str) -> str:
        """Build formatted citations list"""
        citations = ["**📚 Sources:**\n"]
        
        for i, doc in enumerate(documents[:5], 1):
            metadata = doc.get('metadata', {})
            filename = metadata.get('filename', 'Unknown Source')
            page = metadata.get('page', None)
            
            if style == "numbered":
                citation = f"[{i}] {filename}"
                if page:
                    citation += f" (Page {page})"
            elif style == "author-date":
                author = metadata.get('author', 'Unknown')
                year = metadata.get('year', 'n.d.')
                citation = f"[{i}] {author} ({year}). {filename}"
            else:
                citation = f"[{i}] {filename}"
            
            citations.append(citation)
        
        return "\n".join(citations)
    
    def _add_numbered_citations(self, answer: str, documents: List[Dict]) -> str:
        """Add numbered citations [1], [2], etc."""
        # For now, add citations at the end of sentences mentioning key terms
        return answer  # Placeholder - would need NLP to identify claims
    
    def _add_author_date_citations(self, answer: str, documents: List[Dict]) -> str:
        """Add author-date citations (Smith, 2023)"""
        return answer  # Placeholder
    
    def _add_footnote_citations(self, answer: str, documents: List[Dict]) -> str:
        """Add footnote citations"""
        return answer  # Placeholder
    
    def generate_bibliography(self, documents: List[Dict]) -> str:
        """
        Generate formal bibliography
        
        Args:
            documents: List of source documents
            
        Returns:
            Formatted bibliography
        """
        bibliography = ["## Bibliography\n"]
        
        for doc in documents:
            metadata = doc.get('metadata', {})
            filename = metadata.get('filename', 'Unknown')
            author = metadata.get('author', 'Unknown Author')
            year = metadata.get('year', 'n.d.')
            title = metadata.get('title', filename)
            
            entry = f"- {author} ({year}). *{title}*."
            bibliography.append(entry)
        
        return "\n".join(bibliography)


class AnswerExplainer:
    """
    Answer explanation system
    نظام شرح الإجابات والاستدلال
    """
    
    def __init__(self, ai_engine):
        """
        Initialize explainer
        
        Args:
            ai_engine: AI engine
        """
        self.ai_engine = ai_engine
    
    def explain_reasoning(self, 
                         query: str, 
                         answer: str, 
                         documents: List[Dict]) -> str:
        """
        Explain reasoning behind answer
        
        Args:
            query: User question
            answer: Generated answer
            documents: Source documents
            
        Returns:
            Explanation of reasoning
        """
        docs_summary = "\n".join([
            f"- {doc.get('metadata', {}).get('filename', 'Doc')}: {doc.get('text', '')[:100]}..."
            for doc in documents[:3]
        ])
        
        prompt = f"""Explain your reasoning for this answer.

Question: {query}

Answer: {answer}

Sources Used:
{docs_summary}

Provide a brief explanation (3-4 sentences) of:
1. How you arrived at this answer
2. Which sources were most relevant
3. What key information you used

Reasoning:"""
        
        try:
            reasoning = self.ai_engine.chat(
                message=prompt,
                system_prompt="You explain your reasoning clearly and concisely.",
                temperature=0.5,
                max_tokens=300
            )
            
            return f"**💭 Reasoning:**\n{reasoning}"
        except:
            return ""
    
    def identify_key_facts(self, answer: str, documents: List[Dict]) -> List[str]:
        """
        Identify key facts used in answer
        
        Args:
            answer: Generated answer
            documents: Source documents
            
        Returns:
            List of key facts
        """
        prompt = f"""Identify the key facts used in this answer.

Answer: {answer}

List 3-5 key facts or data points that support this answer.
Format: one fact per line, starting with "- "

Key Facts:"""
        
        try:
            response = self.ai_engine.chat(
                message=prompt,
                system_prompt="You identify key supporting facts.",
                temperature=0.3,
                max_tokens=200
            )
            
            facts = [line.strip() for line in response.split('\n') if line.strip().startswith('-')]
            return facts
        except:
            return []
    
    def generate_follow_up_questions(self, query: str, answer: str) -> List[str]:
        """
        Generate relevant follow-up questions
        
        Args:
            query: Original query
            answer: Generated answer
            
        Returns:
            List of follow-up questions
        """
        prompt = f"""Based on this Q&A, suggest 3 relevant follow-up questions.

Question: {query}
Answer: {answer}

Generate 3 natural follow-up questions (one per line):"""
        
        try:
            response = self.ai_engine.chat(
                message=prompt,
                system_prompt="You suggest helpful follow-up questions.",
                temperature=0.7,
                max_tokens=150
            )
            
            questions = [q.strip() for q in response.split('\n') if q.strip()]
            questions = [re.sub(r'^\d+[\.\)]\s*', '', q) for q in questions]
            
            return questions[:3]
        except:
            return []


class SemanticCache:
    """
    Semantic caching system for similar queries
    نظام تخزين ذكي للاستعلامات المتشابهة
    """
    
    def __init__(self, threshold: float = 0.85):
        """
        Initialize semantic cache
        
        Args:
            threshold: Similarity threshold (0-1)
        """
        self.cache = {}
        self.threshold = threshold
        self.hits = 0
        self.misses = 0
        
        try:
            from sentence_transformers import SentenceTransformer
            self.embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.available = True
        except:
            self.available = False
            print("⚠️ Semantic cache not available (sentence-transformers not installed)")
    
    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Get cached result for similar query
        
        Args:
            query: Query to search for
            
        Returns:
            Cached result if found, None otherwise
        """
        if not self.available or not self.cache:
            self.misses += 1
            return None
        
        query_emb = self.embeddings_model.encode(query)
        
        best_match = None
        best_similarity = 0.0
        
        for cached_query, cached_data in self.cache.items():
            cached_emb = cached_data['embedding']
            
            # Calculate cosine similarity
            similarity = np.dot(query_emb, cached_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(cached_emb)
            )
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = cached_data
        
        if best_similarity >= self.threshold:
            self.hits += 1
            return best_match['result']
        
        self.misses += 1
        return None
    
    def set(self, query: str, result: Any):
        """
        Add query and result to cache
        
        Args:
            query: Query
            result: Result to cache
        """
        if not self.available:
            return
        
        query_emb = self.embeddings_model.encode(query)
        
        self.cache[query] = {
            'embedding': query_emb,
            'result': result,
            'timestamp': datetime.now()
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'cache_size': len(self.cache)
        }
    
    def clear(self):
        """Clear cache"""
        self.cache = {}
        self.hits = 0
        self.misses = 0


class QualityMetrics:
    """
    Track and analyze response quality metrics
    تتبع وتحليل جودة الإجابات
    """
    
    def __init__(self):
        """Initialize metrics tracker"""
        self.metrics = defaultdict(list)
        self.session_start = datetime.now()
    
    def add_metric(self, name: str, value: float):
        """
        Add metric value
        
        Args:
            name: Metric name
            value: Metric value
        """
        self.metrics[name].append({
            'value': value,
            'timestamp': datetime.now()
        })
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get metrics summary
        
        Returns:
            Dictionary with summary statistics
        """
        summary = {}
        
        for name, values in self.metrics.items():
            values_only = [v['value'] for v in values]
            
            if values_only:
                summary[name] = {
                    'mean': np.mean(values_only),
                    'std': np.std(values_only),
                    'min': np.min(values_only),
                    'max': np.max(values_only),
                    'count': len(values_only)
                }
        
        summary['session_duration'] = (datetime.now() - self.session_start).total_seconds()
        
        return summary
    
    def get_recent_trend(self, name: str, window: int = 10) -> str:
        """
        Get trend for recent metrics
        
        Args:
            name: Metric name
            window: Number of recent values to analyze
            
        Returns:
            Trend description (improving, declining, stable)
        """
        if name not in self.metrics or len(self.metrics[name]) < 2:
            return "insufficient_data"
        
        recent = [v['value'] for v in self.metrics[name][-window:]]
        
        if len(recent) < 2:
            return "insufficient_data"
        
        # Calculate trend
        x = np.arange(len(recent))
        coeffs = np.polyfit(x, recent, 1)
        slope = coeffs[0]
        
        if slope > 0.01:
            return "improving"
        elif slope < -0.01:
            return "declining"
        else:
            return "stable"
    
    def export_metrics(self) -> str:
        """
        Export metrics as formatted string
        
        Returns:
            Formatted metrics report
        """
        summary = self.get_summary()
        
        report = ["## Quality Metrics Report\n"]
        report.append(f"**Session Duration:** {summary.get('session_duration', 0):.0f}s\n")
        
        for name, stats in summary.items():
            if name != 'session_duration' and isinstance(stats, dict):
                trend = self.get_recent_trend(name)
                report.append(f"### {name}")
                report.append(f"- Mean: {stats['mean']:.3f}")
                report.append(f"- Std: {stats['std']:.3f}")
                report.append(f"- Range: [{stats['min']:.3f}, {stats['max']:.3f}]")
                report.append(f"- Count: {stats['count']}")
                report.append(f"- Trend: {trend}\n")
        
        return "\n".join(report)


# Example usage
if __name__ == "__main__":
    print("✅ Advanced Enhancements Ready")
    print("\nFeatures:")
    print("  - Query Enhancement (Rewriting, Multi-Query)")
    print("  - Source Citation System")
    print("  - Answer Explanation")
    print("  - Semantic Caching")
    print("  - Quality Metrics Tracking")
    