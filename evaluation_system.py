"""
📊 RAG Evaluation System
Comprehensive metrics for retrieval and generation quality
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import json


class RAGEvaluator:
    """
    Comprehensive evaluation system for RAG pipelines
    """
    
    def __init__(self):
        """Initialize evaluator with metrics"""
        self.metrics_history = []
    
    def evaluate_retrieval(self, 
                          query: str,
                          retrieved_docs: List[Dict],
                          relevant_docs: List[str] = None,
                          k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, float]:
        """
        Evaluate retrieval quality
        
        Args:
            query: Search query
            retrieved_docs: Retrieved documents
            relevant_docs: Ground truth relevant document IDs (if available)
            k_values: K values for Precision@K and Recall@K
            
        Returns:
            Dictionary with retrieval metrics
        """
        metrics = {}
        
        if relevant_docs:
            # Get retrieved doc IDs
            retrieved_ids = [doc.get('doc_id', '') for doc in retrieved_docs]
            
            # Precision@K and Recall@K
            for k in k_values:
                precision_k = self.precision_at_k(retrieved_ids[:k], relevant_docs)
                recall_k = self.recall_at_k(retrieved_ids[:k], relevant_docs)
                
                metrics[f'precision@{k}'] = precision_k
                metrics[f'recall@{k}'] = recall_k
                
                # F1@K
                if precision_k + recall_k > 0:
                    metrics[f'f1@{k}'] = 2 * (precision_k * recall_k) / (precision_k + recall_k)
                else:
                    metrics[f'f1@{k}'] = 0.0
            
            # MRR (Mean Reciprocal Rank)
            metrics['mrr'] = self.mean_reciprocal_rank(retrieved_ids, relevant_docs)
            
            # NDCG (Normalized Discounted Cumulative Gain)
            metrics['ndcg@10'] = self.ndcg_at_k(retrieved_ids, relevant_docs, k=10)
        
        # Coverage and Diversity (no ground truth needed)
        metrics['num_retrieved'] = len(retrieved_docs)
        metrics['diversity'] = self.calculate_diversity(retrieved_docs)
        
        return metrics
    
    def evaluate_generation(self,
                          query: str,
                          generated_answer: str,
                          reference_answer: str = None,
                          sources: List[Dict] = None) -> Dict[str, Any]:
        """
        Evaluate generated answer quality
        
        Args:
            query: User query
            generated_answer: Generated answer
            reference_answer: Ground truth answer (if available)
            sources: Source documents used
            
        Returns:
            Dictionary with generation metrics
        """
        metrics = {}
        
        # Length metrics
        metrics['answer_length'] = len(generated_answer)
        metrics['answer_words'] = len(generated_answer.split())
        
        if reference_answer:
            # BLEU Score (requires nltk)
            try:
                from nltk.translate.bleu_score import sentence_bleu
                reference_tokens = [reference_answer.split()]
                generated_tokens = generated_answer.split()
                metrics['bleu'] = sentence_bleu(reference_tokens, generated_tokens)
            except:
                metrics['bleu'] = None
            
            # ROUGE Score (requires rouge)
            try:
                from rouge import Rouge
                rouge = Rouge()
                scores = rouge.get_scores(generated_answer, reference_answer)[0]
                metrics['rouge-1'] = scores['rouge-1']['f']
                metrics['rouge-2'] = scores['rouge-2']['f']
                metrics['rouge-l'] = scores['rouge-l']['f']
            except:
                metrics['rouge-1'] = None
                metrics['rouge-2'] = None
                metrics['rouge-l'] = None
        
        # Faithfulness (answer supported by sources)
        if sources:
            metrics['faithfulness'] = self.check_faithfulness(generated_answer, sources)
        
        # Relevance to query
        metrics['relevance'] = self.check_relevance(query, generated_answer)
        
        # Completeness (basic heuristic)
        metrics['completeness_score'] = self.estimate_completeness(generated_answer)
        
        return metrics
    
    def evaluate_end_to_end(self,
                           query: str,
                           generated_answer: str,
                           retrieved_docs: List[Dict],
                           reference_answer: str = None,
                           relevant_doc_ids: List[str] = None) -> Dict[str, Any]:
        """
        Complete end-to-end evaluation
        
        Args:
            query: User query
            generated_answer: Generated answer
            retrieved_docs: Retrieved documents
            reference_answer: Ground truth answer
            relevant_doc_ids: Ground truth relevant docs
            
        Returns:
            Comprehensive metrics dictionary
        """
        metrics = {
            'query': query,
            'timestamp': self._get_timestamp()
        }
        
        # Retrieval metrics
        retrieval_metrics = self.evaluate_retrieval(
            query, 
            retrieved_docs, 
            relevant_doc_ids
        )
        metrics['retrieval'] = retrieval_metrics
        
        # Generation metrics
        generation_metrics = self.evaluate_generation(
            query,
            generated_answer,
            reference_answer,
            retrieved_docs
        )
        metrics['generation'] = generation_metrics
        
        # Overall score (weighted combination)
        if reference_answer and relevant_doc_ids:
            retrieval_score = retrieval_metrics.get('f1@5', 0.5)
            generation_score = generation_metrics.get('rouge-l', 0.5) or 0.5
            metrics['overall_score'] = 0.4 * retrieval_score + 0.6 * generation_score
        
        # Store in history
        self.metrics_history.append(metrics)
        
        return metrics
    
    # Helper metric functions
    
    def precision_at_k(self, retrieved: List[str], relevant: List[str], k: int = None) -> float:
        """Calculate Precision@K"""
        if k:
            retrieved = retrieved[:k]
        
        if not retrieved:
            return 0.0
        
        relevant_set = set(relevant)
        retrieved_set = set(retrieved)
        
        true_positives = len(relevant_set & retrieved_set)
        
        return true_positives / len(retrieved)
    
    def recall_at_k(self, retrieved: List[str], relevant: List[str], k: int = None) -> float:
        """Calculate Recall@K"""
        if k:
            retrieved = retrieved[:k]
        
        if not relevant:
            return 0.0
        
        relevant_set = set(relevant)
        retrieved_set = set(retrieved)
        
        true_positives = len(relevant_set & retrieved_set)
        
        return true_positives / len(relevant)
    
    def mean_reciprocal_rank(self, retrieved: List[str], relevant: List[str]) -> float:
        """Calculate Mean Reciprocal Rank (MRR)"""
        for i, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                return 1.0 / i
        return 0.0
    
    def ndcg_at_k(self, retrieved: List[str], relevant: List[str], k: int = 10) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain
        """
        retrieved = retrieved[:k]
        
        # Create relevance scores (1 if relevant, 0 otherwise)
        relevance_scores = [1 if doc_id in relevant else 0 for doc_id in retrieved]
        
        # DCG
        dcg = sum(
            (2**rel - 1) / np.log2(i + 2)
            for i, rel in enumerate(relevance_scores)
        )
        
        # Ideal DCG
        ideal_relevance = sorted(relevance_scores, reverse=True)
        idcg = sum(
            (2**rel - 1) / np.log2(i + 2)
            for i, rel in enumerate(ideal_relevance)
        )
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def calculate_diversity(self, documents: List[Dict]) -> float:
        """
        Calculate diversity of retrieved documents
        Uses simple lexical diversity
        """
        if not documents:
            return 0.0
        
        all_words = set()
        total_words = 0
        
        for doc in documents:
            text = doc.get('document', '')
            words = text.lower().split()
            all_words.update(words)
            total_words += len(words)
        
        if total_words == 0:
            return 0.0
        
        # Diversity = unique words / total words
        return len(all_words) / total_words
    
    def check_faithfulness(self, answer: str, sources: List[Dict], threshold: float = 0.5) -> float:
        """
        Check if answer is faithful to sources
        Simple overlap-based measure
        """
        if not sources:
            return 0.0
        
        answer_words = set(answer.lower().split())
        
        # Combine all source texts
        source_words = set()
        for source in sources:
            source_text = source.get('document', '')
            source_words.update(source_text.lower().split())
        
        if not answer_words:
            return 0.0
        
        # Calculate overlap
        overlap = len(answer_words & source_words)
        faithfulness = overlap / len(answer_words)
        
        return faithfulness
    
    def check_relevance(self, query: str, answer: str) -> float:
        """
        Check if answer is relevant to query
        Simple keyword overlap measure
        """
        query_words = set(query.lower().split())
        answer_words = set(answer.lower().split())
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words & answer_words)
        relevance = overlap / len(query_words)
        
        return min(relevance, 1.0)
    
    def estimate_completeness(self, answer: str) -> float:
        """
        Estimate answer completeness
        Based on length and structure heuristics
        """
        score = 0.0
        
        # Length score
        word_count = len(answer.split())
        if word_count >= 50:
            score += 0.4
        elif word_count >= 20:
            score += 0.2
        
        # Structure score (has multiple sentences)
        sentence_count = answer.count('.') + answer.count('!') + answer.count('?')
        if sentence_count >= 3:
            score += 0.3
        elif sentence_count >= 2:
            score += 0.15
        
        # Has examples or evidence (contains "for example", numbers, etc.)
        if any(phrase in answer.lower() for phrase in ['for example', 'such as', 'including']):
            score += 0.15
        
        # Has citations or references
        if 'according to' in answer.lower() or 'source' in answer.lower():
            score += 0.15
        
        return min(score, 1.0)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def get_average_metrics(self) -> Dict[str, float]:
        """Calculate average metrics from history"""
        if not self.metrics_history:
            return {}
        
        avg_metrics = defaultdict(list)
        
        for entry in self.metrics_history:
            # Retrieval metrics
            for key, value in entry.get('retrieval', {}).items():
                if isinstance(value, (int, float)):
                    avg_metrics[f'avg_retrieval_{key}'].append(value)
            
            # Generation metrics
            for key, value in entry.get('generation', {}).items():
                if isinstance(value, (int, float)) and value is not None:
                    avg_metrics[f'avg_generation_{key}'].append(value)
        
        # Calculate averages
        final_metrics = {}
        for key, values in avg_metrics.items():
            if values:
                final_metrics[key] = sum(values) / len(values)
        
        return final_metrics
    
    def export_metrics(self, filepath: str):
        """Export metrics history to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'metrics_history': self.metrics_history,
                'average_metrics': self.get_average_metrics()
            }, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Metrics exported to {filepath}")
    
    def generate_report(self) -> str:
        """Generate a text report of evaluation results"""
        if not self.metrics_history:
            return "No evaluation data available."
        
        avg_metrics = self.get_average_metrics()
        
        report = []
        report.append("=" * 60)
        report.append("📊 RAG EVALUATION REPORT")
        report.append("=" * 60)
        report.append(f"\nTotal Evaluations: {len(self.metrics_history)}\n")
        
        report.append("### RETRIEVAL METRICS (Average)")
        report.append("-" * 40)
        for key, value in sorted(avg_metrics.items()):
            if 'retrieval' in key:
                metric_name = key.replace('avg_retrieval_', '')
                report.append(f"  {metric_name:20s}: {value:.4f}")
        
        report.append("\n### GENERATION METRICS (Average)")
        report.append("-" * 40)
        for key, value in sorted(avg_metrics.items()):
            if 'generation' in key:
                metric_name = key.replace('avg_generation_', '')
                report.append(f"  {metric_name:20s}: {value:.4f}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)


class PerformanceMonitor:
    """
    Monitor system performance in real-time
    """
    
    def __init__(self):
        """Initialize performance monitor"""
        self.query_logs = []
        self.latency_logs = []
        self.error_logs = []
    
    def log_query(self, 
                  query: str, 
                  response_time: float, 
                  num_retrieved: int,
                  success: bool = True,
                  error: str = None):
        """
        Log a query execution
        
        Args:
            query: User query
            response_time: Time taken in seconds
            num_retrieved: Number of documents retrieved
            success: Whether query succeeded
            error: Error message if failed
        """
        log_entry = {
            'timestamp': self._get_timestamp(),
            'query': query,
            'query_length': len(query),
            'response_time': response_time,
            'num_retrieved': num_retrieved,
            'success': success
        }
        
        if error:
            log_entry['error'] = error
            self.error_logs.append(log_entry)
        
        self.query_logs.append(log_entry)
        self.latency_logs.append(response_time)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.query_logs:
            return {
                'total_queries': 0,
                'avg_latency': 0,
                'success_rate': 0
            }
        
        successful = sum(1 for log in self.query_logs if log['success'])
        
        stats = {
            'total_queries': len(self.query_logs),
            'successful_queries': successful,
            'failed_queries': len(self.error_logs),
            'success_rate': successful / len(self.query_logs),
            'avg_latency_ms': np.mean(self.latency_logs) * 1000,
            'median_latency_ms': np.median(self.latency_logs) * 1000,
            'p95_latency_ms': np.percentile(self.latency_logs, 95) * 1000,
            'p99_latency_ms': np.percentile(self.latency_logs, 99) * 1000,
            'min_latency_ms': np.min(self.latency_logs) * 1000,
            'max_latency_ms': np.max(self.latency_logs) * 1000,
        }
        
        return stats
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def generate_performance_report(self) -> str:
        """Generate performance report"""
        stats = self.get_statistics()
        
        report = []
        report.append("=" * 60)
        report.append("⚡ PERFORMANCE REPORT")
        report.append("=" * 60)
        
        report.append(f"\nTotal Queries: {stats['total_queries']}")
        report.append(f"Success Rate: {stats['success_rate']:.1%}")
        
        report.append("\n### LATENCY STATISTICS")
        report.append("-" * 40)
        report.append(f"  Average:  {stats['avg_latency_ms']:.2f} ms")
        report.append(f"  Median:   {stats['median_latency_ms']:.2f} ms")
        report.append(f"  P95:      {stats['p95_latency_ms']:.2f} ms")
        report.append(f"  P99:      {stats['p99_latency_ms']:.2f} ms")
        report.append(f"  Min:      {stats['min_latency_ms']:.2f} ms")
        report.append(f"  Max:      {stats['max_latency_ms']:.2f} ms")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)