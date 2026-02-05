"""
🧠 Self-RAG System - FIXED VERSION
إصدار مصلح من Self-RAG مع تحسينات أساسية
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class RetrievalGrade(Enum):
    """Grades for retrieved documents"""
    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"
    PARTIALLY_RELEVANT = "partially_relevant"


class GenerationGrade(Enum):
    """Grades for generated answers"""
    SUPPORTED = "supported"
    NOT_SUPPORTED = "not_supported"
    PARTIALLY_SUPPORTED = "partially_supported"


class AnswerRelevance(Enum):
    """Answer relevance to question"""
    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"
    NEEDS_MORE = "needs_more"


class SelfRAGSystemFixed:
    """
    Fixed Self-RAG System with improved reliability
    
    Key Fixes:
    1. Better retrieval validation
    2. Smarter fallback mechanisms
    3. Improved grading logic
    4. Enhanced error handling
    """
    
    def __init__(self, ai_engine, vector_store, hybrid_retriever=None):
        self.ai_engine = ai_engine
        self.vector_store = vector_store
        self.hybrid_retriever = hybrid_retriever
        
        # Adjusted thresholds for better performance
        self.max_retries = 3
        self.confidence_threshold = 0.5  # Lowered from 0.7
        self.min_doc_length = 50  # Minimum characters for valid doc
        
        self.stats = {
            'total_queries': 0,
            'retrieval_grades': {'relevant': 0, 'not_relevant': 0, 'partially_relevant': 0},
            'generation_grades': {'supported': 0, 'not_supported': 0, 'partially_supported': 0},
            'answer_relevance': {'relevant': 0, 'not_relevant': 0, 'needs_more': 0},
            'retries': 0,
            'fallbacks_to_llm': 0,
            'successful_retrievals': 0,
            'empty_retrievals': 0
        }
    
    def process_query(self, 
                     query: str, 
                     use_hybrid: bool = True,
                     n_results: int = 5) -> Dict[str, Any]:
        """
        Process query with improved Self-RAG pipeline
        """
        self.stats['total_queries'] += 1
        
        result = {
            'query': query,
            'answer': '',
            'retrieval_grade': None,
            'generation_grade': None,
            'answer_relevance': None,
            'retrieved_docs': [],
            'confidence': 0.0,
            'used_documents': True,
            'retry_count': 0,
            'reasoning': []
        }
        
        # Step 1: Enhanced Retrieval with validation
        retrieved_docs = self._retrieve_with_validation(query, use_hybrid, n_results)
        
        if not retrieved_docs or len(retrieved_docs) == 0:
            # No documents found - enhanced fallback
            result['reasoning'].append("⚠️ No documents retrieved - using LLM knowledge")
            result['used_documents'] = False
            self.stats['empty_retrievals'] += 1
            
            # Generate answer from LLM knowledge
            result['answer'] = self._generate_from_llm(query)
            result['confidence'] = 0.3  # Low confidence without docs
            result['retrieval_grade'] = RetrievalGrade.NOT_RELEVANT.value
            
            return result
        
        result['retrieved_docs'] = retrieved_docs
        self.stats['successful_retrievals'] += 1
        
        # Step 2: Grade retrieved documents (more lenient)
        retrieval_grade = self._grade_retrieval_improved(query, retrieved_docs)
        result['retrieval_grade'] = retrieval_grade.value
        self.stats['retrieval_grades'][retrieval_grade.value] += 1
        
        # Step 3: Generate answer based on grade
        if retrieval_grade == RetrievalGrade.NOT_RELEVANT:
            # Try again with different parameters
            if result['retry_count'] < self.max_retries:
                result['retry_count'] += 1
                self.stats['retries'] += 1
                result['reasoning'].append(f"🔄 Retry {result['retry_count']}: Documents not relevant")
                
                # Retry with more results
                return self.process_query(query, use_hybrid, n_results + 3)
            else:
                # Fallback to LLM
                result['reasoning'].append("❌ Max retries reached - using LLM")
                result['answer'] = self._generate_from_llm(query)
                result['used_documents'] = False
                result['confidence'] = 0.4
                return result
        
        # Generate answer from documents
        result['answer'] = self._generate_answer(query, retrieved_docs)
        
        # Step 4: Check for hallucination (more balanced)
        generation_grade = self._grade_generation_improved(result['answer'], retrieved_docs)
        result['generation_grade'] = generation_grade.value
        self.stats['generation_grades'][generation_grade.value] += 1
        
        # Step 5: Check answer relevance (more lenient)
        answer_relevance = self._grade_answer_relevance_improved(query, result['answer'])
        result['answer_relevance'] = answer_relevance.value
        self.stats['answer_relevance'][answer_relevance.value] += 1
        
        # Calculate confidence (improved formula)
        result['confidence'] = self._calculate_confidence_improved(
            retrieval_grade, generation_grade, answer_relevance
        )
        
        # Add reasoning
        result['reasoning'].append(
            f"✅ Retrieved {len(retrieved_docs)} documents | "
            f"Grade: {retrieval_grade.value} | "
            f"Confidence: {result['confidence']:.0%}"
        )
        
        return result
    
    def _retrieve_with_validation(self, query: str, use_hybrid: bool, n_results: int) -> List[Dict]:
        """Enhanced retrieval with validation"""
        try:
            # Try hybrid first if available
            if use_hybrid and self.hybrid_retriever:
                try:
                    # HybridRetriever uses hybrid_search, not retrieve
                    docs = self.hybrid_retriever.hybrid_search(query, top_k=n_results)
                    if docs:
                        # Convert to standard format
                        formatted_docs = []
                        for doc in docs:
                            formatted_docs.append({
                                'text': doc.get('document', ''),
                                'metadata': doc.get('metadata', {}),
                                'score': doc.get('combined_score', 0)
                            })
                        return self._validate_documents(formatted_docs)
                except Exception as e:
                    print(f"⚠️ Hybrid retrieval failed: {e}")
            
            # Fallback to vector store
            if hasattr(self.vector_store, 'query'):
                docs = self.vector_store.query(query, n_results=n_results)
                return self._validate_documents(docs)
            elif hasattr(self.vector_store, 'similarity_search'):
                docs = self.vector_store.similarity_search(query, k=n_results)
                return self._validate_documents(docs)
            
            return []
            
        except Exception as e:
            print(f"❌ Retrieval error: {e}")
            return []
    
    def _validate_documents(self, docs: List[Dict]) -> List[Dict]:
        """Validate and clean retrieved documents"""
        valid_docs = []
        
        for doc in docs:
            # Extract text content
            if isinstance(doc, dict):
                text = doc.get('text', doc.get('content', doc.get('page_content', '')))
            else:
                text = str(doc)
            
            # Validate
            if text and len(text.strip()) >= self.min_doc_length:
                if isinstance(doc, dict):
                    valid_docs.append(doc)
                else:
                    valid_docs.append({'text': text})
        
        return valid_docs
    
    def _grade_retrieval_improved(self, query: str, docs: List[Dict]) -> RetrievalGrade:
        """Improved retrieval grading - more lenient"""
        if not docs:
            return RetrievalGrade.NOT_RELEVANT
        
        # Simple keyword matching (more reliable than LLM)
        query_terms = set(query.lower().split())
        
        relevant_count = 0
        for doc in docs:
            doc_text = self._extract_text(doc).lower()
            
            # Count matching terms
            matches = sum(1 for term in query_terms if term in doc_text)
            match_ratio = matches / len(query_terms) if query_terms else 0
            
            if match_ratio >= 0.3:  # Lowered threshold
                relevant_count += 1
        
        relevance_ratio = relevant_count / len(docs)
        
        if relevance_ratio >= 0.5:  # At least 50% relevant
            return RetrievalGrade.RELEVANT
        elif relevance_ratio >= 0.2:  # At least 20% relevant
            return RetrievalGrade.PARTIALLY_RELEVANT
        else:
            return RetrievalGrade.NOT_RELEVANT
    
    def _grade_generation_improved(self, answer: str, docs: List[Dict]) -> GenerationGrade:
        """Improved generation grading - checks for hallucination"""
        if not answer or not docs:
            return GenerationGrade.NOT_SUPPORTED
        
        # Extract key facts from answer
        answer_sentences = [s.strip() for s in answer.split('.') if s.strip()]
        if not answer_sentences:
            return GenerationGrade.NOT_SUPPORTED
        
        # Check how many facts are supported by docs
        supported_count = 0
        doc_texts = [self._extract_text(doc).lower() for doc in docs]
        combined_docs = ' '.join(doc_texts)
        
        for sentence in answer_sentences:
            # Check if main terms from sentence appear in docs
            terms = [t for t in sentence.lower().split() if len(t) > 3]
            if not terms:
                continue
            
            matches = sum(1 for term in terms if term in combined_docs)
            if matches >= len(terms) * 0.4:  # 40% of terms match
                supported_count += 1
        
        support_ratio = supported_count / len(answer_sentences)
        
        if support_ratio >= 0.6:
            return GenerationGrade.SUPPORTED
        elif support_ratio >= 0.3:
            return GenerationGrade.PARTIALLY_SUPPORTED
        else:
            return GenerationGrade.NOT_SUPPORTED
    
    def _grade_answer_relevance_improved(self, query: str, answer: str) -> AnswerRelevance:
        """Improved answer relevance grading"""
        if not answer:
            return AnswerRelevance.NOT_RELEVANT
        
        # Simple term overlap check
        query_terms = set(query.lower().split())
        answer_terms = set(answer.lower().split())
        
        overlap = query_terms & answer_terms
        overlap_ratio = len(overlap) / len(query_terms) if query_terms else 0
        
        if overlap_ratio >= 0.3:  # At least 30% overlap
            return AnswerRelevance.RELEVANT
        elif overlap_ratio >= 0.1:
            return AnswerRelevance.NEEDS_MORE
        else:
            return AnswerRelevance.NOT_RELEVANT
    
    def _calculate_confidence_improved(self, 
                                      retrieval_grade: RetrievalGrade,
                                      generation_grade: GenerationGrade,
                                      answer_relevance: AnswerRelevance) -> float:
        """Improved confidence calculation"""
        # Base scores
        retrieval_score = {
            RetrievalGrade.RELEVANT: 0.9,
            RetrievalGrade.PARTIALLY_RELEVANT: 0.6,
            RetrievalGrade.NOT_RELEVANT: 0.2
        }.get(retrieval_grade, 0.2)
        
        generation_score = {
            GenerationGrade.SUPPORTED: 0.9,
            GenerationGrade.PARTIALLY_SUPPORTED: 0.6,
            GenerationGrade.NOT_SUPPORTED: 0.3
        }.get(generation_grade, 0.3)
        
        relevance_score = {
            AnswerRelevance.RELEVANT: 0.9,
            AnswerRelevance.NEEDS_MORE: 0.5,
            AnswerRelevance.NOT_RELEVANT: 0.2
        }.get(answer_relevance, 0.2)
        
        # Weighted average (more weight on retrieval)
        confidence = (
            retrieval_score * 0.4 +
            generation_score * 0.3 +
            relevance_score * 0.3
        )
        
        return round(confidence, 2)
    
    def _generate_answer(self, query: str, docs: List[Dict]) -> str:
        """Generate answer from documents"""
        # Build context
        context_parts = []
        for i, doc in enumerate(docs[:5], 1):
            text = self._extract_text(doc)
            context_parts.append(f"[Document {i}]\n{text}\n")
        
        context = "\n".join(context_parts)
        
        prompt = f"""Based on the following documents, answer this question accurately.

Documents:
{context}

Question: {query}

Instructions:
- Use ONLY information from the documents
- Be specific and cite sources when possible
- If documents don't contain the answer, say "The documents don't contain enough information"

Answer:"""
        
        try:
            answer = self.ai_engine.chat(prompt, max_tokens=500, temperature=0.3)
            return answer
        except Exception as e:
            return f"Error generating answer: {e}"
    
    def _generate_from_llm(self, query: str) -> str:
        """Generate answer from LLM knowledge"""
        prompt = f"""Answer this question based on your knowledge:

Question: {query}

Note: This answer is based on general knowledge, not specific documents.

Answer:"""
        
        try:
            answer = self.ai_engine.chat(prompt, max_tokens=500, temperature=0.5)
            return f"⚠️ Note: Based on general knowledge (no documents found)\n\n{answer}"
        except Exception as e:
            return f"Error: {e}"
    
    def _extract_text(self, doc: Dict) -> str:
        """Extract text from document object"""
        if isinstance(doc, dict):
            return doc.get('text', doc.get('content', doc.get('page_content', str(doc))))
        return str(doc)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        return {
            **self.stats,
            'success_rate': f"{(self.stats['successful_retrievals'] / max(self.stats['total_queries'], 1)):.1%}",
            'avg_confidence': 'N/A'  # Can be calculated if you track it
        }


def format_self_rag_result(result: Dict[str, Any]) -> str:
    """Format Self-RAG result for display"""
    output = []
    
    # Header
    output.append("\n🧠 **Self-RAG Analysis**\n")
    
    # Confidence
    confidence = result.get('confidence', 0)
    if confidence >= 0.7:
        level = "High"
        emoji = "🟢"
    elif confidence >= 0.4:
        level = "Medium"
        emoji = "🟡"
    else:
        level = "Low"
        emoji = "🔴"
    
    output.append(f"{emoji} **Confidence**: {level} ({confidence:.0%})")
    
    # Grades
    output.append(f"* **Retrieval Quality**: {result.get('retrieval_grade', 'N/A')}")
    output.append(f"* **Generation Quality**: {result.get('generation_grade', 'N/A')}")
    output.append(f"* **Answer Relevance**: {result.get('answer_relevance', 'N/A')}")
    
    # Document usage
    used_docs = "Yes" if result.get('used_documents', False) else "No (LLM Knowledge)"
    output.append(f"* **Used Documents**: {used_docs}")
    
    # Reasoning
    if result.get('reasoning'):
        output.append(f"\n**Reasoning**: {result['reasoning'][-1]}")
    
    return "\n".join(output)


# For backward compatibility
SelfRAGSystem = SelfRAGSystemFixed