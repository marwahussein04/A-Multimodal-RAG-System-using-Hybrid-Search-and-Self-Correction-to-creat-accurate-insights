""" 
🚀 DATA2DASH - Professional Multimodal RAG
Advanced Research Assistant with:
- Hybrid Retrieval (BM25 + Vector + Reranking)
- Self-RAG with Answer Verification
- Multi-Vector Representations
- Query Decomposition
- Comprehensive Evaluation
- Real-time Monitoring
"""

import sys
import streamlit as st
import os
import time
import uuid
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from config import Config
from document_processor import DocumentProcessor
from ai_engine_enhanced import EnhancedAIEngine
from cache_system import ProcessingCache

# Import enhanced modules
try:
    from vector_store_pro import EnhancedVectorStore, ConversationMemory
    VECTOR_STORE_PRO = True
except:
    from vector_store import VectorStore as EnhancedVectorStore, ConversationMemory
    VECTOR_STORE_PRO = False

try:
    from hybrid_retriever import HybridRetriever, QueryDecomposer, ContextualCompressor
    HYBRID_AVAILABLE = True
except:
    HYBRID_AVAILABLE = False
    print("⚠️ Hybrid retrieval not available")

try:
    from self_rag import MultiVectorRetriever, SelfRAG, AdaptiveRAG
    SELF_RAG_AVAILABLE = True
except:
    SELF_RAG_AVAILABLE = False
    print("⚠️ Self-RAG not available")

try:
    from evaluation_system import RAGEvaluator, PerformanceMonitor
    EVALUATION_AVAILABLE = True
except:
    EVALUATION_AVAILABLE = False
    print("⚠️ Evaluation system not available")

try:
    from advanced_pdf_processor import AdvancedPDFProcessor
    PDF_PROCESSOR_AVAILABLE = True
except:
    PDF_PROCESSOR_AVAILABLE = False

st.set_page_config(
    page_title="🚀 DATA2DASH AI - Professional",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
st.markdown("""
<style>
    .stApp { background-color: #1a1a1a; }
    .stApp, .stApp * { color: #ffffff !important; }
    .stChatMessage { background-color: #2d2d2d; border-radius: 10px; padding: 15px; margin: 10px 0; }
    .stChatMessage[data-testid="user-message"] { background-color: #3d3d3d; }
    .stChatMessage[data-testid="assistant-message"] { background-color: #2d2d2d; }
    .stChatInput textarea { background-color: #2d2d2d !important; color: #ffffff !important; border: 1px solid #444444; border-radius: 8px; }
    .css-1d391kg, [data-testid="stSidebar"] { background-color: #252525; }
    .stButton button { background-color: #4a4a4a; color: #ffffff !important; border: none; border-radius: 6px; padding: 8px 16px; transition: all 0.3s; }
    .stButton button:hover { background-color: #5a5a5a; transform: translateY(-2px); }
    .custom-header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 30px; border-radius: 15px; text-align: center; margin-bottom: 30px; box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3); }
    .custom-header h1 { color: #ffffff !important; font-size: 2.5em; margin: 0; font-weight: bold; }
    .metric-card { background-color: #2d2d2d; padding: 15px; border-radius: 10px; border-left: 4px solid #667eea; margin: 10px 0; }
    .source-card { background-color: #3d3d3d; padding: 12px; border-radius: 8px; margin: 8px 0; border-left: 3px solid #00ff88; }
</style>
""", unsafe_allow_html=True)


class EquationFilter:
    """فلتر ذكي للمعادلات"""
    MATH_SYMBOLS = {'∫', '∑', '∏', '∂', '∇', '√', '±', '∞', '≈', '≠', '≤', '≥', '∈', '∉', '⊂', '⊃', '∪', '∩', '→', '←', '↔', '∝', 'α', 'β', 'γ', 'δ', 'ε', 'θ', 'λ', 'μ', 'σ', 'π', 'ω'}
    
    @classmethod
    def is_real_equation(cls, text: str) -> bool:
        text = text.strip()
        if len(text) < 3 or len(text) > 500:
            return False
        has_equals = '=' in text
        has_math_symbol = any(symbol in text for symbol in cls.MATH_SYMBOLS)
        has_structure = any(char in text for char in '()[]{}xyz')
        return (has_equals or has_math_symbol) and has_structure


def init_session_state():
    """تهيئة الجلسة مع الميزات المتقدمة"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.uploaded_files = []
        st.session_state.file_contents = {}
        st.session_state.conversation_context = []
        st.session_state.cache = ProcessingCache()
        
        # AI Engine
        try:
            st.session_state.ai_engine = EnhancedAIEngine()
        except Exception as e:
            st.error(f"⚠️ AI Engine Error: {str(e)}")
            st.stop()
        
        st.session_state.document_processor = DocumentProcessor()
        
        # Enhanced Vector Store
        st.session_state.vector_store = EnhancedVectorStore(
            collection_name=f"docs_{st.session_state.session_id[:8]}"
        )
        
        # Hybrid Retriever
        if HYBRID_AVAILABLE:
            st.session_state.hybrid_retriever = HybridRetriever(
                vector_store=st.session_state.vector_store
            )
            st.session_state.query_decomposer = QueryDecomposer(st.session_state.ai_engine)
            st.session_state.context_compressor = ContextualCompressor(st.session_state.ai_engine)
        
        # Self-RAG
        if SELF_RAG_AVAILABLE and HYBRID_AVAILABLE:
            st.session_state.self_rag = SelfRAG(
                st.session_state.ai_engine,
                st.session_state.hybrid_retriever
            )
            st.session_state.adaptive_rag = AdaptiveRAG(
                st.session_state.ai_engine,
                st.session_state.hybrid_retriever
            )
        
        # Evaluation & Monitoring
        if EVALUATION_AVAILABLE:
            st.session_state.evaluator = RAGEvaluator()
            st.session_state.performance_monitor = PerformanceMonitor()
        
        st.session_state.conversation_memory = ConversationMemory()
        st.session_state.conversation_memory.create_session(st.session_state.session_id)
        
        if PDF_PROCESSOR_AVAILABLE:
            st.session_state.pdf_processor = AdvancedPDFProcessor()
        
        # Settings
        st.session_state.use_hybrid_search = True
        st.session_state.use_reranking = True
        st.session_state.use_self_rag = False
        st.session_state.use_adaptive_rag = False


def display_header():
    """عرض العنوان الاحترافي"""
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("""
        <div class='custom-header'>
            <h1>🚀 DATA2DASH AI - Professional</h1>
            <p>Advanced Multimodal RAG System</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Show system status
        if HYBRID_AVAILABLE:
            st.success("🔍 Hybrid Search")
        if SELF_RAG_AVAILABLE:
            st.success("✅ Self-RAG")
        if EVALUATION_AVAILABLE:
            st.success("📊 Evaluation")


def sidebar_content():
    """الشريط الجانبي المحسّن"""
    with st.sidebar:
        st.markdown("### 📁 Documents")
        
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload research papers"
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                already_uploaded = any(
                    f.get('filename') == uploaded_file.name 
                    for f in st.session_state.uploaded_files
                )
                if not already_uploaded:
                    process_uploaded_file_with_cache(uploaded_file)
        
        # Files info
        if st.session_state.uploaded_files:
            st.markdown("---")
            st.markdown(f"**📚 {len(st.session_state.uploaded_files)} files uploaded**")
            
            for idx, file_info in enumerate(st.session_state.uploaded_files, 1):
                with st.expander(f"{idx}. {file_info.get('filename', 'Unknown')}", expanded=False):
                    st.markdown(f"""
- **Pages:** {file_info.get('num_pages', 0)}
- **Equations:** {len(file_info.get('equations', []))}
- **Tables:** {len(file_info.get('tables', []))}
- **Status:** {'⚡ Cached' if file_info.get('from_cache') else '✅ Processed'}
                    """)
        
        st.markdown("---")
        st.markdown("### ⚙️ Advanced Settings")
        
        # Retrieval settings
        with st.expander("🔍 Retrieval Settings", expanded=False):
            st.session_state.use_hybrid_search = st.checkbox(
                "Hybrid Search (BM25 + Vector)", 
                value=True,
                help="Combines keyword and semantic search"
            )
            
            st.session_state.use_reranking = st.checkbox(
                "Reranking", 
                value=True,
                help="Use cross-encoder to rerank results"
            )
            
            if SELF_RAG_AVAILABLE:
                st.session_state.use_self_rag = st.checkbox(
                    "Self-RAG (Verification)", 
                    value=False,
                    help="Verify answer quality automatically"
                )
            
            if SELF_RAG_AVAILABLE:
                st.session_state.use_adaptive_rag = st.checkbox(
                    "Adaptive RAG", 
                    value=False,
                    help="Automatically adapt retrieval strategy"
                )
        
        # Actions
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.conversation_context = []
                st.session_state.ai_engine.clear_history()
                st.rerun()
        
        with col2:
            if st.button("New Session", use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()
        
        # Stats
        with st.expander("📊 System Stats"):
            if EVALUATION_AVAILABLE and hasattr(st.session_state, 'performance_monitor'):
                stats = st.session_state.performance_monitor.get_statistics()
                st.markdown(f"""
- **Queries:** {stats['total_queries']}
- **Avg Latency:** {stats.get('avg_latency_ms', 0):.0f}ms
- **Success Rate:** {stats['success_rate']:.1%}
                """)
            
            # Vector store stats
            if hasattr(st.session_state.vector_store, 'get_stats'):
                vs_stats = st.session_state.vector_store.get_stats()
                st.markdown(f"""
- **Documents:** {vs_stats['total_documents']}
- **Hybrid:** {'✅' if vs_stats['hybrid_search_available'] else '❌'}
- **Reranker:** {'✅' if vs_stats['reranker_available'] else '❌'}
                """)
            
            # Cache stats
            cache_stats = st.session_state.cache.get_cache_stats()
            st.markdown(f"""
- **Cached Files:** {cache_stats['total_cached_files']}
- **Cache Size:** {cache_stats['cache_size_mb']}MB
            """)


def process_uploaded_file_with_cache(uploaded_file):
    """معالجة الملف مع Cache والفهرسة المتقدمة"""
    try:
        file_path = Config.UPLOAD_DIR / uploaded_file.name
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        cached_data = st.session_state.cache.load_from_cache(str(file_path))
        
        if cached_data:
            st.success(f"⚡ Loaded from cache: {uploaded_file.name}")
        else:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                if uploaded_file.name.lower().endswith('.pdf') and st.session_state.pdf_processor:
                    pdf_data = st.session_state.pdf_processor.extract_all(str(file_path))
                    
                    # Filter equations
                    real_equations = [
                        eq for eq in pdf_data.get('equations', [])
                        if EquationFilter.is_real_equation(eq['equation'])
                    ]
                    pdf_data['equations'] = real_equations
                    
                    st.session_state.cache.save_to_cache(str(file_path), pdf_data)
                    cached_data = pdf_data
                    st.success(f"✅ Processed: {uploaded_file.name}")
        
        # Store content
        st.session_state.file_contents[uploaded_file.name] = {
            'text': cached_data.get('text', ''),
            'metadata': cached_data.get('metadata', {}),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'full_data': cached_data
        }
        
        # Advanced indexing
        if cached_data.get('text'):
            # Add to vector store with hybrid indexing
            st.session_state.vector_store.add_document_with_chunks(
                text=cached_data['text'],
                metadata={
                    'filename': uploaded_file.name,
                    'type': 'pdf',
                    'num_pages': cached_data.get('metadata', {}).get('num_pages', 0)
                }
            )
        
        # Store file info
        st.session_state.uploaded_files.append({
            'filename': uploaded_file.name,
            'type': 'pdf',
            'size_mb': uploaded_file.size / (1024 * 1024),
            'path': str(file_path),
            'pdf_data': cached_data,
            'equations': cached_data.get('equations', []),
            'tables': cached_data.get('tables', []),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'from_cache': bool(st.session_state.cache.is_cached(str(file_path)))
        })
        
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")


def advanced_query_processing(user_message: str) -> Dict[str, Any]:
    """معالجة متقدمة للاستعلام"""
    start_time = time.time()
    
    try:
        # Choose strategy
        if st.session_state.use_adaptive_rag and SELF_RAG_AVAILABLE:
            # Adaptive RAG - automatically chooses strategy
            result = st.session_state.adaptive_rag.query(user_message)
            response = result['answer']
            sources = result.get('sources', [])
            
        elif st.session_state.use_self_rag and SELF_RAG_AVAILABLE:
            # Self-RAG with verification
            result = st.session_state.self_rag.generate_with_verification(
                user_message,
                top_k=5,
                quality_threshold=0.7
            )
            response = result['answer']
            sources = result.get('sources', [])
            verification = result.get('verification', {})
            
            # Show verification scores
            if verification:
                st.sidebar.markdown("### 🔍 Answer Verification")
                st.sidebar.markdown(f"""
- **Supported:** {verification.get('supported', 0):.2f}
- **Relevant:** {verification.get('relevant', 0):.2f}
- **Complete:** {verification.get('complete', 0):.2f}
- **Overall:** {verification.get('overall_score', 0):.2f}
                """)
        
        elif HYBRID_AVAILABLE:
            # Standard hybrid search
            sources = st.session_state.hybrid_retriever.hybrid_search(
                user_message,
                top_k=5,
                rerank=st.session_state.use_reranking
            )
            
            # Build context
            context = "\n\n".join([
                f"[Source {i+1}] {s['document']}" 
                for i, s in enumerate(sources[:5])
            ])
            
            # Generate answer
            response = st.session_state.ai_engine.chat(
                message=f"Question: {user_message}\n\nContext:\n{context}\n\nAnswer:",
                system_prompt="You are a helpful research assistant. Answer based on the provided context.",
                temperature=0.3
            )
        
        else:
            # Fallback to basic retrieval
            context = st.session_state.vector_store.get_relevant_context(
                user_message,
                n_results=5
            )
            
            response = st.session_state.ai_engine.chat(
                message=f"Question: {user_message}\n\nContext:\n{context}\n\nAnswer:",
                temperature=0.3
            )
            sources = []
        
        # Calculate latency
        latency = time.time() - start_time
        
        # Log performance
        if EVALUATION_AVAILABLE:
            st.session_state.performance_monitor.log_query(
                query=user_message,
                response_time=latency,
                num_retrieved=len(sources),
                success=True
            )
        
        return {
            'response': response,
            'sources': sources,
            'latency': latency
        }
    
    except Exception as e:
        latency = time.time() - start_time
        if EVALUATION_AVAILABLE:
            st.session_state.performance_monitor.log_query(
                query=user_message,
                response_time=latency,
                num_retrieved=0,
                success=False,
                error=str(e)
            )
        raise e


def display_sources(sources: List[Dict]):
    """عرض المصادر بشكل احترافي"""
    if not sources:
        return
    
    with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
        for i, source in enumerate(sources[:5], 1):
            st.markdown(f"""
<div class="source-card">
    <strong>Source {i}</strong><br>
    <small>{source.get('metadata', {}).get('filename', 'Unknown')}</small><br>
    {source['document'][:300]}...
    <br><small>Score: {source.get('score', 0):.3f} | 
    RRF: {source.get('rrf_score', 0):.3f} | 
    Rerank: {source.get('rerank_score', 0):.3f}</small>
</div>
            """, unsafe_allow_html=True)


def main():
    """التطبيق الرئيسي المحسّن"""
    init_session_state()
    display_header()
    sidebar_content()
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if available
            if message["role"] == "assistant" and "sources" in message:
                display_sources(message["sources"])
    
    # Chat input
    if prompt := st.chat_input("Message DATA2DASH Professional..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Processing..."):
                try:
                    result = advanced_query_processing(prompt)
                    
                    # Display response
                    st.markdown(result['response'])
                    
                    # Display sources
                    display_sources(result.get('sources', []))
                    
                    # Show metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.caption(f"⚡ {result['latency']:.2f}s")
                    with col2:
                        st.caption(f"📚 {len(result.get('sources', []))} sources")
                    with col3:
                        if st.session_state.use_hybrid_search:
                            st.caption("🔍 Hybrid")
                        if st.session_state.use_reranking:
                            st.caption("🎯 Reranked")
                    
                    # Save message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result['response'],
                        "sources": result.get('sources', []),
                        "latency": result['latency']
                    })
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


if __name__ == "__main__":
    main()
    
    