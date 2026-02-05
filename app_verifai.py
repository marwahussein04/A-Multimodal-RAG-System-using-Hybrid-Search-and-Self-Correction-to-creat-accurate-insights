"""
🚀 VerifAI - Enhanced Application with Self-RAG
نظام RAG متطور مع التحقق الذاتي من الإجابات
"""

import sys
import streamlit as st
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from config import Config
from document_processor import DocumentProcessor
from ai_engine_enhanced import EnhancedAIEngine
from vector_store import VectorStore, ConversationMemory
from cache_system import ProcessingCache
from self_rag_system import SelfRAGSystem, format_self_rag_result

try:
    from advanced_pdf_processor import AdvancedPDFProcessor
    PDF_PROCESSOR_AVAILABLE = True
except:
    PDF_PROCESSOR_AVAILABLE = False

try:
    from hybrid_retriever import HybridRetriever
    HYBRID_AVAILABLE = True
except:
    HYBRID_AVAILABLE = False

st.set_page_config(
    page_title="🧠 VerifAI - Self-RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: #ffffff;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #1a1a1a;
        border-right: 1px solid #333;
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* Chat Messages */
    .stChatMessage {
        border-radius: 0;
        padding: 1.5rem 2rem;
        margin: 0;
        border-bottom: 1px solid #e5e5e5;
    }
    
    .stChatMessage[data-testid="user-message"] {
        background: #f0f0f0;
    }
    
    .stChatMessage[data-testid="assistant-message"] {
        background: #ffffff;
    }
    
    .stChatMessage p {
        color: #000000 !important;
        font-size: 16px;
        line-height: 1.75;
    }
    
    /* Confidence Badge */
    .confidence-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 600;
        margin-left: 8px;
    }
    
    .confidence-high {
        background: #d4edda;
        color: #155724;
    }
    
    .confidence-medium {
        background: #fff3cd;
        color: #856404;
    }
    
    .confidence-low {
        background: #f8d7da;
        color: #721c24;
    }
    
    /* Self-RAG Info Box */
    .selfrag-info {
        background: #f8f9fa;
        border-left: 4px solid #0066cc;
        padding: 12px 16px;
        margin: 12px 0;
        border-radius: 4px;
    }
    
    .selfrag-info h4 {
        margin: 0 0 8px 0;
        color: #0066cc;
        font-size: 14px;
        font-weight: 600;
    }
    
    .selfrag-info ul {
        margin: 0;
        padding-left: 20px;
    }
    
    .selfrag-info li {
        font-size: 13px;
        color: #333;
        margin: 4px 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'ai_engine' not in st.session_state:
        st.session_state.ai_engine = EnhancedAIEngine()
    
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = VectorStore()
    
    if 'cache' not in st.session_state:
        st.session_state.cache = ProcessingCache()
    
    if 'pdf_processor' not in st.session_state and PDF_PROCESSOR_AVAILABLE:
        st.session_state.pdf_processor = AdvancedPDFProcessor()
    
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    
    if 'file_contents' not in st.session_state:
        st.session_state.file_contents = {}
    
    # Initialize Hybrid Retriever
    if 'hybrid_retriever' not in st.session_state and HYBRID_AVAILABLE:
        st.session_state.hybrid_retriever = HybridRetriever(
            vector_store=st.session_state.vector_store
        )
    else:
        st.session_state.hybrid_retriever = None
    
    # Initialize Self-RAG System
    if 'self_rag' not in st.session_state:
        st.session_state.self_rag = SelfRAGSystem(
            ai_engine=st.session_state.ai_engine,
            vector_store=st.session_state.vector_store,
            hybrid_retriever=st.session_state.hybrid_retriever
        )
    
    # Settings
    if 'use_self_rag' not in st.session_state:
        st.session_state.use_self_rag = True
    
    if 'use_hybrid_search' not in st.session_state:
        st.session_state.use_hybrid_search = True


def display_header():
    """Display application header"""
    st.markdown("""
    <div style='text-align: center; padding: 2rem 0 1rem 0;'>
        <h1 style='font-size: 2.5rem; font-weight: 700; color: #1a1a1a; margin-bottom: 0.5rem;'>
            🧠 VerifAI
        </h1>
        <p style='font-size: 1.1rem; color: #666; margin: 0;'>
            Self-Reflective RAG with Hallucination Detection
        </p>
    </div>
    """, unsafe_allow_html=True)


def sidebar_content():
    """Sidebar with file upload and settings"""
    with st.sidebar:
        st.markdown("### 📁 Documents")
        
        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload research papers and documents"
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                already_uploaded = any(
                    f.get('filename') == uploaded_file.name 
                    for f in st.session_state.uploaded_files
                )
                
                if not already_uploaded:
                    process_uploaded_file(uploaded_file)
        
        if st.session_state.uploaded_files:
            st.markdown("---")
            st.markdown(f"**📚 {len(st.session_state.uploaded_files)} files uploaded**")
            
            for idx, file_info in enumerate(st.session_state.uploaded_files, 1):
                with st.expander(f"{idx}. {file_info.get('filename', 'Unknown')}", expanded=False):
                    st.markdown(f"""
                    - **Pages:** {file_info.get('num_pages', 0)}
                    - **Equations:** {len(file_info.get('equations', []))}
                    - **Tables:** {len(file_info.get('tables', []))}
                    - **Cached:** {'✅' if file_info.get('from_cache') else '❌'}
                    """)
        
        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        
        # Self-RAG Toggle
        st.session_state.use_self_rag = st.checkbox(
            "🧠 Enable Self-RAG",
            value=st.session_state.use_self_rag,
            help="Enable self-reflective RAG with hallucination detection"
        )
        
        # Hybrid Search Toggle
        if HYBRID_AVAILABLE:
            st.session_state.use_hybrid_search = st.checkbox(
                "🔍 Use Hybrid Search",
                value=st.session_state.use_hybrid_search,
                help="Combine BM25 and vector search with reranking"
            )
        
        # Action Buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.ai_engine.clear_history()
                st.rerun()
        
        with col2:
            if st.button("🔄 New Session", use_container_width=True):
                st.session_state.messages = []
                st.session_state.uploaded_files = []
                st.session_state.file_contents = {}
                st.session_state.self_rag.reset_stats()
                st.rerun()
        
        # Statistics
        if st.session_state.use_self_rag:
            with st.expander("📊 Self-RAG Stats", expanded=False):
                stats = st.session_state.self_rag.get_stats()
                st.markdown(f"""
                - **Total Queries:** {stats['total_queries']}
                - **Success Rate:** {stats['success_rate']*100:.0f}%
                - **Retries:** {stats['retries']}
                - **LLM Fallbacks:** {stats['fallbacks_to_llm']}
                """)
                
                if st.button("Reset Stats", use_container_width=True):
                    st.session_state.self_rag.reset_stats()
                    st.rerun()
        
        # Cache Info
        with st.expander("💾 Cache Info", expanded=False):
            cache_stats = st.session_state.cache.get_cache_stats()
            st.markdown(f"""
            - **Cached Files:** {cache_stats['total_cached_files']}
            - **Equations:** {cache_stats['total_equations']}
            - **Tables:** {cache_stats['total_tables']}
            - **Size:** {cache_stats['cache_size_mb']:.2f} MB
            """)
            
            if st.button("Clear Cache", use_container_width=True):
                st.session_state.cache.clear_cache()
                st.success("✅ Cache cleared")


def process_uploaded_file(uploaded_file):
    """Process uploaded PDF file with caching"""
    try:
        file_path = Config.UPLOAD_DIR / uploaded_file.name
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        # Try to load from cache
        cached_data = st.session_state.cache.load_from_cache(str(file_path))
        
        if not cached_data:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                if PDF_PROCESSOR_AVAILABLE and uploaded_file.name.lower().endswith('.pdf'):
                    pdf_data = st.session_state.pdf_processor.extract_all(str(file_path))
                    st.session_state.cache.save_to_cache(str(file_path), pdf_data)
                    cached_data = pdf_data
        
        # Store file content
        st.session_state.file_contents[uploaded_file.name] = {
            'text': cached_data.get('text', ''),
            'metadata': cached_data.get('metadata', {}),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'full_data': cached_data
        }
        
        # Add to vector store
        if cached_data.get('text'):
            st.session_state.vector_store.add_document_with_chunks(
                text=cached_data['text'],
                metadata={'filename': uploaded_file.name}
            )
            
            # Index in hybrid retriever if available
            if st.session_state.hybrid_retriever:
                chunks = st.session_state.vector_store._split_text_into_chunks(
                    cached_data['text']
                )
                st.session_state.hybrid_retriever.index_documents(
                    documents=chunks,
                    doc_ids=[f"{uploaded_file.name}_{i}" for i in range(len(chunks))],
                    metadatas=[{'filename': uploaded_file.name} for _ in chunks]
                )
        
        # Add to uploaded files list
        st.session_state.uploaded_files.append({
            'filename': uploaded_file.name,
            'type': 'pdf',
            'size_mb': uploaded_file.size / (1024 * 1024),
            'equations': cached_data.get('equations', []),
            'tables': cached_data.get('tables', []),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'from_cache': bool(st.session_state.cache.is_cached(str(file_path)))
        })
        
        st.success(f"✅ {uploaded_file.name} processed successfully")
    
    except Exception as e:
        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")


def get_confidence_badge(confidence: float) -> str:
    """Generate HTML badge for confidence level"""
    if confidence >= 0.8:
        css_class = "confidence-high"
        label = "High"
    elif confidence >= 0.6:
        css_class = "confidence-medium"
        label = "Medium"
    else:
        css_class = "confidence-low"
        label = "Low"
    
    return f'<span class="confidence-badge {css_class}">{label} ({confidence*100:.0f}%)</span>'


def process_query(query: str) -> str:
    """Process query with or without Self-RAG"""
    if st.session_state.use_self_rag and st.session_state.vector_store.get_collection_count() > 0:
        # Use Self-RAG
        result = st.session_state.self_rag.process_query(
            query,
            use_hybrid=st.session_state.use_hybrid_search,
            n_results=5
        )
        
        # Format response with Self-RAG metadata
        response = result['answer']
        
        # Add confidence badge
        confidence_badge = get_confidence_badge(result['confidence'])
        
        # Create info box
        info_box = f"""
<div class="selfrag-info">
    <h4>🔍 Self-RAG Analysis {confidence_badge}</h4>
    <ul>
        <li><strong>Retrieval Quality:</strong> {result.get('retrieval_grade', 'N/A')}</li>
        <li><strong>Generation Quality:</strong> {result.get('generation_grade', 'N/A')}</li>
        <li><strong>Answer Relevance:</strong> {result.get('answer_relevance', 'N/A')}</li>
        <li><strong>Used Documents:</strong> {'Yes' if result['used_documents'] else 'No (LLM Knowledge)'}</li>
    </ul>
</div>
"""
        
        return response + "\n\n" + info_box
    
    else:
        # Regular RAG
        if st.session_state.vector_store.get_collection_count() > 0:
            relevant_context = st.session_state.vector_store.get_relevant_context(
                query, 
                n_results=5
            )
            
            prompt = f"""Based on the following context, answer the question:

Context:
{relevant_context}

Question: {query}

Answer:"""
            
            return st.session_state.ai_engine.chat(
                message=prompt,
                system_prompt="You are a helpful research assistant. Answer based on provided context.",
                temperature=0.7,
                max_tokens=2048
            )
        else:
            return st.session_state.ai_engine.chat(
                message=query,
                system_prompt="You are a helpful assistant.",
                temperature=0.7,
                max_tokens=2048
            )


def main():
    """Main application"""
    init_session_state()
    display_header()
    sidebar_content()
    
    # Display system status
    if st.session_state.use_self_rag:
        st.info("🧠 Self-RAG is **ENABLED** - Answers will be verified for accuracy")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"], unsafe_allow_html=True)
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                start_time = time.time()
                response = process_query(prompt)
                elapsed = time.time() - start_time
                
                st.markdown(response, unsafe_allow_html=True)
                st.caption(f"⚡ Response time: {elapsed:.2f}s")
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()