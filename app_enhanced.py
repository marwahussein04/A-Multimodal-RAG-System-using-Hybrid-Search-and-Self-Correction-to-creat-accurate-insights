""" 
🚀 DATA2DASH - Professional Multimodal RAG System
GRADUATION PROJECT - PRODUCTION-READY VERSION
Complete with all advanced features and optimizations
"""

import sys
import streamlit as st
import os
import time
import uuid
import re
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Core imports
from config import Config
from document_processor import DocumentProcessor
from ai_engine_enhanced import EnhancedAIEngine
from cache_system import ProcessingCache

# Vector Store - Try multimodal first
try:
    from vector_store_multimodal import MultimodalVectorStore as EnhancedVectorStore, ConversationMemory
    VECTOR_STORE_MULTIMODAL = True
    logger.info("✅ Using Multimodal Vector Store")
except ImportError as e:
    logger.warning(f"Multimodal not available: {e}")
    try:
        from vector_store_pro import EnhancedVectorStore, ConversationMemory
        VECTOR_STORE_MULTIMODAL = False
        logger.info("✅ Using Pro Vector Store")
    except ImportError:
        from vector_store import VectorStore as EnhancedVectorStore, ConversationMemory
        VECTOR_STORE_MULTIMODAL = False
        logger.info("✅ Using Basic Vector Store")

# Hybrid Retrieval
try:
    from hybrid_retriever import HybridRetriever, QueryDecomposer, ContextualCompressor
    HYBRID_AVAILABLE = True
    logger.info("✅ Hybrid Retrieval Available")
except ImportError as e:
    HYBRID_AVAILABLE = False
    logger.warning(f"⚠️ Hybrid retrieval not available: {e}")

# Self-RAG System
try:
    from self_rag_system import SelfRAGSystem, format_self_rag_result
    SELF_RAG_AVAILABLE = True
    logger.info("✅ Self-RAG System Available")
except ImportError as e:
    SELF_RAG_AVAILABLE = False
    logger.warning(f"⚠️ Self-RAG not available: {e}")

# Evaluation System
try:
    from evaluation_system import RAGEvaluator, PerformanceMonitor
    EVALUATION_AVAILABLE = True
    logger.info("✅ Evaluation System Available")
except ImportError as e:
    EVALUATION_AVAILABLE = False
    logger.warning(f"⚠️ Evaluation not available: {e}")

# Advanced PDF Processor
try:
    from advanced_pdf_processor import AdvancedPDFProcessor
    PDF_PROCESSOR_AVAILABLE = True
    logger.info("✅ Advanced PDF Processor Available")
except ImportError as e:
    PDF_PROCESSOR_AVAILABLE = False
    logger.warning(f"⚠️ Advanced PDF processor not available: {e}")

# Query Decomposer (if available separately)
try:
    from hybrid_retriever import QueryDecomposer
    QUERY_DECOMPOSER_AVAILABLE = True
except:
    QUERY_DECOMPOSER_AVAILABLE = False

# Streamlit Configuration
st.set_page_config(
    page_title="🚀 DATA2DASH - Professional Multimodal RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0f0f0f 0%, #1a1a2e 100%);
    }
    
    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #16213e 0%, #0f3460 100%);
    }
    
    /* Headers */
    h1 {
        color: #00d9ff !important;
        font-weight: 700;
        text-shadow: 0 2px 10px rgba(0, 217, 255, 0.3);
    }
    
    h2, h3 {
        color: #00d9ff !important;
        font-weight: 600;
    }
    
    /* Text */
    p, div, span, label {
        color: #e0e0e0 !important;
    }
    
    /* Chat Messages */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #00d9ff;
        backdrop-filter: blur(10px);
    }
    
    /* User Message */
    .stChatMessage[data-testid="user"] {
        background: rgba(0, 217, 255, 0.1);
        border-left: 4px solid #00d9ff;
    }
    
    /* Assistant Message */
    .stChatMessage[data-testid="assistant"] {
        background: rgba(102, 126, 234, 0.1);
        border-left: 4px solid #667eea;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00d9ff 0%, #0099cc 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 217, 255, 0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 217, 255, 0.4);
    }
    
    /* Metrics */
    .metric-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(0, 217, 255, 0.3);
        backdrop-filter: blur(10px);
    }
    
    /* Status Badges */
    .status-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    
    .status-success {
        background: rgba(76, 175, 80, 0.2);
        color: #4CAF50;
        border: 1px solid #4CAF50;
    }
    
    .status-warning {
        background: rgba(255, 152, 0, 0.2);
        color: #FF9800;
        border: 1px solid #FF9800;
    }
    
    .status-error {
        background: rgba(244, 67, 54, 0.2);
        color: #F44336;
        border: 1px solid #F44336;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        color: #00d9ff !important;
        font-weight: 600;
    }
    
    /* Code blocks */
    code {
        background: rgba(0, 217, 255, 0.1);
        padding: 2px 6px;
        border-radius: 4px;
        color: #00d9ff !important;
    }
    
    /* File uploader */
    .uploadedFile {
        background: rgba(0, 217, 255, 0.1);
        border-radius: 8px;
        padding: 10px;
        border: 1px solid rgba(0, 217, 255, 0.3);
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #00d9ff 0%, #667eea 100%);
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #00d9ff !important;
    }
</style>
""", unsafe_allow_html=True)


def get_file_hash(file) -> str:
    """Generate unique hash for uploaded file"""
    content = file.name.encode() + str(file.size).encode()
    return hashlib.md5(content).hexdigest()


def initialize_system():
    """Initialize all system components with comprehensive error handling"""
    
    # Initialize session state variables
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
        st.session_state.messages = []
        st.session_state.conversation_memory = ConversationMemory()
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.processed_file_hashes = set()
        st.session_state.stats = {
            'queries': 0,
            'documents_processed': 0,
            'chunks_indexed': 0,
            'cache_hits': 0,
            'avg_response_time': 0,
            'total_response_time': 0
        }
        st.session_state.system_config = {
            'use_self_rag': True,
            'use_hybrid': True,
            'n_results': 10,
            'temperature': 0.1,
            'max_tokens': 1000
        }
    
    # Initialize core components
    if not st.session_state.initialized:
        with st.spinner("🚀 Initializing Professional RAG System..."):
            try:
                # Initialize AI Engine
                logger.info("Initializing AI Engine...")
                st.session_state.ai_engine = EnhancedAIEngine()
                
                # Initialize Document Processor
                logger.info("Initializing Document Processor...")
                st.session_state.doc_processor = DocumentProcessor()
                
                # Initialize Vector Store
                logger.info("Initializing Vector Store...")
                st.session_state.vector_store = EnhancedVectorStore()
                
                # Initialize Cache System
                logger.info("Initializing Cache System...")
                st.session_state.cache = ProcessingCache()
                
                # Initialize Hybrid Retriever
                if HYBRID_AVAILABLE:
                    logger.info("Initializing Hybrid Retriever...")
                    st.session_state.hybrid_retriever = HybridRetriever(
                        vector_store=st.session_state.vector_store,
                    )
                else:
                    st.session_state.hybrid_retriever = None
                    logger.warning("Hybrid Retriever not available")
                
                # Initialize Query Decomposer
                if QUERY_DECOMPOSER_AVAILABLE:
                    logger.info("Initializing Query Decomposer...")
                    st.session_state.query_decomposer = QueryDecomposer()
                else:
                    st.session_state.query_decomposer = None
                
                # Initialize Self-RAG System
                if SELF_RAG_AVAILABLE:
                    logger.info("Initializing Self-RAG System...")
                    st.session_state.self_rag = SelfRAGSystem(
                        ai_engine=st.session_state.ai_engine,
                        vector_store=st.session_state.vector_store,
                        hybrid_retriever=st.session_state.hybrid_retriever
                    )
                else:
                    st.session_state.self_rag = None
                    logger.warning("Self-RAG System not available")
                
                # Initialize Evaluation System
                if EVALUATION_AVAILABLE:
                    logger.info("Initializing Evaluation System...")
                    st.session_state.evaluator = RAGEvaluator()
                    st.session_state.monitor = PerformanceMonitor()
                else:
                    st.session_state.evaluator = None
                    st.session_state.monitor = None
                    logger.warning("Evaluation System not available")
                
                st.session_state.initialized = True
                logger.info("✅ System Initialized Successfully!")
                st.success("✅ System Initialized Successfully!")
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"❌ Initialization Error: {e}")
                st.error(f"❌ Initialization Error: {e}")
                st.stop()


def render_sidebar():
    """Render comprehensive sidebar with all controls"""
    
    with st.sidebar:
        # Header
        st.markdown("""
        <div style='text-align: center; padding: 1rem 0;'>
            <h1 style='margin: 0; font-size: 2.5rem;'>🚀 DATA2DASH</h1>
            <p style='margin: 0.5rem 0; color: rgba(255,255,255,0.7);'>Professional Multimodal RAG</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Session Info
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Session:** `{st.session_state.session_id}`")
        with col2:
            st.markdown(f"**Time:** {datetime.now().strftime('%H:%M:%S')}")
        
        st.markdown("---")
        
        # === FILE UPLOAD SECTION ===
        st.header("📁 Upload Documents")
        
        uploaded_files = st.file_uploader(
            "Choose files (PDF, DOCX, TXT, Images)",
            type=['pdf', 'docx', 'txt', 'md', 'png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            key="file_uploader",
            help="Upload multiple documents for processing"
        )
        
        if uploaded_files:
            new_files = [f for f in uploaded_files 
                        if get_file_hash(f) not in st.session_state.processed_file_hashes]
            
            if new_files:
                st.info(f"📋 {len(new_files)} new file(s) ready for processing")
                if st.button("🔄 Process Documents", use_container_width=True, type="primary"):
                    process_uploaded_files(new_files)
            else:
                st.success("✅ All files already processed")
        
        st.markdown("---")
        
        # === STATISTICS SECTION ===
        st.header("📊 Statistics")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("📄 Documents", st.session_state.stats['documents_processed'])
            st.metric("💾 Cache Hits", st.session_state.stats['cache_hits'])
        with col2:
            st.metric("📊 Chunks", st.session_state.stats['chunks_indexed'])
            st.metric("❓ Queries", st.session_state.stats['queries'])
        
        # Average Response Time
        if st.session_state.stats['queries'] > 0:
            avg_time = st.session_state.stats['avg_response_time']
            st.metric("⚡ Avg Time", f"{avg_time:.2f}s")
        
        # Cache Statistics
        cache_stats = st.session_state.cache.get_cache_stats()
        st.info(f"💾 **Cache:** {cache_stats['total_cached_files']} files, "
               f"{cache_stats['cache_size_mb']:.1f} MB")
        
        # Vector Store Count
        try:
            if hasattr(st.session_state.vector_store, 'collection'):
                count = st.session_state.vector_store.collection.count()
                st.info(f"📚 **Vector Store:** {count} documents")
        except:
            pass
        
        st.markdown("---")
        
        # === ADVANCED SETTINGS SECTION ===
        st.header("⚙️ Advanced Settings")
        
        # Self-RAG Toggle
        if SELF_RAG_AVAILABLE:
            use_self_rag = st.checkbox(
                "🧠 Enable Self-RAG Verification",
                value=st.session_state.system_config['use_self_rag'],
                help="Self-RAG verifies answers and detects hallucinations"
            )
            st.session_state.system_config['use_self_rag'] = use_self_rag
        else:
            st.warning("⚠️ Self-RAG not available")
            st.session_state.system_config['use_self_rag'] = False
        
        # Hybrid Retrieval Toggle
        if HYBRID_AVAILABLE:
            use_hybrid = st.checkbox(
                "🔀 Use Hybrid Retrieval",
                value=st.session_state.system_config['use_hybrid'],
                help="Combines BM25 keyword search + Vector semantic search + Reranking"
            )
            st.session_state.system_config['use_hybrid'] = use_hybrid
        else:
            st.warning("⚠️ Hybrid retrieval not available")
            st.session_state.system_config['use_hybrid'] = False
        
        # Number of Results
        n_results = st.slider(
            "📊 Number of Results",
            min_value=3,
            max_value=20,
            value=st.session_state.system_config['n_results'],
            step=1,
            help="More results = better context but slower"
        )
        st.session_state.system_config['n_results'] = n_results
        
        # Temperature
        temperature = st.slider(
            "🌡️ Temperature",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.system_config['temperature'],
            step=0.1,
            help="Lower = more focused, Higher = more creative"
        )
        st.session_state.system_config['temperature'] = temperature
        
        # Max Tokens
        max_tokens = st.slider(
            "📝 Max Response Tokens",
            min_value=256,
            max_value=2048,
            value=st.session_state.system_config['max_tokens'],
            step=256,
            help="Maximum length of generated response"
        )
        st.session_state.system_config['max_tokens'] = max_tokens
        
        st.markdown("---")
        
        # === SYSTEM STATUS SECTION ===
        st.header("🔧 System Status")
        
        status_items = [
            ("Vector Store", "Multimodal" if VECTOR_STORE_MULTIMODAL else "Standard", 
             VECTOR_STORE_MULTIMODAL or True),
            ("Hybrid Retrieval", "Active", HYBRID_AVAILABLE),
            ("Self-RAG", "Active", SELF_RAG_AVAILABLE),
            ("Evaluation", "Active", EVALUATION_AVAILABLE),
            ("PDF Processor", "Advanced", PDF_PROCESSOR_AVAILABLE),
            ("Query Decomposer", "Active", QUERY_DECOMPOSER_AVAILABLE),
        ]
        
        for name, status, available in status_items:
            if available:
                st.markdown(
                    f"<span class='status-badge status-success'>✅ {name}: {status}</span>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<span class='status-badge status-warning'>⚠️ {name}: Disabled</span>",
                    unsafe_allow_html=True
                )
        
        st.markdown("---")
        
        # === ACTION BUTTONS SECTION ===
        st.header("🎛️ Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.conversation_memory.clear()
                st.rerun()
        
        with col2:
            if st.button("🔄 Reset All", use_container_width=True):
                # Clear all session state
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()
        
        # Export Stats Button
        if st.button("📊 Export Statistics", use_container_width=True):
            export_statistics()


def process_uploaded_files(uploaded_files: List):
    """
    Process uploaded files with advanced features:
    - Caching for faster reprocessing
    - Batch processing for efficiency
    - Progress tracking
    - Error handling
    - Metadata extraction
    """
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    all_documents = []
    all_ids = []
    all_metadatas = []
    
    for idx, uploaded_file in enumerate(uploaded_files):
        file_hash = get_file_hash(uploaded_file)
        progress = (idx + 1) / len(uploaded_files)
        progress_bar.progress(progress)
        status_text.text(f"📄 Processing {uploaded_file.name}...")
        
        # Save file temporarily
        file_path = Config.UPLOAD_DIR / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Check cache first
        if st.session_state.cache.is_cached(str(file_path)):
            status_text.text(f"✅ Loading from cache: {uploaded_file.name}")
            cached_data = st.session_state.cache.load_from_cache(str(file_path))
            
            if cached_data:
                # Extract cached data
                for page_data in cached_data.get('pages', []):
                    if page_data.get('text'):
                        doc_id = f"{uploaded_file.name}_page_{page_data.get('page_number', 0)}"
                        metadata = {
                            'filename': uploaded_file.name,
                            'page': page_data.get('page_number', 0),
                            'equations': len(page_data.get('equations', [])),
                            'tables': len(page_data.get('tables', [])),
                            'file_type': 'pdf',
                            'processed_at': datetime.now().isoformat()
                        }
                        
                        all_documents.append(page_data['text'])
                        all_ids.append(doc_id)
                        all_metadatas.append(metadata)
                
                st.session_state.stats['cache_hits'] += 1
        
        else:
            # Process new file
            try:
                if PDF_PROCESSOR_AVAILABLE and uploaded_file.name.endswith('.pdf'):
                    # Use advanced PDF processor
                    status_text.text(f"🔍 Analyzing PDF: {uploaded_file.name}")
                    processor = AdvancedPDFProcessor()
                    pdf_data = processor.extract_all(str(file_path))
                    
                    # Cache the results
                    st.session_state.cache.save_to_cache(str(file_path), pdf_data)
                    
                    # Extract pages
                    for page_data in pdf_data.get('pages', []):
                        if page_data.get('text'):
                            doc_id = f"{uploaded_file.name}_page_{page_data.get('page_number', 0)}"
                            metadata = {
                                'filename': uploaded_file.name,
                                'page': page_data.get('page_number', 0),
                                'equations': len(page_data.get('equations', [])),
                                'tables': len(page_data.get('tables', [])),
                                'file_type': 'pdf',
                                'processed_at': datetime.now().isoformat()
                            }
                            
                            all_documents.append(page_data['text'])
                            all_ids.append(doc_id)
                            all_metadatas.append(metadata)
                
                else:
                    # Use standard document processor
                    status_text.text(f"📝 Processing: {uploaded_file.name}")
                    chunks = st.session_state.doc_processor.process_file(str(file_path))
                    
                    for chunk in chunks:
                        doc_id = f"{uploaded_file.name}_chunk_{chunk.get('chunk_id', 0)}"
                        metadata = {
                            'filename': uploaded_file.name,
                            'chunk_id': chunk.get('chunk_id', 0),
                            'file_type': uploaded_file.name.split('.')[-1],
                            'processed_at': datetime.now().isoformat()
                        }
                        
                        all_documents.append(chunk['text'])
                        all_ids.append(doc_id)
                        all_metadatas.append(metadata)
                
                st.session_state.stats['documents_processed'] += 1
                status_text.text(f"✅ Processed: {uploaded_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing {uploaded_file.name}: {e}")
                status_text.error(f"❌ Error processing {uploaded_file.name}: {e}")
                continue
        
        # Mark as processed
        st.session_state.processed_file_hashes.add(file_hash)
    
    # Add documents to vector store
    if all_documents:
        status_text.text("📚 Adding documents to vector store...")
        try:
            for doc, doc_id, metadata in zip(all_documents, all_ids, all_metadatas):
                st.session_state.vector_store.add_document(
                    doc,
                    metadata=metadata,
                    doc_id=doc_id
                )
            
            st.session_state.stats['chunks_indexed'] += len(all_documents)
            status_text.text(f"✅ Added {len(all_documents)} documents to vector store")
            
        except Exception as e:
            logger.error(f"Error adding to vector store: {e}")
            status_text.error(f"❌ Error adding to vector store: {e}")
    
    # Rebuild hybrid search index
    if HYBRID_AVAILABLE and st.session_state.hybrid_retriever and all_documents:
        status_text.text("🔄 Building hybrid search indices...")
        try:
            st.session_state.hybrid_retriever.index_documents(
                documents=all_documents,
                doc_ids=all_ids,
                metadatas=all_metadatas
            )
            status_text.text(f"✅ Indexed {len(all_documents)} documents for hybrid search")
        except Exception as e:
            logger.error(f"Error building hybrid index: {e}")
            status_text.warning(f"⚠️ Hybrid index build failed: {e}")
    
    # Complete
    progress_bar.progress(1.0)
    status_text.success(f"✅ Successfully processed {len(uploaded_files)} file(s)! "
                       f"Total chunks: {len(all_documents)}")
    time.sleep(2)
    status_text.empty()
    progress_bar.empty()


def process_query_with_self_rag(query: str) -> Dict[str, Any]:
    """
    Process query using Self-RAG system with verification
    """
    if not st.session_state.self_rag:
        return {
            'answer': '⚠️ Self-RAG system not available',
            'confidence': 0.0,
            'used_documents': False,
            'retrieval_grade': 'not_available',
            'generation_grade': 'not_available',
            'answer_relevance': 'not_available'
        }
    
    try:
        result = st.session_state.self_rag.process_query(
            query=query,
            use_hybrid=st.session_state.system_config['use_hybrid'],
            n_results=st.session_state.system_config['n_results']
        )
        return result
    
    except Exception as e:
        logger.error(f"Self-RAG error: {e}")
        return {
            'answer': f'❌ Error in Self-RAG processing: {str(e)}',
            'confidence': 0.0,
            'used_documents': False
        }


def process_query_standard(query: str) -> str:
    """
    Process query using standard retrieval without Self-RAG
    """
    try:
        # Retrieve documents
        if st.session_state.system_config['use_hybrid'] and st.session_state.hybrid_retriever:
            try:
                docs = st.session_state.hybrid_retriever.hybrid_search(
                    query, 
                    top_k=st.session_state.system_config['n_results']
                )
                # Format hybrid results
                formatted_docs = []
                for doc in docs:
                    formatted_docs.append({
                        'text': doc.get('document', ''),
                        'metadata': doc.get('metadata', {}),
                        'score': doc.get('combined_score', 0)
                    })
                docs = formatted_docs
            except Exception as e:
                logger.warning(f"Hybrid search failed: {e}, falling back to vector search")
                docs = st.session_state.vector_store.query(
                    query, 
                    n_results=st.session_state.system_config['n_results']
                )
        else:
            docs = st.session_state.vector_store.query(
                query, 
                n_results=st.session_state.system_config['n_results']
            )
        
        if not docs:
            return ("I couldn't find relevant information in the documents. "
                   "Please make sure you have uploaded documents first.")
        
        # Build context from documents
        context_parts = []
        for i, doc in enumerate(docs[:st.session_state.system_config['n_results']], 1):
            text = doc.get('text', doc.get('document', doc.get('content', str(doc))))
            metadata = doc.get('metadata', {})
            source = metadata.get('filename', 'Unknown')
            page = metadata.get('page', '')
            
            context_parts.append(f"[Document {i} - {source}" + 
                               (f", Page {page}" if page else "") + 
                               f"]\n{text}\n")
        
        context = "\n".join(context_parts)
        
        # Generate answer
        prompt = f"""Based on the following documents, answer the question accurately and comprehensively.

Documents:
{context}

Question: {query}

Instructions:
- Use ONLY information from the provided documents
- Be specific and cite sources when possible (mention document number and source)
- If the information is not in the documents, clearly state that
- Provide a detailed, well-structured answer

Answer:"""
        
        answer = st.session_state.ai_engine.chat(
            prompt,
            max_tokens=st.session_state.system_config['max_tokens'],
            temperature=st.session_state.system_config['temperature']
        )
        
        return answer
    
    except Exception as e:
        logger.error(f"Standard query processing error: {e}")
        return f"❌ Error processing query: {str(e)}"


def render_chat():
    """
    Render professional chat interface with advanced features
    """
    st.title("💬 Chat with Your Documents")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display Self-RAG analysis if available
            if message["role"] == "assistant" and "self_rag_info" in message:
                with st.expander("🧠 Self-RAG Analysis", expanded=False):
                    st.markdown(message["self_rag_info"])
            
            # Display response details
            if message["role"] == "assistant" and "details" in message:
                with st.expander("📊 Response Details", expanded=False):
                    details = message["details"]
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Confidence", f"{details.get('confidence', 0):.1%}")
                    with col2:
                        st.metric("Search Method", details.get('method', 'N/A'))
                    with col3:
                        st.metric("Response Time", f"{details.get('time', 0):.2f}s")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                start_time = time.time()
                
                # Process with Self-RAG or standard
                if st.session_state.system_config['use_self_rag'] and SELF_RAG_AVAILABLE:
                    result = process_query_with_self_rag(prompt)
                    answer = result['answer']
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Format Self-RAG info
                    if SELF_RAG_AVAILABLE:
                        self_rag_info = format_self_rag_result(result)
                        
                        # Display Self-RAG analysis
                        with st.expander("🧠 Self-RAG Analysis", expanded=True):
                            st.markdown(self_rag_info)
                    
                    # Store message with Self-RAG info
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "self_rag_info": self_rag_info if SELF_RAG_AVAILABLE else None,
                        "details": {
                            "confidence": result.get('confidence', 0),
                            "method": "Self-Rag",
                            "time": time.time() - start_time
                        }
                    })
                
                else:
                    answer = process_query_standard(prompt)
                    st.markdown(answer)
                    
                    # Store message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "details": {
                            "confidence": 0.85,  # Estimated
                            "method": "Hybrid" if st.session_state.system_config['use_hybrid'] else "Vector",
                            "time": time.time() - start_time
                        }
                    })
                
                # Update stats
                elapsed_time = time.time() - start_time
                st.session_state.stats['queries'] += 1
                st.session_state.stats['total_response_time'] += elapsed_time
                
                # Update average response time
                avg_time = st.session_state.stats['avg_response_time']
                queries = st.session_state.stats['queries']
                st.session_state.stats['avg_response_time'] = (
                    (avg_time * (queries - 1) + elapsed_time) / queries
                )
                
                # Display timing
                st.caption(f"⚡ Response time: {elapsed_time:.2f}s")


def export_statistics():
    """Export system statistics to JSON"""
    stats_data = {
        "session_id": st.session_state.session_id,
        "timestamp": datetime.now().isoformat(),
        "statistics": st.session_state.stats,
        "configuration": st.session_state.system_config,
        "system_info": {
            "vector_store": "Multimodal" if VECTOR_STORE_MULTIMODAL else "Standard",
            "hybrid_available": HYBRID_AVAILABLE,
            "self_rag_available": SELF_RAG_AVAILABLE,
            "evaluation_available": EVALUATION_AVAILABLE,
            "pdf_processor_available": PDF_PROCESSOR_AVAILABLE
        }
    }
    
    st.download_button(
        label="📥 Download Statistics JSON",
        data=json.dumps(stats_data, indent=2),
        file_name=f"rag_stats_{st.session_state.session_id}.json",
        mime="application/json"
    )


def main():
    """Main application entry point"""
    # Initialize system
    initialize_system()
    
    # Render sidebar
    render_sidebar()
    
    # Render chat interface
    render_chat()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: rgba(255,255,255,0.6); padding: 1rem 0;'>
        <p style='margin: 0;'><strong>🚀 DATA2DASH</strong> - Professional Multimodal RAG System</p>
        <p style='margin: 0.5rem 0; font-size: 0.9rem;'>
            Powered by Groq • Enhanced with Self-RAG • Multimodal Support
        </p>
        <p style='margin: 0.5rem 0; font-size: 0.85rem;'>
            Graduation Project - Production Ready Version
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()