""" 
🚀 DATA2DASH - ChatGPT Style Edition
نسخة احترافية بأسلوب ChatGPT مع Multimodal RAG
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
from vector_store import VectorStore, ConversationMemory
from cache_system import ProcessingCache

try:
    from advanced_pdf_processor import AdvancedPDFProcessor
    PDF_PROCESSOR_AVAILABLE = True
except:
    PDF_PROCESSOR_AVAILABLE = False

st.set_page_config(
    page_title="🚀 DATA2DASH AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS - ChatGPT Style with Clear Colors
st.markdown("""
<style>
    /* Main container and background */
    .stApp {
        background-color: #1a1a1a;
    }
    
    /* All text elements - white color */
    .stApp, .stApp * {
        color: #ffffff !important;
    }
    
    /* Chat messages styling */
    .stChatMessage {
        background-color: #2d2d2d;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    
    /* User message */
    .stChatMessage[data-testid="user-message"] {
        background-color: #3d3d3d;
    }
    
    /* Assistant message */
    .stChatMessage[data-testid="assistant-message"] {
        background-color: #2d2d2d;
    }
    
    /* Chat input box */
    .stChatInput textarea {
        background-color: #2d2d2d !important;
        color: #ffffff !important;
        border: 1px solid #444444;
        border-radius: 8px;
    }
    
    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background-color: #252525;
    }
    
    /* Sidebar text */
    .css-1d391kg *, [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* Buttons */
    .stButton button {
        background-color: #4a4a4a;
        color: #ffffff !important;
        border: none;
        border-radius: 6px;
        padding: 8px 16px;
        transition: all 0.3s;
    }
    
    .stButton button:hover {
        background-color: #5a5a5a;
        transform: translateY(-2px);
    }
    
    /* File uploader */
    .stFileUploader {
        background-color: #2d2d2d;
        border-radius: 8px;
        padding: 10px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #2d2d2d !important;
        color: #ffffff !important;
        border-radius: 6px;
    }
    
    /* Markdown text */
    .stMarkdown, .stMarkdown * {
        color: #ffffff !important;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
    }
    
    /* Code blocks */
    code {
        background-color: #3d3d3d !important;
        color: #00ff88 !important;
        padding: 2px 6px;
        border-radius: 4px;
    }
    
    pre code {
        background-color: #2d2d2d !important;
        color: #ffffff !important;
        display: block;
        padding: 15px;
        border-radius: 8px;
    }
    
    /* Tables */
    table {
        color: #ffffff !important;
        background-color: #2d2d2d !important;
    }
    
    th {
        background-color: #3d3d3d !important;
        color: #ffffff !important;
    }
    
    td {
        background-color: #2d2d2d !important;
        color: #ffffff !important;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #00ff88 !important;
    }
    
    /* Success/Error/Info messages */
    .stSuccess, .stError, .stWarning, .stInfo {
        color: #ffffff !important;
    }
    
    /* Caption text */
    .stCaptionContainer {
        color: #b0b0b0 !important;
    }
    
    /* Header custom styling */
    .custom-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .custom-header h1 {
        color: #ffffff !important;
        font-size: 2.5em;
        margin: 0;
        font-weight: bold;
    }
    
    .custom-header p {
        color: #e0e0e0 !important;
        font-size: 1.1em;
        margin-top: 10px;
    }
    
    /* File info text */
    .element-container p, .element-container div {
        color: #ffffff !important;
    }
    
    /* Ensure all text is visible */
    * {
        color: #ffffff !important;
    }
    
    /* Override any dark text */
    [class*="st"] {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

class EquationFilter:
    """فلتر ذكي للمعادلات"""
    
    MATH_SYMBOLS = {
        '∫', '∑', '∏', '∂', '∇', '√', '±', '∞', '≈', '≠', '≤', '≥',
        '∈', '∉', '⊂', '⊃', '∪', '∩', '→', '←', '↔', '∝',
        'α', 'β', 'γ', 'δ', 'ε', 'θ', 'λ', 'μ', 'σ', 'π', 'ω'
    }
    
    ID_PATTERNS = [
        r'^id\s*=\s*[A-Za-z0-9_-]+$',
        r'^[A-Za-z0-9_-]{8,}$',
        r'^http[s]?://',
        r'^\d+$',
    ]
    
    @classmethod
    def is_real_equation(cls, text: str) -> bool:
        text = text.strip()
        if len(text) < 3 or len(text) > 500:
            return False
        
        for pattern in cls.ID_PATTERNS:
            if re.match(pattern, text, re.IGNORECASE):
                return False
        
        has_equals = '=' in text
        has_math_symbol = any(symbol in text for symbol in cls.MATH_SYMBOLS)
        has_structure = any(char in text for char in '()[]{}xyz')
        
        return (has_equals or has_math_symbol) and has_structure
    
    @classmethod
    def clean_latex(cls, latex: str) -> str:
        replacements = {
            '(cid:0)': '', '(cid:1)': '', '(cid:62)': r'^\top',
            '(cid:48)': "'", '(cid:80)': r'\sum',
            '∝': r'\propto', '≈': r'\approx', '≠': r'\neq',
            '≤': r'\leq', '≥': r'\geq', '∈': r'\in',
            '∫': r'\int', '∑': r'\sum', '∏': r'\prod',
            '∂': r'\partial', '∇': r'\nabla', '√': r'\sqrt',
            '±': r'\pm', '∞': r'\infty',
            'α': r'\alpha', 'β': r'\beta', 'γ': r'\gamma',
            'δ': r'\delta', 'ε': r'\epsilon', 'θ': r'\theta',
            'λ': r'\lambda', 'μ': r'\mu', 'σ': r'\sigma',
            'π': r'\pi', 'ω': r'\omega',
        }
        
        cleaned = latex
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

def init_session_state():
    """تهيئة الجلسة"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.uploaded_files = []
        st.session_state.file_contents = {}
        st.session_state.conversation_context = []  # للسياق الكامل
        st.session_state.cache = ProcessingCache()
        
        try:
            st.session_state.ai_engine = EnhancedAIEngine()
        except Exception as e:
            st.error(f"⚠️ AI Engine Error: {str(e)}")
            st.info("💡 Make sure GROQ_API_KEY is set in your .env file")
            st.stop()
        
        st.session_state.document_processor = DocumentProcessor()
        st.session_state.vector_store = VectorStore(
            collection_name=f"docs_{st.session_state.session_id[:8]}"
        )
        st.session_state.conversation_memory = ConversationMemory()
        st.session_state.conversation_memory.create_session(st.session_state.session_id)
        
        if PDF_PROCESSOR_AVAILABLE:
            st.session_state.pdf_processor = AdvancedPDFProcessor()
        else:
            st.session_state.pdf_processor = None

def display_header():
    """عرض العنوان - بسيط وأنيق"""
    st.markdown("""
    <div class='custom-header'>
        <h1>🚀 DATA2DASH AI</h1>
        <p>Intelligent Research Assistant with Multimodal RAG</p>
    </div>
    """, unsafe_allow_html=True)

def is_arabic(text: str) -> bool:
    """كشف العربية"""
    return bool(re.compile(r'[\u0600-\u06FF]').search(text))

def sidebar_content():
    """الشريط الجانبي - نظيف"""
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
        st.markdown("### ⚙️ Settings")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.conversation_context = []
                st.session_state.ai_engine.clear_history()
                st.rerun()
        
        with col2:
            if st.button("New Session", use_container_width=True):
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.messages = []
                st.session_state.conversation_context = []
                st.session_state.uploaded_files = []
                st.session_state.file_contents = {}
                st.rerun()
        
        # Cache info
        with st.expander("💾 Cache Info"):
            cache_stats = st.session_state.cache.get_cache_stats()
            st.markdown(f"""
- Files: {cache_stats['total_cached_files']}
- Size: {cache_stats['cache_size_mb']} MB
            """)
            if st.button("Clear Cache", use_container_width=True):
                st.session_state.cache.clear_cache()
                st.success("Cache cleared")
        
        return {}

def process_uploaded_file_with_cache(uploaded_file):
    """معالجة الملف مع Cache"""
    try:
        file_path = Config.UPLOAD_DIR / uploaded_file.name
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        cached_data = st.session_state.cache.load_from_cache(str(file_path))
        
        if cached_data:
            st.success(f"⚡ Loaded: {uploaded_file.name}")
        else:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                if uploaded_file.name.lower().endswith('.pdf') and st.session_state.pdf_processor:
                    pdf_data = st.session_state.pdf_processor.extract_all(str(file_path))
                    
                    real_equations = [
                        eq for eq in pdf_data.get('equations', [])
                        if EquationFilter.is_real_equation(eq['equation'])
                    ]
                    
                    for eq in real_equations:
                        eq['latex'] = EquationFilter.clean_latex(eq['latex'])
                    
                    pdf_data['equations'] = real_equations
                    st.session_state.cache.save_to_cache(str(file_path), pdf_data)
                    cached_data = pdf_data
                    
                    st.success(f"✅ Processed: {uploaded_file.name}")
        
        # حفظ المحتوى
        st.session_state.file_contents[uploaded_file.name] = {
            'text': cached_data.get('text', ''),
            'metadata': cached_data.get('metadata', {}),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'full_data': cached_data
        }
        
        # الفهرسة
        if cached_data.get('text'):
            st.session_state.vector_store.add_document_with_chunks(
                text=cached_data['text'],
                metadata={
                    'filename': uploaded_file.name,
                    'type': 'pdf'
                }
            )
        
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
        st.error(f"Error: {str(e)}")

def build_context_prompt(user_message: str) -> str:
    """بناء prompt قوي مع السياق الكامل"""
    # جمع معلومات الملفات
    files_context = ""
    if st.session_state.uploaded_files:
        files_list = []
        for f in st.session_state.uploaded_files:
            files_list.append(f"- {f['filename']} ({f['num_pages']} pages, {len(f['equations'])} equations, {len(f['tables'])} tables)")
        files_context = "\n\n**UPLOADED DOCUMENTS:**\n" + "\n".join(files_list)
    
    # جمع سياق المحادثة السابقة
    conversation_context = ""
    if st.session_state.conversation_context:
        recent_context = st.session_state.conversation_context[-6:]  # آخر 3 أسئلة وإجابات
        conversation_context = "\n\n**RECENT CONVERSATION:**\n" + "\n".join(recent_context)
    
    # جمع السياق من الـ Vector Store
    vector_context = ""
    if st.session_state.vector_store.get_collection_count() > 0:
        relevant_docs = st.session_state.vector_store.get_relevant_context(user_message, n_results=5)
        if relevant_docs:
            vector_context = f"\n\n**RELEVANT CONTENT FROM DOCUMENTS:**\n{relevant_docs}"
    
    # بناء الـ prompt الكامل
    full_context = f"""{files_context}{conversation_context}{vector_context}

**USER QUESTION:**
{user_message}

**INSTRUCTIONS:**
- Answer naturally and conversationally like ChatGPT
- Use information from the uploaded documents when relevant
- If the question is about equations, explain them clearly in context
- If the question is about tables, format them properly
- If asking "what is RAG", explain it based on the document content, not just the acronym
- Maintain context from previous messages
- Be concise but comprehensive
- Use markdown for formatting (bold, lists, code blocks, tables)
"""
    
    return full_context

def chatgpt_style_response(user_message: str) -> str:
    """استجابة بأسلوب ChatGPT الطبيعي"""
    # بناء السياق الكامل
    context_prompt = build_context_prompt(user_message)
    
    # تحديد اللغة
    language = "ar" if is_arabic(user_message) else "en"
    
    # System prompt قوي
    if language == "ar":
        system_prompt = """أنت مساعد ذكي متخصص في البحث العلمي.

أسلوب الرد:
- تحدث بطريقة طبيعية ومحادثة كأنك ChatGPT
- استخدم المعلومات من المستندات المرفوعة عند الإجابة
- اشرح المفاهيم بوضوح مع السياق
- نسّق الإجابات بشكل جميل باستخدام Markdown
- حافظ على سياق المحادثة السابقة
- كن دقيقاً ومفيداً

عند السؤال عن:
- **المعادلات**: اشرحها في سياق البحث، ليس كرموز فقط
- **الجداول**: اعرضها بتنسيق واضح
- **المفاهيم** (مثل RAG): اشرحها من المستند، ليس فقط الاختصار
- **ملخصات**: قدم ملخص شامل ومفيد"""
    else:
        system_prompt = """You are an intelligent research assistant.

Response style:
- Speak naturally and conversationally like ChatGPT
- Use information from uploaded documents when answering
- Explain concepts clearly with context
- Format answers beautifully using Markdown
- Maintain conversation context
- Be accurate and helpful

When asked about:
- **Equations**: Explain them in research context, not just as symbols
- **Tables**: Display them with clear formatting
- **Concepts** (like RAG): Explain from the document, not just the acronym
- **Summaries**: Provide comprehensive and useful summaries"""
    
    # الحصول على الرد
    response = st.session_state.ai_engine.chat(
        message=context_prompt,
        system_prompt=system_prompt,
        temperature=0.7,
        max_tokens=4096
    )
    
    # حفظ في سياق المحادثة
    st.session_state.conversation_context.append(f"User: {user_message}")
    st.session_state.conversation_context.append(f"Assistant: {response[:200]}...")  # حفظ بداية الرد
    
    return response

def main():
    """التطبيق الرئيسي"""
    init_session_state()
    display_header()
    sidebar_content()
    
    # عرض المحادثة
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # إدخال المحادثة
    if prompt := st.chat_input("Message DATA2DASH..."):
        # عرض سؤال المستخدم
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # الحصول على الرد
        with st.chat_message("assistant"):
            with st.spinner(""):
                start_time = time.time()
                response = chatgpt_style_response(prompt)
                elapsed = time.time() - start_time
                
                st.markdown(response)
                st.caption(f"⚡ {elapsed:.1f}s")
        
        # حفظ الرد
        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

if __name__ == "__main__":
    main()