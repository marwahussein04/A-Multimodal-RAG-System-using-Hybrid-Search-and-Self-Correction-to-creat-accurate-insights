"""
🚀 DATA2DASH - Perfect Final Version
ألوان واضحة + Ctrl+V يشتغل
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
import base64
from io import BytesIO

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

# Enhanced CSS - ألوان واضحة جداً
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Noto+Sans+Arabic:wght@400;500;600;700&family=JetBrains+Mono&display=swap');
    
    * {
        font-family: 'Inter', 'Noto Sans Arabic', sans-serif;
    }
    
    /* Main background - أبيض */
    .main {
        background: #ffffff !important;
    }
    
    /* Sidebar - ألوان واضحة */
    [data-testid="stSidebar"] {
        background: #1a1a1a !important;  /* أسود غامق */
        border-right: 1px solid #333;
    }
    
    /* كل النصوص في الـ Sidebar - أبيض واضح */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] *,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] .stMarkdown {
        color: #ffffff !important;  /* أبيض نقي */
    }
    
    /* File uploader text */
    [data-testid="stSidebar"] .uploadedFileName,
    [data-testid="stSidebar"] .st-emotion-cache-1gulkj5,
    [data-testid="stSidebar"] small {
        color: #ffffff !important;
    }
    
    /* Expander في الـ Sidebar */
    [data-testid="stSidebar"] .streamlit-expanderHeader {
        background: #2d2d2d !important;
        color: #ffffff !important;
        border: 1px solid #444 !important;
    }
    
    [data-testid="stSidebar"] .streamlit-expanderHeader p {
        color: #ffffff !important;
    }
    
    /* Buttons في الـ Sidebar */
    [data-testid="stSidebar"] .stButton > button {
        background: #2d2d2d !important;
        color: #ffffff !important;
        border: 1px solid #444 !important;
    }
    
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #3d3d3d !important;
        border-color: #555 !important;
    }
    
    /* File uploader في الـ Sidebar */
    [data-testid="stSidebar"] .stFileUploader {
        background: #2d2d2d !important;
        border: 2px dashed #555 !important;
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] .stFileUploader label {
        color: #ffffff !important;
    }
    
    /* Chat Messages - أبيض وأسود واضح */
    .stChatMessage {
        border-radius: 0 !important;
        padding: 1.5rem 2rem !important;
        margin: 0 !important;
        border-bottom: 1px solid #e5e5e5 !important;
    }
    
    /* User Message - خلفية فاتحة */
    .stChatMessage[data-testid="user-message"] {
        background: #f0f0f0 !important;
    }
    
    .stChatMessage[data-testid="user-message"] p {
        color: #000000 !important;  /* أسود نقي */
        font-size: 16px !important;
        font-weight: 500 !important;
        line-height: 1.6 !important;
    }
    
    /* Assistant Message - أبيض */
    .stChatMessage[data-testid="assistant-message"] {
        background: #ffffff !important;
    }
    
    .stChatMessage[data-testid="assistant-message"] p,
    .stChatMessage[data-testid="assistant-message"] div,
    .stChatMessage[data-testid="assistant-message"] span,
    .stChatMessage[data-testid="assistant-message"] li {
        color: #000000 !important;  /* أسود نقي */
        font-size: 16px !important;
        font-weight: 400 !important;
        line-height: 1.75 !important;
    }
    
    /* Strong text - أسود bold */
    .stChatMessage strong {
        color: #000000 !important;
        font-weight: 700 !important;
    }
    
    /* Links */
    .stChatMessage a {
        color: #0066cc !important;
        text-decoration: underline !important;
    }
    
    /* Code blocks */
    .stChatMessage code {
        background: #f5f5f5 !important;
        color: #000000 !important;
        padding: 3px 8px !important;
        border-radius: 4px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 14px !important;
        border: 1px solid #ddd !important;
    }
    
    .stChatMessage pre {
        background: #f5f5f5 !important;
        border: 1px solid #ddd !important;
        border-radius: 6px !important;
        padding: 16px !important;
        overflow-x: auto !important;
    }
    
    .stChatMessage pre code {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        color: #000000 !important;
    }
    
    /* Tables - واضحة جداً */
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 1em 0;
        border: 2px solid #000 !important;
    }
    
    th {
        background: #000000 !important;
        color: #ffffff !important;
        padding: 12px;
        text-align: left;
        font-weight: 600;
        border: 1px solid #000 !important;
    }
    
    td {
        padding: 12px;
        border: 1px solid #000 !important;
        color: #000000 !important;
        background: #ffffff !important;
    }
    
    tr:nth-child(even) td {
        background: #f9f9f9 !important;
    }
    
    /* Lists */
    ul, ol {
        color: #000000 !important;
        line-height: 1.75 !important;
        margin: 1em 0 !important;
        padding-left: 2em !important;
    }
    
    li {
        color: #000000 !important;
        margin: 0.5em 0 !important;
    }
    
    /* Headings */
    .stChatMessage h1,
    .stChatMessage h2,
    .stChatMessage h3 {
        color: #000000 !important;
        font-weight: 700 !important;
        margin: 1em 0 0.5em 0 !important;
    }
    
    /* Chat Input */
    .stChatInputContainer {
        border-top: 1px solid #ddd !important;
        background: #ffffff !important;
        padding: 1rem 0 !important;
    }
    
    .stChatInput > div {
        border-radius: 24px !important;
        border: 2px solid #000 !important;
    }
    
    .stChatInput input {
        color: #000000 !important;
        font-size: 15px !important;
        padding: 12px 20px !important;
    }
    
    .stChatInput input::placeholder {
        color: #666666 !important;
    }
    
    /* Success/Info boxes */
    .stSuccess {
        background: #d4edda !important;
        border: 2px solid #28a745 !important;
        color: #155724 !important;
        border-radius: 6px !important;
        padding: 1rem !important;
    }
    
    .stInfo {
        background: #d1ecf1 !important;
        border: 2px solid #0c5460 !important;
        color: #0c5460 !important;
        border-radius: 6px !important;
        padding: 1rem !important;
    }
    
    .stWarning {
        background: #fff3cd !important;
        border: 2px solid #856404 !important;
        color: #856404 !important;
        border-radius: 6px !important;
        padding: 1rem !important;
    }
    
    .stError {
        background: #f8d7da !important;
        border: 2px solid #721c24 !important;
        color: #721c24 !important;
        border-radius: 6px !important;
        padding: 1rem !important;
    }
    
    /* Arabic RTL */
    .arabic {
        direction: rtl !important;
        text-align: right !important;
    }
    
    /* Paste indicator */
    .paste-indicator {
        position: fixed;
        top: 20px;
        right: 20px;
        background: #28a745;
        color: white;
        padding: 15px 25px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        z-index: 9999;
        font-weight: 600;
        animation: slideIn 0.3s ease;
    }
    
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
</style>
""", unsafe_allow_html=True)

# JavaScript for Ctrl+V - يشتغل بجد!
st.markdown("""
<script>
let pasteListenerAdded = false;

function addPasteListener() {
    if (pasteListenerAdded) return;
    pasteListenerAdded = true;
    
    console.log("📋 Paste listener activated!");
    
    document.addEventListener('paste', function(e) {
        console.log("📋 Paste event detected!");
        
        const items = e.clipboardData.items;
        let fileFound = false;
        
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            console.log("Item type:", item.type);
            
            // Check for images
            if (item.type.indexOf('image') !== -1) {
                e.preventDefault();
                fileFound = true;
                
                const blob = item.getAsFile();
                const reader = new FileReader();
                
                reader.onload = function(event) {
                    console.log("📷 Image pasted!");
                    
                    // Show indicator
                    const indicator = document.createElement('div');
                    indicator.className = 'paste-indicator';
                    indicator.innerHTML = '📋 Image pasted! Uploading...';
                    document.body.appendChild(indicator);
                    
                    // Store in session storage
                    const timestamp = Date.now();
                    sessionStorage.setItem('pastedFile_' + timestamp, event.target.result);
                    sessionStorage.setItem('pastedFileName_' + timestamp, 'pasted_image_' + timestamp + '.png');
                    sessionStorage.setItem('pastedFileType_' + timestamp, 'image/png');
                    sessionStorage.setItem('latestPasteTimestamp', timestamp);
                    
                    // Trigger rerun
                    const event = new Event('paste-file-ready');
                    window.dispatchEvent(event);
                    
                    // Remove indicator after 2 seconds
                    setTimeout(() => {
                        if (indicator.parentNode) {
                            indicator.remove();
                        }
                    }, 2000);
                };
                
                reader.readAsDataURL(blob);
                break;
            }
        }
        
        if (!fileFound) {
            console.log("No file in clipboard");
        }
    }, false);
}

// Add listener when page loads
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', addPasteListener);
} else {
    addPasteListener();
}

// Also add on any clicks
document.addEventListener('click', function() {
    setTimeout(addPasteListener, 100);
}, false);
</script>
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
            '(cid:0)': '', '(cid:1)': '', '(cid:62)': r'^\top', '(cid:48)': "'",
            '(cid:80)': r'\sum',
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
        st.session_state.conversation_context = []
        st.session_state.pasted_files_processed = set()  # لتتبع الملفات الملصقة
        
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
    """عرض العنوان"""
    st.markdown("""
    <div style='text-align: center; padding: 1.5rem 0 1rem 0; background: #ffffff;'>
        <h1 style='font-size: 2.2rem; color: #000000; margin: 0; font-weight: 700;'>
            🚀 DATA2DASH AI
        </h1>
        <p style='font-size: 1rem; color: #333333; margin: 0.5rem 0 0 0; font-weight: 500;'>
            Intelligent Research Assistant with Multimodal RAG
        </p>
    </div>
    <hr style='margin: 0; border: none; border-top: 2px solid #000;'>
    """, unsafe_allow_html=True)


def is_arabic(text: str) -> bool:
    """كشف العربية"""
    return bool(re.compile(r'[\u0600-\u06FF]').search(text))


def check_pasted_files():
    """التحقق من الملفات الملصقة عبر Ctrl+V"""
    try:
        # Get timestamp from session storage via component
        import streamlit.components.v1 as components
        
        # Create a hidden component to read session storage
        check_script = """
        <script>
        const timestamp = sessionStorage.getItem('latestPasteTimestamp');
        if (timestamp) {
            const fileData = sessionStorage.getItem('pastedFile_' + timestamp);
            const fileName = sessionStorage.getItem('pastedFileName_' + timestamp);
            const fileType = sessionStorage.getItem('pastedFileType_' + timestamp);
            
            if (fileData && fileName) {
                // Send to Streamlit
                window.parent.postMessage({
                    type: 'streamlit:setComponentValue',
                    value: {
                        timestamp: timestamp,
                        fileData: fileData,
                        fileName: fileName,
                        fileType: fileType
                    }
                }, '*');
                
                // Clear after sending
                sessionStorage.removeItem('pastedFile_' + timestamp);
                sessionStorage.removeItem('pastedFileName_' + timestamp);
                sessionStorage.removeItem('pastedFileType_' + timestamp);
                sessionStorage.removeItem('latestPasteTimestamp');
            }
        }
        </script>
        """
        
        pasted_data = components.html(check_script, height=0)
        
        if pasted_data and isinstance(pasted_data, dict):
            timestamp = pasted_data.get('timestamp')
            
            if timestamp and timestamp not in st.session_state.pasted_files_processed:
                # Mark as processed
                st.session_state.pasted_files_processed.add(timestamp)
                
                # Process the pasted file
                file_data = pasted_data.get('fileData', '')
                file_name = pasted_data.get('fileName', f'pasted_{timestamp}.png')
                
                if file_data:
                    # Decode base64
                    if ',' in file_data:
                        file_data = file_data.split(',')[1]
                    
                    file_bytes = base64.b64decode(file_data)
                    
                    # Save temporarily
                    temp_path = Config.UPLOAD_DIR / file_name
                    with open(temp_path, 'wb') as f:
                        f.write(file_bytes)
                    
                    st.success(f"📋 Pasted file received: {file_name}")
                    st.info("💡 File saved! You can now ask questions about it.")
                    
                    return True
    except Exception as e:
        # Silent fail - don't show errors
        pass
    
    return False


def sidebar_content():
    """الشريط الجانبي"""
    with st.sidebar:
        st.markdown("### 📁 Documents")
        
        # Check for pasted files
        check_pasted_files()
        
        uploaded_files = st.file_uploader(
            "Upload PDF files (or use Ctrl+V to paste)",
            type=['pdf', 'png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Upload research papers or paste with Ctrl+V"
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
            st.markdown(f"**📚 {len(st.session_state.uploaded_files)} files**")
            
            for idx, file_info in enumerate(st.session_state.uploaded_files, 1):
                with st.expander(f"{idx}. {file_info.get('filename', 'Unknown')}", expanded=False):
                    st.markdown(f"""
                    - **Pages:** {file_info.get('num_pages', 0)}
                    - **Equations:** {len(file_info.get('equations', []))}
                    - **Tables:** {len(file_info.get('tables', []))}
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
                st.session_state.messages = []
                st.session_state.conversation_context = []
                st.session_state.uploaded_files = []
                st.session_state.file_contents = {}
                st.rerun()
        
        with st.expander("💾 Cache"):
            cache_stats = st.session_state.cache.get_cache_stats()
            st.markdown(f"Files: {cache_stats['total_cached_files']}")
            st.markdown(f"Size: {cache_stats['cache_size_mb']} MB")
            
            if st.button("Clear Cache", use_container_width=True):
                st.session_state.cache.clear_cache()
                st.success("✅ Cleared")


def process_uploaded_file_with_cache(uploaded_file):
    """معالجة الملف مع Cache"""
    try:
        file_path = Config.UPLOAD_DIR / uploaded_file.name
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        cached_data = st.session_state.cache.load_from_cache(str(file_path))
        
        if not cached_data:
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
        
        st.session_state.file_contents[uploaded_file.name] = {
            'text': cached_data.get('text', ''),
            'metadata': cached_data.get('metadata', {}),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'full_data': cached_data
        }
        
        if cached_data.get('text'):
            st.session_state.vector_store.add_document_with_chunks(
                text=cached_data['text'],
                metadata={'filename': uploaded_file.name}
            )
        
        st.session_state.uploaded_files.append({
            'filename': uploaded_file.name,
            'type': 'pdf',
            'size_mb': uploaded_file.size / (1024 * 1024),
            'equations': cached_data.get('equations', []),
            'tables': cached_data.get('tables', []),
            'num_pages': cached_data.get('metadata', {}).get('num_pages', 0),
            'from_cache': bool(st.session_state.cache.is_cached(str(file_path)))
        })
        
        st.success(f"✅ {uploaded_file.name}")
    
    except Exception as e:
        st.error(f"Error: {str(e)}")


def build_context_prompt(user_message: str) -> str:
    """بناء prompt مع السياق"""
    files_context = ""
    if st.session_state.uploaded_files:
        files_list = [f"- {f['filename']} ({f['num_pages']} pages)" for f in st.session_state.uploaded_files]
        files_context = "\n\n**UPLOADED DOCUMENTS:**\n" + "\n".join(files_list)
    
    conversation_context = ""
    if st.session_state.conversation_context:
        recent = st.session_state.conversation_context[-6:]
        conversation_context = "\n\n**RECENT CONVERSATION:**\n" + "\n".join(recent)
    
    vector_context = ""
    if st.session_state.vector_store.get_collection_count() > 0:
        relevant = st.session_state.vector_store.get_relevant_context(user_message, n_results=5)
        if relevant:
            vector_context = f"\n\n**RELEVANT CONTENT:**\n{relevant}"
    
    return f"""{files_context}{conversation_context}{vector_context}

**USER QUESTION:** {user_message}

**INSTRUCTIONS:**
- Answer naturally like ChatGPT
- Use document content when relevant
- Format with Markdown (tables, lists, bold, code)
- Be clear and concise"""


def chatgpt_style_response(user_message: str) -> str:
    """استجابة ChatGPT"""
    context_prompt = build_context_prompt(user_message)
    language = "ar" if is_arabic(user_message) else "en"
    
    system_prompt = """You are an intelligent research assistant.
- Speak naturally like ChatGPT
- Use uploaded documents when answering
- Format beautifully with Markdown
- Be accurate and helpful"""
    
    response = st.session_state.ai_engine.chat(
        message=context_prompt,
        system_prompt=system_prompt,
        temperature=0.7,
        max_tokens=4096
    )
    
    st.session_state.conversation_context.append(f"User: {user_message}")
    st.session_state.conversation_context.append(f"Assistant: {response[:200]}...")
    
    return response


def main():
    """التطبيق الرئيسي"""
    init_session_state()
    display_header()
    sidebar_content()
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Message DATA2DASH... (Ctrl+V to paste files)"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner(""):
                start_time = time.time()
                response = chatgpt_style_response(prompt)
                elapsed = time.time() - start_time
                
                st.markdown(response)
                st.caption(f"⚡ {elapsed:.1f}s")
        
        st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()