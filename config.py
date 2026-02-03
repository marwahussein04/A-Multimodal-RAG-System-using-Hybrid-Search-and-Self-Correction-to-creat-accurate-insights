"""
Configuration Management for MultiModal AI Assistant
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Application configuration"""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # Model Configuration
    TEXT_MODEL = os.getenv("TEXT_MODEL", "llama-3.3-70b-versatile")
    VISION_MODEL = os.getenv("VISION_MODEL", "llama-4-scout-17b-16e-instruct")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    # File Processing
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "200"))  # MB
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Directories
    BASE_DIR = Path(__file__).parent
    UPLOAD_DIR = BASE_DIR / "uploads"
    EXTRACTED_DIR = BASE_DIR / "extracted_data"
    VECTOR_DB_DIR = BASE_DIR / "vector_db"
    MEMORY_DIR = BASE_DIR / "memory"
    
    # Supported File Types
    SUPPORTED_EXTENSIONS = {
        'documents': ['.pdf', '.docx', '.doc', '.txt', '.md', '.rtf'],
        'images': ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp'],
        'spreadsheets': ['.xlsx', '.xls', '.csv'],
        'presentations': ['.pptx', '.ppt'],
        'audio': ['.mp3', '.wav', '.m4a', '.ogg'],
        'archives': ['.zip', '.rar', '.7z']
    }
    
    # UI Configuration
    PAGE_TITLE = "ðŸ¤– MultiModal AI Assistant"
    PAGE_ICON = "ðŸ¤–"
    LAYOUT = "wide"
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist"""
        for directory in [cls.UPLOAD_DIR, cls.EXTRACTED_DIR, 
                         cls.VECTOR_DB_DIR, cls.MEMORY_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate_api_keys(cls):
        """Validate that required API keys are present"""
        missing_keys = []
        
        if not cls.GROQ_API_KEY:
            missing_keys.append("GROQ_API_KEY")
            
        return missing_keys

# Initialize directories on import
Config.create_directories()