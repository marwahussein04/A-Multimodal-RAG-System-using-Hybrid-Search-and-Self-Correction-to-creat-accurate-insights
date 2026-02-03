"""
Document Processing Module
Handles extraction and processing of various file formats
"""

import io
import os
import base64
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import mimetypes

# PDF Processing
try:
    import PyPDF2
    from pdfplumber import open as pdf_open
    from pdf2image import convert_from_bytes
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: PDF processing libraries not available")

# Document Processing
try:
    import docx
    from pptx import Presentation
    import openpyxl
    import pandas as pd
    OFFICE_AVAILABLE = True
except ImportError:
    OFFICE_AVAILABLE = False
    print("Warning: Office document libraries not available")

# Image Processing
try:
    from PIL import Image
    import pytesseract
    IMAGE_AVAILABLE = True
except ImportError:
    IMAGE_AVAILABLE = False
    print("Warning: Image processing libraries not available")

# Audio Processing
try:
    import speech_recognition as sr
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("Warning: Audio processing libraries not available")

from config import Config


class DocumentProcessor:
    """Main document processor class"""
    
    def __init__(self):
        """Initialize document processor"""
        self.supported_formats = Config.SUPPORTED_EXTENSIONS
        self.max_file_size = Config.MAX_FILE_SIZE * 1024 * 1024  # Convert MB to bytes
    
    def process_file(self, file_path: str) -> Dict[str, Any]:
        """
        Process any supported file type
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with extracted content and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size > self.max_file_size:
            raise ValueError(f"File size ({file_size / 1024 / 1024:.2f}MB) exceeds maximum ({Config.MAX_FILE_SIZE}MB)")
        
        # Get file extension
        extension = file_path.suffix.lower()
        
        # Route to appropriate processor
        if extension in self.supported_formats['documents']:
            return self._process_document(file_path)
        elif extension in self.supported_formats['images']:
            return self._process_image(file_path)
        elif extension in self.supported_formats['spreadsheets']:
            return self._process_spreadsheet(file_path)
        elif extension in self.supported_formats['presentations']:
            return self._process_presentation(file_path)
        elif extension in self.supported_formats['audio']:
            return self._process_audio(file_path)
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    
    def _process_document(self, file_path: Path) -> Dict[str, Any]:
        """Process document files (PDF, DOCX, TXT, etc.)"""
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            return self._process_pdf(file_path)
        elif extension in ['.docx', '.doc']:
            return self._process_docx(file_path)
        elif extension in ['.txt', '.md', '.rtf']:
            return self._process_text(file_path)
        else:
            raise ValueError(f"Unsupported document format: {extension}")
    
    def _process_pdf(self, file_path: Path) -> Dict[str, Any]:
        """Process PDF files"""
        if not PDF_AVAILABLE:
            raise ImportError("PDF processing libraries not installed")
        
        result = {
            'type': 'pdf',
            'filename': file_path.name,
            'text': '',
            'pages': [],
            'tables': [],
            'images': [],
            'metadata': {}
        }
        
        try:
            # Extract text and tables using pdfplumber
            with pdf_open(file_path) as pdf:
                result['metadata']['num_pages'] = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages):
                    # Extract text
                    page_text = page.extract_text() or ''
                    result['pages'].append({
                        'page_number': page_num + 1,
                        'text': page_text
                    })
                    result['text'] += page_text + '\n\n'
                    
                    # Extract tables
                    tables = page.extract_tables()
                    for table in tables:
                        result['tables'].append({
                            'page': page_num + 1,
                            'data': table
                        })
        
        except Exception as e:
            result['error'] = f"Error processing PDF: {str(e)}"
        
        return result
    
    def _process_docx(self, file_path: Path) -> Dict[str, Any]:
        """Process DOCX files"""
        if not OFFICE_AVAILABLE:
            raise ImportError("Office document libraries not installed")
        
        result = {
            'type': 'docx',
            'filename': file_path.name,
            'text': '',
            'paragraphs': [],
            'tables': [],
            'metadata': {}
        }
        
        try:
            doc = docx.Document(file_path)
            
            # Extract paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    result['paragraphs'].append(para.text)
                    result['text'] += para.text + '\n'
            
            # Extract tables
            for table_idx, table in enumerate(doc.tables):
                table_data = []
                for row in table.rows:
                    row_data = [cell.text for cell in row.cells]
                    table_data.append(row_data)
                result['tables'].append({
                    'table_number': table_idx + 1,
                    'data': table_data
                })
            
            # Metadata
            result['metadata']['num_paragraphs'] = len(result['paragraphs'])
            result['metadata']['num_tables'] = len(result['tables'])
        
        except Exception as e:
            result['error'] = f"Error processing DOCX: {str(e)}"
        
        return result
    
    def _process_text(self, file_path: Path) -> Dict[str, Any]:
        """Process plain text files"""
        result = {
            'type': 'text',
            'filename': file_path.name,
            'text': '',
            'metadata': {}
        }
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                result['text'] = f.read()
            
            result['metadata']['num_lines'] = len(result['text'].split('\n'))
            result['metadata']['num_words'] = len(result['text'].split())
        
        except Exception as e:
            result['error'] = f"Error processing text file: {str(e)}"
        
        return result
    
    def _process_image(self, file_path: Path) -> Dict[str, Any]:
        """Process image files"""
        if not IMAGE_AVAILABLE:
            raise ImportError("Image processing libraries not installed")
        
        result = {
            'type': 'image',
            'filename': file_path.name,
            'text': '',
            'base64': '',
            'metadata': {}
        }
        
        try:
            # Open image
            img = Image.open(file_path)
            
            # Get metadata
            result['metadata']['size'] = img.size
            result['metadata']['format'] = img.format
            result['metadata']['mode'] = img.mode
            
            # Convert to base64
            buffered = io.BytesIO()
            img.save(buffered, format=img.format or 'PNG')
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            result['base64'] = img_base64
            
            # OCR text extraction (if pytesseract available)
            try:
                text = pytesseract.image_to_string(img)
                result['text'] = text
            except:
                result['text'] = ''
        
        except Exception as e:
            result['error'] = f"Error processing image: {str(e)}"
        
        return result
    
    def _process_spreadsheet(self, file_path: Path) -> Dict[str, Any]:
        """Process spreadsheet files (XLSX, CSV)"""
        if not OFFICE_AVAILABLE:
            raise ImportError("Spreadsheet libraries not installed")
        
        result = {
            'type': 'spreadsheet',
            'filename': file_path.name,
            'text': '',
            'sheets': [],
            'metadata': {}
        }
        
        extension = file_path.suffix.lower()
        
        try:
            if extension == '.csv':
                df = pd.read_csv(file_path)
                result['sheets'].append({
                    'name': 'Sheet1',
                    'data': df.to_dict('records'),
                    'text': df.to_string()
                })
                result['text'] = df.to_string()
            
            elif extension in ['.xlsx', '.xls']:
                excel_file = pd.ExcelFile(file_path)
                for sheet_name in excel_file.sheet_names:
                    df = pd.read_excel(file_path, sheet_name=sheet_name)
                    sheet_text = f"Sheet: {sheet_name}\n{df.to_string()}\n\n"
                    result['sheets'].append({
                        'name': sheet_name,
                        'data': df.to_dict('records'),
                        'text': sheet_text
                    })
                    result['text'] += sheet_text
            
            result['metadata']['num_sheets'] = len(result['sheets'])
        
        except Exception as e:
            result['error'] = f"Error processing spreadsheet: {str(e)}"
        
        return result
    
    def _process_presentation(self, file_path: Path) -> Dict[str, Any]:
        """Process presentation files (PPTX)"""
        if not OFFICE_AVAILABLE:
            raise ImportError("Presentation libraries not installed")
        
        result = {
            'type': 'presentation',
            'filename': file_path.name,
            'text': '',
            'slides': [],
            'metadata': {}
        }
        
        try:
            prs = Presentation(file_path)
            
            for slide_idx, slide in enumerate(prs.slides):
                slide_text = ''
                shapes_data = []
                
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        slide_text += shape.text + '\n'
                        shapes_data.append({
                            'type': 'text',
                            'content': shape.text
                        })
                
                result['slides'].append({
                    'slide_number': slide_idx + 1,
                    'text': slide_text,
                    'shapes': shapes_data
                })
                result['text'] += f"Slide {slide_idx + 1}:\n{slide_text}\n\n"
            
            result['metadata']['num_slides'] = len(result['slides'])
        
        except Exception as e:
            result['error'] = f"Error processing presentation: {str(e)}"
        
        return result
    
    def _process_audio(self, file_path: Path) -> Dict[str, Any]:
        """Process audio files"""
        if not AUDIO_AVAILABLE:
            raise ImportError("Audio processing libraries not installed")
        
        result = {
            'type': 'audio',
            'filename': file_path.name,
            'text': '',
            'metadata': {}
        }
        
        try:
            recognizer = sr.Recognizer()
            
            with sr.AudioFile(str(file_path)) as source:
                audio = recognizer.record(source)
                try:
                    text = recognizer.recognize_google(audio)
                    result['text'] = text
                except sr.UnknownValueError:
                    result['text'] = ''
                    result['error'] = 'Could not understand audio'
                except sr.RequestError as e:
                    result['error'] = f'Speech recognition error: {str(e)}'
        
        except Exception as e:
            result['error'] = f"Error processing audio: {str(e)}"
        
        return result
    
    def extract_text(self, file_path: str) -> str:
        """
        Simple text extraction from any file
        
        Args:
            file_path: Path to file
            
        Returns:
            Extracted text
        """
        result = self.process_file(file_path)
        return result.get('text', '')
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """
        Get file information without full processing
        
        Args:
            file_path: Path to file
            
        Returns:
            File information dictionary
        """
        file_path = Path(file_path)
        
        return {
            'filename': file_path.name,
            'extension': file_path.suffix,
            'size': file_path.stat().st_size,
            'size_mb': file_path.stat().st_size / 1024 / 1024,
            'mime_type': mimetypes.guess_type(file_path)[0]
        }


class ImageToBase64:
    """Helper class for image to base64 conversion"""
    
    @staticmethod
    def from_file(file_path: str) -> str:
        """
        Convert image file to base64
        
        Args:
            file_path: Path to image file
            
        Returns:
            Base64 encoded string
        """
        with open(file_path, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    
    @staticmethod
    def from_bytes(image_bytes: bytes) -> str:
        """
        Convert image bytes to base64
        
        Args:
            image_bytes: Image bytes
            
        Returns:
            Base64 encoded string
        """
        return base64.b64encode(image_bytes).decode()
    
    @staticmethod
    def from_pil(pil_image: 'Image.Image') -> str:
        """
        Convert PIL Image to base64
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            Base64 encoded string
        """
        buffered = io.BytesIO()
        pil_image.save(buffered, format='PNG')
        return base64.b64encode(buffered.getvalue()).decode()


class TableExtractor:
    """Extract and format tables from documents"""
    
    @staticmethod
    def format_table(table_data: List[List[str]]) -> str:
        """
        Format table data as markdown
        
        Args:
            table_data: 2D list of table cells
            
        Returns:
            Markdown formatted table
        """
        if not table_data:
            return ""
        
        # Create header
        header = "| " + " | ".join(str(cell) for cell in table_data[0]) + " |"
        separator = "|" + "|".join(["---" for _ in table_data[0]]) + "|"
        
        # Create rows
        rows = []
        for row in table_data[1:]:
            rows.append("| " + " | ".join(str(cell) for cell in row) + " |")
        
        return "\n".join([header, separator] + rows)
    
    @staticmethod
    def table_to_dataframe(table_data: List[List[str]]) -> 'pd.DataFrame':
        """
        Convert table data to pandas DataFrame
        
        Args:
            table_data: 2D list of table cells
            
        Returns:
            pandas DataFrame
        """
        if not OFFICE_AVAILABLE:
            raise ImportError("pandas not installed")
        
        if not table_data:
            return pd.DataFrame()
        
        df = pd.DataFrame(table_data[1:], columns=table_data[0])
        return df


# Helper functions
def save_uploaded_file(uploaded_file, destination: str) -> str:
    """
    Save uploaded file to destination
    
    Args:
        uploaded_file: Streamlit uploaded file object
        destination: Destination path
        
    Returns:
        Path to saved file
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    
    with open(destination, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    
    return str(destination)


def batch_process_files(file_paths: List[str], processor: DocumentProcessor = None) -> List[Dict[str, Any]]:
    """
    Process multiple files in batch
    
    Args:
        file_paths: List of file paths
        processor: DocumentProcessor instance (creates new if None)
        
    Returns:
        List of processing results
    """
    if processor is None:
        processor = DocumentProcessor()
    
    results = []
    for file_path in file_paths:
        try:
            result = processor.process_file(file_path)
            results.append(result)
        except Exception as e:
            results.append({
                'filename': Path(file_path).name,
                'error': str(e)
            })
    
    return results