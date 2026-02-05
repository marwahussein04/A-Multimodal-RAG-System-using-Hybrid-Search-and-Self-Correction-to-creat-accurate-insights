"""
🎨 Professional Multimodal Document Processor
Uses Unstructured.io + CLIP Embeddings for Enterprise-Grade Processing

Features:
- Layout-aware PDF parsing (preserves tables, images structure)
- CLIP multimodal embeddings for images
- Intelligent document-based chunking
- Professional table extraction with context
"""

import os
import io
import base64
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json

# Core processing
try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.documents.elements import Table, Image, Title, NarrativeText
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False
    print("⚠️ Unstructured not available. Install: pip install unstructured[pdf]")

# Image processing and CLIP
try:
    from PIL import Image as PILImage
    from transformers import CLIPProcessor, CLIPModel
    import torch
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("⚠️ CLIP not available. Install: pip install transformers torch pillow")

# Fallback OCR
try:
    import pytesseract
    OCR_AVAILABLE = True
except:
    OCR_AVAILABLE = False


class LayoutAwareChunker:
    """
    Intelligent chunking that respects document structure
    - Keeps tables together
    - Keeps images with captions
    - Semantic section boundaries
    """
    
    def __init__(self, max_chunk_size: int = 1000, overlap: int = 100):
        """
        Initialize chunker
        
        Args:
            max_chunk_size: Maximum characters per chunk
            overlap: Overlap between chunks
        """
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
    
    def chunk_elements(self, elements: List) -> List[Dict[str, Any]]:
        """
        Chunk document elements intelligently
        
        Args:
            elements: List of Unstructured document elements
            
        Returns:
            List of chunks with metadata
        """
        chunks = []
        current_chunk = []
        current_size = 0
        current_type = None
        
        for element in elements:
            element_type = type(element).__name__
            element_text = str(element)
            element_size = len(element_text)
            
            # Special handling for tables and images - never split them
            if element_type in ['Table', 'Image']:
                # Save current chunk if exists
                if current_chunk:
                    chunks.append(self._create_chunk(current_chunk, current_type))
                    current_chunk = []
                    current_size = 0
                
                # Add table/image as standalone chunk
                chunks.append(self._create_chunk([element], element_type))
                current_type = None
                continue
            
            # For text elements, use intelligent chunking
            if current_size + element_size > self.max_chunk_size and current_chunk:
                # Create chunk
                chunks.append(self._create_chunk(current_chunk, current_type))
                
                # Start new chunk with overlap
                if current_chunk:
                    overlap_element = current_chunk[-1]
                    current_chunk = [overlap_element]
                    current_size = len(str(overlap_element))
                else:
                    current_chunk = []
                    current_size = 0
            
            current_chunk.append(element)
            current_size += element_size
            current_type = element_type
        
        # Add final chunk
        if current_chunk:
            chunks.append(self._create_chunk(current_chunk, current_type))
        
        return chunks
    
    def _create_chunk(self, elements: List, chunk_type: str) -> Dict[str, Any]:
        """Create chunk dictionary"""
        text_parts = []
        metadata = {
            'type': chunk_type,
            'element_count': len(elements)
        }
        
        for element in elements:
            text_parts.append(str(element))
            
            # Add metadata from element
            if hasattr(element, 'metadata'):
                elem_meta = element.metadata.to_dict() if hasattr(element.metadata, 'to_dict') else {}
                for key, value in elem_meta.items():
                    if key not in metadata:
                        metadata[key] = value
        
        return {
            'text': '\n\n'.join(text_parts),
            'metadata': metadata
        }


class ProfessionalDocumentProcessor:
    """
    Professional document processor with multimodal capabilities
    """
    
    def __init__(self, 
                 use_multimodal_embeddings: bool = True,
                 clip_model: str = "openai/clip-vit-base-patch32",
                 extract_images: bool = True,
                 extract_tables: bool = True):
        """
        Initialize processor
        
        Args:
            use_multimodal_embeddings: Use CLIP for image embeddings
            clip_model: CLIP model to use
            extract_images: Extract images from documents
            extract_tables: Extract tables from documents
        """
        self.use_multimodal = use_multimodal_embeddings
        self.extract_images = extract_images
        self.extract_tables = extract_tables
        
        # Initialize CLIP if available
        self.clip_model = None
        self.clip_processor = None
        
        if use_multimodal_embeddings and CLIP_AVAILABLE:
            try:
                print(f"🎨 Loading CLIP model: {clip_model}...")
                self.clip_model = CLIPModel.from_pretrained(clip_model)
                self.clip_processor = CLIPProcessor.from_pretrained(clip_model)
                print("✅ CLIP model loaded successfully!")
            except Exception as e:
                print(f"⚠️ Could not load CLIP model: {e}")
                self.use_multimodal = False
        
        # Initialize chunker
        self.chunker = LayoutAwareChunker(max_chunk_size=1000, overlap=100)
    
    def process_pdf(self, 
                    pdf_path: str, 
                    extract_images: bool = True) -> Dict[str, Any]:
        """
        Process PDF with professional multimodal extraction
        
        Args:
            pdf_path: Path to PDF file
            extract_images: Whether to extract images
            
        Returns:
            Dictionary with processed content
        """
        if not UNSTRUCTURED_AVAILABLE:
            raise ImportError("Unstructured library required. Install: pip install unstructured[pdf]")
        
        print(f"📄 Processing PDF with layout-aware parsing: {pdf_path}")
        
        # Extract images to temp directory
        output_dir = Path("temp_extractions")
        output_dir.mkdir(exist_ok=True)
        
        try:
            # Partition PDF with Unstructured (layout-aware)
            elements = partition_pdf(
                filename=pdf_path,
                extract_images_in_pdf=extract_images,
                extract_image_block_types=["Image", "Table"],
                extract_image_block_to_payload=False,
                extract_image_block_output_dir=str(output_dir),
                strategy="hi_res",  # High-resolution strategy
                infer_table_structure=True,
                include_page_breaks=True,
                languages=["eng", "ara"]  # English and Arabic
            )
            
            print(f"✅ Extracted {len(elements)} elements from PDF")
            
            # Separate elements by type
            text_elements = []
            table_elements = []
            image_elements = []
            
            for element in elements:
                element_type = type(element).__name__
                
                if element_type == 'Table':
                    table_elements.append(element)
                elif element_type == 'Image':
                    image_elements.append(element)
                else:
                    text_elements.append(element)
            
            # Process each type
            result = {
                'chunks': [],
                'images': [],
                'tables': [],
                'metadata': {
                    'filename': Path(pdf_path).name,
                    'total_elements': len(elements),
                    'text_elements': len(text_elements),
                    'table_elements': len(table_elements),
                    'image_elements': len(image_elements)
                }
            }
            
            # Chunk text elements (layout-aware)
            if text_elements:
                chunks = self.chunker.chunk_elements(text_elements)
                result['chunks'] = chunks
                print(f"✅ Created {len(chunks)} intelligent chunks")
            
            # Process tables
            if table_elements and self.extract_tables:
                tables = self._process_tables(table_elements)
                result['tables'] = tables
                print(f"✅ Processed {len(tables)} tables")
            
            # Process images
            if image_elements and self.extract_images:
                images = self._process_images(image_elements, output_dir)
                result['images'] = images
                print(f"✅ Processed {len(images)} images")
            
            return result
            
        except Exception as e:
            print(f"❌ Error processing PDF: {e}")
            import traceback
            traceback.print_exc()
            return {
                'chunks': [],
                'images': [],
                'tables': [],
                'metadata': {'error': str(e)}
            }
    
    def _process_tables(self, table_elements: List) -> List[Dict[str, Any]]:
        """
        Process table elements with context preservation
        
        Args:
            table_elements: List of Table elements
            
        Returns:
            List of processed tables
        """
        tables = []
        
        for i, table in enumerate(table_elements, 1):
            table_text = str(table)
            
            # Try to convert to markdown if possible
            try:
                table_html = table.metadata.text_as_html if hasattr(table.metadata, 'text_as_html') else None
                
                # Convert HTML to markdown (simple version)
                if table_html:
                    # TODO: Use proper HTML to Markdown converter
                    table_markdown = self._html_table_to_markdown(table_html)
                else:
                    table_markdown = table_text
            except:
                table_markdown = table_text
            
            # Extract table metadata
            metadata = {}
            if hasattr(table, 'metadata'):
                meta_dict = table.metadata.to_dict() if hasattr(table.metadata, 'to_dict') else {}
                metadata.update(meta_dict)
            
            tables.append({
                'table_id': f"table_{i}",
                'text': table_text,
                'markdown': table_markdown,
                'metadata': metadata,
                'modality': 'table'
            })
        
        return tables
    
    def _process_images(self, 
                       image_elements: List, 
                       extract_dir: Path) -> List[Dict[str, Any]]:
        """
        Process image elements with CLIP embeddings and OCR
        
        Args:
            image_elements: List of Image elements
            extract_dir: Directory where images were extracted
            
        Returns:
            List of processed images
        """
        images = []
        
        for i, img_element in enumerate(image_elements, 1):
            try:
                # Get image path
                img_path = None
                if hasattr(img_element.metadata, 'image_path'):
                    img_path = extract_dir / img_element.metadata.image_path
                
                if not img_path or not img_path.exists():
                    # Try to find image in extract directory
                    possible_images = list(extract_dir.glob(f"*{i}*.jpg")) + \
                                    list(extract_dir.glob(f"*{i}*.png"))
                    if possible_images:
                        img_path = possible_images[0]
                
                if not img_path or not img_path.exists():
                    print(f"⚠️ Image {i} not found, skipping...")
                    continue
                
                # Load image
                pil_image = PILImage.open(img_path)
                
                # Generate description using CLIP + OCR
                description = self._generate_image_description(pil_image, img_path)
                
                # Get CLIP embedding if available
                clip_embedding = None
                if self.use_multimodal and self.clip_model:
                    clip_embedding = self._get_clip_embedding(pil_image)
                
                # Convert to base64 for storage
                img_base64 = self._image_to_base64(pil_image)
                
                # Extract metadata
                metadata = {}
                if hasattr(img_element, 'metadata'):
                    meta_dict = img_element.metadata.to_dict() if hasattr(img_element.metadata, 'to_dict') else {}
                    metadata.update(meta_dict)
                
                images.append({
                    'image_id': f"image_{i}",
                    'text': description,
                    'caption': description.split('.')[0],  # First sentence as caption
                    'image_base64': img_base64,
                    'clip_embedding': clip_embedding.tolist() if clip_embedding is not None else None,
                    'metadata': metadata,
                    'modality': 'image'
                })
                
            except Exception as e:
                print(f"⚠️ Error processing image {i}: {e}")
                continue
        
        return images
    
    def _generate_image_description(self, 
                                   pil_image: PILImage.Image, 
                                   img_path: Path) -> str:
        """
        Generate rich description for image using OCR and analysis
        
        Args:
            pil_image: PIL Image object
            img_path: Path to image
            
        Returns:
            Description text
        """
        description_parts = []
        
        # 1. Basic image info
        description_parts.append(f"Image ({pil_image.width}x{pil_image.height})")
        
        # 2. Try OCR if text is present
        if OCR_AVAILABLE:
            try:
                ocr_text = pytesseract.image_to_string(pil_image)
                if ocr_text.strip():
                    description_parts.append(f"Contains text: {ocr_text.strip()[:200]}")
            except:
                pass
        
        # 3. Simple image analysis
        try:
            # Check if predominantly light or dark
            import numpy as np
            img_array = np.array(pil_image.convert('L'))
            avg_brightness = img_array.mean()
            
            if avg_brightness > 200:
                description_parts.append("Light/white background")
            elif avg_brightness < 50:
                description_parts.append("Dark background")
            
            # Detect if it's a chart/diagram (high contrast)
            if img_array.std() > 50:
                description_parts.append("Appears to be a chart, diagram, or technical illustration")
        except:
            pass
        
        return ". ".join(description_parts)
    
    def _get_clip_embedding(self, pil_image: PILImage.Image) -> Optional[torch.Tensor]:
        """
        Get CLIP embedding for image
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            CLIP embedding tensor
        """
        if not self.clip_model or not self.clip_processor:
            return None
        
        try:
            # Process image
            inputs = self.clip_processor(images=pil_image, return_tensors="pt")
            
            # Get embedding
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**inputs)
                # Normalize
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.squeeze(0)
        except Exception as e:
            print(f"⚠️ CLIP embedding failed: {e}")
            return None
    
    def _image_to_base64(self, pil_image: PILImage.Image) -> str:
        """Convert PIL image to base64 string"""
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()
        return base64.b64encode(img_bytes).decode('utf-8')
    
    def _html_table_to_markdown(self, html: str) -> str:
        """Convert HTML table to Markdown (simple version)"""
        # This is a simplified version
        # For production, use a library like html2text
        try:
            import re
            # Remove HTML tags
            text = re.sub(r'<[^>]+>', ' ', html)
            # Clean up whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        except:
            return html


# Helper functions
def test_professional_processor():
    """Test the professional processor"""
    processor = ProfessionalDocumentProcessor(
        use_multimodal_embeddings=True,
        extract_images=True,
        extract_tables=True
    )
    
    # Test with a sample PDF
    test_pdf = "test.pdf"
    if Path(test_pdf).exists():
        result = processor.process_pdf(test_pdf)
        
        print("\n📊 Processing Results:")
        print(f"  Chunks: {len(result['chunks'])}")
        print(f"  Images: {len(result['images'])}")
        print(f"  Tables: {len(result['tables'])}")
        
        # Show sample chunk
        if result['chunks']:
            print(f"\n📝 Sample Chunk:")
            print(f"  {result['chunks'][0]['text'][:200]}...")
    else:
        print(f"❌ Test PDF not found: {test_pdf}")


if __name__ == "__main__":
    print("🚀 Professional Multimodal Document Processor")
    print("=" * 60)
    test_professional_processor()