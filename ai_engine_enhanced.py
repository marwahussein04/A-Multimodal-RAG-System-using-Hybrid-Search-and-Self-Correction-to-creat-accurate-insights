"""
Enhanced AI Engine - Specialized for Scientific PDFs
Understands equations, tables, and mathematical content
"""

import base64
import json
from typing import List, Dict, Any, Optional
from groq import Groq
from langchain_groq import ChatGroq
from config import Config

# Import PDF processor
try:
    from advanced_pdf_processor import AdvancedPDFProcessor
    PDF_PROCESSOR_AVAILABLE = True
except:
    PDF_PROCESSOR_AVAILABLE = False


class EnhancedAIEngine:
    """Enhanced AI engine for scientific content"""
    
    def __init__(self):
        """Initialize enhanced AI engine"""
        self.conversation_history = []
        
        if not Config.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not found")
        
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.text_model = Config.TEXT_MODEL
        self.vision_model = Config.VISION_MODEL
        
        # Initialize PDF processor
        if PDF_PROCESSOR_AVAILABLE:
            self.pdf_processor = AdvancedPDFProcessor()
        else:
            self.pdf_processor = None
        
        # Initialize embeddings
        try:
            from sentence_transformers import SentenceTransformer
            self.embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
        except:
            self.embeddings_model = None
    
    def process_pdf_query(self, pdf_path: str, query: str) -> str:
        """
        Process query about PDF content
        
        Args:
            pdf_path: Path to PDF file
            query: User's question
            
        Returns:
            Detailed answer with equations, tables, etc.
        """
        if not self.pdf_processor:
            return "PDF processor not available. Please install pdfplumber."
        
        # Extract all content from PDF
        pdf_data = self.pdf_processor.extract_all(pdf_path)
        
        # Check what user is asking for
        query_lower = query.lower()
        
        # If asking for equations
        if any(word in query_lower for word in ['equation', 'formula', 'Ù…Ø¹Ø§Ø¯Ù„Ø©', 'Ù…Ø¹Ø§Ø¯Ù„Ø§Øª', 'latex']):
            return self._respond_equations(pdf_data, query)
        
        # If asking for tables
        elif any(word in query_lower for word in ['table', 'Ø¬Ø¯ÙˆÙ„', 'Ø¬Ø¯Ø§ÙˆÙ„', 'data']):
            return self._respond_tables(pdf_data, query)
        
        # If asking for specific reference
        elif 'reference' in query_lower or 'Ù…Ø±Ø¬Ø¹' in query_lower:
            return self._respond_references(pdf_data, query)
        
        # General query
        else:
            return self._respond_general(pdf_data, query)
    
    def _respond_equations(self, pdf_data: Dict, query: str) -> str:
        """Respond to equation-related queries"""
        equations = pdf_data.get("equations", [])
        
        if not equations:
            return "âŒ No equations found in the PDF."
        
        response = []
        response.append("# ðŸ“ Extracted Equations from PDF\n")
        response.append(f"**Total equations found:** {len(equations)}\n")
        response.append("---\n")
        
        for idx, eq_data in enumerate(equations, 1):
            response.append(f"\n## Equation {idx} (Page {eq_data['page']})\n")
            response.append(f"**Original Text:**\n```\n{eq_data['equation']}\n```\n")
            response.append(f"**LaTeX Format:**\n```latex\n{eq_data['latex']}\n```\n")
            
            # Add explanation
            explanation = self._explain_equation(eq_data['equation'])
            response.append(f"\n**Explanation:**\n{explanation}\n")
            response.append("\n---\n")
        
        return "\n".join(response)
    
    def _respond_tables(self, pdf_data: Dict, query: str) -> str:
        """Respond to table-related queries"""
        tables = pdf_data.get("tables", [])
        
        if not tables:
            return "âŒ No tables found in the PDF."
        
        response = []
        response.append("# ðŸ“Š Extracted Tables from PDF\n")
        response.append(f"**Total tables found:** {len(tables)}\n")
        response.append("---\n")
        
        for table_data in tables:
            response.append(f"\n## Table {table_data['table_number']} (Page {table_data['page']})\n")
            response.append("\n### Markdown Format:\n")
            response.append(table_data['formatted'])
            response.append("\n\n### LaTeX Format:\n")
            response.append(f"```latex\n{table_data['latex']}\n```\n")
            
            # Add analysis
            analysis = self._analyze_table(table_data['data'])
            response.append(f"\n**Analysis:**\n{analysis}\n")
            response.append("\n---\n")
        
        return "\n".join(response)
    
    def _respond_references(self, pdf_data: Dict, query: str) -> str:
        """Respond to reference-related queries"""
        text = pdf_data.get("text", "")
        
        # Extract references section
        ref_pattern = r'References?(.*?)(?:\n\n[A-Z]|\Z)'
        import re
        matches = re.findall(ref_pattern, text, re.DOTALL | re.IGNORECASE)
        
        if not matches:
            return "âŒ No references section found in the PDF."
        
        references_text = matches[0]
        
        # Parse individual references
        ref_lines = [line.strip() for line in references_text.split('\n') if line.strip()]
        
        response = []
        response.append("# ðŸ“š References from PDF\n")
        response.append(f"**Total references found:** {len(ref_lines)}\n")
        response.append("---\n")
        
        for idx, ref in enumerate(ref_lines[:20], 1):  # Limit to first 20
            response.append(f"\n**[{idx}]** {ref}\n")
        
        return "\n".join(response)
    
    def _respond_general(self, pdf_data: Dict, query: str) -> str:
        """Respond to general queries"""
        # Get relevant context
        text = pdf_data.get("text", "")[:5000]  # First 5000 chars
        equations = pdf_data.get("equations", [])
        tables = pdf_data.get("tables", [])
        
        # Build context
        context_parts = [f"PDF Content Summary:\n{text}\n"]
        
        if equations:
            context_parts.append(f"\nEquations found: {len(equations)}")
            context_parts.append("Sample equations:")
            for eq in equations[:3]:
                context_parts.append(f"- {eq['equation']}")
        
        if tables:
            context_parts.append(f"\nTables found: {len(tables)}")
        
        context = "\n".join(context_parts)
        
        # Generate response using AI
        prompt = f"""Based on this PDF content, answer the question:

{context}

Question: {query}

Provide a detailed, accurate answer."""
        
        response = self.chat(prompt, system_prompt="You are an expert at analyzing scientific papers.")
        
        return response
    
    def _explain_equation(self, equation: str) -> str:
        """Generate explanation for an equation"""
        prompt = f"""Explain this mathematical equation in simple terms:

{equation}

Provide:
1. What the equation represents
2. Meaning of each variable/symbol
3. Context where it's typically used"""
        
        try:
            response = self.chat(prompt, system_prompt="You are a mathematics expert.")
            return response
        except:
            return "Unable to generate explanation."
    
    def _analyze_table(self, table_data: List[List[str]]) -> str:
        """Analyze table contents"""
        if not table_data:
            return "Empty table"
        
        # Basic analysis
        num_rows = len(table_data)
        num_cols = len(table_data[0]) if table_data else 0
        
        analysis = f"- **Dimensions:** {num_rows} rows Ã— {num_cols} columns\n"
        
        if num_rows > 0:
            analysis += f"- **Headers:** {', '.join(str(h) for h in table_data[0] if h)}\n"
        
        return analysis
    
    def chat(self, 
             message: str, 
             images: Optional[List[str]] = None,
             system_prompt: Optional[str] = None,
             max_tokens: int = 4096,
             temperature: float = 0.7) -> str:
        """
        Send a chat message
        
        Args:
            message: User message
            images: List of base64 encoded images
            system_prompt: System prompt
            max_tokens: Maximum tokens
            temperature: Response creativity
            
        Returns:
            AI response
        """
        model = self.vision_model if images else self.text_model
        
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        for msg in self.conversation_history[-10:]:
            messages.append(msg)
        
        if images:
            content = []
            for img_base64 in images:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
                })
            content.append({"type": "text", "text": message})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": message})
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            response_text = response.choices[0].message.content
            
            self.conversation_history.append({"role": "user", "content": message})
            self.conversation_history.append({"role": "assistant", "content": response_text})
            
            return response_text
        
        except Exception as e:
            return f"Error: {str(e)}"
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []


# For backward compatibility
AIEngine = EnhancedAIEngine
VisionAnalyzer = EnhancedAIEngine