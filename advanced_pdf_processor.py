"""
Advanced PDF Processor with LaTeX Equation Extraction
Extracts equations, tables, and text from scientific PDFs
"""

import re
import io
import base64
from typing import List, Dict, Any, Tuple
from pathlib import Path

try:
    import pdfplumber
    from pdfplumber import open as pdf_open
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    print("Warning: pdfplumber not available")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: PIL not available")


class AdvancedPDFProcessor:
    """Advanced PDF processor with equation and table extraction"""
    
    def __init__(self):
        self.equations = []
        self.tables = []
        self.images = []
        self.text = ""
    
    def extract_all(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract everything from PDF: text, equations, tables, images
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with all extracted content
        """
        if not PDFPLUMBER_AVAILABLE:
            return {"error": "pdfplumber not installed"}
        
        result = {
            "text": "",
            "equations": [],
            "tables": [],
            "images": [],
            "pages": [],
            "metadata": {}
        }
        
        try:
            with pdf_open(pdf_path) as pdf:
                result["metadata"]["num_pages"] = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages, 1):
                    page_data = self._process_page(page, page_num)
                    result["pages"].append(page_data)
                    result["text"] += page_data["text"] + "\n\n"
                    result["equations"].extend(page_data["equations"])
                    result["tables"].extend(page_data["tables"])
                    result["images"].extend(page_data["images"])
        
        except Exception as e:
            result["error"] = str(e)
        
        return result
    
    def _process_page(self, page, page_num: int) -> Dict[str, Any]:
        """Process a single PDF page"""
        page_data = {
            "page_number": page_num,
            "text": "",
            "equations": [],
            "tables": [],
            "images": []
        }
        
        # Extract text
        text = page.extract_text() or ""
        page_data["text"] = text
        
        # Extract equations (look for mathematical patterns)
        equations = self._extract_equations(text)
        for eq in equations:
            page_data["equations"].append({
                "page": page_num,
                "equation": eq,
                "latex": self._convert_to_latex(eq)
            })
        
        # Extract tables
        tables = page.extract_tables()
        for table_idx, table in enumerate(tables):
            if table:
                page_data["tables"].append({
                    "page": page_num,
                    "table_number": table_idx + 1,
                    "data": table,
                    "formatted": self._format_table(table),
                    "latex": self._table_to_latex(table)
                })
        
        # Extract images
        if hasattr(page, 'images'):
            for img_idx, img in enumerate(page.images):
                page_data["images"].append({
                    "page": page_num,
                    "image_number": img_idx + 1,
                    "bbox": (img.get('x0'), img.get('top'), img.get('x1'), img.get('bottom'))
                })
        
        return page_data
    
    def _extract_equations(self, text: str) -> List[str]:
        """Extract mathematical equations from text"""
        equations = []
        
        # Pattern 1: Lines with mathematical symbols
        math_patterns = [
            r'[âˆ‘âˆ«âˆâˆšÂ±âˆžâˆ‚âˆ‡][^.!?]*',  # Mathematical symbols
            r'p\([^)]+\)\s*[=â‰ˆâˆ]',  # Probability equations
            r'[a-zA-Z]\([^)]+\)\s*[=â‰ˆ]',  # Function equations
            r'\w+\s*=\s*[^.!?]+',  # Basic equations
        ]
        
        for pattern in math_patterns:
            matches = re.findall(pattern, text)
            equations.extend([m.strip() for m in matches if len(m.strip()) > 5])
        
        # Pattern 2: Look for equation-like structures
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            # Check if line contains = and mathematical content
            if '=' in line and any(char in line for char in 'âˆ‘âˆ«âˆâˆšÂ±()[]'):
                if len(line) < 200:  # Not too long
                    equations.append(line)
        
        return list(set(equations))  # Remove duplicates
    
    def _convert_to_latex(self, equation: str) -> str:
        """Convert equation text to LaTeX format"""
        latex = equation
        
        # Replace common symbols
        replacements = {
            'âˆ‘': r'\sum',
            'âˆ«': r'\int',
            'âˆ': r'\prod',
            'âˆš': r'\sqrt',
            'Â±': r'\pm',
            'âˆž': r'\infty',
            'âˆ‚': r'\partial',
            'âˆ‡': r'\nabla',
            'â‰ˆ': r'\approx',
            'â‰ ': r'\neq',
            'â‰¤': r'\leq',
            'â‰¥': r'\geq',
            'Ã—': r'\times',
            'Ã·': r'\div',
            'âˆˆ': r'\in',
            'âˆ‰': r'\notin',
            'âŠ‚': r'\subset',
            'âŠƒ': r'\supset',
            'âˆª': r'\cup',
            'âˆ©': r'\cap',
            'â†’': r'\rightarrow',
            'â†': r'\leftarrow',
            'â†”': r'\leftrightarrow',
            'Î¸': r'\theta',
            'Î·': r'\eta',
            'Î±': r'\alpha',
            'Î²': r'\beta',
            'Î³': r'\gamma',
            'Î´': r'\delta',
            'Îµ': r'\epsilon',
            'Î»': r'\lambda',
            'Î¼': r'\mu',
            'Ïƒ': r'\sigma',
            'Ï€': r'\pi',
            'Ï‰': r'\omega',
        }
        
        for symbol, latex_code in replacements.items():
            latex = latex.replace(symbol, latex_code)
        
        # Wrap in math mode if not already
        if not latex.startswith('$'):
            latex = f'${latex}$'
        
        return latex
    
    def _format_table(self, table: List[List[str]]) -> str:
        """Format table as markdown"""
        if not table:
            return ""
        
        # Create markdown table
        lines = []
        
        # Header
        header = "| " + " | ".join(str(cell) if cell else "" for cell in table[0]) + " |"
        lines.append(header)
        
        # Separator
        separator = "|" + "|".join(["---" for _ in table[0]]) + "|"
        lines.append(separator)
        
        # Rows
        for row in table[1:]:
            row_str = "| " + " | ".join(str(cell) if cell else "" for cell in row) + " |"
            lines.append(row_str)
        
        return "\n".join(lines)
    
    def _table_to_latex(self, table: List[List[str]]) -> str:
        """Convert table to LaTeX format"""
        if not table or not table[0]:
            return ""
        
        num_cols = len(table[0])
        
        # Start table
        latex_lines = [
            r"\begin{table}[h]",
            r"\centering",
            r"\begin{tabular}{|" + "c|" * num_cols + "}",
            r"\hline"
        ]
        
        # Add rows
        for row in table:
            row_str = " & ".join(str(cell).replace('_', r'\_') if cell else "" for cell in row)
            latex_lines.append(row_str + r" \\")
            latex_lines.append(r"\hline")
        
        # End table
        latex_lines.extend([
            r"\end{tabular}",
            r"\caption{Table}",
            r"\end{table}"
        ])
        
        return "\n".join(latex_lines)
    
    def get_formatted_output(self, pdf_path: str) -> str:
        """Get formatted output with all extracted content"""
        data = self.extract_all(pdf_path)
        
        output = []
        output.append("=" * 80)
        output.append("ðŸ“„ PDF ANALYSIS REPORT")
        output.append("=" * 80)
        output.append(f"\nTotal Pages: {data.get('metadata', {}).get('num_pages', 0)}\n")
        
        # Equations
        if data.get("equations"):
            output.append("\n" + "=" * 80)
            output.append("ðŸ“ EXTRACTED EQUATIONS (LaTeX Format)")
            output.append("=" * 80)
            
            for idx, eq_data in enumerate(data["equations"], 1):
                output.append(f"\n[Equation {idx}] - Page {eq_data['page']}")
                output.append(f"Original: {eq_data['equation']}")
                output.append(f"LaTeX:    {eq_data['latex']}")
                output.append("-" * 40)
        
        # Tables
        if data.get("tables"):
            output.append("\n" + "=" * 80)
            output.append("ðŸ“Š EXTRACTED TABLES")
            output.append("=" * 80)
            
            for table_data in data["tables"]:
                output.append(f"\n[Table {table_data['table_number']}] - Page {table_data['page']}")
                output.append("\nMarkdown Format:")
                output.append(table_data['formatted'])
                output.append("\nLaTeX Format:")
                output.append(table_data['latex'])
                output.append("-" * 40)
        
        # Text summary
        output.append("\n" + "=" * 80)
        output.append("ðŸ“ TEXT SUMMARY")
        output.append("=" * 80)
        output.append(f"\nTotal characters: {len(data.get('text', ''))}")
        output.append(f"Total words: {len(data.get('text', '').split())}")
        
        return "\n".join(output)


def extract_equations_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Quick function to extract equations
    
    Args:
        pdf_path: Path to PDF
        
    Returns:
        List of equation dictionaries
    """
    processor = AdvancedPDFProcessor()
    result = processor.extract_all(pdf_path)
    return result.get("equations", [])


def extract_tables_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Quick function to extract tables
    
    Args:
        pdf_path: Path to PDF
        
    Returns:
        List of table dictionaries
    """
    processor = AdvancedPDFProcessor()
    result = processor.extract_all(pdf_path)
    return result.get("tables", [])


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python advanced_pdf_processor.py <pdf_file>")
        sys.exit(1)
    
    pdf_file = sys.argv[1]
    
    processor = AdvancedPDFProcessor()
    output = processor.get_formatted_output(pdf_file)
    print(output)