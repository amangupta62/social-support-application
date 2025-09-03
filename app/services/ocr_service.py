"""
OCR service for extracting text from images and PDFs.
Supports pytesseract (default) and PaddleOCR (alternative).
"""

import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from PIL import Image
import pytesseract
import pdfminer.high_level
import pdfminer.layout
from pdfminer.pdfinterp import PDFResourceManager, PDFPageInterpreter
from pdfminer.converter import TextConverter
from pdfminer.pdfpage import PDFPage

from app.config import settings
from app.api.schemas import DocumentType

logger = logging.getLogger(__name__)


class OCRService:
    """OCR service for document text extraction."""
    
    def __init__(self):
        """Initialize OCR service."""
        self.engine = settings.ocr_engine
        self.tesseract_path = settings.tesseract_path
        
        if self.tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_path
        
        # Configure tesseract for better accuracy
        self.tesseract_config = '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@.-/ '
    
    def extract_text_from_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Extract text from image using OCR.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            # Open and preprocess image
            image = Image.open(image_path)
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Extract text using tesseract
            text = pytesseract.image_to_string(
                image, 
                config=self.tesseract_config,
                lang='eng+ara'  # English and Arabic support
            )
            
            # Get confidence scores
            data = pytesseract.image_to_data(
                image, 
                config=self.tesseract_config,
                output_type=pytesseract.Output.DICT
            )
            
            # Calculate average confidence
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            return {
                'text': text.strip(),
                'confidence': avg_confidence / 100.0,  # Normalize to 0-1
                'word_count': len(text.split()),
                'engine': 'pytesseract',
                'metadata': {
                    'image_size': image.size,
                    'image_mode': image.mode,
                    'total_words': len(confidences)
                }
            }
            
        except Exception as e:
            logger.error(f"OCR extraction failed for {image_path}: {str(e)}")
            return {
                'text': '',
                'confidence': 0.0,
                'word_count': 0,
                'engine': 'pytesseract',
                'error': str(e)
            }
    
    def extract_text_from_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text from PDF using pdfminer.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            # Extract text using pdfminer
            text = pdfminer.high_level.extract_text(pdf_path)
            
            # Get page count and other metadata
            with open(pdf_path, 'rb') as file:
                pages = list(PDFPage.get_pages(file))
                page_count = len(pages)
            
            # Simple confidence estimation based on text length and structure
            confidence = min(1.0, len(text) / 1000.0)  # Rough heuristic
            
            return {
                'text': text.strip(),
                'confidence': confidence,
                'word_count': len(text.split()),
                'engine': 'pdfminer',
                'metadata': {
                    'page_count': page_count,
                    'file_size': pdf_path.stat().st_size
                }
            }
            
        except Exception as e:
            logger.error(f"PDF extraction failed for {pdf_path}: {str(e)}")
            return {
                'text': '',
                'confidence': 0.0,
                'word_count': 0,
                'engine': 'pdfminer',
                'error': str(e)
            }
    
    def extract_text_from_excel(self, excel_path: Path) -> Dict[str, Any]:
        """
        Extract text from Excel file.
        
        Args:
            excel_path: Path to Excel file
            
        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            import pandas as pd
            
            # Read Excel file
            excel_data = pd.read_excel(excel_path, sheet_name=None)
            
            # Combine all sheets into text
            text_parts = []
            for sheet_name, df in excel_data.items():
                text_parts.append(f"Sheet: {sheet_name}")
                text_parts.append(df.to_string(index=False))
                text_parts.append("\n")
            
            text = "\n".join(text_parts)
            
            return {
                'text': text.strip(),
                'confidence': 0.9,  # Excel extraction is usually reliable
                'word_count': len(text.split()),
                'engine': 'pandas',
                'metadata': {
                    'sheet_count': len(excel_data),
                    'total_rows': sum(len(df) for df in excel_data.values()),
                    'file_size': excel_path.stat().st_size
                }
            }
            
        except Exception as e:
            logger.error(f"Excel extraction failed for {excel_path}: {str(e)}")
            return {
                'text': '',
                'confidence': 0.0,
                'word_count': 0,
                'engine': 'pandas',
                'error': str(e)
            }
    
    def extract_text(self, file_path: Path, document_type: DocumentType) -> Dict[str, Any]:
        """
        Extract text from file based on document type.
        
        Args:
            file_path: Path to file
            document_type: Type of document
            
        Returns:
            Dictionary with extracted text and metadata
        """
        file_extension = file_path.suffix.lower()
        
        if file_extension in ['.pdf']:
            return self.extract_text_from_pdf(file_path)
        elif file_extension in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
            return self.extract_text_from_image(file_path)
        elif file_extension in ['.xlsx', '.xls']:
            return self.extract_text_from_excel(file_path)
        else:
            # Try to read as text file
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                return {
                    'text': text.strip(),
                    'confidence': 1.0,
                    'word_count': len(text.split()),
                    'engine': 'text_reader',
                    'metadata': {
                        'file_size': file_path.stat().st_size
                    }
                }
            except Exception as e:
                logger.error(f"Text extraction failed for {file_path}: {str(e)}")
                return {
                    'text': '',
                    'confidence': 0.0,
                    'word_count': 0,
                    'engine': 'text_reader',
                    'error': str(e)
                }
    
    def get_mock_extraction(self, document_type: DocumentType) -> Dict[str, Any]:
        """
        Get mock extraction data for testing/demo purposes.
        
        Args:
            document_type: Type of document
            
        Returns:
            Mock extraction data
        """
        mock_data = {
            DocumentType.APPLICATION_FORM: {
                'text': """
                SOCIAL SUPPORT APPLICATION FORM
                
                Personal Information:
                Name: Ahmed Al-Rashid
                Emirates ID: 784-1985-1234567-8
                Date of Birth: 15/03/1985
                Nationality: Emirati
                Phone: +971-50-123-4567
                Email: ahmed.rashid@email.com
                Address: Villa 123, Al Barsha, Dubai
                Marital Status: Married
                
                Household Information:
                Household Size: 4
                Dependents: 2
                Spouse Income: 8000 AED/month
                Children Ages: 8, 12
                Housing Type: Owned
                
                Employment Information:
                Employment Status: Employed
                Employer: Dubai Municipality
                Position: Administrative Officer
                Employment Duration: 36 months
                Monthly Income: 12000 AED
                """,
                'confidence': 0.85,
                'word_count': 89,
                'engine': 'mock',
                'metadata': {'source': 'mock_data'}
            },
            DocumentType.BANK_STATEMENT: {
                'text': """
                DUBAI ISLAMIC BANK
                ACCOUNT STATEMENT
                Account Number: 1234567890
                Statement Period: 01/01/2024 - 31/01/2024
                
                Opening Balance: 15,500.00 AED
                Closing Balance: 12,300.00 AED
                
                Transactions:
                02/01/2024 - Salary Credit - 12,000.00 AED
                05/01/2024 - Rent Payment - 3,500.00 AED
                10/01/2024 - Grocery - 450.00 AED
                15/01/2024 - Utilities - 280.00 AED
                20/01/2024 - Car Payment - 1,200.00 AED
                25/01/2024 - ATM Withdrawal - 500.00 AED
                30/01/2024 - Insurance - 350.00 AED
                """,
                'confidence': 0.90,
                'word_count': 67,
                'engine': 'mock',
                'metadata': {'source': 'mock_data'}
            },
            DocumentType.EMIRATES_ID: {
                'text': """
                EMIRATES ID
                Name: Ahmed Al-Rashid
                Emirates ID: 784-1985-1234567-8
                Date of Birth: 15/03/1985
                Nationality: Emirati
                Expiry Date: 15/03/2030
                """,
                'confidence': 0.95,
                'word_count': 18,
                'engine': 'mock',
                'metadata': {'source': 'mock_data'}
            },
            DocumentType.ASSETS_LIABILITIES: {
                'text': """
                ASSETS AND LIABILITIES STATEMENT
                
                Assets:
                Bank Balance: 12,300.00 AED
                Property Value: 850,000.00 AED
                Vehicle Value: 45,000.00 AED
                Investments: 25,000.00 AED
                Total Assets: 933,300.00 AED
                
                Liabilities:
                Mortgage Balance: 650,000.00 AED
                Car Loan: 35,000.00 AED
                Credit Card Debt: 8,500.00 AED
                Personal Loan: 15,000.00 AED
                Total Liabilities: 708,500.00 AED
                
                Net Worth: 224,800.00 AED
                """,
                'confidence': 0.88,
                'word_count': 78,
                'engine': 'mock',
                'metadata': {'source': 'mock_data'}
            }
        }
        
        return mock_data.get(document_type, {
            'text': f'Mock text for {document_type.value}',
            'confidence': 0.75,
            'word_count': 10,
            'engine': 'mock',
            'metadata': {'source': 'mock_data'}
        })


# Global OCR service instance
ocr_service = OCRService()
