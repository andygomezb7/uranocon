"""
Procesador de Documentos - Soporte para múltiples formatos (PDF, DOCX, TXT)
"""

import os
import logging
from typing import List, Dict, Any, Optional
import re


class DocumentProcessor:
    """Procesador que maneja múltiples formatos de documentos"""
    
    def __init__(self):
        self.logger = logging.getLogger('DocumentProcessor')
        self.supported_formats = ['.txt', '.pdf', '.docx', '.doc']
        
        # Intentar importar librerías opcionales
        self.pdf_available = self._check_pdf_support()
        self.docx_available = self._check_docx_support()
        
    def _check_pdf_support(self) -> bool:
        """Verifica si las librerías de PDF están disponibles"""
        try:
            import PyPDF2
            return True
        except ImportError:
            try:
                import pdfplumber
                return True
            except ImportError:
                self.logger.warning("Librerías de PDF no disponibles. Instala: pip install PyPDF2 pdfplumber")
                return False
    
    def _check_docx_support(self) -> bool:
        """Verifica si las librerías de DOCX están disponibles"""
        try:
            import python_docx
            return True
        except ImportError:
            try:
                import docx
                return True
            except ImportError:
                self.logger.warning("Librerías de DOCX no disponibles. Instala: pip install python-docx")
                return False
    
    def get_supported_formats(self) -> List[str]:
        """Retorna los formatos soportados según las librerías disponibles"""
        formats = ['.txt']
        
        if self.pdf_available:
            formats.extend(['.pdf'])
        if self.docx_available:
            formats.extend(['.docx', '.doc'])
            
        return formats
    
    def is_supported_file(self, file_path: str) -> bool:
        """Verifica si el archivo está en un formato soportado"""
        _, ext = os.path.splitext(file_path.lower())
        return ext in self.get_supported_formats()
    
    def read_txt_file(self, file_path: str, encoding: str = 'utf-8') -> str:
        """Lee archivo de texto plano"""
        try:
            with open(file_path, 'r', encoding=encoding) as file:
                content = file.read()
            return content
        except UnicodeDecodeError:
            # Intentar con diferentes encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            for enc in encodings:
                try:
                    with open(file_path, 'r', encoding=enc) as file:
                        content = file.read()
                    self.logger.info(f"Archivo leído con encoding: {enc}")
                    return content
                except UnicodeDecodeError:
                    continue
            raise ValueError(f"No se pudo leer el archivo {file_path} con ningún encoding")
    
    def read_pdf_file(self, file_path: str) -> str:
        """Lee archivo PDF"""
        if not self.pdf_available:
            raise ValueError("Soporte PDF no disponible. Instala: py pip install PyPDF2 pdfplumber")
        
        content = ""
        
        # Intentar con pdfplumber primero (mejor extracción)
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        content += text + "\n"
            if content.strip():
                return content
        except ImportError:
            pass
        except Exception as e:
            self.logger.warning(f"Error con pdfplumber: {e}")
        
        # Fallback a PyPDF2
        try:
            import PyPDF2
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        content += text + "\n"
            return content
        except Exception as e:
            raise ValueError(f"Error leyendo PDF {file_path}: {e}")
    
    def read_docx_file(self, file_path: str) -> str:
        """Lee archivo DOCX"""
        if not self.docx_available:
            raise ValueError("Soporte DOCX no disponible. Instala: py pip install python-docx")
        
        try:
            import docx
            doc = docx.Document(file_path)
            content = ""
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content += paragraph.text + "\n"
            
            # También extraer texto de tablas
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            content += cell.text + " "
                    content += "\n"
            
            return content
        except Exception as e:
            raise ValueError(f"Error leyendo DOCX {file_path}: {e}")
    
    def read_document(self, file_path: str) -> str:
        """Lee cualquier documento soportado"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
        
        if not self.is_supported_file(file_path):
            raise ValueError(f"Formato no soportado: {file_path}")
        
        _, ext = os.path.splitext(file_path.lower())
        
        if ext == '.txt':
            return self.read_txt_file(file_path)
        elif ext == '.pdf':
            return self.read_pdf_file(file_path)
        elif ext in ['.docx', '.doc']:
            return self.read_docx_file(file_path)
        else:
            raise ValueError(f"Extensión no reconocida: {ext}")
    
    def process_directory(self, directory_path: str, recursive: bool = True) -> Dict[str, str]:
        """Procesa todos los documentos en un directorio"""
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directorio no encontrado: {directory_path}")
        
        documents = {}
        
        if recursive:
            for root, dirs, files in os.walk(directory_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    if self.is_supported_file(file_path):
                        try:
                            content = self.read_document(file_path)
                            # Usar ruta relativa como clave
                            relative_path = os.path.relpath(file_path, directory_path)
                            documents[relative_path] = content
                            self.logger.info(f"Procesado: {relative_path}")
                        except Exception as e:
                            self.logger.error(f"Error procesando {file_path}: {e}")
        else:
            for file in os.listdir(directory_path):
                file_path = os.path.join(directory_path, file)
                if os.path.isfile(file_path) and self.is_supported_file(file_path):
                    try:
                        content = self.read_document(file_path)
                        documents[file] = content
                        self.logger.info(f"Procesado: {file}")
                    except Exception as e:
                        self.logger.error(f"Error procesando {file_path}: {e}")
        
        return documents
    
    def clean_text(self, text: str) -> str:
        """Limpia y normaliza el texto extraído"""
        if not text:
            return ""
        
        # Normalizar espacios en blanco
        text = re.sub(r'\s+', ' ', text)
        
        # Eliminar caracteres problemáticos pero mantener acentos españoles
        text = re.sub(r'[^\w\sáéíóúüñÁÉÍÓÚÜÑ.,;:¡!¿?()-]', '', text)
        
        # Normalizar puntuación
        text = re.sub(r'\s+([.,;:¡!¿?])', r'\1', text)
        
        return text.strip()
    
    def get_file_stats(self, file_path: str) -> Dict[str, Any]:
        """Obtiene estadísticas del archivo procesado"""
        try:
            content = self.read_document(file_path)
            cleaned_content = self.clean_text(content)
            
            words = cleaned_content.split()
            sentences = re.split(r'[.!?]+', cleaned_content)
            paragraphs = [p.strip() for p in cleaned_content.split('\n') if p.strip()]
            
            return {
                'file_path': file_path,
                'file_size_bytes': os.path.getsize(file_path),
                'content_length': len(content),
                'cleaned_length': len(cleaned_content),
                'word_count': len(words),
                'sentence_count': len([s for s in sentences if s.strip()]),
                'paragraph_count': len(paragraphs),
                'unique_words': len(set(word.lower() for word in words if word.isalpha())),
                'avg_words_per_sentence': len(words) / max(1, len([s for s in sentences if s.strip()])),
                'format': os.path.splitext(file_path)[1].lower()
            }
        except Exception as e:
            return {
                'file_path': file_path,
                'error': str(e),
                'format': os.path.splitext(file_path)[1].lower()
            }


def install_pdf_support():
    """Función helper para instalar soporte PDF"""
    import subprocess
    import sys
    
    try:
        print("Instalando soporte para PDF...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "PyPDF2", "pdfplumber"])
        print("Soporte PDF instalado correctamente")
        return True
    except Exception as e:
        print(f"Error instalando soporte PDF: {e}")
        return False


def install_docx_support():
    """Función helper para instalar soporte DOCX"""
    import subprocess
    import sys
    
    try:
        print("Instalando soporte para DOCX...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
        print("Soporte DOCX instalado correctamente")
        return True
    except Exception as e:
        print(f"Error instalando soporte DOCX: {e}")
        return False


# Ejemplo de uso
if __name__ == "__main__":
    processor = DocumentProcessor()
    print("Formatos soportados:", processor.get_supported_formats())
    
    # Ejemplo de procesamiento de directorio
    # docs = processor.process_directory("datos_entrenamiento/ciclo_1")
    # for file, content in docs.items():
    #     print(f"{file}: {len(content)} caracteres")
