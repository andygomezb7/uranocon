"""
Script de ejemplo para generar un PDF de prueba
Para usarlo: py ejemplo_uso_pdf.py
"""

try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    import os
    
    def crear_pdf_ejemplo():
        filename = "datos_entrenamiento/nuevos/documento_ejemplo.pdf"
        c = canvas.Canvas(filename, pagesize=letter)
        
        # Contenido del PDF
        texto = [
            "Documento de Ejemplo para Entrenamiento",
            "",
            "Este es un ejemplo de documento PDF que contiene texto en español.",
            "El sistema puede procesar automáticamente archivos PDF, DOCX y TXT.",
            "",
            "Contenido de entrenamiento:",
            "- Literatura clásica española",
            "- Textos científicos y técnicos", 
            "- Conversaciones naturales",
            "- Documentos académicos",
            "",
            "El procesador de documentos extrae automáticamente el texto",
            "y lo prepara para el entrenamiento del modelo de lenguaje.",
            "",
            "Características del sistema:",
            "• Soporte para múltiples formatos",
            "• Procesamiento automático por ciclos",
            "• Análisis lingüístico avanzado",
            "• Entrenamiento progresivo",
            "",
            "Ejemplo de texto técnico:",
            "La inteligencia artificial y el procesamiento de lenguaje natural",
            "representan campos de investigación en constante evolución.",
            "Los modelos de transformers han revolucionado la comprensión",
            "automática del lenguaje humano."
        ]
        
        y = 750
        for linea in texto:
            c.drawString(50, y, linea)
            y -= 20
            if y < 50:
                c.showPage()
                y = 750
        
        c.save()
        print(f"PDF creado: {filename}")
    
    if __name__ == "__main__":
        crear_pdf_ejemplo()
        
except ImportError:
    print("ReportLab no instalado. Para crear PDFs:")
    print("py -m pip install reportlab")
    print("")
    print("ALTERNATIVA: Puedes agregar PDFs manualmente a la carpeta")
    print("   datos_entrenamiento/nuevos/")
    print("   El sistema los procesará automáticamente.")
