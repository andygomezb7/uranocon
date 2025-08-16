#!/usr/bin/env python3
"""
Ejemplo muy simple del LLM UranoCON
"""

from urano_con.main_handler import ManejadorPrincipal
from urano_con.patterns import ManejadorPatronLLM

def main():
    print("🚀 Iniciando LLM Simple UranoCON...")
    
    # 1. Crear manejador principal
    main_handler = ManejadorPrincipal()
    
    # 2. Crear y registrar el LLM
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    
    # 3. Iniciar sistema
    main_handler.iniciar_todos_los_procesos()
    
    # 4. Textos de entrenamiento (muy simples)
    textos = [
        "hola mundo",
        "buenos días",
        "buenas noches",
        "como estás",
        "muy bien gracias",
        "hasta luego",
        "nos vemos",
        "que tengas un buen día"
    ]
    
    print(f"📚 Entrenando con {len(textos)} textos...")
    
    # 5. Entrenar (pocas épocas para ejemplo rápido)
    resultado = llm_handler.entrenar(textos, epochs=5)
    print(f"✅ Entrenamiento completado. Loss: {resultado['final_loss']:.4f}")
    
    # 6. Generar texto
    print("\n🤖 Generando texto...")
    prompts = ["hola", "buenos", "como"]
    
    for prompt in prompts:
        texto = llm_handler.generar(prompt, max_length=5)
        print(f"Prompt: '{prompt}' → '{texto}'")
    
    # 7. Guardar modelo
    print("\n💾 Guardando modelo...")
    llm_handler.guardar_modelo("modelo_ejemplo.pth")
    print("✅ Modelo guardado como 'modelo_ejemplo.pth'")
    
    print("\n🎉 ¡Ejemplo completado!")

if __name__ == "__main__":
    main()
