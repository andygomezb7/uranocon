#!/usr/bin/env python3
"""
Ejemplo de Entrenamiento Interactivo - UranoCON LLM

Este script demuestra cómo usar el entrenamiento interactivo que permite
agregar texto dinámicamente durante el entrenamiento.

Uso:
    python ejemplo_interactivo.py
"""

import logging
from urano_con.main_handler import ManejadorPrincipal
from urano_con.patterns import ManejadorPatronLLM

def main():
    # Configurar logging
    logging.basicConfig(level=logging.INFO)
    
    # Inicializar manejadores
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()
    
    # Textos iniciales para el entrenamiento
    textos_iniciales = [
        "el gato negro corre por el jardín",
        "el perro blanco duerme en la casa", 
        "los pájaros cantan en la mañana",
        "el sol brilla en el cielo azul",
        "la luna aparece en la noche",
        "las flores crecen en primavera",
        "el viento sopla entre los árboles",
        "la lluvia cae sobre el techo"
    ]
    
    print("🎯 EJEMPLO DE ENTRENAMIENTO INTERACTIVO")
    print("="*50)
    print("Este ejemplo te permitirá:")
    print("1. Entrenar el modelo con textos iniciales")
    print("2. Agregar texto dinámicamente durante el entrenamiento")
    print("3. Probar la generación en tiempo real")
    print("4. Guardar el modelo cuando termines")
    print("="*50)
    
    # Iniciar entrenamiento interactivo
    resultado = llm_handler.entrenamiento_interactivo(
        textos_iniciales=textos_iniciales,
        epochs_iniciales=5,  # 5 épocas iniciales
        batch_size=4,
        warmup_steps=20
    )
    
    print("\n🎉 ¡Entrenamiento interactivo completado!")
    print("📊 Estadísticas finales:")
    for key, value in resultado.items():
        print(f"  - {key}: {value}")

if __name__ == "__main__":
    main()
