"""
UranoCON LLM Experimental - CLI
"""

import argparse
import os
import sys
import logging
from typing import List

from urano_con.main_handler import ManejadorPrincipal
from urano_con.patterns import ManejadorPatronLLM


DEFAULT_MODEL_PATH = os.path.join('modelos', 'llm_simple.pth')


def _leer_textos_desde_archivo(path: str) -> List[str]:
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def cmd_generate(args) -> None:
    logging.basicConfig(level=logging.INFO)
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()

    model_path = args.load or DEFAULT_MODEL_PATH
    # Verificar que existan los archivos necesarios
    required_files = [
        model_path + '.tokenizer.json',
        model_path + '.model',
        model_path + '.config.json'
    ]
    
    if all(os.path.exists(f) for f in required_files):
        ok = llm_handler.cargar_modelo(model_path)
        if not ok:
            print(f"Error al cargar modelo desde {model_path}")
            sys.exit(1)
    else:
        print(f"No se encontró modelo en {model_path}. Archivos faltantes:")
        for f in required_files:
            if not os.path.exists(f):
                print(f"  - {f}")
        print("Entrene primero o especifique --load.")
        sys.exit(1)

    texto = llm_handler.generar(
        args.prompt, 
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        beam_size=args.beam_size
    )
    print(texto)


def cmd_status(args) -> None:
    logging.basicConfig(level=logging.INFO)
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()
    estado = main_handler.obtener_estado_global()
    for k, v in estado.items():
        print(f"{k}: {v}")


def cmd_experimental(args) -> None:
    """Entrenamiento experimental con arrays de letras para aprendizaje progresivo"""
    logging.basicConfig(level=logging.INFO)
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()

    # Array de letras para experimento progresivo
    letras_array = []
    
    # Agregar letras del usuario si se proporcionan
    if args.texto:
        letras_array.extend(args.texto)
    
    if args.file:
        try:
            with open(args.file, 'r', encoding='utf-8') as f:
                letras_archivo = [line.strip() for line in f if line.strip()]
                letras_array.extend(letras_archivo)
        except Exception as e:
            print(f"Error al leer archivo {args.file}: {e}")
            sys.exit(1)
    
    # Si no se proporcionaron letras, usar ejemplos progresivos por defecto
    if not letras_array:
        # Ejemplo de entrenamiento progresivo: letras individuales -> combinaciones -> palabras
        letras_array = [
            # Etapa 1: Letras individuales
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            
            # Etapa 2: Combinaciones dobles básicas
            "ab", "ac", "ad", "ae", "af", "ag", "ah", "ai", "aj", "ak", "al", "am", "an", "ao", "ap", "aq", "ar", "as", "at", "au", "av", "aw", "ax", "ay", "az",
            "ba", "bc", "bd", "be", "bf", "bg", "bh", "bi", "bj", "bk", "bl", "bm", "bn", "bo", "bp", "bq", "br", "bs", "bt", "bu", "bv", "bw", "bx", "by", "bz",
            "ca", "cb", "cd", "ce", "cf", "cg", "ch", "ci", "cj", "ck", "cl", "cm", "cn", "co", "cp", "cq", "cr", "cs", "ct", "cu", "cv", "cw", "cx", "cy", "cz",
            
            # Etapa 3: Combinaciones triples
            "abc", "abd", "abe", "abf", "abg", "abh", "abi", "abj", "abk", "abl", "abm", "abn", "abo", "abp", "abq", "abr", "abs", "abt", "abu", "abv", "abw", "abx", "aby", "abz",
            "acd", "ace", "acf", "acg", "ach", "aci", "acj", "ack", "acl", "acm", "acn", "aco", "acp", "acq", "acr", "acs", "act", "acu", "acv", "acw", "acx", "acy", "acz",
            "bcd", "bce", "bcf", "bcg", "bch", "bci", "bcj", "bck", "bcl", "bcm", "bcn", "bco", "bcp", "bcq", "bcr", "bcs", "bct", "bcu", "bcv", "bcw", "bcx", "bcy", "bcz",
            
            # Etapa 4: Combinaciones más complejas
            "abcd", "abce", "abcf", "abcg", "abch", "abci", "abcj", "abck", "abcl", "abcm", "abcn", "abco", "abcp", "abcq", "abcr", "abcs", "abct", "abcu", "abcv", "abcw", "abcx", "abcy", "abcz",
            "defg", "defh", "defi", "defj", "defk", "defl", "defm", "defn", "defo", "defp", "defq", "defr", "defs", "deft", "defu", "defv", "defw", "defx", "defy", "defz",
            
        ]
        print(f"[EXPERIMENTAL] Usando array progresivo por defecto para experimento")
    
    print(f"[EXPERIMENTAL] Iniciando entrenamiento experimental con {len(letras_array)} elementos")
    print(f"[EXPERIMENTAL] Array: {letras_array[:20]}{'...' if len(letras_array) > 20 else ''}")
    
    # Iniciar entrenamiento experimental
    resultado = llm_handler.entrenamiento_experimental(
        letras_array=letras_array,
        epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        modelo_preentrenado=args.modelo
    )
    
    print(f"\n[EXPERIMENTAL] Entrenamiento experimental completado exitosamente!")
    print(f"[EXPERIMENTAL] Resumen final:")
    for key, value in resultado.items():
        if key == "analisis_array":
            print(f"  - {key}:")
            for sub_key, sub_value in value.items():
                print(f"    * {sub_key}: {sub_value}")
        else:
            print(f"  - {key}: {value}")


def cmd_avanzado_experimental(args) -> None:
    """Comando para entrenamiento avanzado experimental con análisis lingüístico complejo"""
    logging.basicConfig(level=logging.INFO)
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()

    # Verificar que se proporcione un archivo
    if not args.file:
        print('[AVANZADO] Error: Debe proporcionar un archivo de texto con --file')
        print('[AVANZADO] Ejemplo: py main.py avanzado-experimental --file texto.txt')
        sys.exit(1)
    
    if not os.path.exists(args.file):
        print(f'[AVANZADO] Error: Archivo no encontrado: {args.file}')
        sys.exit(1)
    
    print(f"[AVANZADO] Iniciando entrenamiento avanzado experimental")
    print(f"[AVANZADO] Archivo: {args.file}")
    print(f"[AVANZADO] Épocas: {args.epochs}")
    print(f"[AVANZADO] Batch size: {args.batch_size}")
    print(f"[AVANZADO] Características avanzadas:")
    print(f"  - Flash Attention: {args.flash_attention}")
    print(f"  - Grouped Query Attention: {args.gqa}")
    print(f"  - Window Attention: {args.window_size if args.window_size else 'No'}")
    print(f"  - Análisis lingüístico completo del español")
    print(f"  - Patrones CV, CVC, VCV, VV, etc.")
    print(f"  - Detección de mayúsculas y tildes")
    
    # Iniciar entrenamiento avanzado experimental
    resultado = llm_handler.entrenamiento_avanzado_experimental(
        archivo_txt=args.file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        use_flash_attention=args.flash_attention,
        use_gqa=args.gqa,
        num_kv_heads=args.kv_heads,
        window_size=args.window_size,
        modelo_preentrenado=args.modelo
    )
    
    print(f"\n[AVANZADO] Entrenamiento avanzado experimental completado exitosamente!")
    print(f"[AVANZADO] Resumen final:")
    for key, value in resultado.items():
        if key == "estadisticas_analisis":
            print(f"  - {key}:")
            for sub_key, sub_value in value.items():
                print(f"    * {sub_key}: {sub_value}")
        elif key == "caracteristicas_avanzadas":
            print(f"  - {key}:")
            for sub_key, sub_value in value.items():
                print(f"    * {sub_key}: {sub_value}")
        elif key == "mejores_patrones":
            print(f"  - {key}:")
            for patron, resultado_gen, epoca in value:
                print(f"    * Época {epoca}: '{patron}' -> '{resultado_gen}'")
        else:
            print(f"  - {key}: {value}")


def cmd_avanzado_experimental_fine_tuning(args) -> None:
    """Comando para entrenamiento avanzado experimental con fine-tuning basado en pesos"""
    logging.basicConfig(level=logging.INFO)
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()

    # Verificar que se proporcione un archivo
    if not args.file:
        print('[AVANZADO-FT] Error: Debe proporcionar un archivo de texto con --file')
        print('[AVANZADO-FT] Ejemplo: py main.py avanzado-experimental-fine-tuning --file texto.txt')
        sys.exit(1)
    
    if not os.path.exists(args.file):
        print(f'[AVANZADO-FT] Error: Archivo no encontrado: {args.file}')
        sys.exit(1)
    
    print(f"[AVANZADO-FT] Iniciando entrenamiento avanzado experimental con fine-tuning basado en pesos")
    print(f"[AVANZADO-FT] Archivo: {args.file}")
    print(f"[AVANZADO-FT] Épocas: {args.epochs}")
    print(f"[AVANZADO-FT] Batch size: {args.batch_size}")
    print(f"[AVANZADO-FT] Fine-tuning basado en pesos: {args.weighted_fine_tuning}")
    print(f"[AVANZADO-FT] Target loss: {args.target_loss}")
    print(f"[AVANZADO-FT] Máximo iteraciones fine-tuning: {args.max_fine_tune_iterations}")
    print(f"[AVANZADO-FT] Características avanzadas:")
    print(f"  - Flash Attention: {args.flash_attention}")
    print(f"  - Grouped Query Attention: {args.gqa}")
    print(f"  - Window Attention: {args.window_size if args.window_size else 'No'}")
    print(f"  - Análisis lingüístico completo del español")
    print(f"  - Patrones CV, CVC, VCV, VV, etc.")
    print(f"  - Detección de mayúsculas y tildes")
    print(f"  - Fine-tuning basado en pesos adaptativos")
    print(f"  - Reentrenamiento iterativo")
    print(f"  - Learning rates adaptativos por capa")
    print(f"  - Quantización: {args.quantization} ({args.quantization_type if args.quantization else 'Deshabilitada'})")
    print(f"  - Pattern Search: peso={args.pattern_weight}, max_results={args.max_pattern_results}")
    print(f"  - Multi-Weight Attention: peso={args.relation_weight}")
    print(f"  - Modelo pequeño y eficiente")
    
    # Iniciar entrenamiento avanzado experimental con fine-tuning
    resultado = llm_handler.entrenamiento_avanzado_experimental_con_fine_tuning(
        archivo_txt=args.file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        use_flash_attention=args.flash_attention,
        use_gqa=args.gqa,
        num_kv_heads=args.kv_heads,
        window_size=args.window_size,
        modelo_preentrenado=args.modelo,
        enable_weighted_fine_tuning=args.weighted_fine_tuning,
        target_loss=args.target_loss,
        max_fine_tune_iterations=args.max_fine_tune_iterations,
        enable_quantization=args.quantization,
        quantization_type=args.quantization_type,
        pattern_weight=args.pattern_weight,
        max_pattern_results=args.max_pattern_results,
        relation_weight=args.relation_weight
    )
    
    print(f"\n[AVANZADO-FT] Entrenamiento avanzado experimental con fine-tuning completado exitosamente!")
    print(f"[AVANZADO-FT] Resumen final:")
    for key, value in resultado.items():
        if key == "estadisticas_analisis":
            print(f"  - {key}:")
            for sub_key, sub_value in value.items():
                print(f"    * {sub_key}: {sub_value}")
        elif key == "caracteristicas_avanzadas":
            print(f"  - {key}:")
            for sub_key, sub_value in value.items():
                print(f"    * {sub_key}: {sub_value}")
        elif key == "mejores_patrones":
            print(f"  - {key}:")
            for patron, resultado_gen, epoca in value:
                print(f"    * Época {epoca}: '{patron}' -> '{resultado_gen}'")
        elif key == "fine_tuning_results":
            print(f"  - {key}:")
            for ft_result in value:
                print(f"    * Época {ft_result['epoch']}: {ft_result['result']['iterations_completed']} iteraciones, Loss: {ft_result['result']['final_loss']:.4f}")
        elif key == "quantization_stats" and value:
            print(f"  - {key}:")
            print(f"    * Tamaño original: {value['original_size_mb']:.2f} MB")
            print(f"    * Tamaño quantizado: {value['quantized_size_mb']:.2f} MB") 
            print(f"    * Reducción: {value['size_reduction_percent']:.1f}%")
            print(f"    * Ratio de compresión: {value['compression_ratio']:.1f}x")
        elif key == "pattern_search_stats" and value:
            print(f"  - {key}:")
            print(f"    * Peso de pattern search: {value['pattern_weight']}")
            print(f"    * Máx resultados: {value['max_results']}")
            print(f"    * Total búsquedas: {value['total_searches']}")
        elif key == "multi_weight_stats" and value:
            print(f"  - {key}:")
            print(f"    * Peso de relaciones: {value['relation_weight']}")
            print(f"    * Tokens con relaciones: {value['total_tokens_with_relations']}")
            print(f"    * Total relaciones: {value['total_relations']}")
        else:
            print(f"  - {key}: {value}")


def cmd_entrenamiento_progresivo(args) -> None:
    """Comando para entrenamiento progresivo por ciclos con múltiples formatos"""
    logging.basicConfig(level=logging.INFO)
    main_handler = ManejadorPrincipal()
    llm_handler = ManejadorPatronLLM(main_handler)
    main_handler.registrar_patron('patron_llm', llm_handler)
    main_handler.iniciar_todos_los_procesos()

    # Verificar que se proporcione un directorio
    if not args.directorio:
        print('[PROGRESIVO] Error: Debe proporcionar un directorio de datos con --directorio')
        print('[PROGRESIVO] Ejemplo: py main.py progresivo --directorio datos_entrenamiento')
        sys.exit(1)
    
    if not os.path.exists(args.directorio):
        print(f'[PROGRESIVO] Error: Directorio no encontrado: {args.directorio}')
        sys.exit(1)
    
    print(f"[PROGRESIVO] Iniciando entrenamiento progresivo por ciclos")
    print(f"[PROGRESIVO] Directorio de datos: {args.directorio}")
    print(f"[PROGRESIVO] Epocas por ciclo: {args.epochs_ciclo}")
    print(f"[PROGRESIVO] Batch size: {args.batch_size}")
    print(f"[PROGRESIVO] Fine-tuning: {args.weighted_fine_tuning}")
    print(f"[PROGRESIVO] Quantizacion: {args.quantization} ({args.quantization_type if args.quantization else 'Deshabilitada'})")
    if args.modelo_base:
        print(f"[PROGRESIVO] Modelo base: {args.modelo_base}")
    print(f"[PROGRESIVO] Caracteristicas:")
    print(f"  - Múltiples formatos: PDF, DOCX, TXT")
    print(f"  - Entrenamiento secuencial por ciclos")
    print(f"  - Análisis lingüístico completo del español")
    print(f"  - Pattern Search y Multi-Weight Attention")
    print(f"  - Anti-overfitting avanzado")
    print(f"  - Modelo pequeño y eficiente")
    
    # Iniciar entrenamiento progresivo
    resultado = llm_handler.entrenamiento_progresivo_ciclos(
        directorio_datos=args.directorio,
        epochs_por_ciclo=args.epochs_ciclo,
        batch_size=args.batch_size,
        enable_quantization=args.quantization,
        quantization_type=args.quantization_type,
        enable_weighted_fine_tuning=args.weighted_fine_tuning,
        modelo_base=args.modelo_base
    )
    
    print(f"\n[PROGRESIVO] Entrenamiento progresivo completado exitosamente!")
    print(f"[PROGRESIVO] Resumen final:")
    for key, value in resultado.items():
        if key == "resultados_por_ciclo":
            print(f"  - {key}:")
            for i, ciclo_result in enumerate(value, 1):
                print(f"    * Ciclo {i} ({ciclo_result.get('ciclo', 'N/A')}): "
                      f"Épocas {ciclo_result.get('epocas_completadas', 'N/A')}, "
                      f"Loss {ciclo_result.get('loss_promedio', 'N/A'):.4f}")
        elif key == "caracteristicas":
            print(f"  - {key}:")
            for sub_key, sub_value in value.items():
                print(f"    * {sub_key}: {sub_value}")
        elif key == "modelos_generados":
            print(f"  - {key}:")
            for modelo in value:
                print(f"    * {modelo}")
        elif key == "mejores_patrones_globales":
            print(f"  - {key}: {len(value)} patrones encontrados")
            for patron, resultado_gen, ciclo in value[-5:]:  # Mostrar ultimos 5
                print(f"    * Ciclo {ciclo}: '{patron}' -> '{resultado_gen}'")
        elif key == "formatos_soportados":
            print(f"  - {key}: {', '.join(value)}")
        else:
            print(f"  - {key}: {value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='UranoCON LLM Experimental - CLI')
    sub = parser.add_subparsers(dest='command', required=True)

    p_gen = sub.add_parser('generate', help='Generar texto con el modelo')
    p_gen.add_argument('--prompt', required=True, help='Texto de entrada')
    p_gen.add_argument('--max-length', type=int, default=20)
    p_gen.add_argument('--temperature', type=float, default=0.8, help='Temperatura para sampling (0.1-2.0)')
    p_gen.add_argument('--top-k', type=int, default=50, help='Top-k sampling (0 para desactivar)')
    p_gen.add_argument('--top-p', type=float, default=0.9, help='Top-p (nucleus) sampling (0.1-1.0)')
    p_gen.add_argument('--beam-size', type=int, default=1, help='Tamaño del beam search (1 para greedy)')
    p_gen.add_argument('--load', help=f'Ruta del modelo a cargar (por defecto {DEFAULT_MODEL_PATH})')
    p_gen.set_defaults(func=cmd_generate)

    p_status = sub.add_parser('status', help='Mostrar estado del sistema')
    p_status.set_defaults(func=cmd_status)

    p_experimental = sub.add_parser('experimental', help='Entrenamiento experimental con arrays de letras para aprendizaje progresivo')
    p_experimental.add_argument('--texto', action='append', help='Letra o combinación de letras (se puede repetir)')
    p_experimental.add_argument('--file', help='Archivo con letras/combinaciones (uno por línea)')
    p_experimental.add_argument('--epochs', type=int, default=20, help='Épocas para el entrenamiento experimental')
    p_experimental.add_argument('--batch-size', type=int, default=16, help='Batch size para el entrenamiento experimental')
    p_experimental.add_argument('--warmup-steps', type=int, default=50, help='Warmup steps para el entrenamiento experimental')
    p_experimental.add_argument('--modelo', help='Ruta al modelo preentrenado para continuar entrenamiento')
    p_experimental.set_defaults(func=cmd_experimental)

    p_avanzado_experimental = sub.add_parser('avanzado-experimental', help='Entrenamiento avanzado experimental con análisis lingüístico complejo del español')
    p_avanzado_experimental.add_argument('--file', required=True, help='Archivo de texto para análisis lingüístico completo')
    p_avanzado_experimental.add_argument('--epochs', type=int, default=30, help='Épocas para el entrenamiento avanzado')
    p_avanzado_experimental.add_argument('--batch-size', type=int, default=8, help='Batch size para el entrenamiento avanzado')
    p_avanzado_experimental.add_argument('--warmup-steps', type=int, default=100, help='Warmup steps para el entrenamiento avanzado')
    p_avanzado_experimental.add_argument('--flash-attention', action='store_true', default=True, help='Usar Flash Attention (por defecto activado)')
    p_avanzado_experimental.add_argument('--gqa', action='store_true', help='Usar Grouped Query Attention')
    p_avanzado_experimental.add_argument('--kv-heads', type=int, help='Número de cabezas KV para GQA')
    p_avanzado_experimental.add_argument('--window-size', type=int, help='Tamaño de ventana para atención local')
    p_avanzado_experimental.add_argument('--modelo', help='Ruta al modelo preentrenado para continuar entrenamiento')
    p_avanzado_experimental.set_defaults(func=cmd_avanzado_experimental)

    p_avanzado_experimental_ft = sub.add_parser('avanzado-experimental-fine-tuning', help='Entrenamiento avanzado experimental con fine-tuning basado en pesos adaptativos y quantización')
    p_avanzado_experimental_ft.add_argument('--file', required=True, help='Archivo de texto para análisis lingüístico completo')
    p_avanzado_experimental_ft.add_argument('--epochs', type=int, default=30, help='Épocas para el entrenamiento avanzado')
    p_avanzado_experimental_ft.add_argument('--batch-size', type=int, default=8, help='Batch size para el entrenamiento avanzado')
    p_avanzado_experimental_ft.add_argument('--warmup-steps', type=int, default=100, help='Warmup steps para el entrenamiento avanzado')
    p_avanzado_experimental_ft.add_argument('--flash-attention', action='store_true', default=True, help='Usar Flash Attention (por defecto activado)')
    p_avanzado_experimental_ft.add_argument('--gqa', action='store_true', help='Usar Grouped Query Attention')
    p_avanzado_experimental_ft.add_argument('--kv-heads', type=int, help='Número de cabezas KV para GQA')
    p_avanzado_experimental_ft.add_argument('--window-size', type=int, help='Tamaño de ventana para atención local')
    p_avanzado_experimental_ft.add_argument('--modelo', help='Ruta al modelo preentrenado para continuar entrenamiento')
    p_avanzado_experimental_ft.add_argument('--weighted-fine-tuning', action='store_true', default=True, help='Habilitar fine-tuning basado en pesos (por defecto activado)')
    p_avanzado_experimental_ft.add_argument('--target-loss', type=float, default=0.1, help='Pérdida objetivo para fine-tuning adaptativo')
    p_avanzado_experimental_ft.add_argument('--max-fine-tune-iterations', type=int, default=10, help='Máximo número de iteraciones de fine-tuning')
    p_avanzado_experimental_ft.add_argument('--quantization', action='store_true', default=True, help='Habilitar quantización para modelos pequeños (por defecto activado)')
    p_avanzado_experimental_ft.add_argument('--quantization-type', choices=['dynamic', 'post_training'], default='dynamic', help='Tipo de quantización (dynamic o post_training)')
    p_avanzado_experimental_ft.add_argument('--pattern-weight', type=float, default=0.05, help='Peso para regularización de pattern search (default: 0.05)')
    p_avanzado_experimental_ft.add_argument('--max-pattern-results', type=int, default=5, help='Máximo número de resultados de pattern search (default: 5)')
    p_avanzado_experimental_ft.add_argument('--relation-weight', type=float, default=0.02, help='Peso para bias de atención multi-weight (default: 0.02)')
    p_avanzado_experimental_ft.set_defaults(func=cmd_avanzado_experimental_fine_tuning)

    p_progresivo = sub.add_parser('progresivo', help='Entrenamiento progresivo por ciclos con múltiples formatos (PDF, DOCX, TXT)')
    p_progresivo.add_argument('--directorio', required=True, help='Directorio con carpetas de ciclos de entrenamiento')
    p_progresivo.add_argument('--epochs-ciclo', type=int, default=10, help='Épocas por ciclo de entrenamiento')
    p_progresivo.add_argument('--batch-size', type=int, default=8, help='Batch size para el entrenamiento')
    p_progresivo.add_argument('--quantization', action='store_true', default=True, help='Habilitar quantización (por defecto activado)')
    p_progresivo.add_argument('--quantization-type', choices=['dynamic', 'post_training'], default='dynamic', help='Tipo de quantización')
    p_progresivo.add_argument('--weighted-fine-tuning', action='store_true', default=True, help='Habilitar fine-tuning basado en pesos (por defecto activado)')
    p_progresivo.add_argument('--modelo-base', help='Ruta al modelo base para continuar entrenamiento')
    p_progresivo.set_defaults(func=cmd_entrenamiento_progresivo)

    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)