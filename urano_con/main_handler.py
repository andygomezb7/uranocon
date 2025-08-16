"""
ManejadorPrincipal - Orquestador central del sistema UranoCON LLM (CLI)
"""

import logging
from typing import Dict, Any, Optional
from urano_con.utils.constants import *
from datetime import datetime

class ManejadorPrincipal:
    def __init__(self):
        """Inicializa el manejador principal del sistema."""
        self._patrones: Dict[str, Any] = {}
        self._estado_global: Dict[str, str] = {}
        
        # Configuración del logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger('ManejadorPrincipal')
        
    def registrar_patron(self, nombre_patron: str, instancia_patron: Any) -> bool:
        """
        Registra una instancia de un manejador de patrón.
        """
        try:
            if nombre_patron in self._patrones:
                self.logger.warning(f"El patrón {nombre_patron} ya está registrado")
                return False
                
            self._patrones[nombre_patron] = instancia_patron
            self._estado_global[nombre_patron] = ESTADO_INACTIVO
            self.logger.info(f"Patrón {nombre_patron} registrado exitosamente")
            return True
            
        except Exception as e:
            self.logger.error(f"Error al registrar patrón {nombre_patron}: {str(e)}")
            return False
            
    def iniciar_todos_los_procesos(self) -> None:
        """Activa todos los patrones registrados."""
        for nombre, patron in self._patrones.items():
            try:
                if hasattr(patron, 'iniciar'):
                    patron.iniciar()
                self._estado_global[nombre] = ESTADO_ACTIVO
                self.logger.info(f"Proceso iniciado para el patrón {nombre}")
            except Exception as e:
                self._estado_global[nombre] = ESTADO_ERROR
                self.logger.error(f"Error al iniciar el patrón {nombre}: {str(e)}")
                
        self.logger.info("Sistema de patrones iniciado")
        self.emitir_estado_en_consola()
                
    def obtener_estado_global(self) -> Dict[str, str]:
        """Retorna el estado actual de todos los patrones."""
        estado_actual = self._estado_global.copy()
        for nombre, patron in self._patrones.items():
            if hasattr(patron, 'obtener_estado'):
                estado_actual[nombre] = patron.obtener_estado()
        return estado_actual
        
    def emitir_estado_en_consola(self) -> None:
        """Imprime en consola el estado actual de los procesos."""
        estado = self.obtener_estado_global()
        self.logger.info("=== Estado Global del Sistema ===")
        for patron, estado_patron in estado.items():
            self.logger.info(f"{patron}: {estado_patron}")
        self.logger.info("==============================")
        
    def obtener_patron(self, nombre_patron: str) -> Optional[Any]:
        """Obtiene una instancia de un patrón registrado."""
        return self._patrones.get(nombre_patron)
        
    def manejar_entrenamiento(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Maneja las solicitudes de entrenamiento del LLM."""
        patron_llm = self.obtener_patron('patron_llm')
        if not patron_llm:
            raise ValueError("Patrón LLM no disponible")
        
        required_fields = ['textos']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            raise ValueError(f"Campos requeridos faltantes: {', '.join(missing_fields)}")
        
        resultado = patron_llm.entrenar(data['textos'], data.get('epochs', 10))
        
        return {
            "status": "success",
            "message": "Entrenamiento completado",
            "resultado": resultado,
            "timestamp": datetime.now().isoformat()
        }
        
    def manejar_generacion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Maneja las solicitudes de generación de texto."""
        patron_llm = self.obtener_patron('patron_llm')
        if not patron_llm:
            raise ValueError("Patrón LLM no disponible")
        
        required_fields = ['prompt']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            raise ValueError(f"Campos requeridos faltantes: {', '.join(missing_fields)}")
        
        texto_generado = patron_llm.generar(data['prompt'], data.get('max_length', 50))
        
        return {
            "status": "success",
            "texto_generado": texto_generado,
            "timestamp": datetime.now().isoformat()
        }
