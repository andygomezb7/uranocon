"""
ModelQuantizer - Sistema de quantización dinámica para modelos pequeños y eficientes
"""

import torch
import torch.nn as nn
import torch.quantization as quant
import sys
from typing import List, Dict, Any, Optional


class ModelQuantizer:
    """Sistema de quantización dinámica para modelos pequeños y eficientes"""
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.quantized_model = None
        self.original_model = model
        
    def apply_dynamic_quantization(self, dtype=torch.qint8, inplace=False):
        """
        Aplica quantización dinámica al modelo para reducir tamaño y mejorar eficiencia.
        
        Args:
            dtype: Tipo de quantización (torch.qint8, torch.qint4x2)
            inplace: Si modificar el modelo original o crear una copia
        """
        def print_flush(message):
            """Función para imprimir y vaciar el buffer inmediatamente - Compatible con Windows"""
            try:
                # Intentar imprimir normalmente
                print(message, flush=True)
                sys.stdout.flush()
            except UnicodeEncodeError:
                # Fallback para Windows: convertir a ASCII
                safe_message = message.encode('ascii', 'replace').decode('ascii')
                print(safe_message, flush=True)
                sys.stdout.flush()
            except Exception as e:
                # Último fallback: mensaje básico
                print(f"[LOG] {len(message)} chars - encoding error", flush=True)
                sys.stdout.flush()
            
        try:
            print_flush(f"[QUANTIZATION] Aplicando quantización dinámica...")
            
            # Capas a quantizar (Linear layers principalmente)
            layers_to_quantize = {nn.Linear}
            
            # Aplicar quantización dinámica
            if inplace:
                self.quantized_model = quant.quantize_dynamic(
                    self.model, 
                    layers_to_quantize, 
                    dtype=dtype
                )
                self.model = self.quantized_model
            else:
                self.quantized_model = quant.quantize_dynamic(
                    self.model, 
                    layers_to_quantize, 
                    dtype=dtype
                )
            
            # Calcular reducción de tamaño
            original_size = self._get_model_size(self.original_model)
            quantized_size = self._get_model_size(self.quantized_model)
            size_reduction = (1 - quantized_size/original_size) * 100
            
            print_flush(f"[QUANTIZATION] Quantización completada:")
            print_flush(f"  - Tamaño original: {original_size:.2f} MB")
            print_flush(f"  - Tamaño quantizado: {quantized_size:.2f} MB")
            print_flush(f"  - Reducción: {size_reduction:.1f}%")
            
            return self.quantized_model
            
        except Exception as e:
            print_flush(f"[QUANTIZATION] Error en quantización: {e}")
            return self.model
    
    def apply_post_training_quantization(self, calibration_data: Optional[List] = None):
        """
        Aplica quantización post-entrenamiento para mayor precisión.
        """
        def print_flush(message):
            """Función para imprimir y vaciar el buffer inmediatamente - Compatible con Windows"""
            try:
                # Intentar imprimir normalmente
                print(message, flush=True)
                sys.stdout.flush()
            except UnicodeEncodeError:
                # Fallback para Windows: convertir a ASCII
                safe_message = message.encode('ascii', 'replace').decode('ascii')
                print(safe_message, flush=True)
                sys.stdout.flush()
            except Exception as e:
                # Último fallback: mensaje básico
                print(f"[LOG] {len(message)} chars - encoding error", flush=True)
                sys.stdout.flush()
            
        try:
            print_flush(f"[QUANTIZATION] Aplicando post-training quantization...")
            
            # Preparar modelo para quantización
            self.model.eval()
            
            # Configurar quantización
            self.model.qconfig = quant.get_default_qconfig('fbgemm')
            
            # Preparar modelo
            prepared_model = quant.prepare(self.model, inplace=False)
            
            # Calibración (si hay datos disponibles)
            if calibration_data is not None:
                print_flush(f"[QUANTIZATION] Calibrando modelo...")
                with torch.no_grad():
                    for data in calibration_data[:10]:  # Usar muestra pequeña
                        if isinstance(data, (list, tuple)):
                            prepared_model(data[0])
                        else:
                            prepared_model(data)
            
            # Convertir a modelo quantizado
            self.quantized_model = quant.convert(prepared_model, inplace=False)
            
            print_flush(f"[QUANTIZATION] Post-training quantization completada")
            return self.quantized_model
            
        except Exception as e:
            print_flush(f"[QUANTIZATION] Error en post-training quantization: {e}")
            # Fallback a quantización dinámica
            return self.apply_dynamic_quantization()
    
    def _get_model_size(self, model):
        """Calcula el tamaño del modelo en MB"""
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / (1024 * 1024)
        return size_mb
    
    def get_quantized_model(self):
        """Retorna el modelo quantizado"""
        return self.quantized_model if self.quantized_model is not None else self.model
    
    def compare_models(self):
        """Compara el modelo original vs quantizado"""
        if self.quantized_model is None:
            return None
            
        original_size = self._get_model_size(self.original_model)
        quantized_size = self._get_model_size(self.quantized_model)
        
        return {
            'original_size_mb': original_size,
            'quantized_size_mb': quantized_size,
            'size_reduction_percent': (1 - quantized_size/original_size) * 100,
            'compression_ratio': original_size / quantized_size
        }
