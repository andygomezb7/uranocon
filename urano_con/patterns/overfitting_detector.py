"""
OverfittingDetector - Sistema de detección y prevención de overfitting en tiempo real
"""

from typing import List, Dict, Any
import torch
import torch.nn as nn


class OverfittingDetector:
    """Detector y prevención de overfitting en tiempo real - MEJORADO"""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.01, vocab_diversity_threshold: float = 0.5):
        # Parámetros más estrictos
        self.patience = patience  # Reducido de 5 a 3
        self.min_delta = min_delta  # Incrementado de 0.001 a 0.01
        self.vocab_diversity_threshold = vocab_diversity_threshold  # Reducido de 0.7 a 0.5
        
        # Historial de métricas
        self.loss_history = []
        self.vocab_diversity_history = []
        self.pattern_diversity_history = []
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # Métricas de overfitting
        self.is_overfitting = False
        self.early_stop = False
        self.should_force_stop = False  # Nueva bandera para parada forzada
        
        # Contadores de emergencia
        self.zero_loss_counter = 0
        self.consecutive_low_diversity = 0
        self.emergency_activated = False
        
    def calculate_vocab_diversity(self, batch_patterns: List[str]) -> float:
        """Calcula diversidad de vocabulario en el batch"""
        if not batch_patterns:
            return 0.0
        
        unique_chars = set()
        total_chars = 0
        
        for pattern in batch_patterns:
            for char in pattern:
                unique_chars.add(char.lower())
                total_chars += 1
        
        return len(unique_chars) / max(total_chars, 1)
    
    def calculate_pattern_diversity(self, batch_patterns: List[str]) -> float:
        """Calcula diversidad de patrones únicos"""
        if not batch_patterns:
            return 0.0
        
        unique_patterns = set(batch_patterns)
        return len(unique_patterns) / len(batch_patterns)
    
    def update_metrics(self, current_loss: float, batch_patterns: List[str]) -> Dict[str, Any]:
        """Actualiza métricas y detecta overfitting - MEJORADO"""
        # Calcular diversidades
        vocab_diversity = self.calculate_vocab_diversity(batch_patterns)
        pattern_diversity = self.calculate_pattern_diversity(batch_patterns)
        
        # Actualizar historiales
        self.loss_history.append(current_loss)
        self.vocab_diversity_history.append(vocab_diversity)
        self.pattern_diversity_history.append(pattern_diversity)
        
        # Mantener solo últimas N métricas
        max_history = 15  # Reducido de 20 a 15
        if len(self.loss_history) > max_history:
            self.loss_history = self.loss_history[-max_history:]
            self.vocab_diversity_history = self.vocab_diversity_history[-max_history:]
            self.pattern_diversity_history = self.pattern_diversity_history[-max_history:]
        
        # NUEVOS CONTADORES DE EMERGENCIA
        if current_loss < 0.01:  # Loss prácticamente cero
            self.zero_loss_counter += 1
        else:
            self.zero_loss_counter = 0
            
        if vocab_diversity < 0.2:  # Diversidad muy baja
            self.consecutive_low_diversity += 1
        else:
            self.consecutive_low_diversity = 0
        
        # Detectar overfitting
        overfitting_signals = self._detect_overfitting_signals(current_loss, vocab_diversity, pattern_diversity)
        
        # ACTIVAR EMERGENCIA si hay señales críticas
        if self.zero_loss_counter >= 2 or self.consecutive_low_diversity >= 3:
            self.emergency_activated = True
            self.should_force_stop = True
            overfitting_signals.append('EMERGENCY_STOP_REQUIRED')
        
        return {
            'vocab_diversity': vocab_diversity,
            'pattern_diversity': pattern_diversity,
            'overfitting_signals': overfitting_signals,
            'should_stop': self.early_stop or self.should_force_stop,
            'emergency_activated': self.emergency_activated,
            'zero_loss_counter': self.zero_loss_counter,
            'consecutive_low_diversity': self.consecutive_low_diversity,
            'suggested_actions': self._get_suggested_actions(overfitting_signals)
        }
    
    def _detect_overfitting_signals(self, current_loss: float, vocab_diversity: float, pattern_diversity: float) -> List[str]:
        """Detecta señales de overfitting"""
        signals = []
        
        # 1. Loss no mejora (early stopping clásico)
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.patience_counter = 0
        else:
            self.patience_counter += 1
            
        if self.patience_counter >= self.patience:
            signals.append("loss_plateau")
            self.early_stop = True
        
        # 2. Diversidad de vocabulario muy baja
        if vocab_diversity < self.vocab_diversity_threshold:
            signals.append("low_vocab_diversity")
        
        # 3. Patrones muy repetitivos
        if pattern_diversity < 0.3:
            signals.append("repetitive_patterns")
        
        # ✅ ANTI-COLAPSO: Detectar colapso extremo
        if vocab_diversity < 0.1:  # Menos de 10% diversidad = colapso
            signals.append("model_collapse")
            self.early_stop = True  # Parar inmediatamente
        
        # ✅ ANTI-COLAPSO: Detectar repetición extrema
        if pattern_diversity < 0.05:  # Menos de 5% diversidad = colapso total
            signals.append("extreme_repetition")
            self.early_stop = True
            
        # ✅ NUEVAS SEÑALES CRÍTICAS
        if current_loss < 0.001:  # Loss extremadamente bajo
            signals.append("suspiciously_low_loss")
            
        if current_loss == 0.0:  # Loss exactamente cero
            signals.append("zero_loss_detected")
            self.early_stop = True  # Parar inmediatamente
        
        # 4. Tendencia descendente en diversidad
        if len(self.vocab_diversity_history) >= 5:
            recent_trend = sum(self.vocab_diversity_history[-3:]) / 3
            earlier_trend = sum(self.vocab_diversity_history[-6:-3]) / 3
            if recent_trend < earlier_trend - 0.1:
                signals.append("decreasing_diversity")
        
        # 5. Loss oscilante (inestabilidad)
        if len(self.loss_history) >= 5:
            recent_losses = self.loss_history[-5:]
            if max(recent_losses) - min(recent_losses) > 0.5:
                signals.append("unstable_loss")
        
        # ✅ ANTI-COLAPSO: Loss demasiado bajo (posible overfitting extremo)
        if current_loss < 0.01:  # Loss menor a 0.01 es sospechoso
            signals.append("suspiciously_low_loss")
        
        self.is_overfitting = len(signals) >= 2
        return signals
    
    def _get_suggested_actions(self, signals: List[str]) -> List[str]:
        """Sugiere acciones correctivas"""
        actions = []
        
        if "loss_plateau" in signals:
            actions.append("reduce_learning_rate")
            actions.append("increase_regularization")
        
        if "low_vocab_diversity" in signals:
            actions.append("add_vocab_augmentation")
            actions.append("increase_dropout")
        
        if "repetitive_patterns" in signals:
            actions.append("pattern_diversification")
            actions.append("curriculum_learning")
        
        if "decreasing_diversity" in signals:
            actions.append("data_augmentation")
            actions.append("mixup_training")
        
        if "unstable_loss" in signals:
            actions.append("reduce_learning_rate")
            actions.append("gradient_clipping")
        
        # ✅ ANTI-COLAPSO: Acciones de emergencia
        if "model_collapse" in signals:
            actions.append("EMERGENCY_STOP")
            actions.append("increase_dropout_drastically")
            actions.append("reduce_lr_drastically")
        
        if "extreme_repetition" in signals:
            actions.append("EMERGENCY_STOP")
            actions.append("restart_training")
            actions.append("reduce_model_complexity")
        
        if "suspiciously_low_loss" in signals:
            actions.append("check_overfitting")
            actions.append("increase_regularization")
            actions.append("add_noise_to_training")
        
        return actions
    
    def apply_automatic_corrections(self, optimizer, model) -> Dict[str, Any]:
        """Aplica correcciones automáticas con límites para evitar exceso"""
        corrections_applied = []
        emergency_signals = ["model_collapse", "extreme_repetition"]
        
        # ✅ ANTI-COLAPSO: Detectar emergencia
        recent_signals = []
        if hasattr(self, '_last_signals'):
            recent_signals = self._last_signals
        
        is_emergency = any(signal in emergency_signals for signal in recent_signals)
        
        if self.is_overfitting and not hasattr(self, '_corrections_applied_this_epoch'):
            self._corrections_applied_this_epoch = True  # Prevenir aplicaciones múltiples
            
            if is_emergency:
                # ✅ CORRECCIONES DE EMERGENCIA - Más agresivas
                corrections_applied.append("EMERGENCY_MODE_ACTIVATED")
                
                # 1. Reducir LR drásticamente
                for param_group in optimizer.param_groups:
                    old_lr = param_group['lr']
                    param_group['lr'] *= 0.1  # Reducir 90% en emergencia
                    corrections_applied.append(f"EMERGENCY_lr_reduced: {old_lr:.6f} -> {param_group['lr']:.6f}")
                
                # 2. Aumentar dropout drásticamente
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        old_p = module.p
                        module.p = 0.8  # Dropout muy alto en emergencia
                        corrections_applied.append(f"EMERGENCY_dropout: {old_p:.3f} -> {module.p:.3f}")
                        break  # Solo uno
            else:
                # Correcciones normales
                # 1. Reducir learning rate automáticamente (SOLO UNA VEZ)
                lr_reduced = False
                for param_group in optimizer.param_groups:
                    if not lr_reduced:  # Solo reducir una vez
                        old_lr = param_group['lr']
                        if old_lr > 1e-6:  # Solo si no es demasiado pequeño
                            param_group['lr'] *= 0.8  # Reducir 20%
                            corrections_applied.append(f"lr_reduced: {old_lr:.6f} -> {param_group['lr']:.6f}")
                            lr_reduced = True
                
                # 2. Aumentar dropout si es posible (SOLO UNA VEZ)
                dropout_increased = False
                for module in model.modules():
                    if isinstance(module, nn.Dropout) and not dropout_increased:
                        old_p = module.p
                        if old_p < 0.4:  # Solo si no es demasiado alto
                            module.p = min(0.5, module.p * 1.1)  # Aumentar 10%, máx 50%
                            corrections_applied.append(f"dropout_increased: {old_p:.3f} -> {module.p:.3f}")
                            dropout_increased = True
        
        return {
            'corrections_applied': corrections_applied,
            'overfitting_detected': self.is_overfitting,
            'emergency_mode': is_emergency
        }
    
    def update_signals_history(self, signals):
        """Actualiza historial de señales para detección de emergencia"""
        self._last_signals = signals
    
    def reset_corrections_flag(self):
        """Resetea el flag de correcciones para la siguiente época"""
        if hasattr(self, '_corrections_applied_this_epoch'):
            delattr(self, '_corrections_applied_this_epoch')
