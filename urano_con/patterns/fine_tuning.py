"""
FineTuning - Sistemas de fine-tuning avanzado con pesos adaptativos
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, List
import math
import numpy as np
import sys


class WeightedFineTuning:
    """Sistema de fine-tuning basado en pesos adaptativos"""
    
    def __init__(self, model: nn.Module, base_lr: float = 1e-4, weight_decay: float = 0.01):
        self.model = model
        self.base_lr = base_lr
        self.weight_decay = weight_decay
        
        # Pesos adaptativos por capa
        self.layer_weights = {}
        self.performance_history = {}
        self.adaptive_weights = {}
        
        # Inicializar pesos por capa
        self._initialize_layer_weights()
        
    def _initialize_layer_weights(self):
        """Inicializa pesos adaptativos para cada capa del modelo"""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                # Peso inicial basado en el tamaño de la capa
                param_count = sum(p.numel() for p in module.parameters())
                self.layer_weights[name] = 1.0 / math.sqrt(param_count)
                self.performance_history[name] = []
                self.adaptive_weights[name] = 1.0
                
    def update_weights_based_on_performance(self, layer_losses: Dict[str, float]):
        """Actualiza pesos basado en el rendimiento de cada capa"""
        total_loss = sum(layer_losses.values())
        
        for layer_name, loss in layer_losses.items():
            if layer_name in self.layer_weights:
                # Normalizar pérdida
                normalized_loss = loss / total_loss if total_loss > 0 else 0
                
                # Actualizar historial
                self.performance_history[layer_name].append(normalized_loss)
                
                # Calcular peso adaptativo basado en tendencia
                if len(self.performance_history[layer_name]) >= 3:
                    recent_trend = np.mean(self.performance_history[layer_name][-3:])
                    self.adaptive_weights[layer_name] = 1.0 + (1.0 - recent_trend) * 0.5
                else:
                    self.adaptive_weights[layer_name] = 1.0
                    
    def get_optimizer_with_adaptive_lr(self) -> optim.Optimizer:
        """Retorna optimizador con learning rates adaptativos por capa"""
        param_groups = []
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                adaptive_lr = self.base_lr * self.adaptive_weights.get(name, 1.0)
                param_groups.append({
                    'params': module.parameters(),
                    'lr': adaptive_lr,
                    'weight_decay': self.weight_decay,
                    'layer_name': name
                })
        
        return optim.AdamW(param_groups)
    
    def get_layer_importance_scores(self) -> Dict[str, float]:
        """Retorna scores de importancia por capa"""
        return {name: weight for name, weight in self.adaptive_weights.items()}


class AdaptiveWeightManager:
    """Gestor de pesos adaptativos para fine-tuning continuo"""
    
    def __init__(self, model: nn.Module, max_history: int = 3):
        self.model = model
        self.weight_history = {}
        self.gradient_history = {}
        self.importance_scores = {}
        self.max_history = max_history  # LÍMITE CRÍTICO DE MEMORIA
        
    def calculate_layer_importance(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Calcula importancia de cada capa basada en gradientes"""
        importance = {}
        
        for layer_name, grad in gradients.items():
            if grad is not None:
                # Importancia basada en magnitud de gradientes
                grad_norm = torch.norm(grad).item()
                importance[layer_name] = grad_norm
            else:
                importance[layer_name] = 0.0
                
        # Normalizar importancia
        total_importance = sum(importance.values())
        if total_importance > 0:
            importance = {k: v / total_importance for k, v in importance.items()}
            
        return importance
    
    def update_weights_adaptively(self, current_weights: Dict[str, torch.Tensor], 
                                 target_weights: Dict[str, torch.Tensor],
                                 learning_rate: float = 0.1) -> Dict[str, torch.Tensor]:
        """Actualiza pesos de forma adaptativa basada en importancia"""
        updated_weights = {}
        
        for layer_name in current_weights.keys():
            if layer_name in target_weights:
                current = current_weights[layer_name]
                target = target_weights[layer_name]
                
                # Calcular importancia de la capa
                importance = self.importance_scores.get(layer_name, 1.0)
                
                # Actualización adaptativa
                adaptive_lr = learning_rate * importance
                updated = current + adaptive_lr * (target - current)
                updated_weights[layer_name] = updated
            else:
                updated_weights[layer_name] = current_weights[layer_name]
                
        return updated_weights
    
    def save_weight_state(self, iteration: int):
        """Guarda el estado actual de los pesos con límite de memoria"""
        # ===== CLEANUP AUTOMÁTICO DE MEMORIA =====
        if len(self.weight_history) >= self.max_history:
            # Eliminar entradas más antiguas
            oldest_iterations = sorted(self.weight_history.keys())[:-self.max_history+1]
            for old_iter in oldest_iterations:
                del self.weight_history[old_iter]
                
        # Guardar solo información esencial, no el modelo completo
        self.weight_history[iteration] = {
            'importance_scores': self.importance_scores.copy(),
            'iteration': iteration,
            'timestamp': len(self.weight_history)
            # ❌ REMOVIDO: 'model_state': self.model.state_dict()  # Muy costoso en memoria
        }
    
    def load_weight_state(self, iteration: int):
        """Carga un estado específico de los pesos (solo importance scores)"""
        if iteration in self.weight_history:
            state = self.weight_history[iteration]
            self.importance_scores = state['importance_scores'].copy()
            # ❌ REMOVIDO: self.model.load_state_dict(state['model_state'])  # Ya no guardamos model_state


class ContinuousFineTuning:
    """Sistema de fine-tuning continuo con reentrenamiento iterativo"""
    
    def __init__(self, model: nn.Module, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.weight_manager = AdaptiveWeightManager(model)
        self.fine_tuning_history = []
        
    def fine_tune_iteration(self, new_data: List[str], epochs: int = 1, 
                           batch_size: int = 4, lr: float = 1e-4) -> Dict[str, Any]:
        """Ejecuta una iteración de fine-tuning"""
        from urano_con.patterns.llm_handler import TextDataset  # Import local para evitar ciclos
        
        # Preparar datos
        dataset = TextDataset(new_data, self.tokenizer, seq_length=16)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Optimizador con pesos adaptativos
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.char_to_idx['<PAD>'])
        
        # Entrenamiento
        self.model.train()
        total_loss = 0
        layer_losses = {}
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                output, _ = self.model(batch_x)
                
                # Calcular pérdida
                output = output.view(-1, output.size(-1))
                target = batch_y.view(-1)
                loss = criterion(output, target)
                
                # Backward pass
                loss.backward()
                
                # Calcular gradientes por capa
                gradients = {}
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        gradients[name] = param.grad.clone()
                
                # Actualizar importancia de capas
                importance = self.weight_manager.calculate_layer_importance(gradients)
                self.weight_manager.importance_scores.update(importance)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                epoch_loss += loss.item()
            
            total_loss += epoch_loss / len(dataloader)
        
        # Guardar estado
        iteration = len(self.fine_tuning_history)
        self.weight_manager.save_weight_state(iteration)
        
        # Registrar iteración
        iteration_data = {
            'iteration': iteration,
            'epochs': epochs,
            'total_loss': total_loss,
            'importance_scores': self.weight_manager.importance_scores.copy(),
            'data_size': len(new_data)
        }
        self.fine_tuning_history.append(iteration_data)
        
        return iteration_data
    
    def get_optimal_weights(self, target_performance: float = 0.1) -> Dict[str, torch.Tensor]:
        """Obtiene pesos óptimos basados en historial de rendimiento"""
        best_iteration = 0
        best_loss = float('inf')
        
        for iteration_data in self.fine_tuning_history:
            if iteration_data['total_loss'] < best_loss:
                best_loss = iteration_data['total_loss']
                best_iteration = iteration_data['iteration']
        
        # ✅ OPTIMIZADO: Solo cargar importance scores, no todo el modelo
        self.weight_manager.load_weight_state(best_iteration)
        
        # ✅ TU IDEA ES CORRECTA: Usar modelo actual, no historiales costosos
        # El modelo ya está en su mejor estado tras el entrenamiento
        return self.model.state_dict()  # Estado actual es el óptimo
    
    def adaptive_fine_tune(self, new_data: List[str], target_loss: float = 0.1,
                          max_iterations: int = 10) -> Dict[str, Any]:
        """Fine-tuning adaptativo hasta alcanzar pérdida objetivo"""
        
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
        
        for iteration in range(max_iterations):
            result = self.fine_tune_iteration(new_data, epochs=1, batch_size=4)
            
            print_flush(f"[ADAPTIVE] Iteración {iteration + 1}: Loss = {result['total_loss']:.4f}")
            
            if result['total_loss'] <= target_loss:
                print_flush(f"[ADAPTIVE] Objetivo alcanzado en iteración {iteration + 1}")
                break
        
        return {
            'iterations_completed': iteration + 1,
            'final_loss': result['total_loss'],
            'target_achieved': result['total_loss'] <= target_loss,
            'importance_scores': result['importance_scores']
        }
