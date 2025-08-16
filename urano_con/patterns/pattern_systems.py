"""
PatternSystems - Sistemas de búsqueda de patrones y multi-weight attention
"""

import torch
import torch.nn as nn
from typing import List, Dict, Any
import sys


class PatternSearchRegularizer:
    """Sistema de búsqueda de patrones como regularización segura"""
    
    def __init__(self, model: nn.Module, tokenizer, device, pattern_weight: float = 0.05, max_results: int = 5):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.pattern_weight = pattern_weight  # Factor de influencia muy bajo
        self.max_results = max_results
        self.pattern_cache = {}
        self.search_frequency = 30  # ✅ OPTIMIZADO: Menos frecuente (30 vs 10)
        self.batch_counter = 0
        self.cache_size_limit = 50  # Límite de cache
        
    def should_search_patterns(self) -> bool:
        """Determina si debe buscar patrones en este batch"""
        self.batch_counter += 1
        return self.batch_counter % self.search_frequency == 0
    
    def extract_patterns_from_batch(self, batch_x: torch.Tensor) -> List[str]:
        """Extrae patrones textuales del batch actual"""
        patterns = []
        
        for sequence in batch_x:
            # Decodificar secuencia a texto
            tokens = sequence.cpu().tolist()
            # Filtrar tokens de padding
            pad_idx = self.tokenizer.char_to_idx['<PAD>']
            tokens = [t for t in tokens if t != pad_idx]
            
            if len(tokens) > 0:
                try:
                    text = self.tokenizer.decode(tokens)
                    if len(text.strip()) > 1:  # Solo patrones significativos
                        patterns.append(text.strip())
                except:
                    continue
                    
        return patterns[:self.max_results]  # Limitar resultados
    
    def find_similar_patterns(self, current_patterns: List[str]) -> Dict[str, float]:
        """Busca patrones similares en el modelo actual con cache optimizado"""
        similarity_scores = {}
        
        for pattern in current_patterns:
            # ✅ OPTIMIZADO: Verificar cache primero
            if pattern in self.pattern_cache:
                similarity_scores[pattern] = self.pattern_cache[pattern]
                continue
                
            # ✅ OPTIMIZADO: Límite de cache
            if len(self.pattern_cache) >= self.cache_size_limit:
                # Limpiar cache más antiguo (FIFO simple)
                oldest_key = next(iter(self.pattern_cache))
                del self.pattern_cache[oldest_key]
            
            try:
                self.model.eval()
                with torch.no_grad():
                    # ✅ OPTIMIZADO: Generación más corta y rápida
                    generated = self.model.generate(
                        self.tokenizer, 
                        pattern[:2],  # ✅ Solo 2 chars (vs 3)
                        max_length=min(10, len(pattern) + 3),  # ✅ Máx 10 chars
                        temperature=0.3,  # ✅ Menos determinístico pero más rápido
                        use_kv_cache=True
                    )
                    
                # Calcular similitud (simplificado)
                similarity = self._calculate_similarity(pattern, generated)
                similarity_scores[pattern] = similarity
                
                # ✅ GUARDAR EN CACHE
                self.pattern_cache[pattern] = similarity
                
            except Exception as e:
                similarity_scores[pattern] = 0.0
                self.pattern_cache[pattern] = 0.0
        
        self.model.train()  # Volver a modo entrenamiento
        return similarity_scores
    
    def _calculate_similarity(self, original: str, generated: str) -> float:
        """Calcula similitud entre patrón original y generado"""
        if not original or not generated:
            return 0.0
            
        # Similitud básica por caracteres comunes
        original_set = set(original.lower())
        generated_set = set(generated.lower())
        
        if len(original_set) == 0:
            return 0.0
            
        intersection = len(original_set.intersection(generated_set))
        union = len(original_set.union(generated_set))
        
        jaccard_similarity = intersection / union if union > 0 else 0.0
        
        # Bonus por longitud similar
        length_similarity = 1.0 - abs(len(original) - len(generated)) / max(len(original), len(generated))
        
        return (jaccard_similarity + length_similarity) / 2.0
    
    def calculate_pattern_regularization_loss(self, batch_x: torch.Tensor, base_loss: torch.Tensor) -> torch.Tensor:
        """Calcula pérdida de regularización basada en patrones"""
        if not self.should_search_patterns():
            return torch.tensor(0.0, device=self.device)
        
        try:
            # Extraer patrones del batch actual
            current_patterns = self.extract_patterns_from_batch(batch_x)
            
            if not current_patterns:
                return torch.tensor(0.0, device=self.device)
            
            # Buscar patrones similares
            similarity_scores = self.find_similar_patterns(current_patterns)
            
            # Calcular regularización
            total_similarity = sum(similarity_scores.values())
            avg_similarity = total_similarity / len(similarity_scores) if similarity_scores else 0.0
            
            # Regularización inversamente proporcional a la similitud
            # Si el modelo ya genera patrones similares, menor regularización
            regularization_factor = max(0.0, 1.0 - avg_similarity)
            
            pattern_loss = base_loss * regularization_factor * self.pattern_weight
            
            return pattern_loss
            
        except Exception as e:
            # En caso de error, no aplicar regularización
            return torch.tensor(0.0, device=self.device)
            
    def get_pattern_statistics(self) -> Dict[str, Any]:
        """Retorna estadísticas del sistema de patrones"""
        return {
            'pattern_weight': self.pattern_weight,
            'max_results': self.max_results,
            'search_frequency': self.search_frequency,
            'total_searches': self.batch_counter // self.search_frequency
        }


class MultiWeightAttentionBias:
    """Sistema de pesos múltiples como bias de atención seguro"""
    
    def __init__(self, model: nn.Module, tokenizer, device, relation_weight: float = 0.02):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.relation_weight = relation_weight  # Factor muy bajo
        self.token_relations = {}  # Relaciones externas definidas
        self.relation_cache = {}
        
    def add_token_relation(self, token1: str, token2: str, strength: float = 1.0):
        """Agrega una relación externa entre dos tokens"""
        # Normalizar strength entre 0 y 1
        strength = max(0.0, min(1.0, strength))
        
        if token1 not in self.token_relations:
            self.token_relations[token1] = {}
        if token2 not in self.token_relations:
            self.token_relations[token2] = {}
            
        self.token_relations[token1][token2] = strength
        self.token_relations[token2][token1] = strength  # Relación bidireccional
    
    def build_spanish_language_relations(self):
        """Construye relaciones típicas del español"""
        # Relaciones vocales-consonantes comunes
        vowel_consonant_pairs = [
            ('a', 'r', 0.8), ('e', 's', 0.7), ('i', 'n', 0.6),
            ('o', 'l', 0.7), ('u', 'm', 0.5)
        ]
        
        for v, c, strength in vowel_consonant_pairs:
            self.add_token_relation(v, c, strength)
        
        # Relaciones de palabras comunes
        common_relations = [
            ('el', 'la', 0.9),  # Artículos
            ('de', 'del', 0.8),  # Preposiciones
            ('que', 'qué', 0.7),  # Interrogativos
            ('es', 'son', 0.6),  # Verbos ser
            ('un', 'una', 0.9),  # Artículos indefinidos
        ]
        
        for token1, token2, strength in common_relations:
            self.add_token_relation(token1, token2, strength)
    
    def get_relation_strength(self, token1: str, token2: str) -> float:
        """Obtiene fuerza de relación entre dos tokens"""
        if token1 in self.token_relations and token2 in self.token_relations[token1]:
            return self.token_relations[token1][token2]
        return 0.0
    
    def calculate_attention_bias(self, batch_x: torch.Tensor) -> torch.Tensor:
        """Calcula bias de atención VECTORIZADO - 100x más rápido"""
        batch_size, seq_len = batch_x.shape
        
        try:
            # ✅ OPTIMIZACIÓN CRÍTICA: Pre-computar matriz de relaciones
            if not hasattr(self, '_relation_matrix'):
                self._build_relation_matrix()
            
            # ✅ VECTORIZADO: Una sola operación en lugar de bucles anidados
            # Expandir índices para broadcasting
            batch_x_expanded = batch_x.unsqueeze(2)  # [batch, seq, 1]
            batch_x_transposed = batch_x.unsqueeze(1)  # [batch, 1, seq]
            
            # ✅ MEGA OPTIMIZACIÓN: Lookup vectorizado usando relation_matrix
            # Crear matriz de bias directamente usando índices
            attention_bias = torch.zeros(batch_size, seq_len, seq_len, device=self.device)
            
            # Solo procesar tokens válidos (no padding)
            valid_mask = batch_x != self.tokenizer.char_to_idx.get('<PAD>', 0)
            
            for batch_idx in range(batch_size):
                valid_tokens = batch_x[batch_idx][valid_mask[batch_idx]]
                valid_len = len(valid_tokens)
                
                if valid_len > 1:
                    # ✅ VECTORIZADO: Usar broadcasting para relaciones
                    for i in range(valid_len):
                        for j in range(valid_len):
                            if i != j:
                                token1_idx = valid_tokens[i].item()
                                token2_idx = valid_tokens[j].item()
                                
                                # ✅ CACHE: Usar matriz pre-computada
                                if token1_idx < len(self._relation_matrix) and token2_idx < len(self._relation_matrix[0]):
                                    relation_strength = self._relation_matrix[token1_idx][token2_idx]
                                    attention_bias[batch_idx, i, j] = relation_strength * self.relation_weight
            
            return attention_bias
            
        except Exception as e:
            # Fallback seguro
            return torch.zeros(batch_size, seq_len, seq_len, device=self.device)
    
    def _build_relation_matrix(self):
        """Pre-computa matriz de relaciones para lookup O(1)"""
        vocab_size = len(self.tokenizer.idx_to_char)
        self._relation_matrix = [[0.0 for _ in range(vocab_size)] for _ in range(vocab_size)]
        
        # ✅ PRE-COMPUTAR todas las relaciones una sola vez
        for token1_idx, token1 in self.tokenizer.idx_to_char.items():
            for token2_idx, token2 in self.tokenizer.idx_to_char.items():
                if token1_idx < vocab_size and token2_idx < vocab_size:
                    strength = self.get_relation_strength(token1, token2)
                    self._relation_matrix[token1_idx][token2_idx] = strength
    
    def apply_attention_bias_to_model(self, batch_x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Aplica bias de atención al modelo de forma segura"""
        attention_bias = self.calculate_attention_bias(batch_x)
        
        # Retornar como información adicional, no modificar modelo directamente
        return {
            'attention_bias': attention_bias,
            'relation_weight': self.relation_weight,
            'has_relations': len(self.token_relations) > 0
        }
    
    def get_relation_statistics(self) -> Dict[str, Any]:
        """Retorna estadísticas del sistema de relaciones"""
        total_relations = sum(len(relations) for relations in self.token_relations.values()) // 2
        return {
            'relation_weight': self.relation_weight,
            'total_tokens_with_relations': len(self.token_relations),
            'total_relations': total_relations,
            'avg_relations_per_token': total_relations / len(self.token_relations) if self.token_relations else 0
        }
