"""
ManejadorPatronLLM - LLM moderno con características avanzadas (REFACTORIZADO)
"""

import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Optional, Tuple
from urano_con.utils.constants import *
import numpy as np
from collections import Counter
import re
import os
import math
import json
import sys
from safetensors.torch import save_file, load_file

# Importar sistemas refactorizados
from urano_con.patterns.spanish_constructor import SpanishLanguageConstructor
from urano_con.patterns.overfitting_detector import OverfittingDetector
from urano_con.patterns.quantization import ModelQuantizer
from urano_con.patterns.pattern_systems import PatternSearchRegularizer, MultiWeightAttentionBias
from urano_con.patterns.fine_tuning import WeightedFineTuning, AdaptiveWeightManager, ContinuousFineTuning
from urano_con.utils.document_processor import DocumentProcessor

# ===========================================
# TOKENIZERS Y COMPONENTES BÁSICOS
# ===========================================

class SimpleTokenizer:
    """Tokenizador simple basado en palabras"""
    
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>', 2: '<START>', 3: '<END>'}
        self.vocab_built = False
        
    def build_vocab(self, texts: List[str]):
        """Construye el vocabulario a partir de los textos"""
        words = []
        for text in texts:
            words.extend(self._tokenize(text))
            
        # Contar frecuencia de palabras
        word_counts = Counter(words)
        
        # Tomar las palabras más frecuentes
        most_common = word_counts.most_common(self.vocab_size - 4)  # -4 por los tokens especiales
        
        for word, _ in most_common:
            if word not in self.word_to_idx:
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word
                
        self.vocab_built = True
        
    def _tokenize(self, text: str) -> List[str]:
        """Tokeniza un texto en palabras"""
        # Limpiar y tokenizar
        text = re.sub(r'[^\w\s]', '', text.lower())
        return text.split()
        
    def encode(self, text: str) -> List[int]:
        """Convierte texto a índices"""
        if not self.vocab_built:
            raise ValueError("Vocabulario no construido. Llama a build_vocab primero.")
            
        tokens = self._tokenize(text)
        return [self.word_to_idx.get(token, self.word_to_idx['<UNK>']) for token in tokens]
        
    def decode(self, indices: List[int]) -> str:
        """Convierte índices a texto"""
        return ' '.join([self.idx_to_word.get(idx, '<UNK>') for idx in indices])


class CharTokenizer:
    """Tokenizador experimental basado en caracteres individuales"""
    
    def __init__(self, vocab_size=256):
        self.vocab_size = vocab_size
        # Inicializar con tokens especiales
        self.char_to_idx = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.idx_to_char = {0: '<PAD>', 1: '<UNK>', 2: '<START>', 3: '<END>'}
        self.vocab_built = False
        
    def build_vocab(self, texts: List[str]):
        """Construye el vocabulario de caracteres a partir de los textos."""
        chars = []
        # Extraer todos los caracteres de todos los textos
        for text in texts:
            chars.extend(list(text.lower()))  # Convertir a minúsculas para consistencia
            
        # Contar frecuencia de caracteres
        char_counts = Counter(chars)
        
        # Tomar los caracteres más frecuentes hasta el límite del vocabulario
        most_common = char_counts.most_common(self.vocab_size - 4)
        
        # Agregar cada carácter al vocabulario con su índice correspondiente
        for char, _ in most_common:
            if char not in self.char_to_idx:
                idx = len(self.char_to_idx)  # Siguiente índice disponible
                self.char_to_idx[char] = idx
                self.idx_to_char[idx] = char
                
        self.vocab_built = True
        
    def _tokenize(self, text: str) -> List[str]:
        """Tokeniza un texto en caracteres individuales."""
        return list(text.lower())  # Convertir a minúsculas y separar en caracteres
        
    def encode(self, text: str) -> List[int]:
        """Convierte texto a índices de caracteres."""
        if not self.vocab_built:
            raise ValueError("Vocabulario no construido. Llama a build_vocab primero.")
            
        # Tokenizar el texto en caracteres
        chars = self._tokenize(text)
        # Convertir cada carácter a su índice, usando <UNK> si no existe
        return [self.char_to_idx.get(char, self.char_to_idx['<UNK>']) for char in chars]
        
    def decode(self, indices: List[int]) -> str:
        """Convierte índices a texto de caracteres."""
        # Convertir cada índice a su carácter correspondiente, usando <UNK> si no existe
        return ''.join([self.idx_to_char.get(idx, '<UNK>') for idx in indices])


class AdvancedCharTokenizer:
    """Tokenizador avanzado para análisis lingüístico complejo del español"""
    
    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        
        # Vocabulario base del español
        self.vocales = ['a', 'e', 'i', 'o', 'u', 'á', 'é', 'í', 'ó', 'ú', 'ü']
        self.vocales_mayusculas = ['A', 'E', 'I', 'O', 'U', 'Á', 'É', 'Í', 'Ó', 'Ú', 'Ü']
        self.consonantes = ['b', 'c', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'm', 'n', 'ñ', 'p', 'q', 'r', 's', 't', 'v', 'w', 'x', 'y', 'z']
        self.consonantes_mayusculas = ['B', 'C', 'D', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'Ñ', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'X', 'Y', 'Z']
        self.especiales = [' ', '.', ',', ';', ':', '!', '?', '-', '_', '(', ')', '[', ']', '{', '}', '"', "'", '¿', '¡']
        
        # Inicializar mapeos
        self.char_to_idx = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.idx_to_char = {0: '<PAD>', 1: '<UNK>', 2: '<START>', 3: '<END>'}
        
        # Agregar vocabulario base
        self._build_base_vocab()
        self.vocab_built = True
        
    def _build_base_vocab(self):
        """Construye el vocabulario base con todos los caracteres del español"""
        # Agregar vocales
        for vocal in self.vocales + self.vocales_mayusculas:
            if vocal not in self.char_to_idx:
                idx = len(self.char_to_idx)
                self.char_to_idx[vocal] = idx
                self.idx_to_char[idx] = vocal
        
        # Agregar consonantes
        for consonante in self.consonantes + self.consonantes_mayusculas:
            if consonante not in self.char_to_idx:
                idx = len(self.char_to_idx)
                self.char_to_idx[consonante] = idx
                self.idx_to_char[idx] = consonante
        
        # Agregar caracteres especiales
        for especial in self.especiales:
            if especial not in self.char_to_idx:
                idx = len(self.char_to_idx)
                self.char_to_idx[especial] = idx
                self.idx_to_char[idx] = especial
    
    def es_vocal(self, char):
        """Determina si un carácter es vocal"""
        return char.lower() in [v.lower() for v in self.vocales]
    
    def es_consonante(self, char):
        """Determina si un carácter es consonante"""
        return char.lower() in [c.lower() for c in self.consonantes]
    
    def analizar_palabra_avanzado(self, palabra):
        """Analiza una palabra de múltiples formas simultáneamente."""
        palabra = palabra.strip()
        if not palabra:
            return {}
        
        analisis = {
            'palabra_original': palabra,
            'longitud': len(palabra),
            'letras_individuales': list(palabra),
            'letras_unicas': list(set(palabra)),
            'grupos_dos_letras': [],
            'grupos_cv': [],  # Consonante-Vocal
            'grupos_cvc': [],  # Consonante-Vocal-Consonante
            'grupos_vc': [],  # Vocal-Consonante
            'grupos_vcv': [],  # Vocal-Consonante-Vocal
            'grupos_vv': [],  # Vocal-Vocal
            'secuencia_completa': []
        }
        
        # Análisis de grupos de dos letras
        for i in range(len(palabra) - 1):
            grupo = palabra[i:i+2]
            analisis['grupos_dos_letras'].append(grupo)
        
        # Análisis de patrones consonante-vocal
        for i in range(len(palabra) - 1):
            if self.es_consonante(palabra[i]) and self.es_vocal(palabra[i+1]):
                grupo = palabra[i:i+2]
                analisis['grupos_cv'].append(grupo)
        
        # Secuencia completa
        analisis['secuencia_completa'] = list(palabra)
        
        return analisis
    
    def encode(self, texto):
        """Codifica texto a índices"""
        if not self.vocab_built:
            raise ValueError("Vocabulario no construido")
        
        chars = list(texto)
        return [self.char_to_idx.get(char, self.char_to_idx['<UNK>']) for char in chars]
    
    def decode(self, indices):
        """Decodifica índices a texto con manejo mejorado de caracteres"""
        try:
            decoded_chars = []
            for idx in indices:
                char = self.idx_to_char.get(idx, '<UNK>')
                # Filtrar caracteres problemáticos
                if char not in ['<PAD>', '<UNK>', '<START>', '<END>']:
                    decoded_chars.append(char)
            return ''.join(decoded_chars)
        except Exception as e:
            # En caso de error, retornar una versión segura
            return ''.join([self.idx_to_char.get(idx, '?') for idx in indices if idx < len(self.idx_to_char)])


# ===========================================
# COMPONENTES DE MODELO
# ===========================================

class RMSNorm(nn.Module):
    """RMS Normalization - más eficiente que LayerNorm"""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        
    def forward(self, x):
        # Calcular RMS
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """Activación SwiGLU - más moderna que ReLU"""
    
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(intermediate_size, hidden_size, bias=False)
        
    def forward(self, x):
        return self.w3(torch.nn.functional.silu(self.w1(x)) * self.w2(x))


class MultiHeadAttention(nn.Module):
    """Atención multicabeza con técnicas modernas"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None, kv_cache=None):
        batch_size, seq_len, d_model = x.size()
        
        # Proyecciones lineales
        Q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Atención tradicional
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        
        # Concatenar cabezas
        output = output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        # Proyección final
        output = self.w_o(output)
        
        return output, None


class FeedForward(nn.Module):
    """Feed-forward con SwiGLU"""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.swiglu = SwiGLU(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.dropout(self.swiglu(x))


class TransformerBlock(nn.Module):
    """Bloque transformer moderno con RMSNorm"""
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None, kv_cache=None):
        # Atención con residual connection
        attn_output, new_kv_cache = self.attention(x, mask, kv_cache)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        
        # Feed-forward con residual connection
        ff_output = self.feed_forward(x)
        x = x + ff_output
        x = self.norm2(x)
        
        return x, new_kv_cache


def get_special_tokens(tokenizer, token_name):
    """Función auxiliar para obtener tokens especiales de manera compatible"""
    if hasattr(tokenizer, 'word_to_idx'):
        return tokenizer.word_to_idx.get(token_name, 0)
    elif hasattr(tokenizer, 'char_to_idx'):
        return tokenizer.char_to_idx.get(token_name, 0)
    else:
        # Valores por defecto
        defaults = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        return defaults.get(token_name, 0)


class SimpleLLM(nn.Module):
    """LLM moderno con características avanzadas y técnicas de vanguardia"""
    
    def __init__(self, vocab_size: int, d_model: int = 128, num_heads: int = 4, 
                 num_layers: int = 2, d_ff: int = 512, dropout: float = 0.1):
        super(SimpleLLM, self).__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Bloques transformer
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Capa de salida
        self.output_layer = nn.Linear(d_model, vocab_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def create_causal_mask(self, seq_len: int) -> torch.Tensor:
        """Crea máscara causal optimizada"""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        return mask == 0
        
    def forward(self, x, mask=None, kv_cache=None):
        """Forward pass del modelo SimpleLLM."""
        batch_size, seq_len = x.size()
        
        # Embeddings
        embedded = self.embedding(x) * math.sqrt(self.d_model)
        embedded = self.dropout(embedded)
        
        # Crear máscara causal
        if mask is None:
            mask = self.create_causal_mask(seq_len).to(x.device)
        
        # Pasar por bloques transformer
        output = embedded
        new_kv_cache = []
        
        for i, transformer_block in enumerate(self.transformer_blocks):
            block_kv_cache = kv_cache[i] if kv_cache is not None else None
            output, block_new_kv_cache = transformer_block(output, mask, block_kv_cache)
            new_kv_cache.append(block_new_kv_cache)
        
        # Capa de salida
        logits = self.output_layer(output)
        
        return logits, new_kv_cache if kv_cache is not None else None
        
    def generate(self, tokenizer, prompt: str, max_length: int = 50, 
                temperature: float = 1.0, use_kv_cache: bool = True) -> str:
        """Generación básica de texto"""
        self.eval()
        with torch.no_grad():
            # Tokenizar el prompt
            prompt_tokens = tokenizer.encode(prompt)
            if len(prompt_tokens) == 0:
                start_token = get_special_tokens(tokenizer, '<START>')
                prompt_tokens = [start_token]
                
            device = next(self.parameters()).device
            x = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
            generated = prompt_tokens.copy()
            
            # Tokens a evitar
            avoid_tokens = {
                get_special_tokens(tokenizer, '<PAD>'),
                get_special_tokens(tokenizer, '<UNK>')
            }
            
            for _ in range(max_length):
                output, _ = self(x)
                last_output = output[0, -1, :]
                
                # Evitar tokens especiales
                for token_id in avoid_tokens:
                    last_output[token_id] = -float('inf')
                
                # Aplicar temperatura
                if temperature != 1.0:
                    last_output = last_output / temperature
                    
                # Muestrear
                probs = torch.softmax(last_output, dim=-1)
                next_token = torch.multinomial(probs, 1).item()
                
                generated.append(next_token)
                
                # Actualizar entrada para siguiente iteración
                x = torch.tensor([generated], dtype=torch.long, device=device)
                
                if next_token == get_special_tokens(tokenizer, '<END>'):
                    break
                    
            return tokenizer.decode(generated)


class TextDataset(Dataset):
    """Dataset optimizado con padding inteligente - compatible con ambos tokenizadores"""
    
    def __init__(self, texts: List[str], tokenizer, seq_length: int = 20):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.data = []
        
        # Detectar tipo de tokenizador y obtener el índice de padding
        if hasattr(tokenizer, 'word_to_idx'):
            pad_idx = tokenizer.word_to_idx['<PAD>']  # Para SimpleTokenizer
        elif hasattr(tokenizer, 'char_to_idx'):
            pad_idx = tokenizer.char_to_idx['<PAD>']  # Para CharTokenizer
        else:
            raise ValueError("Tokenizador no compatible")
        
        # Procesar cada elemento del array
        for text in texts:
            # Convertir texto a tokens
            tokens = tokenizer.encode(text)
            if not tokens:
                continue
                
            # Filtrado de secuencias - permitir secuencias de al menos 1 token
            if len(tokens) < 1:
                continue
                
            # Crear secuencias de entrenamiento
            if len(tokens) <= seq_length:
                # Para textos cortos, crear una secuencia con padding mínimo
                seq_total_len = seq_length + 1  # +1 para crear pares (x, y)
                seq = tokens + [pad_idx] * max(0, seq_total_len - len(tokens))
                self.data.append(seq[:seq_total_len])
            else:
                # Para textos largos, crear ventanas deslizantes
                for i in range(0, len(tokens) - seq_length):
                    self.data.append(tokens[i:i + seq_length + 1])
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        sequence = self.data[idx]
        # Crear pares de entrenamiento: cada token predice el siguiente
        x = torch.tensor(sequence[:-1], dtype=torch.long)  # Entrada: todos menos el último
        y = torch.tensor(sequence[1:], dtype=torch.long)   # Objetivo: todos menos el primero
        return x, y


# ===========================================
# MANEJADOR PRINCIPAL
# ===========================================

class ManejadorPatronLLM:
    """Manejador para el LLM moderno - REFACTORIZADO"""
    
    def __init__(self, main_handler):
        self._main_handler = main_handler
        self._estado = ESTADO_INACTIVO
        self.logger = logging.getLogger('ManejadorPatronLLM')
        
        # Componentes del LLM
        self.tokenizer = SimpleTokenizer(vocab_size=500)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.logger.info(f"Dispositivo: {self.device}")
        
    def iniciar(self) -> bool:
        try:
            self._estado = ESTADO_ACTIVO
            self.logger.info("LLM inicializado correctamente")
            return True
        except Exception as e:
            self._estado = ESTADO_ERROR
            self.logger.error(f"Error al inicializar LLM: {str(e)}")
            return False
    
    def obtener_estado(self) -> str:
        return self._estado
    
    def generar(self, prompt: str, max_length: int = 50, temperature: float = 0.8,
                use_kv_cache: bool = True) -> str:
        """Generación de texto"""
        try:
            if self.model is None:
                raise ValueError("Modelo no entrenado. Entrena primero el modelo.")
                
            texto_generado = self.model.generate(
                self.tokenizer, 
                prompt, 
                max_length=max_length,
                temperature=temperature,
                use_kv_cache=use_kv_cache
            )
            
            return texto_generado
            
        except Exception as e:
            self.logger.error(f"Error en generación: {str(e)}")
            raise
    
    def guardar_modelo(self, ruta: str) -> bool:
        """Guarda el modelo con safetensors"""
        try:
            if self.model is None:
                raise ValueError("No hay modelo para guardar")
                
            dirpath = os.path.dirname(ruta)
            if dirpath:
                os.makedirs(dirpath, exist_ok=True)
            
            # Tokenizer - guardar como JSON
            if hasattr(self.tokenizer, 'word_to_idx'):
                tokenizer_dict = {
                    'type': 'word',
                    'word_to_idx': self.tokenizer.word_to_idx,
                    'idx_to_word': self.tokenizer.idx_to_word,
                    'vocab_size': self.tokenizer.vocab_size,
                    'vocab_built': self.tokenizer.vocab_built
                }
                vocab_size = len(self.tokenizer.word_to_idx)
            elif hasattr(self.tokenizer, 'char_to_idx'):
                tokenizer_dict = {
                    'type': 'char',
                    'char_to_idx': self.tokenizer.char_to_idx,
                    'idx_to_char': self.tokenizer.idx_to_char,
                    'vocab_size': self.tokenizer.vocab_size,
                    'vocab_built': self.tokenizer.vocab_built
                }
                vocab_size = len(self.tokenizer.char_to_idx)
            else:
                raise ValueError("Tokenizador no compatible")

            # Modelo
            model_state_dict = self.model.state_dict()
            model_config = {
                'd_model': self.model.d_model,
                'num_heads': self.model.transformer_blocks[0].attention.num_heads,
                'num_layers': len(self.model.transformer_blocks),
                'd_ff': self.model.transformer_blocks[0].feed_forward.swiglu.w1.out_features,
                'vocab_size': vocab_size
            }

            # Guardar
            with open(ruta + '.tokenizer.json', 'w') as f:
                json.dump(tokenizer_dict, f)
            save_file(model_state_dict, ruta + '.model')
            with open(ruta + '.config.json', 'w') as f:
                json.dump(model_config, f)
            
            self.logger.info(f"Modelo guardado en {ruta}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error al guardar modelo: {str(e)}")
            return False
    
    def cargar_modelo(self, ruta: str) -> bool:
        """Carga el modelo con safetensors"""
        try:
            # Tokenizer
            with open(ruta + '.tokenizer.json', 'r') as f:
                tokenizer_data = json.load(f)
            
            if tokenizer_data.get('type') == 'char':
                self.tokenizer = CharTokenizer(vocab_size=tokenizer_data['vocab_size'])
                self.tokenizer.char_to_idx = tokenizer_data['char_to_idx']
                # Convertir índices de string a int
                self.tokenizer.idx_to_char = {int(k): v for k, v in tokenizer_data['idx_to_char'].items()}
                self.tokenizer.vocab_built = tokenizer_data['vocab_built']
            else:
                # Por defecto, usar SimpleTokenizer
                self.tokenizer = SimpleTokenizer(vocab_size=tokenizer_data['vocab_size'])
                self.tokenizer.word_to_idx = tokenizer_data['word_to_idx']
                # Convertir índices de string a int
                self.tokenizer.idx_to_word = {int(k): v for k, v in tokenizer_data['idx_to_word'].items()}
                self.tokenizer.vocab_built = tokenizer_data['vocab_built']

            # Modelo
            model_state_dict = load_file(ruta + '.model')
            with open(ruta + '.config.json', 'r') as f:
                config = json.load(f)
            
            self.model = SimpleLLM(
                vocab_size=config['vocab_size'],
                d_model=config['d_model'],
                num_heads=config['num_heads'],
                num_layers=config['num_layers'],
                d_ff=config['d_ff']
            ).to(self.device)
            
            self.model.load_state_dict(model_state_dict)
            
            self.logger.info(f"Modelo cargado desde {ruta}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error al cargar modelo: {str(e)}")
            return False

    def entrenamiento_avanzado_experimental_con_fine_tuning(self, archivo_txt: str, epochs: int = 15, batch_size: int = 8, 
                                                          gradient_clip: float = 1.0, warmup_steps: int = 100,
                                                          use_flash_attention: bool = True, use_gqa: bool = False,
                                                          num_kv_heads: int = None, window_size: int = None,
                                                          modelo_preentrenado: str = None, 
                                                          enable_weighted_fine_tuning: bool = True,
                                                          target_loss: float = 0.1,
                                                          max_fine_tune_iterations: int = 10,
                                                          enable_quantization: bool = True,
                                                          quantization_type: str = "dynamic",
                                                          pattern_weight: float = 0.05,
                                                          max_pattern_results: int = 5,
                                                          relation_weight: float = 0.02) -> Dict[str, Any]:
        
        def print_flush(message):
            """Función para imprimir y vaciar el buffer inmediatamente - Compatible con Windows"""
            try:
                print(message, flush=True)
                sys.stdout.flush()
            except UnicodeEncodeError:
                # Mejorar el manejo de caracteres especiales
                safe_message = message.encode('utf-8', 'replace').decode('utf-8')
                safe_message = safe_message.replace('▒', '[CHAR]').replace('□', '[BOX]')
                print(safe_message, flush=True)
                sys.stdout.flush()
            except Exception as e:
                print(f"[LOG] {len(message)} chars - encoding error", flush=True)
                sys.stdout.flush()
                
        """
        Entrenamiento avanzado experimental con fine-tuning basado en pesos adaptativos y quantización.
        """
        try:
            print_flush(f"[AVANZADO-FT] Iniciando entrenamiento avanzado experimental con fine-tuning basado en pesos")
            print_flush(f"[AVANZADO-FT] Archivo: {archivo_txt}")
            print_flush(f"[AVANZADO-FT] Fine-tuning basado en pesos: {enable_weighted_fine_tuning}")
            print_flush(f"[AVANZADO-FT] Quantización: {enable_quantization} (tipo: {quantization_type})")
            print_flush(f"[AVANZADO-FT] Pattern Search: peso={pattern_weight}, max_resultados={max_pattern_results}")
            print_flush(f"[AVANZADO-FT] Multi-Weight: peso={relation_weight}")
            
            # Cargar modelo preentrenado si se especifica
            if modelo_preentrenado and os.path.exists(modelo_preentrenado):
                print_flush(f"[AVANZADO-FT] Cargando modelo preentrenado: {modelo_preentrenado}")
                self.cargar_modelo(modelo_preentrenado)
            
            # Inicializar tokenizador avanzado y constructor del español
            self.tokenizer = AdvancedCharTokenizer(vocab_size=512)
            self.spanish_constructor = SpanishLanguageConstructor()
            print_flush(f"[AVANZADO-FT] Tokenizador avanzado inicializado")
            print_flush(f"[AVANZADO-FT] Constructor del Lenguaje Español inicializado")
            
            # Leer y analizar archivo de texto
            print_flush(f"[AVANZADO-FT] Leyendo y analizando archivo de texto...")
            
            if not os.path.exists(archivo_txt):
                raise FileNotFoundError(f"Archivo no encontrado: {archivo_txt}")
            
            with open(archivo_txt, 'r', encoding='utf-8') as f:
                contenido = f.read()
            
            # Separar en palabras
            palabras = re.findall(r'\b\w+\b', contenido)
            palabras = [palabra for palabra in palabras if len(palabra) > 0]
            
            print_flush(f"[AVANZADO-FT] Encontradas {len(palabras)} palabras para analizar")
            
            # Análisis lingüístico completo con Constructor del Español
            print_flush(f"[AVANZADO-FT] Realizando análisis lingüístico completo con Constructor del Español...")
            
            # MEJORA: Procesar MÁS palabras para archivos grandes
            max_words_to_process = min(5000, len(palabras))  # Incrementado de 1000 a 5000
            palabras_procesadas = palabras[:max_words_to_process]
            
            print_flush(f"[AVANZADO-FT] Procesando {len(palabras_procesadas)} de {len(palabras)} palabras totales")
            
            # Usar el nuevo sistema mejorado de generación de secuencias
            datos_entrenamiento = self.spanish_constructor.generate_advanced_training_sequences(
                palabras_procesadas, 
                max_words=max_words_to_process
            )
            
            # Análisis completo con los 4 sistemas (para estadísticas)
            comprehensive_analysis = self.spanish_constructor.comprehensive_analysis(palabras_procesadas)
            
            print_flush(f"[CONSTRUCTOR-ESP] Análisis completo realizado:")
            print_flush(f"  - Score de integración: {comprehensive_analysis['integration_score']}")
            print_flush(f"  - Palabras únicas: {comprehensive_analysis['vocabulary_frequency']['unique_words']}")
            print_flush(f"  - Densidad semántica: {comprehensive_analysis['semantic_context']['semantic_density']:.3f}")
            
            # Contar diferentes tipos de secuencias generadas
            sequence_types = {}
            for seq_type, _ in datos_entrenamiento:
                sequence_types[seq_type] = sequence_types.get(seq_type, 0) + 1
            
            spaced_sequences = sum(count for seq_type, count in sequence_types.items() 
                                 if any(keyword in seq_type for keyword in ['space', 'phrase', 'svo', 'question', 'semantic']))
            
            print_flush(f"[CONSTRUCTOR-ESP] Análisis lingüístico completado:")
            print_flush(f"  - Secuencias de entrenamiento: {len(datos_entrenamiento)}")
            print_flush(f"  - Secuencias con espacios: {spaced_sequences} ({spaced_sequences/len(datos_entrenamiento)*100:.1f}%)")
            
            # Mostrar tipos de secuencias más comunes
            sorted_types = sorted(sequence_types.items(), key=lambda x: x[1], reverse=True)[:10]
            print_flush(f"[CONSTRUCTOR-ESP] Tipos de secuencias más frecuentes:")
            for seq_type, count in sorted_types:
                print_flush(f"    {seq_type}: {count} secuencias")
            
            # Crear modelo con dimensiones OPTIMIZADAS PARA EFECTIVIDAD
            if not hasattr(self, 'model') or self.model is None:
                # PARÁMETROS OPTIMIZADOS: Modelo más pequeño pero más eficaz
                d_model = 128          # Reducido de 256 -> 128 (menos overfitting)
                num_heads = 4          # Reducido de 8 -> 4 (más eficiente)
                d_ff = 512            # Reducido de 1024 -> 512 (previene memorización)
                num_layers = 3        # Reducido de 4 -> 3 (arquitectura más simple)
                
                self.model = SimpleLLM(
                    vocab_size=len(self.tokenizer.char_to_idx),
                    d_model=d_model,
                    num_heads=num_heads,
                    num_layers=num_layers,
                    d_ff=d_ff,
                    dropout=0.4  # Incrementado a 0.4 para modelo más pequeño
                ).to(self.device)
                
                print_flush(f"[OPTIMIZADO] Modelo eficaz creado:")
                print_flush(f"  - d_model: {d_model} (era 256)")
                print_flush(f"  - heads: {num_heads} (era 8)")  
                print_flush(f"  - layers: {num_layers} (era 4)")
                print_flush(f"  - d_ff: {d_ff} (era 1024)")
                print_flush(f"  - dropout: 0.4 (era 0.3)")
                print_flush(f"  - Parámetros totales: ~{(d_model * d_model * num_layers * 3 + d_model * d_ff * num_layers) / 1000:.1f}K")
            
            # Inicializar sistemas de fine-tuning avanzados
            if enable_weighted_fine_tuning:
                print_flush(f"[AVANZADO-FT] Inicializando sistemas de fine-tuning basado en pesos...")
                
                self.weighted_fine_tuning = WeightedFineTuning(self.model, base_lr=1e-4)
                self.continuous_fine_tuning = ContinuousFineTuning(self.model, self.tokenizer, self.device)
                
                print_flush(f"[AVANZADO-FT] Inicializando Pattern Search y Multi-Weight systems...")
                
                self.pattern_search = PatternSearchRegularizer(
                    self.model, 
                    self.tokenizer, 
                    self.device,
                    pattern_weight=pattern_weight,
                    max_results=max_pattern_results
                )
                
                self.multi_weight_system = MultiWeightAttentionBias(
                    self.model,
                    self.tokenizer, 
                    self.device,
                    relation_weight=relation_weight
                )
                
                self.multi_weight_system.build_spanish_language_relations()
                
                print_flush(f"[AVANZADO-FT] Sistemas avanzados inicializados:")
                print_flush(f"  - Pattern Search: {self.pattern_search.max_results} max resultados")
                print_flush(f"  - Multi-Weight: {len(self.multi_weight_system.token_relations)} tokens con relaciones")
            
            # Preparar dataset OPTIMIZADO
            print_flush(f"[OPTIMIZADO] Preparando dataset optimizado...")
            
            # SECUENCIA MÁS CORTA: Mejor para aprendizaje gradual
            seq_length = 16  # Reducido de 32 -> 16 (más fácil de aprender)
            dataset_avanzado = []
            print_flush(f"[OPTIMIZADO] Longitud de secuencia: {seq_length} (era 32)")
            
            for tipo, secuencia in datos_entrenamiento:
                if len(secuencia) < 2:
                    continue
                
                tokens = self.tokenizer.encode(''.join(secuencia))
                
                if len(tokens) <= seq_length:
                    pad_idx = self.tokenizer.char_to_idx['<PAD>']
                    seq_total_len = seq_length + 1
                    seq = tokens + [pad_idx] * max(0, seq_total_len - len(tokens))
                    dataset_avanzado.append(seq[:seq_total_len])
                else:
                    for i in range(0, len(tokens) - seq_length):
                        dataset_avanzado.append(tokens[i:i + seq_length + 1])
            
            print_flush(f"[AVANZADO-FT] Dataset creado: {len(dataset_avanzado)} secuencias")
            
            # Configurar entrenamiento avanzado
            criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.char_to_idx['<PAD>'])
            
            # ANTI-OVERFITTING: Regularización MUY AGRESIVA
            if enable_weighted_fine_tuning:
                optimizer = self.weighted_fine_tuning.get_optimizer_with_adaptive_lr()
                print_flush(f"[AVANZADO-FT] Optimizador con learning rates adaptativos inicializado")
            else:
                # PARÁMETROS OPTIMIZADOS PARA EFECTIVIDAD
                optimizer = optim.AdamW(
                    self.model.parameters(), 
                    lr=0.0005,      # LR más alto para modelo pequeño (era 0.0001)
                    weight_decay=0.01,  # Weight decay moderado (era 0.1)
                    eps=1e-8,
                    betas=(0.9, 0.95)   # Beta2 más bajo para mayor estabilidad
                )
                print_flush(f"[OPTIMIZADO] Optimizador para modelo eficaz: LR=0.0005, WD=0.01, Beta2=0.95")
            
            # ANTI-OVERFITTING: Sistema balanceado (no demasiado agresivo)
            self.overfitting_detector = OverfittingDetector(
                patience=3,        # Incrementado de 2 a 3 (más permisivo)
                min_delta=0.01,    # Reducido de 0.05 a 0.01 (más sensible a mejoras)
                vocab_diversity_threshold=0.3  # Reducido de 0.4 a 0.3 (más realista)
            )
            print_flush(f"[BALANCEADO] Detector configurado: patience=3, min_delta=0.01, vocab_threshold=0.3")
            
            # LEARNING RATE SCHEDULER para mayor efectividad
            from torch.optim.lr_scheduler import CosineAnnealingLR
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
            print_flush(f"[OPTIMIZADO] Learning Rate Scheduler configurado: Cosine Annealing")
            
            print_flush(f"[OPTIMIZADO] Iniciando entrenamiento optimizado: {epochs} épocas, batch_size={batch_size}")
            
            # Bucle de entrenamiento avanzado con fine-tuning
            total_training_loss = 0
            mejores_patrones = []
            fine_tuning_results = []
            total_batches = len(dataset_avanzado) // batch_size
            
            for epoch in range(epochs):
                epoch_loss = 0
                self.model.train()
                batch_idx = 0
                
                # ANTI-OVERFITTING: Resetear flag de correcciones por época
                if hasattr(self, 'overfitting_detector'):
                    self.overfitting_detector.reset_corrections_flag()
                
                # Crear batches manualmente para mayor control
                for i in range(0, len(dataset_avanzado), batch_size):
                    batch_data = dataset_avanzado[i:i + batch_size]
                    
                    if len(batch_data) < 2:
                        continue
                    
                    # Crear tensores de entrada y salida
                    batch_x = []
                    batch_y = []
                    
                    for seq in batch_data:
                        x = torch.tensor(seq[:-1], dtype=torch.long)
                        y = torch.tensor(seq[1:], dtype=torch.long)
                        batch_x.append(x)
                        batch_y.append(y)
                    
                    # Padding para batch
                    max_len = max(len(x) for x in batch_x)
                    pad_idx = self.tokenizer.char_to_idx['<PAD>']
                    
                    batch_x_padded = []
                    batch_y_padded = []
                    
                    for x, y in zip(batch_x, batch_y):
                        x_padded = torch.cat([x, torch.full((max_len - len(x),), pad_idx, dtype=torch.long)])
                        y_padded = torch.cat([y, torch.full((max_len - len(y),), pad_idx, dtype=torch.long)])
                        batch_x_padded.append(x_padded)
                        batch_y_padded.append(y_padded)
                    
                    batch_x = torch.stack(batch_x_padded).to(self.device)
                    batch_y = torch.stack(batch_y_padded).to(self.device)
                    
                    # Forward pass
                    optimizer.zero_grad()
                    output, _ = self.model(batch_x)
                    
                    # Reshape para loss
                    output = output.view(-1, output.size(-1))
                    target = batch_y.view(-1)
                    
                    loss = criterion(output, target)
                    
                    # Aplicar pattern search regularization
                    pattern_loss = torch.tensor(0.0, device=self.device)
                    if enable_weighted_fine_tuning and hasattr(self, 'pattern_search'):
                        try:
                            pattern_loss = self.pattern_search.calculate_pattern_regularization_loss(batch_x, loss)
                        except Exception as e:
                            pattern_loss = torch.tensor(0.0, device=self.device)
                    
                    # Combinar pérdidas de forma segura
                    total_loss = loss + pattern_loss
                    
                    # ANTI-OVERFITTING: Detectar menos frecuentemente al inicio
                    overfitting_metrics = None
                    detection_frequency = 10 if epoch < 3 else 5  # Menos frecuente las primeras épocas
                    if hasattr(self, 'overfitting_detector') and batch_idx % detection_frequency == 0:
                        try:
                            batch_patterns = self.pattern_search.extract_patterns_from_batch(batch_x) if hasattr(self, 'pattern_search') else []
                            overfitting_metrics = self.overfitting_detector.update_metrics(total_loss.item(), batch_patterns)
                            
                            if overfitting_metrics['overfitting_signals']:
                                self.overfitting_detector.update_signals_history(overfitting_metrics['overfitting_signals'])
                            
                            # EARLY STOPPING REAL - APLICAR CORRECCIONES
                            if overfitting_metrics['overfitting_signals']:
                                corrections = self.overfitting_detector.apply_automatic_corrections(optimizer, self.model)
                                if corrections['corrections_applied']:
                                    if corrections.get('emergency_mode', False):
                                        print_flush(f"[EMERGENCY] Modo emergencia activado: {corrections['corrections_applied']}")
                                    else:
                                        print_flush(f"[ANTI-OVERFITTING] Correcciones aplicadas: {corrections['corrections_applied']}")
                                
                                # PARAR REALMENTE si es necesario
                                if overfitting_metrics['should_stop'] or overfitting_metrics.get('emergency_activated', False):
                                    print_flush(f"[ANTI-OVERFITTING] ⛔ EARLY STOPPING REAL ACTIVADO ⛔")
                                    print_flush(f"[ANTI-OVERFITTING] Señales: {overfitting_metrics['overfitting_signals']}")
                                    print_flush(f"[ANTI-OVERFITTING] Zero loss counter: {overfitting_metrics.get('zero_loss_counter', 0)}")
                                    print_flush(f"[ANTI-OVERFITTING] Low diversity counter: {overfitting_metrics.get('consecutive_low_diversity', 0)}")
                                    # SALIR DEL BUCLE DE BATCHES Y ÉPOCAS  
                                    return self._finalize_training_early(datos_entrenamiento, spaced_sequences, total_training_loss, epoch, enable_quantization, quantization_type, enable_weighted_fine_tuning, ruta_modelo="modelos/avanzado_experimental_fine_tuning", print_flush=print_flush)
                        except Exception as e:
                            print_flush(f"[WARNING] Error en overfitting detection: {e}")
                            pass
                    
                    total_loss.backward()
                    
                    # Gradient clipping MÁS AGRESIVO
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)  # Reducido de 1.0 a 0.5
                    
                    optimizer.step()
                    
                    epoch_loss += total_loss.item()
                    
                    # Mostrar progreso cada 5 batches
                    batch_idx += 1
                    if batch_idx % 5 == 0:
                        progress_msg = f"[AVANZADO-FT] Epoca {epoch+1}/{epochs}, Batch {batch_idx}/{total_batches}, Total Loss: {total_loss.item():.4f}, Base Loss: {loss.item():.4f}"
                        
                        # ANTI-OVERFITTING: Mostrar métricas de overfitting
                        if overfitting_metrics:
                            progress_msg += f", Vocab Div: {overfitting_metrics['vocab_diversity']:.3f}, Pattern Div: {overfitting_metrics['pattern_diversity']:.3f}"
                            if overfitting_metrics['overfitting_signals']:
                                progress_msg += f", Señales: {overfitting_metrics['overfitting_signals']}"
                        
                        print_flush(progress_msg)
                
                # Resumen de época
                avg_epoch_loss = epoch_loss / max(1, len(dataset_avanzado) // batch_size)
                total_training_loss += avg_epoch_loss
                
                epoch_summary = f"[AVANZADO-FT] Epoca {epoch+1}/{epochs} - Loss: {avg_epoch_loss:.4f}"
                
                if hasattr(self, 'overfitting_detector'):
                    detector_status = ""
                    if self.overfitting_detector.is_overfitting:
                        detector_status += ", [!] OVERFITTING DETECTADO"
                    if self.overfitting_detector.patience_counter > 0:
                        detector_status += f", Patience: {self.overfitting_detector.patience_counter}/{self.overfitting_detector.patience}"
                    epoch_summary += detector_status
                
                print_flush(epoch_summary)
                
                # ACTUALIZAR LEARNING RATE SCHEDULER
                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]
                print_flush(f"[SCHEDULER] Learning rate actualizado: {current_lr:.6f}")
                
                # Pruebas de generación avanzadas cada 5 épocas
                if (epoch + 1) % 5 == 0:
                    print_flush(f"\n[AVANZADO-FT] Pruebas de generación (época {epoch+1}):")
                    
                    patrones_prueba = [
                        ('a', 'vocal_individual'),
                        ('ba', 'patron_cv'),
                        ('aba', 'patron_vcv'),
                        ('hola', 'palabra_completa'),
                        ('el', 'articulo')
                    ]
                    
                    for patron, descripcion in patrones_prueba:
                        try:
                            resultado = self.generar(patron, max_length=25, temperature=0.7, use_kv_cache=True)
                            print_flush(f"  '{patron}' ({descripcion}) -> {resultado}")
                            
                            if len(resultado) > len(patron) + 5:
                                mejores_patrones.append((patron, resultado, epoch + 1))
                                
                        except Exception as e:
                            print_flush(f"  Error con '{patron}': {e}")
            
            # Aplicar quantización
            quantization_stats = None
            quantized_model_path = None
            
            if enable_quantization:
                print_flush(f"\n[AVANZADO-FT] Aplicando quantización para modelo pequeño y eficiente...")
                
                model_quantizer = ModelQuantizer(self.model)
                
                # Preparar datos de calibración para quantización
                calibration_data = []
                if len(dataset_avanzado) > 0:
                    for i in range(0, min(50, len(dataset_avanzado)), batch_size):
                        batch_data = dataset_avanzado[i:i + batch_size]
                        if len(batch_data) >= 2:
                            batch_x = []
                            for seq in batch_data:
                                x = torch.tensor(seq[:-1], dtype=torch.long)
                                batch_x.append(x)
                            
                            max_len = max(len(x) for x in batch_x)
                            pad_idx = self.tokenizer.char_to_idx['<PAD>']
                            batch_x_padded = []
                            for x in batch_x:
                                x_padded = torch.cat([x, torch.full((max_len - len(x),), pad_idx, dtype=torch.long)])
                                batch_x_padded.append(x_padded)
                            
                            batch_tensor = torch.stack(batch_x_padded).to(self.device)
                            calibration_data.append(batch_tensor)
                
                # Aplicar quantización según el tipo
                if quantization_type.lower() == "post_training":
                    quantized_model = model_quantizer.apply_post_training_quantization(calibration_data)
                else:  # default: dynamic
                    quantized_model = model_quantizer.apply_dynamic_quantization()
                
                # Obtener estadísticas de quantización
                quantization_stats = model_quantizer.compare_models()
                
                if quantization_stats:
                    print_flush(f"[QUANTIZATION] Estadísticas de compresión:")
                    print_flush(f"  - Tamaño original: {quantization_stats['original_size_mb']:.2f} MB")
                    print_flush(f"  - Tamaño quantizado: {quantization_stats['quantized_size_mb']:.2f} MB")
                    print_flush(f"  - Reducción: {quantization_stats['size_reduction_percent']:.1f}%")
                
                # Actualizar modelo principal con el quantizado
                self.model = quantized_model
            
            # Guardar modelo avanzado
            ruta_modelo = "modelos/avanzado_experimental_fine_tuning"
            if enable_quantization:
                quantized_model_path = ruta_modelo + "_quantized"
                try:
                    torch.save(self.model.state_dict(), quantized_model_path + '.pth')
                    print_flush(f"[QUANTIZATION] Modelo quantizado guardado en: {quantized_model_path}.pth")
                except Exception as e:
                    print_flush(f"[QUANTIZATION] Advertencia - Error guardando modelo quantizado: {e}")
            
            self.guardar_modelo(ruta_modelo)
            
            print_flush(f"\n[AVANZADO-FT] Entrenamiento avanzado con fine-tuning completado!")
            print_flush(f"[AVANZADO-FT] Modelo guardado en: {ruta_modelo}")
            if enable_quantization and quantized_model_path:
                print_flush(f"[AVANZADO-FT] Modelo quantizado guardado en: {quantized_model_path}")
            print_flush(f"[AVANZADO-FT] Loss promedio total: {total_training_loss/epochs:.4f}")
            
            # Obtener pesos óptimos
            if enable_weighted_fine_tuning:
                print_flush(f"[AVANZADO-FT] Obteniendo pesos óptimos...")
                try:
                    optimal_weights = self.continuous_fine_tuning.get_optimal_weights()
                    
                    # FIX: Solo aplicar si el modelo NO está quantizado
                    if not enable_quantization:
                        self.model.load_state_dict(optimal_weights)
                        print_flush(f"[AVANZADO-FT] Pesos óptimos aplicados al modelo")
                    else:
                        print_flush(f"[AVANZADO-FT] Pesos óptimos calculados pero no aplicados (modelo quantizado)")
                except Exception as e:
                    print_flush(f"[AVANZADO-FT] Advertencia: No se pudieron aplicar pesos óptimos: {e}")
            
            # Pruebas finales extensas
            print_flush(f"\n[AVANZADO-FT] Pruebas finales extensas:")
            
            palabras_complejas = [
                'hola', 'mundo', 'casa', 'el gato', 'la mesa'
            ]
            
            for palabra in palabras_complejas:
                try:
                    resultado = self.generar(palabra, max_length=30, temperature=0.6, use_kv_cache=True)
                    print_flush(f"  '{palabra}' -> {resultado}")
                except Exception as e:
                    print_flush(f"  Error con '{palabra}': {e}")
            
            # Retornar resultados avanzados
            return {
                "tipo": "avanzado_experimental_fine_tuning_español",
                "epocas": epochs,
                "vocab_size": len(self.tokenizer.char_to_idx),
                "loss_promedio": total_training_loss/epochs,
                "modelo_guardado": ruta_modelo,
                "modelo_quantizado": quantized_model_path if enable_quantization else None,
                "secuencias_entrenamiento": len(datos_entrenamiento),
                "spaced_sequences": spaced_sequences,
                "mejores_patrones": mejores_patrones[-10:],
                "fine_tuning_habilitado": enable_weighted_fine_tuning,
                "quantization_stats": quantization_stats,
                "pattern_search_stats": self.pattern_search.get_pattern_statistics() if enable_weighted_fine_tuning and hasattr(self, 'pattern_search') else None,
                "multi_weight_stats": self.multi_weight_system.get_relation_statistics() if enable_weighted_fine_tuning and hasattr(self, 'multi_weight_system') else None,
                "caracteristicas_avanzadas": {
                    "vocabulario_español": True,
                    "analisis_multiple": True,
                    "weighted_fine_tuning": enable_weighted_fine_tuning,
                    "quantization": enable_quantization,
                    "quantization_type": quantization_type if enable_quantization else None,
                    "pattern_search": enable_weighted_fine_tuning,
                    "multi_weight_attention": enable_weighted_fine_tuning,
                    "word_structures": True,
                    "anti_overfitting": True
                }
                        }
        
        except Exception as e:
            self.logger.error(f"Error en entrenamiento avanzado experimental con fine-tuning: {str(e)}")
            raise

    def entrenamiento_progresivo_ciclos(self, directorio_datos: str = "datos_entrenamiento", 
                                      epochs_por_ciclo: int = 10, batch_size: int = 8,
                                      enable_quantization: bool = True, quantization_type: str = "dynamic",
                                      enable_weighted_fine_tuning: bool = True,
                                      modelo_base: str = None) -> Dict[str, Any]:
        """
        Entrenamiento progresivo por ciclos usando múltiples archivos y formatos
        """
        
        def print_flush(message):
            """Función para imprimir con flush inmediato"""
            try:
                print(message, flush=True)
                sys.stdout.flush()
            except UnicodeEncodeError:
                safe_message = message.encode('utf-8', 'replace').decode('utf-8')
                safe_message = safe_message.replace('▒', '[CHAR]').replace('□', '[BOX]')
                print(safe_message, flush=True)
                sys.stdout.flush()
            except Exception as e:
                print(f"[LOG] {len(message)} chars - encoding error", flush=True)
                sys.stdout.flush()
        
        try:
            print_flush(f"\n[CICLOS-PROGRESIVOS] Iniciando Entrenamiento Progresivo por Ciclos")
            print_flush(f"[CICLOS] Directorio de datos: {directorio_datos}")
            print_flush(f"[CICLOS] Epocas por ciclo: {epochs_por_ciclo}")
            print_flush(f"[CICLOS] Fine-tuning: {enable_weighted_fine_tuning}")
            print_flush(f"[CICLOS] Quantizacion: {enable_quantization} ({quantization_type})")
            
            # Inicializar procesador de documentos
            doc_processor = DocumentProcessor()
            supported_formats = doc_processor.get_supported_formats()
            print_flush(f"[CICLOS] Formatos soportados: {', '.join(supported_formats)}")
            
            # Verificar directorio base
            if not os.path.exists(directorio_datos):
                raise FileNotFoundError(f"Directorio no encontrado: {directorio_datos}")
            
            # Buscar carpetas de ciclos
            ciclos_encontrados = []
            for item in os.listdir(directorio_datos):
                item_path = os.path.join(directorio_datos, item)
                if os.path.isdir(item_path) and ('ciclo' in item.lower() or item.lower() in ['nuevos', 'new', 'additional']):
                    ciclos_encontrados.append(item_path)
            
            ciclos_encontrados.sort()  # Ordenar para procesamiento secuencial
            print_flush(f"[CICLOS] Encontrados {len(ciclos_encontrados)} directorios de ciclos:")
            for ciclo in ciclos_encontrados:
                print_flush(f"    {os.path.basename(ciclo)}")
            
            if not ciclos_encontrados:
                raise ValueError("No se encontraron directorios de ciclos")
            
            # Cargar modelo base si se especifica
            if modelo_base and os.path.exists(modelo_base):
                print_flush(f"[CICLOS] Cargando modelo base: {modelo_base}")
                self.cargar_modelo(modelo_base)
            
            # Inicializar componentes avanzados una sola vez
            self.tokenizer = AdvancedCharTokenizer(vocab_size=512)
            self.spanish_constructor = SpanishLanguageConstructor()
            
            print_flush(f"[CICLOS] Tokenizador avanzado y Constructor Espanol inicializados")
            
            # Estadísticas globales
            resultados_globales = {
                "ciclos_procesados": [],
                "total_documentos": 0,
                "total_palabras": 0,
                "mejores_patrones_globales": [],
                "modelos_generados": []
            }
            
            # PROCESAR CADA CICLO SECUENCIALMENTE
            for i, directorio_ciclo in enumerate(ciclos_encontrados, 1):
                ciclo_nombre = os.path.basename(directorio_ciclo)
                print_flush(f"\n🔄 [CICLO-{i}] === INICIANDO CICLO: {ciclo_nombre} ===")
                
                # Procesar todos los documentos del ciclo
                print_flush(f"📖 [CICLO-{i}] Procesando documentos en {directorio_ciclo}...")
                documentos_ciclo = doc_processor.process_directory(directorio_ciclo, recursive=True)
                
                if not documentos_ciclo:
                    print_flush(f"⚠️ [CICLO-{i}] No se encontraron documentos válidos en {directorio_ciclo}")
                    continue
                
                print_flush(f"📊 [CICLO-{i}] Documentos encontrados: {len(documentos_ciclo)}")
                for archivo, contenido in documentos_ciclo.items():
                    print_flush(f"    📄 {archivo}: {len(contenido)} caracteres")
                
                # Combinar todo el contenido del ciclo
                contenido_combinado = ""
                for contenido in documentos_ciclo.values():
                    contenido_limpio = doc_processor.clean_text(contenido)
                    contenido_combinado += contenido_limpio + "\n"
                
                # Extraer palabras para análisis
                palabras_ciclo = re.findall(r'\b\w+\b', contenido_combinado)
                palabras_ciclo = [palabra for palabra in palabras_ciclo if len(palabra) > 0]
                
                print_flush(f"📝 [CICLO-{i}] Palabras extraídas: {len(palabras_ciclo)}")
                resultados_globales["total_palabras"] += len(palabras_ciclo)
                resultados_globales["total_documentos"] += len(documentos_ciclo)
                
                # Análisis lingüístico del ciclo
                print_flush(f"🔍 [CICLO-{i}] Realizando análisis lingüístico...")
                max_words_to_process = min(3000, len(palabras_ciclo))
                palabras_procesadas = palabras_ciclo[:max_words_to_process]
                
                # Generar datos de entrenamiento para este ciclo
                datos_entrenamiento_ciclo = self.spanish_constructor.generate_advanced_training_sequences(
                    palabras_procesadas, 
                    max_words=max_words_to_process
                )
                
                comprehensive_analysis = self.spanish_constructor.comprehensive_analysis(palabras_procesadas)
                
                print_flush(f"📈 [CICLO-{i}] Análisis completado:")
                print_flush(f"    📊 Score de integración: {comprehensive_analysis['integration_score']}")
                print_flush(f"    📚 Palabras únicas: {comprehensive_analysis['vocabulary_frequency']['unique_words']}")
                print_flush(f"    🎯 Secuencias generadas: {len(datos_entrenamiento_ciclo)}")
                
                # Crear/Actualizar modelo para este ciclo
                if not hasattr(self, 'model') or self.model is None:
                    print_flush(f"🆕 [CICLO-{i}] Creando nuevo modelo...")
                    d_model = 128
                    num_heads = 4
                    d_ff = 512
                    num_layers = 3
                    
                    self.model = SimpleLLM(
                        vocab_size=len(self.tokenizer.char_to_idx),
                        d_model=d_model,
                        num_heads=num_heads,
                        num_layers=num_layers,
                        d_ff=d_ff,
                        dropout=0.4
                    ).to(self.device)
                else:
                    print_flush(f"🔄 [CICLO-{i}] Utilizando modelo existente para fine-tuning continuo...")
                
                # Configurar sistemas avanzados para este ciclo
                if enable_weighted_fine_tuning:
                    self.weighted_fine_tuning = WeightedFineTuning(self.model, base_lr=1e-4)
                    self.continuous_fine_tuning = ContinuousFineTuning(self.model, self.tokenizer, self.device)
                    
                    self.pattern_search = PatternSearchRegularizer(
                        self.model, self.tokenizer, self.device,
                        pattern_weight=0.05, max_results=5
                    )
                    
                    self.multi_weight_system = MultiWeightAttentionBias(
                        self.model, self.tokenizer, self.device,
                        relation_weight=0.02
                    )
                    self.multi_weight_system.build_spanish_language_relations()
                
                # Detector de overfitting balanceado
                self.overfitting_detector = OverfittingDetector(
                    patience=3, min_delta=0.01, vocab_diversity_threshold=0.3
                )
                
                # ENTRENAR ESTE CICLO
                print_flush(f"🎯 [CICLO-{i}] Iniciando entrenamiento ({epochs_por_ciclo} épocas)...")
                resultado_ciclo = self._entrenar_ciclo_individual(
                    datos_entrenamiento_ciclo, epochs_por_ciclo, batch_size,
                    ciclo_nombre, i, enable_weighted_fine_tuning, print_flush
                )
                
                # Guardar modelo del ciclo
                ruta_modelo_ciclo = f"modelos/progresivo_ciclo_{i}_{ciclo_nombre}"
                self.guardar_modelo(ruta_modelo_ciclo)
                resultado_ciclo["modelo_guardado"] = ruta_modelo_ciclo
                
                # Aplicar quantización SOLO AL FINAL (después del último ciclo)
                if enable_quantization and i == len(ciclos_encontrados):
                    print_flush(f"📦 [CICLO-{i}] Aplicando quantización final...")
                    try:
                        model_quantizer = ModelQuantizer(self.model)
                        if quantization_type.lower() == "post_training":
                            quantized_model = model_quantizer.apply_post_training_quantization([])
                        else:
                            quantized_model = model_quantizer.apply_dynamic_quantization()
                        
                        quantization_stats = model_quantizer.compare_models()
                        
                        # Guardar modelo quantizado por separado (no reemplazar el modelo activo)
                        ruta_quantized = ruta_modelo_ciclo + "_quantized"
                        torch.save(quantized_model.state_dict(), ruta_quantized + '.pth')
                        
                        resultado_ciclo["modelo_quantizado"] = ruta_quantized
                        resultado_ciclo["quantization_stats"] = quantization_stats
                        
                        print_flush(f"✅ [CICLO-{i}] Quantización aplicada - Reducción: {quantization_stats.get('size_reduction_percent', 0):.1f}%")
                        print_flush(f"📝 [CICLO-{i}] Modelo quantizado guardado por separado: {ruta_quantized}")
                    except Exception as e:
                        print_flush(f"⚠️ [CICLO-{i}] Error en quantización: {e}")
                
                # Pruebas de generación del ciclo
                print_flush(f"🧪 [CICLO-{i}] Pruebas de generación:")
                patrones_prueba = ['hola', 'el', 'casa', 'mundo']
                mejores_patrones_ciclo = []
                
                for patron in patrones_prueba:
                    try:
                        resultado = self.generar(patron, max_length=25, temperature=0.7)
                        print_flush(f"    '{patron}' -> {resultado}")
                        if len(resultado) > len(patron) + 3:
                            mejores_patrones_ciclo.append((patron, resultado, i))
                    except Exception as e:
                        print_flush(f"    Error con '{patron}': {e}")
                
                resultado_ciclo["mejores_patrones"] = mejores_patrones_ciclo
                resultados_globales["mejores_patrones_globales"].extend(mejores_patrones_ciclo)
                resultados_globales["ciclos_procesados"].append(resultado_ciclo)
                resultados_globales["modelos_generados"].append(ruta_modelo_ciclo)
                
                print_flush(f"✅ [CICLO-{i}] CICLO {ciclo_nombre} COMPLETADO")
                print_flush(f"    📊 Loss promedio: {resultado_ciclo.get('loss_promedio', 'N/A')}")
                print_flush(f"    🎯 Épocas completadas: {resultado_ciclo.get('epocas_completadas', epochs_por_ciclo)}")
                print_flush(f"    💾 Modelo guardado: {ruta_modelo_ciclo}")
            
            # RESUMEN FINAL
            print_flush(f"\n🎉 [PROGRESIVO] === ENTRENAMIENTO PROGRESIVO COMPLETADO ===")
            print_flush(f"📊 [RESUMEN] Ciclos procesados: {len(resultados_globales['ciclos_procesados'])}")
            print_flush(f"📄 [RESUMEN] Total documentos: {resultados_globales['total_documentos']}")
            print_flush(f"📝 [RESUMEN] Total palabras: {resultados_globales['total_palabras']}")
            print_flush(f"🎯 [RESUMEN] Mejores patrones: {len(resultados_globales['mejores_patrones_globales'])}")
            print_flush(f"💾 [RESUMEN] Modelos generados: {len(resultados_globales['modelos_generados'])}")
            
            # Guardar modelo final
            ruta_modelo_final = "modelos/progresivo_final"
            self.guardar_modelo(ruta_modelo_final)
            print_flush(f"🏆 [FINAL] Modelo final guardado: {ruta_modelo_final}")
            
            return {
                "tipo": "entrenamiento_progresivo_ciclos",
                "directorio_datos": directorio_datos,
                "ciclos_completados": len(resultados_globales['ciclos_procesados']),
                "total_documentos": resultados_globales['total_documentos'],
                "total_palabras": resultados_globales['total_palabras'],
                "epochs_por_ciclo": epochs_por_ciclo,
                "modelo_final": ruta_modelo_final,
                "modelos_generados": resultados_globales['modelos_generados'],
                "mejores_patrones_globales": resultados_globales['mejores_patrones_globales'],
                "resultados_por_ciclo": resultados_globales['ciclos_procesados'],
                "formatos_soportados": supported_formats,
                "caracteristicas": {
                    "multiple_formats": True,
                    "progressive_training": True,
                    "weighted_fine_tuning": enable_weighted_fine_tuning,
                    "quantization": enable_quantization,
                    "anti_overfitting": True,
                    "spanish_language_constructor": True
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error en entrenamiento progresivo por ciclos: {str(e)}")
            raise
    
    def _entrenar_ciclo_individual(self, datos_entrenamiento, epochs, batch_size, 
                                  ciclo_nombre, ciclo_num, enable_weighted_fine_tuning, print_flush):
        """Entrena un ciclo individual"""
        
        # Configurar entrenamiento
        criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.char_to_idx['<PAD>'])
        
        if enable_weighted_fine_tuning and hasattr(self, 'weighted_fine_tuning'):
            optimizer = self.weighted_fine_tuning.get_optimizer_with_adaptive_lr()
        else:
            optimizer = optim.AdamW(
                self.model.parameters(), 
                lr=0.0005, weight_decay=0.01, eps=1e-8, betas=(0.9, 0.95)
            )
        
        # Learning rate scheduler
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        
        # Preparar dataset para este ciclo
        seq_length = 16
        dataset_ciclo = []
        
        for tipo, secuencia in datos_entrenamiento:
            if len(secuencia) < 2:
                continue
            
            tokens = self.tokenizer.encode(''.join(secuencia))
            
            if len(tokens) <= seq_length:
                pad_idx = self.tokenizer.char_to_idx['<PAD>']
                seq_total_len = seq_length + 1
                seq = tokens + [pad_idx] * max(0, seq_total_len - len(tokens))
                dataset_ciclo.append(seq[:seq_total_len])
            else:
                for i in range(0, len(tokens) - seq_length):
                    dataset_ciclo.append(tokens[i:i + seq_length + 1])
        
        print_flush(f"📊 [CICLO-{ciclo_num}] Dataset preparado: {len(dataset_ciclo)} secuencias")
        
        # Entrenamiento del ciclo
        total_loss_ciclo = 0
        total_batches = len(dataset_ciclo) // batch_size
        
        for epoch in range(epochs):
            epoch_loss = 0
            self.model.train()
            
            # Resetear correcciones del detector
            if hasattr(self, 'overfitting_detector'):
                self.overfitting_detector.reset_corrections_flag()
            
            # Procesar batches
            for i in range(0, len(dataset_ciclo), batch_size):
                batch_data = dataset_ciclo[i:i + batch_size]
                
                if len(batch_data) < 2:
                    continue
                
                # Preparar tensores
                batch_x, batch_y = self._preparar_batch(batch_data)
                
                # Forward pass
                optimizer.zero_grad()
                output, _ = self.model(batch_x)
                
                # Calcular loss
                output = output.view(-1, output.size(-1))
                target = batch_y.view(-1)
                loss = criterion(output, target)
                
                # Pattern regularization
                pattern_loss = torch.tensor(0.0, device=self.device)
                if enable_weighted_fine_tuning and hasattr(self, 'pattern_search'):
                    try:
                        pattern_loss = self.pattern_search.calculate_pattern_regularization_loss(batch_x, loss)
                    except:
                        pattern_loss = torch.tensor(0.0, device=self.device)
                
                total_loss = loss + pattern_loss
                
                # Detectar overfitting (menos frecuente para ciclos)
                if hasattr(self, 'overfitting_detector') and i % 15 == 0:
                    try:
                        batch_patterns = self.pattern_search.extract_patterns_from_batch(batch_x) if hasattr(self, 'pattern_search') else []
                        overfitting_metrics = self.overfitting_detector.update_metrics(total_loss.item(), batch_patterns)
                        
                        if overfitting_metrics.get('should_stop', False):
                            print_flush(f"⛔ [CICLO-{ciclo_num}] Early stopping activado en época {epoch+1}")
                            return {
                                "ciclo": ciclo_nombre,
                                "epocas_completadas": epoch + 1,
                                "loss_promedio": total_loss_ciclo / max(1, epoch + 1),
                                "early_stop": True
                            }
                    except:
                        pass
                
                # Backpropagation
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                optimizer.step()
                
                epoch_loss += total_loss.item()
            
            # Resumen de época
            avg_epoch_loss = epoch_loss / max(1, len(dataset_ciclo) // batch_size)
            total_loss_ciclo += avg_epoch_loss
            scheduler.step()
            
            if (epoch + 1) % 3 == 0:
                print_flush(f"    🔄 [CICLO-{ciclo_num}] Época {epoch+1}/{epochs}, Loss: {avg_epoch_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        return {
            "ciclo": ciclo_nombre,
            "epocas_completadas": epochs,
            "loss_promedio": total_loss_ciclo / epochs,
            "early_stop": False
        }
    
    def _preparar_batch(self, batch_data):
        """Prepara un batch para entrenamiento"""
        batch_x = []
        batch_y = []
        
        for seq in batch_data:
            x = torch.tensor(seq[:-1], dtype=torch.long)
            y = torch.tensor(seq[1:], dtype=torch.long)
            batch_x.append(x)
            batch_y.append(y)
        
        # Padding
        max_len = max(len(x) for x in batch_x)
        pad_idx = self.tokenizer.char_to_idx['<PAD>']
        
        batch_x_padded = []
        batch_y_padded = []
        
        for x, y in zip(batch_x, batch_y):
            x_padded = torch.cat([x, torch.full((max_len - len(x),), pad_idx, dtype=torch.long)])
            y_padded = torch.cat([y, torch.full((max_len - len(y),), pad_idx, dtype=torch.long)])
            batch_x_padded.append(x_padded)
            batch_y_padded.append(y_padded)
        
        batch_x = torch.stack(batch_x_padded).to(self.device)
        batch_y = torch.stack(batch_y_padded).to(self.device)
        
        return batch_x, batch_y
    
    def _finalize_training_early(self, datos_entrenamiento, spaced_sequences, total_training_loss, current_epoch, 
                                enable_quantization, quantization_type, enable_weighted_fine_tuning, ruta_modelo, print_flush):
        """Finaliza el entrenamiento tempranamente debido a overfitting"""
        print_flush(f"[EARLY-STOP] Finalizando entrenamiento en época {current_epoch + 1} debido a overfitting")
        
        # Aplicar quantización si está habilitada
        quantization_stats = None
        quantized_model_path = None
        
        if enable_quantization:
            print_flush(f"[EARLY-STOP] Aplicando quantización...")
            try:
                from urano_con.patterns.quantization import ModelQuantizer
                model_quantizer = ModelQuantizer(self.model)
                
                if quantization_type.lower() == "post_training":
                    quantized_model = model_quantizer.apply_post_training_quantization([])
                else:
                    quantized_model = model_quantizer.apply_dynamic_quantization()
                
                quantization_stats = model_quantizer.compare_models()
                self.model = quantized_model
                
                quantized_model_path = ruta_modelo + "_early_stop_quantized"
                torch.save(self.model.state_dict(), quantized_model_path + '.pth')
                print_flush(f"[EARLY-STOP] Modelo quantizado guardado: {quantized_model_path}")
            except Exception as e:
                print_flush(f"[EARLY-STOP] Error en quantización: {e}")
        
        # Guardar modelo
        try:
            ruta_final = ruta_modelo + "_early_stop"
            self.guardar_modelo(ruta_final)
            print_flush(f"[EARLY-STOP] Modelo guardado: {ruta_final}")
        except Exception as e:
            print_flush(f"[EARLY-STOP] Error guardando modelo: {e}")
        
        # Pruebas finales rápidas
        print_flush(f"[EARLY-STOP] Pruebas rápidas de generación:")
        test_words = ['a', 'hola', 'el']
        for word in test_words:
            try:
                resultado = self.generar(word, max_length=15, temperature=0.7)
                print_flush(f"  '{word}' -> {resultado}")
            except Exception as e:
                print_flush(f"  Error con '{word}': {e}")
        
        return {
            "tipo": "avanzado_experimental_fine_tuning_early_stop",
            "epocas_completadas": current_epoch + 1,
            "vocab_size": len(self.tokenizer.char_to_idx),
            "loss_promedio": total_training_loss / max(1, current_epoch + 1),
            "modelo_guardado": ruta_modelo + "_early_stop",
            "modelo_quantizado": quantized_model_path,
            "secuencias_entrenamiento": len(datos_entrenamiento),
            "spaced_sequences": spaced_sequences,
            "razon_parada": "overfitting_detectado",
            "quantization_stats": quantization_stats,
            "early_stop": True,
            "caracteristicas_avanzadas": {
                "vocabulario_español": True,
                "analisis_multiple": True,
                "weighted_fine_tuning": enable_weighted_fine_tuning,
                "quantization": enable_quantization,
                "anti_overfitting": True,
                "early_stopping_real": True
            }
        }


# ===========================================
# CLASES REFACTORIZADAS - MOVIDAS A ARCHIVOS SEPARADOS
# ===========================================
# 
# ✅ SpanishLanguageConstructor -> spanish_constructor.py
# ✅ OverfittingDetector -> overfitting_detector.py  
# ✅ ModelQuantizer -> quantization.py
# ✅ PatternSearchRegularizer -> pattern_systems.py
# ✅ MultiWeightAttentionBias -> pattern_systems.py
# ✅ WeightedFineTuning -> fine_tuning.py
# ✅ AdaptiveWeightManager -> fine_tuning.py
# ✅ ContinuousFineTuning -> fine_tuning.py
#
# Las clases se importan al inicio del archivo
# ==========================================
