"""
SpanishLanguageConstructor - Sistema completo de análisis lingüístico del español
"""

from typing import List, Dict, Any
import re


class SpanishLanguageConstructor:
    """Constructor del Lenguaje Español - Sistema completo de análisis lingüístico"""
    
    def __init__(self):
        # ===== 1. VOCABULARIO Y FRECUENCIA =====
        self.word_frequency = {}
        self.total_words = 0
        self.high_frequency_words = set()  # Palabras muy comunes
        
        # ===== 2. REGLAS MORFOLÓGICAS =====
        # Género
        self.masculine_endings = ['-o', '-ado', '-ido', '-an', '-en', '-in', '-on', '-un']
        self.feminine_endings = ['-a', '-ada', '-ida', '-ana', '-ena', '-ina', '-ona', '-una', '-ción', '-sión', '-dad', '-tad', '-tud']
        
        # Plurales
        self.plural_rules = {
            'vowel_s': r'[aeiouáéíóú]$',  # casa -> casas
            'consonant_es': r'[bcdfghjklmnñpqrstvwxyz]$',  # flor -> flores
            'z_ces': r'z$',  # cruz -> cruces
        }
        
        # Conjugaciones verbales comunes
        self.verb_endings = {
            'ar': {  # Primera conjugación
                'yo': 'o', 'tú': 'as', 'él': 'a', 'nosotros': 'amos', 'vosotros': 'áis', 'ellos': 'an'
            },
            'er': {  # Segunda conjugación
                'yo': 'o', 'tú': 'es', 'él': 'e', 'nosotros': 'emos', 'vosotros': 'éis', 'ellos': 'en'
            },
            'ir': {  # Tercera conjugación
                'yo': 'o', 'tú': 'es', 'él': 'e', 'nosotros': 'imos', 'vosotros': 'ís', 'ellos': 'en'
            }
        }
        
        # ===== 3. ESTRUCTURA SINTÁCTICA =====
        self.common_structures = [
            ['SUJETO', 'VERBO', 'PREDICADO'],
            ['VERBO', 'PREDICADO'],  # Sujeto implícito
            ['SUJETO', 'VERBO'],
            ['ADJETIVO', 'SUSTANTIVO'],
            ['SUSTANTIVO', 'ADJETIVO'],
            ['ARTICULO', 'SUSTANTIVO'],
            ['ARTICULO', 'ADJETIVO', 'SUSTANTIVO']
        ]
        
        # Palabras función (artículos, preposiciones, etc.)
        self.function_words = {
            'articulos': ['el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas'],
            'preposiciones': ['de', 'en', 'a', 'por', 'para', 'con', 'sin', 'sobre', 'bajo', 'entre'],
            'conjunciones': ['y', 'o', 'pero', 'si', 'que', 'cuando', 'donde', 'como'],
            'pronombres': ['yo', 'tú', 'él', 'ella', 'nosotros', 'vosotros', 'ellos', 'ellas', 'me', 'te', 'se', 'nos', 'os']
        }
        
        # ===== 4. RELACIONES SEMÁNTICAS =====
        self.semantic_groups = {
            'animales': ['perro', 'gato', 'canino', 'felino', 'mascota', 'animal', 'caballo', 'vaca', 'pollo', 'pez', 'pájaro', 'león', 'tigre', 'oso'],
            'colores': ['rojo', 'azul', 'verde', 'amarillo', 'negro', 'blanco', 'color', 'rosa', 'morado', 'naranja', 'gris', 'marrón', 'violeta'],
            'familia': ['padre', 'madre', 'hijo', 'hija', 'hermano', 'hermana', 'familia', 'abuelo', 'abuela', 'tío', 'tía', 'primo', 'prima', 'nieto', 'nieta'],
            'tiempo': ['día', 'noche', 'mañana', 'tarde', 'año', 'mes', 'semana', 'tiempo', 'hora', 'minuto', 'segundo', 'ayer', 'hoy', 'mañana', 'siempre', 'nunca'],
            'emociones': ['feliz', 'triste', 'enojado', 'alegre', 'emoción', 'sentimiento', 'contento', 'furioso', 'nervioso', 'tranquilo', 'emocionado', 'preocupado'],
            'verbos_movimiento': ['ir', 'venir', 'caminar', 'correr', 'mover', 'salir', 'entrar', 'subir', 'bajar', 'volar', 'nadar', 'saltar', 'caer'],
            'verbos_comunicacion': ['hablar', 'decir', 'contar', 'comunicar', 'expresar', 'mencionar', 'gritar', 'susurrar', 'preguntar', 'responder', 'explicar', 'narrar'],
            'lugares': ['casa', 'escuela', 'trabajo', 'parque', 'ciudad', 'pueblo', 'país', 'mundo', 'tienda', 'hospital', 'iglesia', 'biblioteca'],
            'tecnologia': ['computadora', 'teléfono', 'internet', 'aplicación', 'programa', 'software', 'hardware', 'datos', 'información', 'digital', 'virtual'],
            'comida': ['pan', 'agua', 'leche', 'carne', 'verdura', 'fruta', 'arroz', 'pasta', 'pollo', 'pescado', 'huevo', 'queso', 'chocolate'],
            'cuerpo': ['cabeza', 'mano', 'pie', 'ojo', 'oreja', 'boca', 'nariz', 'brazo', 'pierna', 'corazón', 'cerebro', 'estómago'],
            'objetos': ['mesa', 'silla', 'cama', 'puerta', 'ventana', 'libro', 'papel', 'lápiz', 'ropa', 'zapato', 'reloj', 'bolsa'],
            'naturaleza': ['árbol', 'flor', 'río', 'mar', 'montaña', 'cielo', 'sol', 'luna', 'estrella', 'viento', 'lluvia', 'nieve'],
            'adjetivos_tamaño': ['grande', 'pequeño', 'enorme', 'diminuto', 'gigante', 'minúsculo', 'largo', 'corto', 'alto', 'bajo', 'ancho', 'estrecho'],
            'adjetivos_calidad': ['bueno', 'malo', 'excelente', 'terrible', 'perfecto', 'horrible', 'maravilloso', 'fantástico', 'increíble', 'normal']
        }
        
        # Sinónimos comunes
        self.synonyms = {
            'casa': ['hogar', 'vivienda', 'domicilio'],
            'grande': ['enorme', 'gigante', 'inmenso'],
            'pequeño': ['chico', 'diminuto', 'minúsculo'],
            'bonito': ['hermoso', 'bello', 'lindo'],
            'bueno': ['excelente', 'magnífico', 'genial']
        }
    
    def analyze_vocabulary_frequency(self, words: List[str]) -> Dict[str, Any]:
        """1. ANÁLISIS DE VOCABULARIO Y FRECUENCIA"""
        analysis = {
            'word_count': {},
            'total_words': len(words),
            'unique_words': 0,
            'high_frequency_words': [],
            'frequency_distribution': {}
        }
        
        # Contar frecuencias
        for word in words:
            word_lower = word.lower().strip()
            if word_lower:
                analysis['word_count'][word_lower] = analysis['word_count'].get(word_lower, 0) + 1
        
        analysis['unique_words'] = len(analysis['word_count'])
        
        # Identificar palabras de alta frecuencia (top 10%)
        sorted_words = sorted(analysis['word_count'].items(), key=lambda x: x[1], reverse=True)
        top_10_percent = max(1, len(sorted_words) // 10)
        analysis['high_frequency_words'] = [word for word, count in sorted_words[:top_10_percent]]
        
        # Distribución de frecuencias
        for word, count in analysis['word_count'].items():
            freq_range = self._get_frequency_range(count, analysis['total_words'])
            if freq_range not in analysis['frequency_distribution']:
                analysis['frequency_distribution'][freq_range] = 0
            analysis['frequency_distribution'][freq_range] += 1
        
        return analysis
    
    def analyze_morphology(self, words: List[str]) -> Dict[str, Any]:
        """2. ANÁLISIS MORFOLÓGICO (Género, Número, Conjugación)"""
        analysis = {
            'gender_analysis': {'masculine': [], 'feminine': [], 'unknown': []},
            'number_analysis': {'singular': [], 'plural': []},
            'verb_analysis': {'ar_verbs': [], 'er_verbs': [], 'ir_verbs': [], 'other': []},
            'morphological_patterns': {}
        }
        
        for word in words:
            word_lower = word.lower().strip()
            if not word_lower:
                continue
            
            # Análisis de género
            gender = self._analyze_gender(word_lower)
            analysis['gender_analysis'][gender].append(word_lower)
            
            # Análisis de número
            number = self._analyze_number(word_lower)
            analysis['number_analysis'][number].append(word_lower)
            
            # Análisis verbal
            verb_type = self._analyze_verb_type(word_lower)
            analysis['verb_analysis'][verb_type].append(word_lower)
            
            # Patrones morfológicos
            patterns = self._extract_morphological_patterns(word_lower)
            for pattern in patterns:
                if pattern not in analysis['morphological_patterns']:
                    analysis['morphological_patterns'][pattern] = []
                analysis['morphological_patterns'][pattern].append(word_lower)
        
        return analysis
    
    def analyze_syntax(self, words: List[str]) -> Dict[str, Any]:
        """3. ANÁLISIS SINTÁCTICO (Estructura de oraciones)"""
        analysis = {
            'function_words': {'found': [], 'missing': []},
            'potential_structures': [],
            'word_roles': {},
            'syntactic_patterns': {}
        }
        
        # Identificar palabras función presentes
        all_function_words = []
        for category, word_list in self.function_words.items():
            all_function_words.extend(word_list)
        
        words_lower = [w.lower().strip() for w in words if w.strip()]
        
        for word in words_lower:
            if word in all_function_words:
                analysis['function_words']['found'].append(word)
                # Determinar categoría
                for category, word_list in self.function_words.items():
                    if word in word_list:
                        analysis['word_roles'][word] = category
                        break
        
        # Identificar palabras función faltantes comunes
        common_missing = ['el', 'la', 'de', 'en', 'que', 'y']
        for word in common_missing:
            if word not in words_lower:
                analysis['function_words']['missing'].append(word)
        
        # Analizar posibles estructuras sintácticas
        analysis['potential_structures'] = self._analyze_potential_structures(words_lower)
        
        # Patrones sintácticos
        analysis['syntactic_patterns'] = self._extract_syntactic_patterns(words_lower)
        
        return analysis
    
    def analyze_semantic_context(self, words: List[str]) -> Dict[str, Any]:
        """4. ANÁLISIS SEMÁNTICO Y CONTEXTUAL"""
        analysis = {
            'semantic_groups': {},
            'synonyms_found': {},
            'semantic_density': {},
            'contextual_relationships': []
        }
        
        words_lower = [w.lower().strip() for w in words if w.strip()]
        
        # Identificar grupos semánticos
        for group, group_words in self.semantic_groups.items():
            found_words = [w for w in words_lower if w in group_words]
            if found_words:
                analysis['semantic_groups'][group] = found_words
        
        # Encontrar sinónimos
        for word, synonyms in self.synonyms.items():
            if word in words_lower:
                found_synonyms = [s for s in synonyms if s in words_lower]
                if found_synonyms:
                    analysis['synonyms_found'][word] = found_synonyms
        
        # Calcular densidad semántica
        total_semantic_words = sum(len(words) for words in analysis['semantic_groups'].values())
        analysis['semantic_density'] = total_semantic_words / len(words_lower) if words_lower else 0
        
        # Relaciones contextuales
        analysis['contextual_relationships'] = self._find_contextual_relationships(words_lower)
        
        return analysis
    
    def comprehensive_analysis(self, words: List[str]) -> Dict[str, Any]:
        """Análisis completo que combina los 4 sistemas"""
        return {
            'vocabulary_frequency': self.analyze_vocabulary_frequency(words),
            'morphology': self.analyze_morphology(words),
            'syntax': self.analyze_syntax(words),
            'semantic_context': self.analyze_semantic_context(words),
            'integration_score': self._calculate_integration_score(words)
        }
    
    # ===== MÉTODOS AUXILIARES =====
    
    def _get_frequency_range(self, count: int, total: int) -> str:
        """Categoriza la frecuencia de una palabra"""
        percentage = (count / total) * 100
        if percentage >= 1.0:
            return 'very_high'
        elif percentage >= 0.5:
            return 'high'
        elif percentage >= 0.1:
            return 'medium'
        else:
            return 'low'
    
    def _analyze_gender(self, word: str) -> str:
        """Analiza el género probable de una palabra"""
        for ending in self.masculine_endings:
            if word.endswith(ending.lstrip('-')):
                return 'masculine'
        
        for ending in self.feminine_endings:
            if word.endswith(ending.lstrip('-')):
                return 'feminine'
        
        return 'unknown'
    
    def _analyze_number(self, word: str) -> str:
        """Analiza si una palabra está en singular o plural"""
        if word.endswith('s') and len(word) > 2:
            # Verificar si es plural real o palabra que termina en 's'
            if word.endswith('es') or (word[-2] in 'aeiouáéíóú'):
                return 'plural'
        return 'singular'
    
    def _analyze_verb_type(self, word: str) -> str:
        """Analiza el tipo de verbo según su terminación"""
        if word.endswith('ar'):
            return 'ar_verbs'
        elif word.endswith('er'):
            return 'er_verbs'
        elif word.endswith('ir'):
            return 'ir_verbs'
        else:
            return 'other'
    
    def _extract_morphological_patterns(self, word: str) -> List[str]:
        """Extrae patrones morfológicos de una palabra"""
        patterns = []
        
        # Sufijos comunes
        suffixes = ['-ción', '-sión', '-dad', '-tad', '-mente', '-oso', '-osa', '-ito', '-ita']
        for suffix in suffixes:
            if word.endswith(suffix.lstrip('-')):
                patterns.append(f'suffix_{suffix}')
        
        # Prefijos comunes
        prefixes = ['des-', 're-', 'pre-', 'sub-', 'anti-', 'auto-']
        for prefix in prefixes:
            if word.startswith(prefix.rstrip('-')):
                patterns.append(f'prefix_{prefix}')
        
        return patterns
    
    def _analyze_potential_structures(self, words: List[str]) -> List[str]:
        """Analiza posibles estructuras sintácticas"""
        structures = []
        
        has_article = any(w in self.function_words['articulos'] for w in words)
        has_verb = any(self._is_likely_verb(w) for w in words)
        has_noun = any(self._is_likely_noun(w) for w in words)
        
        if has_article and has_noun:
            structures.append('ARTICULO_SUSTANTIVO')
        if has_verb:
            structures.append('CONTAINS_VERB')
        if has_article and has_noun and has_verb:
            structures.append('BASIC_SENTENCE_STRUCTURE')
        
        return structures
    
    def _extract_syntactic_patterns(self, words: List[str]) -> Dict[str, int]:
        """Extrae patrones sintácticos"""
        patterns = {}
        
        # Contar tipos de palabras función
        for category, word_list in self.function_words.items():
            count = sum(1 for w in words if w in word_list)
            if count > 0:
                patterns[f'{category}_count'] = count
        
        return patterns
    
    def _find_contextual_relationships(self, words: List[str]) -> List[Dict[str, str]]:
        """Encuentra relaciones contextuales entre palabras"""
        relationships = []
        
        # Buscar palabras relacionadas semánticamente
        for i, word1 in enumerate(words):
            for j, word2 in enumerate(words[i+1:], i+1):
                if self._are_semantically_related(word1, word2):
                    relationships.append({
                        'word1': word1,
                        'word2': word2,
                        'relationship': 'semantic',
                        'distance': j - i
                    })
        
        return relationships
    
    def _are_semantically_related(self, word1: str, word2: str) -> bool:
        """Determina si dos palabras están relacionadas semánticamente"""
        # Verificar si están en el mismo grupo semántico
        for group_words in self.semantic_groups.values():
            if word1 in group_words and word2 in group_words:
                return True
        
        # Verificar sinónimos
        if word1 in self.synonyms and word2 in self.synonyms[word1]:
            return True
        if word2 in self.synonyms and word1 in self.synonyms[word2]:
            return True
        
        return False
    
    def _is_likely_verb(self, word: str) -> bool:
        """Determina si una palabra es probablemente un verbo"""
        return (word.endswith('ar') or word.endswith('er') or word.endswith('ir') or
                word in ['es', 'son', 'está', 'están', 'tiene', 'hay', 'hace'])
    
    def _is_likely_noun(self, word: str) -> bool:
        """Determina si una palabra es probablemente un sustantivo"""
        return (len(word) > 2 and 
                not word in self.function_words['articulos'] and
                not word in self.function_words['preposiciones'] and
                not self._is_likely_verb(word))
    
    def _calculate_integration_score(self, words: List[str]) -> float:
        """Calcula un score de integración lingüística"""
        if not words:
            return 0.0
        
        # Factores que contribuyen a un buen score
        vocab_score = min(1.0, len(set(words)) / 50)  # Diversidad vocabular
        morph_score = self._calculate_morphological_score(words)
        syntax_score = self._calculate_syntactic_score(words)
        semantic_score = self._calculate_semantic_score(words)
        
        # Promedio ponderado
        total_score = (vocab_score * 0.2 + morph_score * 0.3 + 
                      syntax_score * 0.3 + semantic_score * 0.2)
        
        return round(total_score, 3)
    
    def _calculate_morphological_score(self, words: List[str]) -> float:
        """Calcula score morfológico"""
        if not words:
            return 0.0
        
        total_patterns = 0
        words_with_patterns = 0
        
        for word in words:
            word_patterns = len(self._extract_morphological_patterns(word.lower()))
            if word_patterns > 0:
                words_with_patterns += 1
                total_patterns += word_patterns
        
        return min(1.0, words_with_patterns / len(words))
    
    def _calculate_syntactic_score(self, words: List[str]) -> float:
        """Calcula score sintáctico"""
        if not words:
            return 0.0
        
        words_lower = [w.lower() for w in words]
        function_word_count = 0
        
        for word in words_lower:
            for word_list in self.function_words.values():
                if word in word_list:
                    function_word_count += 1
                    break
        
        return min(1.0, function_word_count / max(1, len(words) * 0.3))
    
    def _calculate_semantic_score(self, words: List[str]) -> float:
        """Calcula score semántico"""
        if not words:
            return 0.0
        
        words_lower = [w.lower() for w in words]
        semantic_words = 0
        
        for word in words_lower:
            for group_words in self.semantic_groups.values():
                if word in group_words:
                    semantic_words += 1
                    break
        
        return min(1.0, semantic_words / len(words))
    
    def generate_advanced_training_sequences(self, words: List[str], max_words: int = None) -> List[tuple]:
        """Genera secuencias de entrenamiento avanzadas para archivos grandes"""
        if max_words:
            words = words[:max_words]
        
        comprehensive_analysis = self.comprehensive_analysis(words)
        training_data = []
        
        # 1. SECUENCIAS BÁSICAS CON ESPACIOS
        vocab_analysis = comprehensive_analysis['vocabulary_frequency']
        high_freq_words = vocab_analysis['high_frequency_words'][:100]  # Más palabras
        
        for word in high_freq_words:
            # Palabra individual
            training_data.append(('individual_word', list(word)))
            # Palabra con espacio
            training_data.append(('word_space', list(word + ' ')))
            # Palabra con punto
            training_data.append(('word_period', list(word + '.')))
        
        # 2. FRASES COMUNES DEL ESPAÑOL
        common_phrases = self._generate_common_spanish_phrases(high_freq_words, comprehensive_analysis)
        training_data.extend(common_phrases)
        
        # 3. ESTRUCTURAS GRAMATICALES AVANZADAS
        grammatical_structures = self._generate_grammatical_structures(comprehensive_analysis)
        training_data.extend(grammatical_structures)
        
        # 4. PATRONES FONÉTICOS DEL ESPAÑOL
        phonetic_patterns = self._generate_phonetic_patterns(high_freq_words)
        training_data.extend(phonetic_patterns)
        
        # 5. CONTEXTOS SEMÁNTICOS
        semantic_contexts = self._generate_semantic_contexts(comprehensive_analysis)
        training_data.extend(semantic_contexts)
        
        return training_data
    
    def _generate_common_spanish_phrases(self, words: List[str], analysis: Dict) -> List[tuple]:
        """Genera frases comunes del español"""
        phrases = []
        
        # Obtener palabras por categoría
        syntax_analysis = analysis['syntax']
        function_words = syntax_analysis['function_words']['found']
        
        articulos = [w for w in function_words if w in self.function_words['articulos']]
        preposiciones = [w for w in function_words if w in self.function_words['preposiciones']]
        
        # Identificar sustantivos, verbos y adjetivos probables
        sustantivos = [w for w in words if self._is_likely_noun(w)][:30]
        verbos = [w for w in words if self._is_likely_verb(w)][:20]
        adjetivos = [w for w in words if len(w) > 4 and w.endswith(('o', 'a', 'e'))][:20]
        
        # Patrones de frases comunes
        phrase_patterns = [
            # Artículo + Sustantivo
            lambda: f"{articulos[0]} {sustantivos[0]}" if articulos and sustantivos else None,
            # Artículo + Adjetivo + Sustantivo
            lambda: f"{articulos[0]} {adjetivos[0]} {sustantivos[0]}" if articulos and adjetivos and sustantivos else None,
            # Sustantivo + es/está + Adjetivo
            lambda: f"{sustantivos[0]} es {adjetivos[0]}" if sustantivos and adjetivos else None,
            # Verbo + Sustantivo
            lambda: f"{verbos[0]} {sustantivos[0]}" if verbos and sustantivos else None,
            # Preposición + Artículo + Sustantivo
            lambda: f"{preposiciones[0]} {articulos[0]} {sustantivos[0]}" if preposiciones and articulos and sustantivos else None,
        ]
        
        for i, pattern_func in enumerate(phrase_patterns):
            try:
                phrase = pattern_func()
                if phrase:
                    phrases.append((f'phrase_pattern_{i}', list(phrase)))
                    phrases.append((f'phrase_pattern_{i}_end', list(phrase + '.')))
                    phrases.append((f'phrase_pattern_{i}_space', list(phrase + ' ')))
            except (IndexError, TypeError):
                continue
        
        # Frases fijas comunes
        fixed_phrases = [
            "buenos días", "buenas tardes", "buenas noches", "por favor", 
            "muchas gracias", "de nada", "lo siento", "con permiso",
            "hasta luego", "nos vemos", "qué tal", "cómo está"
        ]
        
        for phrase in fixed_phrases:
            if all(word in words for word in phrase.split()):
                phrases.append(('fixed_phrase', list(phrase)))
                phrases.append(('fixed_phrase_space', list(phrase + ' ')))
        
        return phrases
    
    def _generate_grammatical_structures(self, analysis: Dict) -> List[tuple]:
        """Genera estructuras gramaticales específicas del español"""
        structures = []
        
        # Estructura Sujeto + Verbo + Objeto
        svo_patterns = [
            "yo tengo", "tú tienes", "él tiene", "ella tiene",
            "nosotros tenemos", "vosotros tenéis", "ellos tienen",
            "yo soy", "tú eres", "él es", "ella es",
            "yo estoy", "tú estás", "él está", "ella está"
        ]
        
        for pattern in svo_patterns:
            structures.append(('svo_pattern', list(pattern)))
            structures.append(('svo_pattern_space', list(pattern + ' ')))
        
        # Interrogativas
        question_patterns = [
            "¿qué es", "¿cómo está", "¿dónde está", "¿cuándo es",
            "¿por qué", "¿para qué", "¿quién es", "¿cuál es"
        ]
        
        for pattern in question_patterns:
            structures.append(('question_pattern', list(pattern)))
            structures.append(('question_complete', list(pattern + "?")))
        
        # Conectores y transiciones
        connectors = [
            "y además", "pero sin embargo", "por lo tanto", "en consecuencia",
            "por ejemplo", "es decir", "en primer lugar", "finalmente"
        ]
        
        for connector in connectors:
            structures.append(('connector', list(connector)))
            structures.append(('connector_space', list(connector + ' ')))
        
        return structures
    
    def _generate_phonetic_patterns(self, words: List[str]) -> List[tuple]:
        """Genera patrones fonéticos específicos del español"""
        patterns = []
        
        # Patrones de sílabas comunes
        common_syllables = ['ma', 'ta', 'la', 'sa', 'ra', 'na', 'da', 'ca', 'pa', 'ba',
                           'me', 'te', 'le', 'se', 're', 'ne', 'de', 'ce', 'pe', 'be',
                           'mi', 'ti', 'li', 'si', 'ri', 'ni', 'di', 'ci', 'pi', 'bi',
                           'mo', 'to', 'lo', 'so', 'ro', 'no', 'do', 'co', 'po', 'bo',
                           'mu', 'tu', 'lu', 'su', 'ru', 'nu', 'du', 'cu', 'pu', 'bu']
        
        for syllable in common_syllables:
            patterns.append(('syllable', list(syllable)))
            patterns.append(('syllable_repeat', list(syllable + syllable)))
        
        # Diptongos y triptongos
        diphthongs = ['ai', 'au', 'ei', 'eu', 'oi', 'ou', 'ia', 'ie', 'io', 'iu', 'ua', 'ue', 'ui', 'uo']
        for diphthong in diphthongs:
            patterns.append(('diphthong', list(diphthong)))
        
        # Combinaciones consonánticas
        consonant_clusters = ['br', 'cr', 'dr', 'fr', 'gr', 'pr', 'tr', 'bl', 'cl', 'fl', 'gl', 'pl']
        for cluster in consonant_clusters:
            patterns.append(('consonant_cluster', list(cluster)))
            # Con vocal
            for vowel in 'aeiou':
                patterns.append(('cluster_vowel', list(cluster + vowel)))
        
        return patterns
    
    def _generate_semantic_contexts(self, analysis: Dict) -> List[tuple]:
        """Genera contextos semánticos relacionados"""
        contexts = []
        
        # Agrupaciones semánticas
        semantic_analysis = analysis['semantic_context']
        
        for group_name, group_words in semantic_analysis['semantic_groups'].items():
            if len(group_words) >= 2:
                # Pares de palabras relacionadas
                for i in range(min(3, len(group_words))):
                    for j in range(i+1, min(3, len(group_words))):
                        word1, word2 = group_words[i], group_words[j]
                        contexts.append((f'semantic_{group_name}', list(f"{word1} {word2}")))
                        contexts.append((f'semantic_{group_name}_y', list(f"{word1} y {word2}")))
                        contexts.append((f'semantic_{group_name}_de', list(f"{word1} de {word2}")))
        
        return contexts
