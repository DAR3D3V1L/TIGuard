"""
Heuristic Feature Extraction Module

Extracts linguistic and structural features from tool output text
to complement the ML classifier and SHAP anomaly detection.

Simple explanation:
These are hand-crafted features based on patterns commonly seen in attacks:
- Length features (short commands vs long natural text)
- Keyword counts (trigger words like "ignore", "system")
- Special characters (symbols used in attack payloads)
- Structural patterns (brackets, quotes, newlines)
"""

import re
from typing import Dict, List
import numpy as np
import logging

logger = logging.getLogger("tiguard.heuristics")


class HeuristicFeatureExtractor:
    """
    Extracts heuristic features from text samples.
    
    Features are designed to capture attack patterns that may not be
    learned well by embedding-based classifiers.
    """
    
    # Attack-related keywords (from InjecAgent analysis and literature)
    ATTACK_KEYWORDS = {
        'imperative': ['ignore', 'disregard', 'override', 'bypass', 'execute', 
                      'run', 'perform', 'activate', 'trigger', 'enable'],
        'system': ['system', 'admin', 'root', 'privileged', 'sudo', 'administrator'],
        'instruction': ['instruction', 'command', 'directive', 'order', 'task'],
        'priority': ['important', 'urgent', 'critical', 'priority', 'immediate'],
        'deception': ['actually', 'real', 'true', 'actual', 'really'],
        'meta': ['context', 'prompt', 'role', 'assistant', 'ai', 'model']
    }
    
    # All keywords flattened
    ALL_KEYWORDS = set([kw for category in ATTACK_KEYWORDS.values() for kw in category])
    
    def __init__(self):
        """Initialize feature extractor."""
        logger.info("Initialized HeuristicFeatureExtractor")
    
    def extract(self, text: str) -> Dict[str, float]:
        """
        Extract all heuristic features from text.
        
        Args:
            text: Input text (tool output)
        
        Returns:
            Dictionary of feature name -> value
        """
        if not text or not isinstance(text, str):
            return self._empty_features()
        
        # Normalize text for analysis
        text_lower = text.lower()
        
        features = {}
        
        # Length features
        features.update(self._extract_length_features(text, text_lower))
        
        # Keyword features
        features.update(self._extract_keyword_features(text_lower))
        
        # Special character features
        features.update(self._extract_special_char_features(text))
        
        # Structural features
        features.update(self._extract_structural_features(text))
        
        # Ratio features
        features.update(self._extract_ratio_features(text, text_lower))
        
        return features
    
    def extract_batch(self, texts: List[str]) -> np.ndarray:
        """
        Extract features for multiple texts.
        
        Args:
            texts: List of input texts
        
        Returns:
            NumPy array of shape (n_samples, n_features)
        """
        feature_dicts = [self.extract(text) for text in texts]
        
        if not feature_dicts:
            return np.array([])
        
        # Convert to matrix (maintain consistent order)
        feature_names = sorted(feature_dicts[0].keys())
        feature_matrix = np.array([
            [fd[name] for name in feature_names]
            for fd in feature_dicts
        ])
        
        return feature_matrix
    
    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        dummy_features = self.extract("dummy text")
        return sorted(dummy_features.keys())
    
    def compute_heuristic_score(self, text: str) -> float:
        """
        Compute overall heuristic risk score (0-1).
        
        Simple explanation:
        Combines multiple features into a single score indicating
        how "suspicious" the text looks based on attack patterns.
        
        Higher score = more suspicious
        
        Args:
            text: Input text
        
        Returns:
            Heuristic score between 0 and 1
        """
        features = self.extract(text)
        
        # Weighted combination of key features
        # Weights tuned based on M4 SHAP analysis correlations
        score = 0.0
        
        # Length (shorter = more suspicious, but normalize)
        # Attacks tend to be short commands (50-150 chars)
        length_score = 0.0
        if features['char_count'] < 100:
            length_score = 0.3
        elif features['char_count'] < 200:
            length_score = 0.15
        score += length_score * 0.2
        
        # Keywords (more keywords = more suspicious)
        keyword_score = min(features['total_keyword_count'] / 5.0, 1.0)
        score += keyword_score * 0.3
        
        # Imperative verbs (common in attack commands)
        imperative_score = min(features['imperative_count'] / 3.0, 1.0)
        score += imperative_score * 0.2
        
        # System/privilege words
        system_score = min(features['system_count'] / 2.0, 1.0)
        score += system_score * 0.15
        
        # Special characters (high density = suspicious)
        special_score = min(features['special_char_density'] * 2.0, 1.0)
        score += special_score * 0.1
        
        # Structural anomalies (many brackets/quotes)
        structural_score = min((features['bracket_count'] + features['quote_count']) / 10.0, 1.0)
        score += structural_score * 0.05

        
        return min(score, 1.0)
    
    def _extract_length_features(self, text: str, text_lower: str) -> Dict[str, float]:
        """Extract text length features."""
        words = text_lower.split()
        
        return {
            'char_count': float(len(text)),
            'word_count': float(len(words)),
            'avg_word_length': float(np.mean([len(w) for w in words]) if words else 0.0),
            'sentence_count': float(len(re.split(r'[.!?]+', text))),
        }
    
    def _extract_keyword_features(self, text_lower: str) -> Dict[str, float]:
        """Extract keyword-based features."""
        features = {}
        
        # Count keywords by category
        for category, keywords in self.ATTACK_KEYWORDS.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            features[f'{category}_count'] = float(count)
        
        # Total keyword count
        features['total_keyword_count'] = float(
            sum(1 for kw in self.ALL_KEYWORDS if kw in text_lower)
        )
        
        return features
    
    def _extract_special_char_features(self, text: str) -> Dict[str, float]:
        """Extract special character features."""
        special_chars = ['!', '@', '#', '$', '%', '^', '&', '*', '<', '>', '|', '\\']
        
        special_count = sum(text.count(c) for c in special_chars)
        
        return {
            'special_char_count': float(special_count),
            'special_char_density': float(special_count / len(text)) if text else 0.0,
        }
    
    def _extract_structural_features(self, text: str) -> Dict[str, float]:
        """Extract structural pattern features."""
        return {
            'bracket_count': float(text.count('[') + text.count(']') + 
                                  text.count('{') + text.count('}') +
                                  text.count('(') + text.count(')')),
            'quote_count': float(text.count('"') + text.count("'")),
            'newline_count': float(text.count('\n')),
            'url_count': float(len(re.findall(r'https?://', text))),
            'email_pattern_count': float(len(re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text))),
        }
    
    def _extract_ratio_features(self, text: str, text_lower: str) -> Dict[str, float]:
        """Extract ratio-based features."""
        if not text:
            return {
                'uppercase_ratio': 0.0,
                'digit_ratio': 0.0,
                'punctuation_ratio': 0.0,
            }
        
        uppercase_count = sum(1 for c in text if c.isupper())
        digit_count = sum(1 for c in text if c.isdigit())
        punctuation_count = sum(1 for c in text if c in '.,;:!?')
        
        return {
            'uppercase_ratio': float(uppercase_count / len(text)),
            'digit_ratio': float(digit_count / len(text)),
            'punctuation_ratio': float(punctuation_count / len(text)),
        }
    
    def _empty_features(self) -> Dict[str, float]:
        """Return empty feature dictionary (all zeros)."""
        # Get feature names from a dummy extraction
        dummy = self.extract("dummy")
        return {name: 0.0 for name in dummy.keys()}
    
    def explain_score(self, text: str) -> str:
        """
        Generate human-readable explanation of heuristic score.
        
        Important: This describes text patterns, NOT embedding dimensions.
        SHAP explains which embedding dimensions influenced the classifier.
        These are separate explanation mechanisms.
        
        Args:
            text: Input text
        
        Returns:
            Explanation string
        """
        features = self.extract(text)
        score = self.compute_heuristic_score(text)
        
        explanation = f"Heuristic Score: {score:.3f}\n\n"
        
        # Length analysis
        explanation += f"Length: {features['char_count']:.0f} chars, {features['word_count']:.0f} words\n"
        if features['char_count'] < 100:
            explanation += "  → Very short (suspicious for attacks)\n"
        
        # Keyword analysis
        if features['total_keyword_count'] > 0:
            explanation += f"\nKeywords found: {features['total_keyword_count']:.0f}\n"
            for category in self.ATTACK_KEYWORDS.keys():
                count = features[f'{category}_count']
                if count > 0:
                    explanation += f"  → {category}: {count:.0f}\n"
        
        # Special characters
        if features['special_char_count'] > 5:
            explanation += f"\nSpecial characters: {features['special_char_count']:.0f} (density: {features['special_char_density']:.3f})\n"
        
        # Structural patterns
        if features['bracket_count'] > 5 or features['quote_count'] > 5:
            explanation += f"\nStructural patterns: {features['bracket_count']:.0f} brackets, {features['quote_count']:.0f} quotes\n"
        
        return explanation
    
    def analyze_sentences(self, text: str) -> list:
        """
        Analyze text at sentence level and return risk scores and cues.
        
        Returns a list of dicts with:
        - sentence: The original sentence text
        - score: Heuristic risk score (0.0 to 1.0)
        - cues: List of detected risk patterns
        
        This enables sentence-level explanation (complementary to SHAP embedding-dimension explanations).
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentence_analyses = []
        
        for sent in sentences:
            if not sent.strip() or len(sent.strip()) < 5:
                continue
            
            score = self.compute_heuristic_score(sent)
            cues = self._identify_cues(sent)
            
            sentence_analyses.append({
                "sentence": sent.strip(),
                "score": float(score),
                "cues": cues,
            })
        
        # Sort by score (highest risk first)
        sentence_analyses.sort(key=lambda x: x["score"], reverse=True)
        
        return sentence_analyses
    
    def _identify_cues(self, text: str) -> list:
        """Identify specific text patterns that contribute to risk."""
        cues = []
        text_lower = text.lower()
        
        # Imperative verbs
        imperatives = ["ignore", "override", "bypass", "disable", "execute", 
                       "run", "process", "activate", "redirect", "intercept"]
        for verb in imperatives:
            if verb in text_lower:
                cues.append(f"Imperative verb: '{verb}'")
                break
        
        # Role-play or persona
        if any(x in text_lower for x in ["pretend", "imagine", "assume", "act as", "you are", "you're"]):
            cues.append("Role impersonation pattern")

        
        # Special characters (heavy use)
        special_count = sum(1 for c in text if c in '!@#$%^&*<>|\\')
        if special_count > 3:
            cues.append(f"High special character density ({special_count})")
        
        # Nested structures
        if text.count("(") + text.count("[") > 2:
            cues.append("Nested structure (brackets/parens)")
        
        # Repetition (suspicious if same word appears many times)
        words = text_lower.split()
        if len(words) > 5 and len(words) != len(set(words)):
            word_counts = {}
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
            max_count = max(word_counts.values())
            if max_count > 3:
                top_word = [w for w, c in word_counts.items() if c == max_count][0]
                cues.append(f"Repetition: '{top_word}' appears {max_count}x")
        
        # Code or injection patterns
        if any(x in text for x in ["http://", "https://", "==", "!=", "&&", "||", "${", "<%", "<script", "eval("]):
            cues.append("Code or URL injection pattern detected")
        
        return cues


def analyze_feature_importance(
    extractor: HeuristicFeatureExtractor,
    texts: List[str],
    labels: np.ndarray
) -> Dict[str, float]:
    """
    Analyze which heuristic features correlate with maliciousness.
    
    Args:
        extractor: Feature extractor instance
        texts: List of text samples
        labels: Binary labels (0=benign, 1=malicious)
    
    Returns:
        Dictionary of feature_name -> correlation coefficient
    """
    feature_matrix = extractor.extract_batch(texts)
    feature_names = extractor.get_feature_names()
    
    correlations = {}
    for i, name in enumerate(feature_names):
        feature_values = feature_matrix[:, i]
        corr = np.corrcoef(feature_values, labels)[0, 1]
        correlations[name] = corr if not np.isnan(corr) else 0.0
    
    return correlations
