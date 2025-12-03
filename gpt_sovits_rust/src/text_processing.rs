use anyhow::Result;
use regex::Regex;
use std::collections::HashMap;

/// Language enum for supported languages
#[derive(Debug, Clone, PartialEq)]
pub enum Language {
    Chinese,
    English,
    Japanese,
    Korean,
    Cantonese,
    Mixed,
}

impl std::str::FromStr for Language {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "zh" | "chinese" | "中文" => Ok(Language::Chinese),
            "en" | "english" | "英文" => Ok(Language::English),
            "ja" | "japanese" | "日文" => Ok(Language::Japanese),
            "ko" | "korean" | "韩文" => Ok(Language::Korean),
            "yue" | "cantonese" | "粤语" => Ok(Language::Cantonese),
            "auto" | "mixed" | "多语种混合" => Ok(Language::Mixed),
            _ => Err(format!("Unknown language: {}", s)),
        }
    }
}

impl ToString for Language {
    fn to_string(&self) -> String {
        match self {
            Language::Chinese => "zh".to_string(),
            Language::English => "en".to_string(),
            Language::Japanese => "ja".to_string(),
            Language::Korean => "ko".to_string(),
            Language::Cantonese => "yue".to_string(),
            Language::Mixed => "auto".to_string(),
        }
    }
}

/// Text cleaner and preprocessor
pub struct TextProcessor {
    punctuation: Vec<char>,
    lang_segmenter: LangSegmenter,
}

impl TextProcessor {
    pub fn new() -> Self {
        Self {
            punctuation: vec!['!', '?', '…', ',', '.', '-', ' '],
            lang_segmenter: LangSegmenter::new(),
        }
    }

    /// Clean text by removing or normalizing certain characters
    pub fn clean_text(&self, text: &str) -> String {
        // Remove extra whitespace
        let cleaned = text.trim();
        
        // Normalize punctuation
        let mut result = String::new();
        for c in cleaned.chars() {
            if self.punctuation.contains(&c) {
                result.push(c);
            } else if c.is_alphanumeric() || c.is_whitespace() {
                result.push(c);
            } else {
                // For non-alphanumeric, non-punctuation characters, 
                // try to preserve them if they're part of valid text
                result.push(c);
            }
        }
        
        result
    }

    /// Segment text by language
    pub fn segment_by_language(&self, text: &str) -> Result<Vec<(String, Language)>> {
        self.lang_segmenter.segment_text(text)
    }

    /// Tokenize text for model input
    pub fn tokenize(&self, text: &str, language: &Language) -> Result<Vec<i32>> {
        // In a real implementation, this would use proper tokenization
        // based on the language and model requirements
        
        match language {
            Language::Chinese => self.tokenize_chinese(text),
            Language::English => self.tokenize_english(text),
            Language::Japanese => self.tokenize_japanese(text),
            Language::Korean => self.tokenize_korean(text),
            Language::Cantonese => self.tokenize_cantonese(text),
            Language::Mixed => {
                // For mixed language, segment first then tokenize each segment
                let segments = self.segment_by_language(text)?;
                let mut tokens = Vec::new();
                for (segment_text, segment_lang) in segments {
                    tokens.extend(self.tokenize(&segment_text, &segment_lang)?);
                }
                Ok(tokens)
            }
        }
    }

    fn tokenize_chinese(&self, text: &str) -> Result<Vec<i32>> {
        // Simplified Chinese tokenization
        // In practice, this would use a proper Chinese tokenizer
        let chars: Vec<char> = text.chars().collect();
        let mut tokens = Vec::new();
        
        for c in chars {
            // Convert character to a simple ID (in practice, use a proper vocab)
            let id = c as u32 as i32;
            tokens.push(id);
        }
        
        Ok(tokens)
    }

    fn tokenize_english(&self, text: &str) -> Result<Vec<i32>> {
        // Simplified English tokenization
        // In practice, this would use a proper tokenizer like BPE
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut tokens = Vec::new();
        
        for word in words {
            // Convert word to a simple ID (in practice, use a proper vocab)
            let id = word.chars().map(|c| c as u32).sum::<u32>() as i32;
            tokens.push(id);
        }
        
        Ok(tokens)
    }

    fn tokenize_japanese(&self, text: &str) -> Result<Vec<i32>> {
        // Simplified Japanese tokenization
        let chars: Vec<char> = text.chars().collect();
        let mut tokens = Vec::new();
        
        for c in chars {
            let id = c as u32 as i32;
            tokens.push(id);
        }
        
        Ok(tokens)
    }

    fn tokenize_korean(&self, text: &str) -> Result<Vec<i32>> {
        // Simplified Korean tokenization
        let chars: Vec<char> = text.chars().collect();
        let mut tokens = Vec::new();
        
        for c in chars {
            let id = c as u32 as i32;
            tokens.push(id);
        }
        
        Ok(tokens)
    }

    fn tokenize_cantonese(&self, text: &str) -> Result<Vec<i32>> {
        // Simplified Cantonese tokenization
        let chars: Vec<char> = text.chars().collect();
        let mut tokens = Vec::new();
        
        for c in chars {
            let id = c as u32 as i32;
            tokens.push(id);
        }
        
        Ok(tokens)
    }
}

/// Language segmenter to identify language boundaries in mixed text
struct LangSegmenter {
    chinese_regex: Regex,
    english_regex: Regex,
    japanese_regex: Regex,
    korean_regex: Regex,
}

impl LangSegmenter {
    fn new() -> Self {
        Self {
            chinese_regex: Regex::new(r"[\u4e00-\u9fff]+").unwrap(),
            english_regex: Regex::new(r"[a-zA-Z\s]+").unwrap(),
            japanese_regex: Regex::new(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]+").unwrap(),
            korean_regex: Regex::new(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]+").unwrap(),
        }
    }

    fn segment_text(&self, text: &str) -> Result<Vec<(String, Language)>> {
        let mut segments = Vec::new();
        
        // This is a simplified implementation
        // In practice, you'd want more sophisticated language detection
        let mut current_pos = 0;
        let chars: Vec<char> = text.chars().collect();
        
        while current_pos < chars.len() {
            let start = current_pos;
            
            // Determine the language of the current character
            let lang = if is_chinese_char(chars[current_pos]) {
                Language::Chinese
            } else if chars[current_pos].is_ascii_alphabetic() {
                Language::English
            } else if is_japanese_char(chars[current_pos]) {
                Language::Japanese
            } else if is_korean_char(chars[current_pos]) {
                Language::Korean
            } else {
                // Default to Chinese for unknown characters
                Language::Chinese
            };
            
            // Extend the segment while characters are of the same language
            while current_pos < chars.len() && 
                  ((lang == Language::Chinese && is_chinese_char(chars[current_pos])) ||
                   (lang == Language::English && chars[current_pos].is_ascii_alphabetic()) ||
                   (lang == Language::Japanese && is_japanese_char(chars[current_pos])) ||
                   (lang == Language::Korean && is_korean_char(chars[current_pos])) ||
                   // Include punctuation and spaces in the segment
                   chars[current_pos].is_whitespace() || 
                   ['!', '?', '…', ',', '.', '-', '、', '。', '，', '？', '！'].contains(&chars[current_pos])) {
                current_pos += 1;
            }
            
            let segment_text: String = chars[start..current_pos].iter().collect();
            segments.push((segment_text, lang));
        }
        
        Ok(segments)
    }
}

/// Helper functions for character detection
fn is_chinese_char(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn is_japanese_char(c: char) -> bool {
    ('\u{3040}'..='\u{309f}').contains(&c) ||  // Hiragana
    ('\u{30a0}'..='\u{30ff}').contains(&c) ||  // Katakana
    ('\u{4e00}'..='\u{9fff}').contains(&c)     // CJK Unified Ideographs
}

fn is_korean_char(c: char) -> bool {
    ('\u{ac00}'..='\u{d7af}').contains(&c) ||  // Hangul Syllables
    ('\u{1100}'..='\u{11ff}').contains(&c) ||  // Hangul Jamo
    ('\u{3130}'..='\u{318f}').contains(&c)     // Hangul Compatibility Jamo
}

/// Convert cleaned text to sequence of IDs
pub fn cleaned_text_to_sequence(text: &str, language: &Language) -> Result<Vec<i32>> {
    let processor = TextProcessor::new();
    processor.tokenize(text, language)
}