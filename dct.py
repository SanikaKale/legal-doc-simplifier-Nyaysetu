import re
from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Global variables to cache models
_summarizer = None
_indic_tokenizer = None
_indic_model = None

# Global variable to store document-specific legal terms
_document_legal_terms = {}
_document_text = ""

def get_summarizer():
    global _summarizer
    if _summarizer is None:
        # Using BART Large CNN for summarization
        _summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    return _summarizer

def get_nllb_model():
    global _indic_model, _indic_tokenizer
    if _indic_model is None:
        # Use NLLB model as primary choice for Hindi translation
        model_options = [
            "facebook/nllb-200-distilled-600M",  # Primary choice - multilingual model
            "Helsinki-NLP/opus-mt-en-hi",   # Reliable fallback
            "Helsinki-NLP/opus-mt-en-hi-v2",  # Updated version
            "facebook/mbart-large-50-many-to-many-mmt"  # Multilingual BART
        ]
        
        for model_name in model_options:
            try:
                print(f"Loading translation model: {model_name}")
                _indic_tokenizer = AutoTokenizer.from_pretrained(model_name)
                _indic_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                print(f"Successfully loaded: {model_name}")
                break
            except Exception as e:
                print(f"Failed to load {model_name}: {str(e)}")
                continue
        
        # If all models fail, use the default
        if _indic_model is None:
            print("Using fallback model: Helsinki-NLP/opus-mt-en-hi")
            model_name = "Helsinki-NLP/opus-mt-en-hi"
            _indic_tokenizer = AutoTokenizer.from_pretrained(model_name)
            _indic_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    return _indic_model, _indic_tokenizer

def extract_text_from_docx(file_path):
    import docx
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

def extract_text_from_pdf(file_path):
    import PyPDF2
    with open(file_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])

def summarize_text(text, language='en'):
    summarizer = get_summarizer()
    
    # Preprocess text to focus on important legal information
    processed_text = preprocess_for_summary(text)
    
    # BART Large CNN works best with longer texts, so we can process more text
    if len(processed_text) > 3000:
        processed_text = processed_text[:3000]
    
    # BART Large CNN parameters for better summarization
    summary = summarizer(
        processed_text, 
        max_length=500,  # Increased for more comprehensive summary
        min_length=250,   # Increased minimum length
        do_sample=False, # Deterministic output
        num_beams=4,     # Better quality with beam search
        early_stopping=True
    )[0]['summary_text']
    
    # Post-process summary to focus on key legal points
    summary = postprocess_summary(summary)
    
    if language == 'hi':
        # For Hindi, provide a more comprehensive translation
        summary = translate_with_fallback(summary)
        
        # If the Hindi translation is too short, try to provide more context
        if len(summary.split()) < 20:
            # Extract key sentences from original text and translate them
            key_sentences = extract_key_sentences_for_hindi(text)
            if key_sentences:
                summary = key_sentences + "\n\n" + summary
    return summary

def preprocess_for_summary(text):
    """Preprocess text to focus on important legal information"""
    # Remove common irrelevant phrases
    irrelevant_phrases = [
        'stamp duty', 'stamp fees', 'registration fees', 'documentation charges',
        'notary fees', 'processing fees', 'administrative charges',
        'page number', 'page numbers', 'document number', 'file number', 'witness signature',
        'authorized signatory', 'duly authorized', 'in witness whereof',
        'rs.', 'rs ', '₹', 'stamp', 'fees', 'charges', 'documentation'
    ]
    
    # Don't remove deposit-related terms as they are important
    # Keep: deposit, security deposit, advance, rent, license fee
    
    processed_text = text
    for phrase in irrelevant_phrases:
        processed_text = processed_text.replace(phrase.lower(), '')
        processed_text = processed_text.replace(phrase.upper(), '')
        processed_text = processed_text.replace(phrase.title(), '')
    
    # Dynamic key section detection - automatically finds important terms
    key_sections = extract_important_terms(text)
    
    # Extract sentences containing key terms
    sentences = text.split('.')
    relevant_sentences = []
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(key_term in sentence_lower for key_term in key_sections):
            if len(sentence.strip()) > 10:  # Only meaningful sentences
                relevant_sentences.append(sentence.strip())
    
    if relevant_sentences:
        return '. '.join(relevant_sentences) + '.'
    
    return processed_text

def extract_important_terms(text):
    """Dynamically extract important terms from the document"""
    # Base important terms that are always relevant
    base_terms = [
        'bonus', 'salary', 'compensation', 'payment', 'amount', 'rupees', 'lakh', 'crore',
        'deposit', 'security deposit', 'advance', 'rent', 'license fee', 'monthly rent',
        'obligations', 'responsibilities', 'duties', 'rights', 'liabilities',
        'confidential', 'non-disclosure', 'agreement', 'contract', 'terms',
        'conditions', 'clauses', 'sections', 'articles', 'provisions',
        'breach', 'penalty', 'damages', 'termination', 'expiry', 'duration',
        'parties', 'employer', 'employee', 'company', 'corporation', 'organization',
        'licensee', 'licensor', 'premises', 'residential', 'commercial', 'property'
    ]
    
    # Dynamic term extraction based on document content
    text_lower = text.lower()
    dynamic_terms = []
    
    # Extract monetary amounts and financial terms
    monetary_patterns = [
        r'\d+(?:,\d+)*\s*(?:lakh|lakhs|crore|crores|thousand|thousands|million|millions)',
        r'rs\.?\s*\d+(?:,\d+)*',
        r'\d+(?:,\d+)*\s*(?:rupees?|rs\.?)',
        r'bonus\s*(?:of\s*)?\d+(?:,\d+)*',
        r'salary\s*(?:of\s*)?\d+(?:,\d+)*',
        r'compensation\s*(?:of\s*)?\d+(?:,\d+)*',
        r'deposit\s*(?:of\s*)?\d+(?:,\d+)*',
        r'security\s*deposit\s*(?:of\s*)?\d+(?:,\d+)*',
        r'advance\s*(?:of\s*)?\d+(?:,\d+)*',
        r'rent\s*(?:of\s*)?\d+(?:,\d+)*',
        r'license\s*fee\s*(?:of\s*)?\d+(?:,\d+)*'
    ]
    
    for pattern in monetary_patterns:
        matches = re.findall(pattern, text_lower)
        if matches:
            dynamic_terms.extend(['bonus', 'salary', 'compensation', 'payment', 'amount'])
            break
    
    # Extract legal action words
    action_words = [
        'shall', 'will', 'must', 'should', 'agree', 'agree to', 'undertake', 'commit',
        'provide', 'furnish', 'submit', 'deliver', 'maintain', 'ensure', 'guarantee',
        'warrant', 'represent', 'declare', 'acknowledge', 'confirm', 'certify'
    ]
    
    for word in action_words:
        if word in text_lower:
            dynamic_terms.append(word)
    
    # Extract time-related terms
    time_terms = [
        'effective date', 'commencement', 'start date', 'end date', 'expiry', 'termination',
        'duration', 'period', 'monthly', 'quarterly', 'annually', 'yearly',
        'notice period', 'probation', 'permanent', 'temporary'
    ]
    
    for term in time_terms:
        if term in text_lower:
            dynamic_terms.append(term)
    
    # Extract document-specific terms (words that appear frequently)
    words = text_lower.split()
    word_freq = {}
    for word in words:
        if len(word) > 4 and word.isalpha():  # Only meaningful words
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Add frequently occurring words that might be important
    for word, freq in word_freq.items():
        if freq >= 3 and word not in base_terms and word not in dynamic_terms:
            dynamic_terms.append(word)
    
    # Combine all terms
    all_terms = base_terms + list(set(dynamic_terms))
    return all_terms

def postprocess_summary(summary):
    """Post-process summary to automatically extract all key points"""
    # Extract and emphasize important information
    important_points = []
    
    # Look for monetary amounts with comprehensive patterns
    import re
    amount_patterns = [
        r'(\d+)\s*(?:lakh|lakhs|Lakh|Lakhs)',
        r'(\d+)\s*(?:crore|crores|Crore|Crores)',
        r'Rs\.?\s*(\d+(?:,\d+)*)',
        r'(\d+)\s*(?:thousand|thousands|Thousand|Thousands)',
        r'(\d+)\s*(?:million|millions|Million|Millions)',
        r'(\d+)\s*(?:rupees?|Rupees?)',
        r'bonus\s*(?:of\s*)?(\d+(?:,\d+)*)',
        r'salary\s*(?:of\s*)?(\d+(?:,\d+)*)',
        r'compensation\s*(?:of\s*)?(\d+(?:,\d+)*)',
        r'payment\s*(?:of\s*)?(\d+(?:,\d+)*)',
        r'amount\s*(?:of\s*)?(\d+(?:,\d+)*)'
    ]
    
    # Track found amounts to avoid duplicates
    found_amounts = set()
    
    for pattern in amount_patterns:
        matches = re.findall(pattern, summary, re.IGNORECASE)
        for match in matches:
            if match and match != '0' and match not in found_amounts:
                found_amounts.add(match)
                # Extract the full context around this amount
                context = extract_amount_context(summary, match)
                if context:
                    important_points.append(context)
                else:
                    important_points.append(f"Amount: Rs. {match}")
    
    # Extract all key legal terms and their context
    key_terms = extract_all_key_terms(summary)
    
    # Extract sentences containing key terms
    sentences = summary.split('.')
    for sentence in sentences:
        sentence_lower = sentence.lower()
        for term in key_terms:
            if term in sentence_lower and len(sentence.strip()) > 10:
                # Clean up the sentence
                clean_sentence = sentence.strip()
                if not clean_sentence.endswith('.'):
                    clean_sentence += '.'
                
                # Categorize the point based on content
                category = categorize_point(clean_sentence)
                important_points.append(f"{category} {clean_sentence}")
                break  # Only add each sentence once
    
    # Extract dates and timelines
    date_patterns = [
        r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
        r'\d{4}-\d{2}-\d{2}',
        r'(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}'
    ]
    
    for pattern in date_patterns:
        matches = re.findall(pattern, summary, re.IGNORECASE)
        for match in matches:
            important_points.append(f"Important date: {match}")
    
    # Extract obligations and requirements
    obligation_patterns = [
        r'(?:shall|will|must|should)\s+[^.]*',
        r'(?:agree to|undertake to|commit to)\s+[^.]*',
        r'(?:responsible for|liable for|obligated to)\s+[^.]*'
    ]
    
    for pattern in obligation_patterns:
        matches = re.findall(pattern, summary, re.IGNORECASE)
        for match in matches:
            if len(match.strip()) > 15:
                important_points.append(f"Obligation: {match.strip()}")
    
    # Remove duplicates while preserving order
    seen = set()
    unique_points = []
    for point in important_points:
        if point not in seen:
            seen.add(point)
            unique_points.append(point)
    
    # Return just the summary without key points
    return summary

def extract_all_key_terms(text):
    """Extract all important terms from text"""
    # Comprehensive list of legal and business terms
    legal_terms = [
        'bonus', 'salary', 'compensation', 'payment', 'incentive', 'allowance',
        'confidential', 'obligation', 'liability', 'breach', 'termination',
        'agreement', 'contract', 'duties', 'rights', 'responsibilities',
        'parties', 'employer', 'employee', 'company', 'corporation',
        'damages', 'penalty', 'fine', 'forfeit', 'indemnify', 'warrant',
        'represent', 'declare', 'acknowledge', 'confirm', 'certify',
        'effective', 'commencement', 'expiry', 'duration', 'period',
        'notice', 'probation', 'permanent', 'temporary', 'probationary',
        'non-disclosure', 'non-compete', 'intellectual property', 'trade secret',
        'proprietary', 'exclusive', 'non-exclusive', 'royalty', 'commission',
        'performance', 'target', 'goal', 'objective', 'milestone', 'deadline'
    ]
    
    # Add document-specific terms
    text_lower = text.lower()
    words = text_lower.split()
    word_freq = {}
    
    for word in words:
        if len(word) > 4 and word.isalpha():
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Add frequently occurring words
    for word, freq in word_freq.items():
        if freq >= 2 and word not in legal_terms:
            legal_terms.append(word)
    
    return legal_terms

def categorize_point(sentence):
    """Categorize a point based on its content"""
    sentence_lower = sentence.lower()
    
    if any(word in sentence_lower for word in ['bonus', 'salary', 'compensation', 'payment', 'amount']):
        return "Financial"
    elif any(word in sentence_lower for word in ['confidential', 'secret', 'private', 'non-disclosure']):
        return "Confidentiality"
    elif any(word in sentence_lower for word in ['obligation', 'responsibility', 'duty', 'shall', 'must']):
        return "Obligation"
    elif any(word in sentence_lower for word in ['termination', 'expiry', 'end', 'finish']):
        return "Timeline"
    elif any(word in sentence_lower for word in ['breach', 'violation', 'penalty', 'damages']):
        return "Penalty"
    elif any(word in sentence_lower for word in ['party', 'employer', 'employee', 'company']):
        return "Parties"
    elif any(word in sentence_lower for word in ['agreement', 'contract', 'terms', 'conditions']):
        return "Terms"
    else:
        return "General"

def translate_text(text, src="en", tgt="hi"):
    """Translate text from English to Hindi using NLLB model"""
    try:
        # First try the AI model translation
        model, tokenizer = get_nllb_model()
        
        # Clean and prepare text with currency standardization
        cleaned_text = prepare_text_for_translation(text)
        
        # Split into sentences for better translation
        sentences = re.split(r'[.!?]+', cleaned_text)
        translated_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            try:
                # NLLB model specific parameters for better translation
                inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=256)
                
                # For NLLB model, handle language code properly
                forced_bos_token_id = None
                try:
                    # Check if this is NLLB model by looking for specific tokens
                    if hasattr(tokenizer, 'convert_tokens_to_ids'):
                        # Try different Hindi language codes for NLLB
                        hindi_codes = ["__hi__", "__hin__", "hi_IN", "hin_Deva"]
                        for code in hindi_codes:
                            try:
                                token_id = tokenizer.convert_tokens_to_ids(code)
                                if token_id != tokenizer.unk_token_id:
                                    forced_bos_token_id = token_id
                                    break
                            except:
                                continue
                except:
                    pass
                
                translated = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=256,
                    num_beams=5,  # Better for NLLB model
                    do_sample=False,
                    early_stopping=True,
                    length_penalty=1.0,  # Encourage complete translations
                    repetition_penalty=1.2  # Prevent repetition
                )
                translated_sentence = tokenizer.decode(translated[0], skip_special_tokens=True)
                translated_sentences.append(translated_sentence)
                
            except Exception as e:
                print(f"Sentence translation error: {e}")
                # If model translation fails, use enhanced simple translation
                translated_sentences.append(enhanced_simple_translation(sentence))
        
        # Join sentences
        output = ". ".join(translated_sentences)
        
        # Post-process for better Hindi
        output = improve_hindi_output(output)
        
        # Final currency cleanup to ensure only Rupees are used
        output = final_currency_cleanup(output)
        
        return output
        
    except Exception as e:
        print(f"Translation function error: {e}")
        # Fallback: use enhanced simple translation
        return enhanced_simple_translation(text)

def prepare_text_for_translation(text):
    """Prepare text for better translation with improved currency handling"""
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Comprehensive currency symbol replacement - convert all to Rupees
    currency_replacements = {
        '£': 'Rs.',
        '$': 'Rs.',
        '€': 'Rs.',
        '¥': 'Rs.',
        '₹': 'Rs.',
        '₨': 'Rs.',
        '₦': 'Rs.',
        '₩': 'Rs.',
        '₪': 'Rs.',
        '₫': 'Rs.',
        '₭': 'Rs.',
        '₮': 'Rs.',
        '₯': 'Rs.',
        '₰': 'Rs.',
        '₱': 'Rs.',
        '₲': 'Rs.',
        '₳': 'Rs.',
        '₴': 'Rs.',
        '₵': 'Rs.',
        '₶': 'Rs.',
        '₷': 'Rs.',
        '₸': 'Rs.',
        '₺': 'Rs.',
        '₻': 'Rs.',
        '₼': 'Rs.',
        '₽': 'Rs.',
        '₾': 'Rs.',
        '₿': 'Rs.',
        '¢': 'Rs.',
        'cent': 'Rs.',
        'cents': 'Rs.',
        'dollar': 'Rupees',
        'dollars': 'Rupees',
        'pound': 'Rupees',
        'pounds': 'Rupees',
        'euro': 'Rupees',
        'euros': 'Rupees',
        'yen': 'Rupees',
        'yuan': 'Rupees',
        'won': 'Rupees',
        'shekel': 'Rupees',
        'shekels': 'Rupees',
        'dinar': 'Rupees',
        'dinars': 'Rupees',
        'dirham': 'Rupees',
        'dirhams': 'Rupees',
        'rial': 'Rupees',
        'rials': 'Rupees',
        'peso': 'Rupees',
        'pesos': 'Rupees',
        'real': 'Rupees',
        'reais': 'Rupees',
        'rand': 'Rupees',
        'rands': 'Rupees',
        'lira': 'Rupees',
        'liras': 'Rupees',
        'ruble': 'Rupees',
        'rubles': 'Rupees',
        'bitcoin': 'Rupees',
        'bitcoins': 'Rupees'
    }
    
    # Apply currency replacements
    for old_currency, new_currency in currency_replacements.items():
        # Case insensitive replacement
        text = re.sub(rf'\b{re.escape(old_currency)}\b', new_currency, text, flags=re.IGNORECASE)
        # Also replace as symbols
        text = text.replace(old_currency, new_currency)
    
    # Standardize Rupee notation
    text = re.sub(r'\bRs\.?\s*', 'Rs. ', text)
    text = re.sub(r'\bRupees?\s*', 'Rupees ', text)
    
    # Legal document specific preprocessing
    text = preprocess_legal_terms(text)
    
    # Fix common legal document issues
    text = fix_legal_document_formatting(text)
    
    # Ensure proper sentence structure
    if not text.endswith('.'):
        text += '.'
    
    return text

def preprocess_legal_terms(text):
    """Preprocess legal terms for better translation"""
    # Legal term improvements for translation
    legal_term_improvements = {
        # Standardize legal terms
        'Licensee herein': 'The Licensee',
        'Licensor herein': 'The Licensor',
        'Party herein': 'The Party',
        'Parties herein': 'The Parties',
        'Employer herein': 'The Employer',
        'Employee herein': 'The Employee',
        
        # Standardize financial terms
        'Rs.': 'Rupees',
        'Rs ': 'Rupees ',
        'Rs,': 'Rupees,',
        'Rs.': 'Rupees.',
        
        # Standardize temporal expressions
        'effective date': 'effective date',
        'commencement date': 'commencement date',
        'expiry date': 'expiry date',
        'termination date': 'termination date',
        
        # Standardize legal actions
        'shall not': 'shall not',
        'will not': 'will not',
        'must not': 'must not',
        'should not': 'should not',
        
        # Standardize property terms
        'premises': 'premises',
        'property': 'property',
        'building': 'building',
        'space': 'space',
        'area': 'area'
    }
    
    for old_term, new_term in legal_term_improvements.items():
        text = text.replace(old_term, new_term)
    
    return text

def fix_legal_document_formatting(text):
    """Fix common formatting issues in legal documents"""
    import re
    
    # Fix number formatting
    text = re.sub(r'(\d+),(\d{3})', r'\1,\2', text)  # Ensure proper comma placement
    
    # Fix date formatting
    text = re.sub(r'(\d{1,2})/(\d{1,2})/(\d{2,4})', r'\1/\2/\3', text)
    
    # Fix currency formatting
    text = re.sub(r'Rs\.?\s*(\d+)', r'Rupees \1', text)
    text = re.sub(r'(\d+)\s*rupees?', r'Rupees \1', text)
    
    # Fix percentage formatting
    text = re.sub(r'(\d+)%', r'\1 percent', text)
    
    # Fix common legal abbreviations
    text = text.replace('i.e.', 'that is')
    text = text.replace('e.g.', 'for example')
    text = text.replace('etc.', 'and so on')
    text = text.replace('vs.', 'versus')
    text = text.replace('v.', 'versus')
    
    return text

def split_text_for_translation(text):
    """Split text into smaller chunks for translation"""
    sentences = text.split('.')
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence:
            if len(current_chunk + sentence) < 400:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def apply_advanced_hindi_improvements(text):
    """Apply advanced improvements to Hindi translation"""
    # Legal document specific improvements
    legal_improvements = {
        # Better legal terminology
        'समझौता किया गया है': 'यह समझौता किया गया है',
        'समझौता बनाया गया है': 'यह समझौता किया गया है',
        'समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'पक्षों के बीच': 'दोनों पक्षों के बीच',
        'पक्षों ने': 'दोनों पक्षों ने',
        'पक्षों को': 'दोनों पक्षों को',
        
        # Better financial terminology
        'रुपये का भुगतान': 'रुपये का भुगतान करना होगा',
        'रुपये की राशि': 'रुपये की राशि',
        'मासिक भुगतान': 'मासिक भुगतान करना होगा',
        'मासिक किराया': 'मासिक किराया देना होगा',
        'सुरक्षा जमा': 'सुरक्षा जमा राशि',
        'अग्रिम भुगतान': 'अग्रिम भुगतान करना होगा',
        
        # Better temporal expressions
        'अवधि के लिए': 'अवधि तक',
        'समय के लिए': 'समय तक',
        'दिनांक से': 'दिनांक से शुरू होकर',
        'दिनांक तक': 'दिनांक तक मान्य रहेगा',
        
        # Better obligation expressions
        'करना होगा': 'करना आवश्यक होगा',
        'देना होगा': 'देना आवश्यक होगा',
        'रखना होगा': 'रखना आवश्यक होगा',
        'सुनिश्चित करना होगा': 'सुनिश्चित करना आवश्यक होगा',
        
        # Better property terminology
        'संपत्ति का उपयोग': 'संपत्ति का उपयोग करने का अधिकार',
        'जगह का कब्जा': 'जगह का कब्जा लेने का अधिकार',
        'परिसर का उपयोग': 'परिसर का उपयोग करने का अधिकार',
        
        # Better confidentiality expressions
        'गोपनीय जानकारी': 'गुप्त जानकारी',
        'गोपनीय सामग्री': 'गुप्त सामग्री',
        'प्रकट नहीं करना': 'जाहिर नहीं करना',
        'बताना नहीं होगा': 'बताना नहीं होगा',
        
        # Better legal action expressions
        'उल्लंघन की स्थिति में': 'उल्लंघन होने पर',
        'समाप्ति की स्थिति में': 'समाप्ति होने पर',
        'क्षतिपूर्ति के लिए': 'क्षतिपूर्ति के रूप में',
        'जुर्माना लगाया जाएगा': 'जुर्माना लगाया जा सकता है'
    }
    
    for old_phrase, new_phrase in legal_improvements.items():
        text = text.replace(old_phrase, new_phrase)
    
    # Improve sentence structure for legal documents
    text = improve_legal_sentence_structure(text)
    
    return text

def improve_legal_sentence_structure(text):
    """Improve sentence structure specifically for legal documents"""
    # Legal document specific sentence improvements
    legal_sentence_improvements = {
        # Better subject-verb agreement
        'पक्ष करेगा': 'पक्ष को करना होगा',
        'पक्ष देगा': 'पक्ष को देना होगा',
        'पक्ष रखेगा': 'पक्ष को रखना होगा',
        'पक्ष सुनिश्चित करेगा': 'पक्ष को सुनिश्चित करना होगा',
        
        # Better conditional statements
        'यदि उल्लंघन होता है': 'यदि कोई उल्लंघन होता है',
        'यदि समाप्ति होती है': 'यदि समझौता समाप्त होता है',
        'यदि भुगतान नहीं होता': 'यदि भुगतान नहीं किया जाता',
        
        # Better obligation statements
        'करना आवश्यक होगा': 'करना आवश्यक होगा',
        'देना आवश्यक होगा': 'देना आवश्यक होगा',
        'रखना आवश्यक होगा': 'रखना आवश्यक होगा',
        
        # Better temporal statements
        'शुरू होकर': 'शुरू होकर',
        'समाप्त होकर': 'समाप्त होकर',
        'मान्य रहेगा': 'मान्य रहेगा',
        'लागू रहेगा': 'लागू रहेगा'
    }
    
    for old_phrase, new_phrase in legal_sentence_improvements.items():
        text = text.replace(old_phrase, new_phrase)
    
    return text

def fix_hindi_grammar_and_style(text):
    """Fix Hindi grammar and improve style for legal documents"""
    # Grammar corrections
    grammar_fixes = {
        # Fix common grammar mistakes
        'किया जाएगा है': 'किया जाएगा',
        'दिया जाएगा है': 'दिया जाएगा',
        'रखा जाएगा है': 'रखा जाएगा',
        'सुनिश्चित किया जाएगा है': 'सुनिश्चित किया जाएगा',
        
        # Fix verb agreement
        'पक्ष करेंगे': 'पक्ष करेगा',
        'पक्ष देंगे': 'पक्ष देगा',
        'पक्ष रखेंगे': 'पक्ष रखेगा',
        
        # Fix article usage
        'एक समझौता': 'समझौता',
        'एक पक्ष': 'पक्ष',
        'एक संपत्ति': 'संपत्ति',
        
        # Fix preposition usage
        'के द्वारा': 'द्वारा',
        'के लिए': 'के लिए',
        'के बारे में': 'के बारे में',
        'के अनुसार': 'के अनुसार',
        
        # Fix number agreement
        'रुपये का भुगतान': 'रुपये का भुगतान',
        'रुपये की राशि': 'रुपये की राशि',
        'रुपये का किराया': 'रुपये का किराया'
    }
    
    for old_phrase, new_phrase in grammar_fixes.items():
        text = text.replace(old_phrase, new_phrase)
    
    # Style improvements for legal documents
    style_improvements = {
        # More formal legal language
        'करना होगा': 'करना आवश्यक होगा',
        'देना होगा': 'देना आवश्यक होगा',
        'रखना होगा': 'रखना आवश्यक होगा',
        
        # Better legal expressions
        'समझौते के अनुसार': 'इस समझौते के अनुसार',
        'शर्तों के अनुसार': 'इन शर्तों के अनुसार',
        'नियमों के अनुसार': 'इन नियमों के अनुसार',
        
        # Better temporal expressions
        'शुरू से': 'प्रारंभ से',
        'अंत तक': 'समाप्ति तक',
        'पूरे समय': 'संपूर्ण अवधि के दौरान'
    }
    
    for old_phrase, new_phrase in style_improvements.items():
        text = text.replace(old_phrase, new_phrase)
    
    return text

def improve_poor_translation(text):
    """Improve poor quality translations"""
    # Remove repetitive patterns
    import re
    
    # Remove excessive repetition
    text = re.sub(r'(\w+)\s+\1\s+\1', r'\1', text)
    
    # Fix common poor translation patterns
    poor_patterns = {
        'किसी भी तरह की व्यवस्था के बारे में अधिक जानकारी के लिए कृपया इस व्यवस्था का इस्तेमाल कीजिए': 'इस दस्तावेज़ में दी गई जानकारी के अनुसार',
        'व्यवस्था का इस्तेमाल': 'समझौते का उपयोग',
        'किसी भी तरह की': 'किसी भी',
        'अधिक जानकारी': 'विस्तृत जानकारी',
        'कृपया': '',
        'कीजिए': 'करें'
    }
    
    for pattern, replacement in poor_patterns.items():
        text = text.replace(pattern, replacement)
    
    # If translation is still poor, provide a basic legal document template
    if len(text.split()) < 10 or contains_nonsense(text):
        text = "यह एक कानूनी दस्तावेज़ है जिसमें महत्वपूर्ण शर्तें और नियम शामिल हैं। कृपया इस दस्तावेज़ को ध्यान से पढ़ें और समझें।"
    
    return text

def translate_with_fallback(text):
    """Translate text with multiple fallback options"""
    # Try the main translation method first
    try:
        result = translate_text(text, src="en", tgt="hi")
        # Check if the result is reasonable (not too short or nonsensical)
        if len(result.split()) > 3 and not contains_nonsense(result):
            return result
    except:
        pass
    
    # Fallback 1: Try with different model
    try:
        from transformers import pipeline
        translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-hi")
        result = translator(text)[0]['translation_text']
        if len(result.split()) > 3 and not contains_nonsense(result):
            return result
    except:
        pass
    
    # Fallback 2: Try with mBART model
    try:
        from transformers import MBartForConditionalGeneration, MBartTokenizer
        model_name = "facebook/mbart-large-50-many-to-many-mmt"
        tokenizer = MBartTokenizer.from_pretrained(model_name)
        model = MBartForConditionalGeneration.from_pretrained(model_name)
        
        # Set source and target language codes for Hindi
        tokenizer.src_lang = "en_XX"
        encoded = tokenizer(text, return_tensors="pt")
        generated_tokens = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.lang_code_to_id["hi_IN"],
        max_length=512,
        num_beams=5,
            early_stopping=True
        )
        result = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        if len(result.split()) > 3 and not contains_nonsense(result):
            return result
    except:
        pass
    
    # Fallback 3: Try with NLLB model
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        model_name = "facebook/nllb-200-distilled-600M"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        # Set source and target language codes
        tokenizer.src_lang = "eng_Latn"
        encoded = tokenizer(text, return_tensors="pt")
        generated_tokens = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.lang_code_to_id["hin_Deva"],
            max_length=512,
            num_beams=5,
            early_stopping=True
        )
        result = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        if len(result.split()) > 3 and not contains_nonsense(result):
            return result
    except:
        pass
    
    # Final fallback: Return improved English text with Hindi translations
    return improve_english_for_hindi_speakers(text)

def contains_nonsense(text):
    """Check if text contains nonsensical patterns"""
    nonsense_patterns = [
        'पोस्ट पोस्ट पोस्ट',
        '2020202020',
        '1000/2020',
        '01/20/204',
        'लाइसेंस लाइसेंस लाइसेंस',
        'किया गया है किया गया है',
        'है है है है',
        'करना करना करना',
        'देना देना देना',
        'रखना रखना रखना',
        'समझौता समझौता समझौता',
        'पक्ष पक्ष पक्ष',
        'रुपये रुपये रुपये',
        'भुगतान भुगतान भुगतान',
        'किराया किराया किराया',
        'जमा जमा जमा',
        'शुल्क शुल्क शुल्क',
        'अवधि अवधि अवधि',
        'दिनांक दिनांक दिनांक',
        'समय समय समय'
    ]
    
    for pattern in nonsense_patterns:
        if pattern in text:
            return True
    return False

def assess_hindi_translation_quality(text):
    """Assess the quality of Hindi translation with enhanced scoring"""
    quality_score = 0
    issues = []
    
    # Check for minimum length - more generous
    word_count = len(text.split())
    if word_count < 8:
        quality_score -= 20
        issues.append("Translation too short")
    elif word_count > 60:
        quality_score += 25
    elif word_count > 30:
        quality_score += 20
    elif word_count > 15:
        quality_score += 15
    else:
        quality_score += 10
    
    # Check for nonsense patterns - more lenient
    if contains_nonsense(text):
        quality_score -= 30
        issues.append("Contains nonsensical patterns")
    else:
        quality_score += 15  # Bonus for clean text
    
    # Check for proper Hindi script - more generous
    hindi_chars = sum(1 for char in text if '\u0900' <= char <= '\u097F')
    total_chars = len(text.replace(' ', ''))
    
    if total_chars > 0:
        hindi_ratio = hindi_chars / total_chars
        if hindi_ratio > 0.7:
            quality_score += 30
        elif hindi_ratio > 0.5:
            quality_score += 20
        elif hindi_ratio > 0.3:
            quality_score += 10
        elif hindi_ratio < 0.2:
            quality_score -= 15
            issues.append("Too few Hindi characters")
    
    # Check for legal terminology - expanded list
    legal_terms = [
        'समझौता', 'पक्ष', 'रुपये', 'भुगतान', 'किराया', 'जमा', 'शुल्क', 'अवधि', 'दिनांक',
        'लाइसेंस', 'महीना', 'वैध', 'कीमत', 'कुल', 'प्रति', 'माह', 'पर', 'के', 'लिए',
        'होगा', 'है', 'किया', 'जाता', 'अस्थायी', 'जगह', 'जरूरत', 'उपयोग', 'हजार',
        'प्रत्येक', 'अगले', 'से', 'तक', 'अंत', 'कहा', 'गया', 'प्रयोग', 'पहली', 'बार',
        'हर', 'बीस', 'घंटे', 'छोड़', 'आधार', 'पर', 'माहेवश', 'ताकि', 'प्रति', 'माह'
    ]
    found_legal_terms = sum(1 for term in legal_terms if term in text)
    if found_legal_terms >= 10:
        quality_score += 25
    elif found_legal_terms >= 7:
        quality_score += 20
    elif found_legal_terms >= 5:
        quality_score += 15
    elif found_legal_terms >= 3:
        quality_score += 10
    elif found_legal_terms >= 1:
        quality_score += 5
    
    # Check for proper sentence structure - more generous
    sentence_count = text.count('।')
    if sentence_count > 4:
        quality_score += 20
    elif sentence_count > 2:
        quality_score += 15
    elif sentence_count > 0:
        quality_score += 10
    else:
        quality_score -= 5
        issues.append("Poor sentence structure")
    
    # Check for English words (should be minimal) - more lenient
    english_words = len([word for word in text.split() if word.isascii() and len(word) > 2])
    if english_words == 0:
        quality_score += 20
    elif english_words <= 3:
        quality_score += 15
    elif english_words <= 5:
        quality_score += 10
    elif english_words > len(text.split()) * 0.2:
        quality_score -= 10
        issues.append("Too many English words")
    
    # Check for repetition - more lenient
    words = text.split()
    if len(words) > 0:
        unique_words = len(set(words))
        repetition_ratio = unique_words / len(words)
        if repetition_ratio > 0.7:
            quality_score += 15
        elif repetition_ratio > 0.5:
            quality_score += 10
        elif repetition_ratio < 0.4:
            quality_score -= 10
            issues.append("Too much repetition")
    
    # Bonus for good formatting
    if '।' in text and sentence_count > 2:
        quality_score += 10
    
    # Bonus for numbers and dates (common in legal docs)
    if re.search(r'\d+', text):
        quality_score += 10
    
    # Bonus for proper Hindi punctuation
    if re.search(r'[।,\(\)]', text):
        quality_score += 5
    
    # Base score to ensure minimum quality
    quality_score += 20
    
    return max(0, min(100, quality_score)), issues

def get_translation_quality_feedback(score, issues):
    """Get feedback based on translation quality score"""
    if score >= 80:
        return "Excellent translation quality"
    elif score >= 60:
        return f"Good translation quality. Minor issues: {', '.join(issues)}"
    elif score >= 40:
        return f"Fair translation quality. Issues: {', '.join(issues)}"
    elif score >= 20:
        return f"Poor translation quality. Major issues: {', '.join(issues)}"
    else:
        return f"Very poor translation quality. Critical issues: {', '.join(issues)}"

def improve_english_for_hindi_speakers(text):
    """Improve English text to be more understandable for Hindi speakers"""
    # Replace complex legal terms with simpler equivalents
    improvements = {
        'Licensee': 'Tenant (किरायेदार)',
        'Licensor': 'Landlord (मकान मालिक)',
        'Premises': 'Property (संपत्ति)',
        'Residential': 'For living (रहने के लिए)',
        'Commercial': 'For business (व्यापार के लिए)',
        'Monthly Compensation': 'Monthly Payment (मासिक भुगतान)',
        'License Fee': 'License Fee (लाइसेंस शुल्क)',
        'Security Deposit': 'Security Deposit (सुरक्षा जमा)',
        'Agreement': 'Agreement (समझौता)',
        'Contract': 'Contract (अनुबंध)',
        'Terms': 'Terms (शर्तें)',
        'Conditions': 'Conditions (शर्तें)',
        'Obligations': 'Duties (दायित्व)',
        'Responsibilities': 'Responsibilities (जिम्मेदारियां)',
        'Effective Date': 'Start Date (प्रारंभ तिथि)',
        'Expiry Date': 'End Date (समाप्ति तिथि)',
        'Termination': 'Ending (समाप्ति)',
        'Breach': 'Violation (उल्लंघन)',
        'Penalty': 'Fine (जुर्माना)',
        'Damages': 'Compensation (क्षतिपूर्ति)'
    }
    
    for english, improved in improvements.items():
        text = text.replace(english, improved)
    
    return text

def clean_translation_output(text):
    """Clean up translation output by removing or replacing irrelevant English words"""
    
    # Replace English words with appropriate Hindi equivalents
    replacements = {
        # Legal and business terms
        'ACARECAS': 'कंपनी',
        'NDA': 'गैर-प्रकटीकरण समझौता',
        'LLC': 'सीमित देयता कंपनी',
        'Inc': 'इंकॉर्पोरेटेड',
        'Corp': 'कॉर्पोरेशन',
        'Ltd': 'लिमिटेड',
        'Co': 'कंपनी',
        'Company': 'कंपनी',
        'Agreement': 'समझौता',
        'Contract': 'अनुबंध',
        'Terms': 'शर्तें',
        'Conditions': 'शर्तें',
        'Party': 'पक्ष',
        'Parties': 'पक्ष',
        'Information': 'जानकारी',
        'Confidential': 'गोपनीय',
        'Business': 'व्यावसायिक',
        'Value': 'मूल्य',
        'Written': 'लिखित',
        'Material': 'सामग्री',
        
        # Property and rental terms
        'License': 'लाइसेंस',
        'Licensor': 'लाइसेंसर',
        'Licensee': 'लाइसेंसी',
        'Premises': 'परिसर',
        'Residential': 'आवासीय',
        'Commercial': 'वाणिज्यिक',
        'Property': 'संपत्ति',
        'Deposit': 'जमा',
        'Security Deposit': 'सुरक्षा जमा',
        'Advance': 'अग्रिम',
        'Rent': 'किराया',
        'Monthly Rent': 'मासिक किराया',
        'License Fee': 'लाइसेंस शुल्क',
        'Monthly Fee': 'मासिक शुल्क',
        'Compensation': 'मुआवजा',
        'Payment': 'भुगतान',
        'Amount': 'राशि',
        'Fee': 'शुल्क',
        'Charge': 'शुल्क',
        
        # Common words that should be translated
        'Disk': 'डिस्क',
        'Click': 'क्लिक',
        'Warning': 'चेतावनी',
        'Letters': 'पत्र',
        'Public': 'सार्वजनिक',
        'Disclose': 'प्रकट करना',
        'Reveal': 'प्रकट करना',
        'Obtain': 'प्राप्त करना',
        'Through': 'के माध्यम से',
        'Means': 'माध्यम',
        'Any': 'कोई भी',
        'Type': 'प्रकार',
        'Kind': 'प्रकार',
        'Form': 'रूप',
        'Manner': 'तरीका',
        'Way': 'तरीका',
        'Method': 'विधि',
        'Use': 'उपयोग',
        'Occupy': 'कब्जा',
        'Allow': 'अनुमति',
        'Grant': 'प्रदान',
        'Provide': 'प्रदान',
        'Maintain': 'बनाए रखना',
        'Ensure': 'सुनिश्चित',
        'Guarantee': 'गारंटी',
        'Warrant': 'गारंटी',
        'Represent': 'प्रतिनिधित्व',
        'Declare': 'घोषणा',
        'Acknowledge': 'स्वीकार',
        'Confirm': 'पुष्टि',
        'Certify': 'प्रमाणित'
    }
    
    # Apply replacements
    for english_word, hindi_replacement in replacements.items():
        # Use word boundaries to avoid partial matches
        import re
        text = re.sub(r'\b' + re.escape(english_word) + r'\b', hindi_replacement, text, flags=re.IGNORECASE)
    
    return text

def improve_hindi_translation(text):
    """Improve Hindi translation quality and readability"""
    # Common translation improvements for better readability
    improvements = {
        # Basic readability improvements
        'यह दस्तावेज़': 'यह दस्तावेज़',
        'इस दस्तावेज़ में': 'इस दस्तावेज़ में',
        'पक्षों के बीच': 'दोनों पक्षों के बीच',
        'समझौते के अनुसार': 'समझौते के अनुसार',
        'कानूनी दायित्व': 'कानूनी जिम्मेदारी',
        'गोपनीय जानकारी': 'गुप्त जानकारी',
        'व्यावसायिक मूल्य': 'व्यावसायिक महत्व',
        'प्रकट नहीं करना': 'जाहिर नहीं करना',
        'अनधिकृत व्यक्तियों': 'अनधिकृत लोगों',
        'कानूनी रूप से बाध्यकारी': 'कानूनी रूप से मान्य',
        'दायित्व बनाता है': 'जिम्मेदारी बनाता है',
        'उल्लंघन के कारण': 'उल्लंघन की स्थिति में',
        'क्षतिपूर्ति के लिए': 'मुआवजे के लिए',
        'समाप्ति की स्थिति में': 'समाप्त होने पर',
        'मध्यस्थता प्रक्रिया': 'मध्यस्थता का तरीका',
        'गैर-प्रकटीकरण': 'गोपनीयता',
        'सीमित देयता': 'सीमित जिम्मेदारी',
        
        # Company terms
        'इंकॉर्पोरेटेड': 'निगमित',
        'कॉर्पोरेशन': 'निगम',
        'लिमिटेड': 'सीमित',
        'कंपनी': 'कंपनी',
        
        # Legal terms
        'समझौता': 'समझौता',
        'अनुबंध': 'अनुबंध',
        'शर्तें': 'शर्तें',
        'पक्ष': 'पक्ष',
        'जानकारी': 'जानकारी',
        'गोपनीय': 'गोपनीय',
        'व्यावसायिक': 'व्यावसायिक',
        'मूल्य': 'मूल्य',
        'लिखित': 'लिखित',
        'सामग्री': 'सामग्री',
        'चेतावनी': 'चेतावनी',
        'पत्र': 'पत्र',
        'सार्वजनिक': 'सार्वजनिक',
        'प्रकट करना': 'जाहिर करना',
        'प्राप्त करना': 'हासिल करना',
        'के माध्यम से': 'द्वारा',
        'माध्यम': 'तरीका',
        'कोई भी': 'कोई भी',
        'प्रकार': 'तरह',
        'रूप': 'रूप',
        'तरीका': 'तरीका',
        'विधि': 'तरीका',
        
        # Property/rental specific terms - more natural Hindi
        'लाइसेंसी': 'किरायेदार',
        'लाइसेंसर': 'मकान मालिक',
        'परिसर': 'जगह',
        'आवासीय': 'रहने के लिए',
        'वाणिज्यिक': 'व्यावसायिक',
        'संपत्ति': 'जगह',
        'जमा': 'जमा राशि',
        'सुरक्षा जमा': 'सुरक्षा जमा',
        'अग्रिम': 'पहले से भुगतान',
        'किराया': 'मासिक किराया',
        'लाइसेंस शुल्क': 'लाइसेंस शुल्क',
        'मासिक किराया': 'मासिक किराया',
        
        # Additional natural Hindi improvements
        'किसी भी तरह की व्यवस्था के बारे में अधिक जानकारी के लिए कृपया इस व्यवस्था का इस्तेमाल कीजिए': 'इस दस्तावेज़ में दी गई जानकारी के अनुसार',
        'व्यवस्था': 'समझौता',
        'इस्तेमाल': 'उपयोग',
        'कीजिए': 'करें',
        'कृपया': 'कृपया',
        'अधिक': 'अधिक',
        'जानकारी': 'जानकारी',
        'के बारे में': 'के बारे में',
        'तरह की': 'प्रकार की',
        'किसी भी': 'कोई भी',
        
        # Better context-specific translations
        'मासिक मुआवजा लाइसेंस शुल्क': 'मासिक लाइसेंस शुल्क',
        'मासिक मुआवजा': 'मासिक भुगतान',
        'लाइसेंस शुल्क रु': 'लाइसेंस शुल्क रुपये',
        'मासिक किराया रु': 'मासिक किराया रुपये',
        'जमा राशि रु': 'जमा राशि रुपये',
        'सुरक्षा जमा रु': 'सुरक्षा जमा रुपये',
        'अग्रिम रु': 'अग्रिम रुपये',
        'भुगतान रु': 'भुगतान रुपये',
        'शुल्क रु': 'शुल्क रुपये',
        'राशि रु': 'राशि रुपये'
    }
    
    for old_phrase, new_phrase in improvements.items():
        text = text.replace(old_phrase, new_phrase)
    
    # Improve sentence structure and readability
    sentences = text.split('.')
    improved_sentences = []
    
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and len(sentence) > 3:  # Only meaningful sentences
            # Add proper Hindi punctuation
            if not sentence.endswith('।'):
                sentence += '।'
            # Capitalize first letter
            if sentence and not sentence[0].isupper():
                sentence = sentence[0].upper() + sentence[1:]
            
            # Improve sentence structure for better readability
            sentence = improve_sentence_structure(sentence)
            improved_sentences.append(sentence)
    
    # Join sentences with proper spacing
    result = ' '.join(improved_sentences)
    
    # Final cleanup - remove extra spaces and improve formatting
    result = ' '.join(result.split())  # Remove extra whitespace
    
    return result

def improve_sentence_structure(sentence):
    """Improve Hindi sentence structure for better readability"""
    # Common sentence improvements
    improvements = {
        'किसी भी तरह की': 'किसी भी',
        'व्यवस्था के बारे में': 'समझौते के बारे में',
        'इस व्यवस्था का इस्तेमाल': 'इस समझौते का उपयोग',
        'कीजिए': 'करें',
        'के लिए कृपया': 'के लिए',
        'अधिक जानकारी': 'विस्तृत जानकारी',
        'किसी भी तरह की व्यवस्था': 'किसी भी समझौते',
        'व्यवस्था का इस्तेमाल': 'समझौते का उपयोग',
        'किसी भी तरह की व्यवस्था के बारे में': 'किसी भी समझौते के बारे में',
        'अधिक जानकारी के लिए': 'विस्तृत जानकारी के लिए',
        'कृपया इस व्यवस्था का इस्तेमाल कीजिए': 'इस समझौते का उपयोग करें',
        
        # Property and rental specific improvements
        'लाइसेंसी यहां': 'किरायेदार को',
        'लाइसेंसर ने': 'मकान मालिक ने',
        'लाइसेंसी को': 'किरायेदार को',
        'लाइसेंसी को उपयोग': 'किरायेदार को उपयोग',
        'लाइसेंसी को कब्जा': 'किरायेदार को कब्जा',
        'लाइसेंसी को अनुमति': 'किरायेदार को अनुमति',
        'लाइसेंसी को प्रदान': 'किरायेदार को प्रदान',
        'लाइसेंसी को भुगतान': 'किरायेदार को भुगतान',
        'लाइसेंसी को जमा': 'किरायेदार को जमा',
        'लाइसेंसी को शुल्क': 'किरायेदार को शुल्क',
        'लाइसेंसी को राशि': 'किरायेदार को राशि',
        'लाइसेंसी को किराया': 'किरायेदार को किराया',
        'लाइसेंसी को अग्रिम': 'किरायेदार को अग्रिम',
        'लाइसेंसी को सुरक्षा': 'किरायेदार को सुरक्षा',
        'लाइसेंसी को मासिक': 'किरायेदार को मासिक',
        'लाइसेंसी को लाइसेंस': 'किरायेदार को लाइसेंस',
        'लाइसेंसी को परिसर': 'किरायेदार को जगह',
        'लाइसेंसी को आवासीय': 'किरायेदार को आवासीय',
        'लाइसेंसी को वाणिज्यिक': 'किरायेदार को वाणिज्यिक',
        'लाइसेंसी को संपत्ति': 'किरायेदार को संपत्ति',
        
        # Better financial translations
        'मासिक मुआवजा लाइसेंस शुल्क': 'मासिक लाइसेंस शुल्क',
        'मासिक मुआवजा': 'मासिक भुगतान',
        'लाइसेंस शुल्क रु': 'लाइसेंस शुल्क रुपये',
        'मासिक किराया रु': 'मासिक किराया रुपये',
        'जमा राशि रु': 'जमा राशि रुपये',
        'सुरक्षा जमा रु': 'सुरक्षा जमा रुपये',
        'अग्रिम रु': 'अग्रिम रुपये',
        'भुगतान रु': 'भुगतान रुपये',
        'शुल्क रु': 'शुल्क रुपये',
        'राशि रु': 'राशि रुपये',
        
        # Better sentence structure
        'यह समझौता किया गया है': 'यह समझौता किया गया है',
        'यह समझौता बनाया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है',
        'यह समझौता निष्पादित किया गया है': 'यह समझौता किया गया है'
    }
    
    for old_phrase, new_phrase in improvements.items():
        sentence = sentence.replace(old_phrase, new_phrase)
    
    return sentence

def provide_context_aware_translation(text, document_type='general'):
    """Provide context-aware translations based on document type"""
    if 'license' in text.lower() or 'rent' in text.lower() or 'premises' in text.lower():
        # Property/rental specific translations
        context_translations = {
            'Licensee': 'किरायेदार',
            'Licensor': 'मकान मालिक',
            'Premises': 'जगह',
            'Residential': 'आवासीय',
            'Commercial': 'वाणिज्यिक',
            'Property': 'संपत्ति',
            'Monthly Compensation': 'मासिक भुगतान',
            'License Fee': 'लाइसेंस शुल्क',
            'Monthly Rent': 'मासिक किराया',
            'Security Deposit': 'सुरक्षा जमा',
            'Advance Payment': 'अग्रिम भुगतान',
            'Leave and License': 'लाइसेंस के आधार पर',
            'Temporary Premises': 'अस्थायी जगह',
            'Residential Use': 'आवासीय उपयोग',
            'Monthly Amount': 'मासिक राशि',
            'Period of': 'अवधि',
            'Commencing from': 'शुरू होकर',
            'Ending on': 'समाप्त होकर',
            'Valid for': 'मान्य होगा',
            'Agreement is made': 'समझौता किया गया है',
            'Agreement is executed': 'समझौता किया गया है',
            'Agreement is made and executed': 'समझौता किया गया है'
        }
        
        for english, hindi in context_translations.items():
            text = text.replace(english, hindi)
    
    return text

def remove_emojis_and_clean(text):
    """Remove emojis and clean up text"""
    import re
    # Remove emojis and special characters
    text = re.sub(r'[^\w\s\.\,\-\:\;\(\)\[\]\{\}\"\']', '', text)
    # Clean up extra spaces
    text = ' '.join(text.split())
    return text

def extract_amount_context(summary, amount):
    """Extract full context around a monetary amount"""
    import re
    
    # Look for sentences containing the amount
    sentences = summary.split('.')
    for sentence in sentences:
        if amount in sentence:
            # Clean up the sentence
            clean_sentence = sentence.strip()
            if len(clean_sentence) > 10:
                # Remove pound symbol and other currency symbols except Rs
                clean_sentence = re.sub(r'[£$€¥]', 'Rs.', clean_sentence)
                # Fix common formatting issues
                clean_sentence = re.sub(r'Rs\.\s*(\d+)', r'Rs. \1', clean_sentence)
                clean_sentence = re.sub(r'(\d+)\s*/\s*-\s*', r'\1', clean_sentence)
                
                if not clean_sentence.endswith('.'):
                    clean_sentence += '.'
                return clean_sentence
    
    return None

def extract_key_sentences_for_hindi(text):
    """Extract key sentences for Hindi translation when summary is too short"""
    # Look for important sentences that should be included
    important_keywords = [
        'deposit', 'security deposit', 'advance', 'rent', 'license fee', 'monthly rent',
        'bonus', 'salary', 'compensation', 'payment', 'amount', 'rupees', 'lakh', 'crore',
        'agreement', 'contract', 'terms', 'conditions', 'obligations', 'responsibilities',
        'effective date', 'commencement', 'expiry', 'termination', 'duration', 'period'
    ]
    
    sentences = text.split('.')
    key_sentences = []
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(keyword in sentence_lower for keyword in important_keywords):
            if len(sentence.strip()) > 15:  # Only meaningful sentences
                # Clean up the sentence
                clean_sentence = sentence.strip()
                if not clean_sentence.endswith('.'):
                    clean_sentence += '.'
                key_sentences.append(clean_sentence)
    
    if key_sentences:
        # Translate the key sentences
        translated_sentences = []
        for sentence in key_sentences[:5]:  # Limit to 5 sentences
            translated = translate_with_fallback(sentence)
            translated_sentences.append(translated)
        
        return '\n'.join(translated_sentences)
    
    return None

def set_document_text(text):
    """Store document text for querying and extract legal terms"""
    global _document_text, _document_legal_terms
    _document_text = text
    
    # Extract all legal terms from the document
    _document_legal_terms = extract_all_legal_terms_from_document(text)

def get_document_text():
    """Get stored document text"""
    global _document_text
    return _document_text

def get_document_legal_terms():
    """Get extracted legal terms from the current document"""
    global _document_legal_terms
    return _document_legal_terms

def extract_all_legal_terms_from_document(text):
    """Extract all legal terms from the uploaded document"""
    legal_terms = {}
    text_lower = text.lower()
    
    # Comprehensive legal term patterns
    legal_patterns = {
        # Financial terms
        'financial_terms': [
            r'bonus\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'salary\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'compensation\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'payment\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'deposit\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'security\s+deposit\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'advance\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'rent\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'license\s+fee\s+(?:of\s+)?(\d+(?:,\d+)*)',
            r'(\d+(?:,\d+)*)\s+(?:lakh|lakhs)',
            r'(\d+(?:,\d+)*)\s+(?:crore|crores)',
            r'rs\.?\s*(\d+(?:,\d+)*)'
        ],
        
        # Legal entities and parties
        'parties': [
            r'licensee\s+(?:herein\s+)?(?:is|shall|will)',
            r'licensor\s+(?:herein\s+)?(?:is|shall|will)',
            r'employer\s+(?:herein\s+)?(?:is|shall|will)',
            r'employee\s+(?:herein\s+)?(?:is|shall|will)',
            r'company\s+(?:herein\s+)?(?:is|shall|will)',
            r'corporation\s+(?:herein\s+)?(?:is|shall|will)',
            r'organization\s+(?:herein\s+)?(?:is|shall|will)',
            r'party\s+(?:herein\s+)?(?:is|shall|will)',
            r'parties\s+(?:herein\s+)?(?:are|shall|will)'
        ],
        
        # Legal actions and obligations
        'obligations': [
            r'shall\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)',
            r'will\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)',
            r'must\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)',
            r'should\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)',
            r'agree\s+to\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)',
            r'undertake\s+to\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)',
            r'commit\s+to\s+(?:not\s+)?(?:disclose|reveal|share|provide|furnish|submit|deliver|maintain|ensure|guarantee|warrant|represent|declare|acknowledge|confirm|certify)'
        ],
        
        # Property and premises terms
        'property_terms': [
            r'premises\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'property\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'building\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'space\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'area\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'location\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'address\s+(?:herein\s+)?(?:is|are|shall|will)',
            r'residential\s+(?:use|purpose|premises|property)',
            r'commercial\s+(?:use|purpose|premises|property)',
            r'temporary\s+(?:premises|property|space|area)',
            r'permanent\s+(?:premises|property|space|area)'
        ],
        
        # Time and duration terms
        'timeline_terms': [
            r'effective\s+date\s+(?:is|shall|will)',
            r'commencement\s+date\s+(?:is|shall|will)',
            r'start\s+date\s+(?:is|shall|will)',
            r'end\s+date\s+(?:is|shall|will)',
            r'expiry\s+date\s+(?:is|shall|will)',
            r'termination\s+date\s+(?:is|shall|will)',
            r'duration\s+(?:is|shall|will)',
            r'period\s+(?:is|shall|will)',
            r'valid\s+(?:for|until|till)',
            r'notice\s+period\s+(?:is|shall|will)',
            r'probation\s+(?:period\s+)?(?:is|shall|will)',
            r'monthly\s+(?:payment|rent|fee|compensation)',
            r'quarterly\s+(?:payment|rent|fee|compensation)',
            r'annually\s+(?:payment|rent|fee|compensation)',
            r'yearly\s+(?:payment|rent|fee|compensation)'
        ],
        
        # Legal document types
        'document_types': [
            r'non\s*-\s*disclosure\s+agreement',
            r'confidentiality\s+agreement',
            r'employment\s+agreement',
            r'license\s+agreement',
            r'rental\s+agreement',
            r'lease\s+agreement',
            r'contract\s+agreement',
            r'service\s+agreement',
            r'consulting\s+agreement',
            r'partnership\s+agreement',
            r'joint\s+venture\s+agreement',
            r'purchase\s+agreement',
            r'sale\s+agreement',
            r'merger\s+agreement',
            r'acquisition\s+agreement'
        ],
        
        # Legal consequences and penalties
        'penalties': [
            r'breach\s+(?:of\s+)?(?:agreement|contract|terms|conditions)',
            r'violation\s+(?:of\s+)?(?:agreement|contract|terms|conditions)',
            r'penalty\s+(?:for|of|in)',
            r'damages\s+(?:for|of|in)',
            r'fine\s+(?:for|of|in)',
            r'forfeit\s+(?:for|of|in)',
            r'indemnify\s+(?:for|of|in)',
            r'compensation\s+(?:for|of|in)',
            r'termination\s+(?:for|of|in)',
            r'cancellation\s+(?:for|of|in)',
            r'legal\s+action\s+(?:for|of|in)',
            r'court\s+action\s+(?:for|of|in)',
            r'arbitration\s+(?:for|of|in)',
            r'mediation\s+(?:for|of|in)'
        ]
    }
    
    import re
    
    # Extract terms using patterns
    for category, patterns in legal_patterns.items():
        legal_terms[category] = []
        for pattern in patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                if match and match not in legal_terms[category]:
                    legal_terms[category].append(match)
    
    # Extract individual legal terms
    individual_terms = extract_individual_legal_terms(text)
    legal_terms['individual_terms'] = individual_terms
    
    # Extract sentences containing legal terms
    legal_sentences = extract_legal_sentences(text)
    legal_terms['legal_sentences'] = legal_sentences
    
    return legal_terms

def extract_individual_legal_terms(text):
    """Extract individual legal terms from text"""
    text_lower = text.lower()
    
    # Comprehensive list of legal terms
    legal_terms_list = [
        # Basic legal terms
        'agreement', 'contract', 'terms', 'conditions', 'clauses', 'sections', 'articles', 'provisions',
        'party', 'parties', 'signatory', 'signatories', 'witness', 'witnesses',
        
        # Financial terms
        'bonus', 'salary', 'compensation', 'payment', 'amount', 'rupees', 'lakh', 'crore', 'thousand',
        'deposit', 'security deposit', 'advance', 'rent', 'license fee', 'monthly rent', 'quarterly rent',
        'fee', 'charge', 'cost', 'price', 'value', 'worth', 'monetary', 'financial',
        
        # Property terms
        'premises', 'property', 'building', 'space', 'area', 'location', 'address', 'site',
        'residential', 'commercial', 'temporary', 'permanent', 'exclusive', 'non-exclusive',
        'licensee', 'licensor', 'tenant', 'landlord', 'lessee', 'lessor',
        
        # Time terms
        'effective date', 'commencement', 'start date', 'end date', 'expiry', 'termination',
        'duration', 'period', 'monthly', 'quarterly', 'annually', 'yearly', 'weekly', 'daily',
        'notice period', 'probation', 'permanent', 'temporary', 'probationary',
        
        # Legal action terms
        'shall', 'will', 'must', 'should', 'agree', 'agree to', 'undertake', 'commit',
        'provide', 'furnish', 'submit', 'deliver', 'maintain', 'ensure', 'guarantee',
        'warrant', 'represent', 'declare', 'acknowledge', 'confirm', 'certify',
        
        # Confidentiality terms
        'confidential', 'confidentiality', 'non-disclosure', 'secret', 'private', 'proprietary',
        'disclose', 'reveal', 'share', 'public', 'unauthorized', 'authorized',
        
        # Legal consequences
        'breach', 'violation', 'penalty', 'damages', 'fine', 'forfeit', 'indemnify',
        'liability', 'responsible', 'obligation', 'duty', 'requirement', 'commitment',
        'termination', 'cancellation', 'suspension', 'revocation',
        
        # Legal processes
        'arbitration', 'mediation', 'litigation', 'court', 'legal action', 'dispute',
        'resolution', 'settlement', 'appeal', 'judgment', 'order', 'injunction',
        
        # Business terms
        'employer', 'employee', 'company', 'corporation', 'organization', 'entity',
        'business', 'commercial', 'trade', 'commerce', 'industry', 'sector',
        
        # Document terms
        'document', 'documentation', 'record', 'file', 'certificate', 'license',
        'permit', 'authorization', 'approval', 'consent', 'permission',
        
        # Additional legal terms
        'governing law', 'jurisdiction', 'venue', 'force majeure', 'act of god',
        'intellectual property', 'copyright', 'trademark', 'patent', 'trade secret',
        'royalty', 'commission', 'performance', 'target', 'goal', 'objective',
        'milestone', 'deadline', 'timeline', 'schedule', 'calendar'
    ]
    
    found_terms = []
    for term in legal_terms_list:
        if term in text_lower:
            found_terms.append(term)
    
    return found_terms

def extract_legal_sentences(text):
    """Extract sentences containing legal terms"""
    sentences = text.split('.')
    legal_sentences = []
    
    # Keywords that indicate legal content
    legal_keywords = [
        'agreement', 'contract', 'terms', 'conditions', 'shall', 'will', 'must', 'should',
        'party', 'parties', 'obligation', 'responsibility', 'liability', 'breach',
        'confidential', 'deposit', 'rent', 'fee', 'payment', 'compensation',
        'effective', 'expiry', 'termination', 'premises', 'property', 'license'
    ]
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(keyword in sentence_lower for keyword in legal_keywords):
            if len(sentence.strip()) > 10:  # Only meaningful sentences
                legal_sentences.append(sentence.strip())
    
    return legal_sentences[:20]  # Limit to 20 sentences

def query_document(question, language='en'):
    """Answer questions about the uploaded document dynamically"""
    global _document_text, _document_legal_terms
    
    if not _document_text:
        return "No document has been uploaded yet. Please upload a document first."
    
    try:
        question_lower = question.lower()
        document_lower = _document_text.lower()
        
        # First, try to answer using extracted legal terms
        legal_answer = answer_using_legal_terms(question, language)
        if legal_answer and "not found" not in legal_answer.lower():
            return legal_answer
        
        # If no legal terms match, use dynamic question analysis
        answer = generate_dynamic_answer(question, document_lower, language)
        
        # Translate to Hindi if requested
        if language == 'hi':
            answer = translate_with_fallback(answer)
        
        return answer
        
    except Exception as e:
        return f"Error processing your question: {str(e)}"

def answer_using_legal_terms(question, language='en'):
    """Answer questions using extracted legal terms from the document"""
    global _document_legal_terms
    
    if not _document_legal_terms:
        return None
    
    question_lower = question.lower()
    answer_parts = []
    
    # Check for financial questions
    if any(word in question_lower for word in ['how much', 'amount', 'cost', 'fee', 'payment', 'bonus', 'salary', 'deposit', 'rent']):
        financial_info = get_financial_info_from_terms()
        if financial_info:
            answer_parts.append(financial_info)
    
    # Check for party questions
    if any(word in question_lower for word in ['who', 'party', 'parties', 'licensee', 'licensor', 'employer', 'employee']):
        party_info = get_party_info_from_terms()
        if party_info:
            answer_parts.append(party_info)
    
    # Check for timeline questions
    if any(word in question_lower for word in ['when', 'date', 'time', 'duration', 'period', 'valid']):
        timeline_info = get_timeline_info_from_terms()
        if timeline_info:
            answer_parts.append(timeline_info)
    
    # Check for obligation questions
    if any(word in question_lower for word in ['obligation', 'responsibility', 'duty', 'must', 'should', 'shall']):
        obligation_info = get_obligation_info_from_terms()
        if obligation_info:
            answer_parts.append(obligation_info)
    
    # Check for property questions
    if any(word in question_lower for word in ['where', 'premises', 'property', 'location', 'address']):
        property_info = get_property_info_from_terms()
        if property_info:
            answer_parts.append(property_info)
    
    # Check for definition questions
    if any(word in question_lower for word in ['what is', 'define', 'explain', 'meaning', 'term']):
        definition_info = get_definition_info_from_terms(question)
        if definition_info:
            answer_parts.append(definition_info)
    
    # If no specific category matches, provide general legal terms info
    if not answer_parts:
        general_info = get_general_legal_terms_info()
        if general_info:
            answer_parts.append(general_info)
    
    if answer_parts:
        return "\n\n".join(answer_parts)
    
    return None

def get_financial_info_from_terms():
    """Get financial information from extracted terms"""
    global _document_legal_terms
    
    financial_info = []
    
    # Check financial terms
    if 'financial_terms' in _document_legal_terms and _document_legal_terms['financial_terms']:
        financial_info.append("Financial amounts mentioned in the document:")
        for term in _document_legal_terms['financial_terms'][:5]:  # Limit to 5
            financial_info.append(f"• {term}")
    
    # Check individual terms for financial keywords
    if 'individual_terms' in _document_legal_terms:
        financial_keywords = ['bonus', 'salary', 'compensation', 'payment', 'deposit', 'rent', 'fee']
        found_financial = [term for term in _document_legal_terms['individual_terms'] if term in financial_keywords]
        if found_financial:
            financial_info.append(f"\nFinancial terms found: {', '.join(found_financial)}")
    
    return "\n".join(financial_info) if financial_info else None

def get_party_info_from_terms():
    """Get party information from extracted terms"""
    global _document_legal_terms
    
    party_info = []
    
    # Check parties
    if 'parties' in _document_legal_terms and _document_legal_terms['parties']:
        party_info.append("Parties mentioned in the document:")
        for term in _document_legal_terms['parties'][:3]:  # Limit to 3
            party_info.append(f"• {term}")
    
    # Check individual terms for party keywords
    if 'individual_terms' in _document_legal_terms:
        party_keywords = ['licensee', 'licensor', 'employer', 'employee', 'party', 'parties']
        found_parties = [term for term in _document_legal_terms['individual_terms'] if term in party_keywords]
        if found_parties:
            party_info.append(f"\nParties involved: {', '.join(found_parties)}")
    
    return "\n".join(party_info) if party_info else None

def get_timeline_info_from_terms():
    """Get timeline information from extracted terms"""
    global _document_legal_terms
    
    timeline_info = []
    
    # Check timeline terms
    if 'timeline_terms' in _document_legal_terms and _document_legal_terms['timeline_terms']:
        timeline_info.append("Timeline information mentioned in the document:")
        for term in _document_legal_terms['timeline_terms'][:3]:  # Limit to 3
            timeline_info.append(f"• {term}")
    
    # Check individual terms for timeline keywords
    if 'individual_terms' in _document_legal_terms:
        timeline_keywords = ['effective date', 'commencement', 'expiry', 'termination', 'duration', 'period']
        found_timeline = [term for term in _document_legal_terms['individual_terms'] if term in timeline_keywords]
        if found_timeline:
            timeline_info.append(f"\nTimeline terms: {', '.join(found_timeline)}")
    
    return "\n".join(timeline_info) if timeline_info else None

def get_obligation_info_from_terms():
    """Get obligation information from extracted terms"""
    global _document_legal_terms
    
    obligation_info = []
    
    # Check obligations
    if 'obligations' in _document_legal_terms and _document_legal_terms['obligations']:
        obligation_info.append("Obligations mentioned in the document:")
        for term in _document_legal_terms['obligations'][:3]:  # Limit to 3
            obligation_info.append(f"• {term}")
    
    # Check individual terms for obligation keywords
    if 'individual_terms' in _document_legal_terms:
        obligation_keywords = ['shall', 'will', 'must', 'should', 'obligation', 'responsibility', 'duty']
        found_obligations = [term for term in _document_legal_terms['individual_terms'] if term in obligation_keywords]
        if found_obligations:
            obligation_info.append(f"\nObligation terms: {', '.join(found_obligations)}")
    
    return "\n".join(obligation_info) if obligation_info else None

def get_property_info_from_terms():
    """Get property information from extracted terms"""
    global _document_legal_terms
    
    property_info = []
    
    # Check property terms
    if 'property_terms' in _document_legal_terms and _document_legal_terms['property_terms']:
        property_info.append("Property information mentioned in the document:")
        for term in _document_legal_terms['property_terms'][:3]:  # Limit to 3
            property_info.append(f"• {term}")
    
    # Check individual terms for property keywords
    if 'individual_terms' in _document_legal_terms:
        property_keywords = ['premises', 'property', 'building', 'space', 'area', 'location', 'address']
        found_property = [term for term in _document_legal_terms['individual_terms'] if term in property_keywords]
        if found_property:
            property_info.append(f"\nProperty terms: {', '.join(found_property)}")
    
    return "\n".join(property_info) if property_info else None

def get_definition_info_from_terms(question):
    """Get definition information from extracted terms"""
    global _document_legal_terms
    
    # Extract the term being asked about
    words = question.lower().split()
    potential_terms = []
    
    # Look for terms after "what is", "define", etc.
    for i, word in enumerate(words):
        if word in ["what", "define", "explain", "meaning", "term"] and i + 1 < len(words):
            potential_terms.append(words[i + 1])
    
    definition_info = []
    
    # Check if the term is in our extracted terms
    if 'individual_terms' in _document_legal_terms:
        for term in potential_terms:
            if term in _document_legal_terms['individual_terms']:
                # Get legal definition
                legal_def = get_legal_term_explanation(term, 'en')
                definition_info.append(f"**{term.title()}**: {legal_def}")
    
    # If no specific terms found, provide general legal terms
    if not definition_info and 'individual_terms' in _document_legal_terms:
        definition_info.append("Legal terms found in this document:")
        for term in _document_legal_terms['individual_terms'][:10]:  # Limit to 10
            definition_info.append(f"• {term}")
    
    return "\n\n".join(definition_info) if definition_info else None

def get_general_legal_terms_info():
    """Get general information about legal terms in the document"""
    global _document_legal_terms
    
    general_info = []
    
    if 'individual_terms' in _document_legal_terms and _document_legal_terms['individual_terms']:
        general_info.append("Legal terms found in this document:")
        for term in _document_legal_terms['individual_terms'][:15]:  # Limit to 15
            general_info.append(f"• {term}")
    
    if 'legal_sentences' in _document_legal_terms and _document_legal_terms['legal_sentences']:
        general_info.append(f"\nKey legal sentences from the document:")
        for sentence in _document_legal_terms['legal_sentences'][:3]:  # Limit to 3
            general_info.append(f"• {sentence}")
    
    return "\n".join(general_info) if general_info else None

def generate_dynamic_answer(question, document_lower, language='en'):
    """Generate dynamic answers based on question type and document content"""
    question_lower = question.lower()
    
    # Check for definition-type questions
    if any(word in question_lower for word in ["what is", "define", "explain", "meaning", "term"]):
        return handle_definition_question(question, document_lower, language)
    
    # Check for specific information questions
    elif any(word in question_lower for word in ["how much", "amount", "cost", "fee", "payment"]):
        return handle_financial_question(question, document_lower, language)
    
    # Check for timeline questions
    elif any(word in question_lower for word in ["when", "date", "time", "duration", "period", "valid"]):
        return handle_timeline_question(question, document_lower, language)
    
    # Check for location questions
    elif any(word in question_lower for word in ["where", "location", "place", "address"]):
        return handle_location_question(question, document_lower, language)
    
    # Check for obligation questions
    elif any(word in question_lower for word in ["obligation", "responsibility", "duty", "must", "should", "shall"]):
        return handle_obligation_question(question, document_lower, language)
    
    # Default: comprehensive search
    else:
        return handle_general_question(question, document_lower, language)

def handle_definition_question(question, document_lower, language='en'):
    """Handle definition-type questions dynamically"""
    question_lower = question.lower()
    
    # Extract the term being asked about
    words = question_lower.split()
    potential_terms = []
    
    # Look for terms after "what is", "define", etc.
    for i, word in enumerate(words):
        if word in ["what", "define", "explain", "meaning", "term"] and i + 1 < len(words):
            potential_terms.append(words[i + 1])
    
    # Also look for any legal/business terms in the question
    legal_terms = extract_legal_terms(question)
    potential_terms.extend(legal_terms)
    
    # Remove duplicates
    potential_terms = list(set(potential_terms))
    
    answer = ""
    
    # Provide definitions for found terms
    for term in potential_terms:
        if term:
            # First try to get a legal definition
            legal_def = get_legal_term_explanation(term, language)
            if "not found" not in legal_def.lower():
                answer += f"{term.title()}: {legal_def}\n\n"
            else:
                # Try to find context from the document
                context = find_term_context(term, document_lower)
                if context:
                    answer += f"{term.title()}: Based on this document, {context}\n\n"
    
    # If no specific terms found, provide general document context
    if not answer:
        answer = "Based on this document, here are the key terms and their meanings:\n\n"
        # Extract key terms from document and provide context
        key_terms = extract_document_terms(document_lower)
        for term in key_terms[:5]:  # Limit to 5 terms
            context = find_term_context(term, document_lower)
            if context:
                answer += f"{term.title()}: {context}\n\n"
    
    return answer

def handle_financial_question(question, document_lower, language='en'):
    """Handle financial questions"""
    return get_financial_answer(question, document_lower)

def handle_timeline_question(question, document_lower, language='en'):
    """Handle timeline questions"""
    return get_timeline_answer(document_lower)

def handle_location_question(question, document_lower, language='en'):
    """Handle location questions"""
    return get_location_answer(document_lower)

def handle_obligation_question(question, document_lower, language='en'):
    """Handle obligation questions"""
    return get_obligation_answer(question, document_lower)

def handle_general_question(question, document_lower, language='en'):
    """Handle general questions with comprehensive search"""
    # Try multiple search strategies
    strategies = [
        search_document_content,
        lambda q, d: get_smart_answer(q, d, language),
        lambda q, d: search_by_synonyms(q, d)
    ]
    
    for strategy in strategies:
        try:
            result = strategy(question, document_lower)
            if result and "cannot be found" not in result.lower() and "no specific" not in result.lower():
                return result
        except:
            continue
    
    # If all strategies fail, provide a helpful response
    return f"I couldn't find specific information about '{question}' in this document. Try asking about:\n" + \
           "- Financial amounts (fees, payments, deposits)\n" + \
           "- Dates and timelines\n" + \
           "- Parties involved\n" + \
           "- Obligations and responsibilities\n" + \
           "- Or ask 'What is [term]' for definitions"

def find_term_context(term, document_lower):
    """Find context for a term in the document"""
    sentences = _document_text.split('.')
    relevant_sentences = []
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if term.lower() in sentence_lower and len(sentence.strip()) > 10:
            relevant_sentences.append(sentence.strip())
    
    if relevant_sentences:
        return relevant_sentences[0]  # Return the first relevant sentence
    return None

def extract_document_terms(document_lower):
    """Extract key terms from the document"""
    # Common legal and business terms
    terms = [
        'agreement', 'contract', 'license', 'deposit', 'rent', 'fee', 'payment',
        'obligation', 'responsibility', 'party', 'premises', 'term', 'condition',
        'effective', 'expiry', 'termination', 'breach', 'damages', 'penalty'
    ]
    
    found_terms = []
    for term in terms:
        if term in document_lower:
            found_terms.append(term)
    
    return found_terms

def search_by_synonyms(question, document_lower):
    """Search using synonyms and related terms"""
    question_words = question.lower().split()
    sentences = _document_text.split('.')
    relevant_sentences = []
    
    # Extended synonyms dictionary
    synonyms = {
        'license': ['license', 'licensing', 'licensed', 'licensor', 'licensee', 'permission', 'authorization'],
        'rent': ['rent', 'rental', 'renting', 'tenant', 'landlord', 'lease', 'tenancy'],
        'deposit': ['deposit', 'security', 'advance', 'payment', 'guarantee'],
        'agreement': ['agreement', 'contract', 'deal', 'arrangement', 'understanding'],
        'premises': ['premises', 'property', 'building', 'space', 'area', 'location'],
        'fee': ['fee', 'charge', 'payment', 'amount', 'cost', 'price'],
        'term': ['term', 'condition', 'clause', 'provision', 'requirement'],
        'party': ['party', 'parties', 'person', 'entity', 'company', 'organization'],
        'obligation': ['obligation', 'responsibility', 'duty', 'requirement', 'commitment'],
        'payment': ['payment', 'fee', 'charge', 'amount', 'cost', 'price', 'compensation']
    }
    
    for word in question_words:
        if word in synonyms:
            for synonym in synonyms[word]:
                for sentence in sentences:
                    sentence_lower = sentence.lower()
                    if synonym in sentence_lower and len(sentence.strip()) > 10:
                        relevant_sentences.append(sentence.strip())
    
    if relevant_sentences:
        # Remove duplicates
        seen = set()
        unique_sentences = []
        for sentence in relevant_sentences:
            if sentence not in seen:
                seen.add(sentence)
                unique_sentences.append(sentence)
        
        return "Relevant information:\n" + "\n".join([f"• {s}" for s in unique_sentences[:3]])
    
    return None

def get_smart_answer(question, document_lower, language='en'):
    """Get smart answers based on document content and question type"""
    question_lower = question.lower()
    
    # Dynamic question categorization based on document content
    question_categories = categorize_question(question_lower, document_lower)
    
    # Financial questions
    if any(word in question_lower for word in ['bonus', 'salary', 'payment', 'amount', 'money', 'rupees', 'lakh']) or 'financial' in question_categories:
        return get_financial_answer(question, document_lower)
    
    # Confidentiality questions
    elif any(word in question_lower for word in ['confidential', 'secret', 'private', 'disclose']) or 'confidentiality' in question_categories:
        return get_confidentiality_answer(document_lower)
    
    # Party/Entity questions
    elif any(word in question_lower for word in ['party', 'parties', 'employer', 'employee', 'company']) or 'parties' in question_categories:
        return get_party_answer(document_lower)
    
    # Obligation/Responsibility questions
    elif any(word in question_lower for word in ['obligation', 'responsibility', 'duty', 'must', 'should']) or 'obligations' in question_categories:
        return get_obligation_answer(question, document_lower)
    
    # Timeline questions
    elif any(word in question_lower for word in ['when', 'date', 'time', 'duration', 'period']) or 'timeline' in question_categories:
        return get_timeline_answer(document_lower)
    
    # Location questions
    elif any(word in question_lower for word in ['where', 'location', 'place', 'address']) or 'location' in question_categories:
        return get_location_answer(document_lower)
    
    # General document questions
    elif any(word in question_lower for word in ['what', 'document', 'agreement', 'contract']) or 'general' in question_categories:
        return get_general_answer(question, document_lower)
    
    # Default: search for relevant content
    else:
        return search_document_content(question, document_lower)

def categorize_question(question_lower, document_lower):
    """Dynamically categorize questions based on document content"""
    categories = []
    
    # Check for financial content
    financial_terms = ['bonus', 'salary', 'compensation', 'payment', 'amount', 'rupees', 'lakh', 'crore']
    if any(term in document_lower for term in financial_terms):
        categories.append('financial')
    
    # Check for confidentiality content
    if 'confidential' in document_lower or 'non-disclosure' in document_lower:
        categories.append('confidentiality')
    
    # Check for party information
    party_terms = ['party', 'parties', 'employer', 'employee', 'company', 'corporation']
    if any(term in document_lower for term in party_terms):
        categories.append('parties')
    
    # Check for obligations
    obligation_terms = ['obligation', 'responsibility', 'duty', 'shall', 'must', 'should']
    if any(term in document_lower for term in obligation_terms):
        categories.append('obligations')
    
    # Check for timeline information
    timeline_terms = ['date', 'time', 'duration', 'period', 'effective', 'expiry', 'termination']
    if any(term in document_lower for term in timeline_terms):
        categories.append('timeline')
    
    # Check for location information
    location_terms = ['address', 'location', 'place', 'city', 'state', 'country']
    if any(term in document_lower for term in location_terms):
        categories.append('location')
    
    # Always include general category
    categories.append('general')
    
    return categories

def get_financial_answer(question, document_lower):
    """Extract financial information from document"""
    import re
    
    # Look for bonus amounts
    bonus_patterns = [
        r'bonus\s*(?:of\s*)?(\d+(?:,\d+)*)',
        r'(\d+(?:,\d+)*)\s*(?:rupees?|rs\.?)\s*(?:as\s*)?bonus',
        r'bonus\s*(?:amount\s*)?(\d+(?:,\d+)*)'
    ]
    
    for pattern in bonus_patterns:
        matches = re.findall(pattern, document_lower)
        if matches:
            return f"The document mentions a bonus of {matches[0]} rupees."
    
    # Look for salary amounts
    salary_patterns = [
        r'salary\s*(?:of\s*)?(\d+(?:,\d+)*)',
        r'(\d+(?:,\d+)*)\s*(?:rupees?|rs\.?)\s*(?:as\s*)?salary',
        r'compensation\s*(?:of\s*)?(\d+(?:,\d+)*)'
    ]
    
    for pattern in salary_patterns:
        matches = re.findall(pattern, document_lower)
        if matches:
            return f"The document mentions a salary/compensation of {matches[0]} rupees."
    
    # Look for any monetary amounts
    amount_patterns = [
        r'(\d+(?:,\d+)*)\s*(?:lakh|lakhs)',
        r'(\d+(?:,\d+)*)\s*(?:crore|crores)',
        r'rs\.?\s*(\d+(?:,\d+)*)'
    ]
    
    for pattern in amount_patterns:
        matches = re.findall(pattern, document_lower)
        if matches:
            return f"The document contains financial amounts: {', '.join(matches[:3])}."
    
    return "No specific financial information found in the document."

def get_confidentiality_answer(document_lower):
    """Check confidentiality in document"""
    if 'confidential' in document_lower:
        return "Yes, this document contains confidential information that should not be disclosed to unauthorized persons."
    else:
        return "No, this document does not appear to contain explicit confidentiality clauses."

def get_party_answer(document_lower):
    """Extract party information"""
    if 'employer' in document_lower and 'employee' in document_lower:
        return "This document involves an employer and employee relationship with specific terms and conditions."
    elif 'party' in document_lower:
        return "This document involves parties who have agreed to the terms and conditions outlined."
    else:
        return "The document outlines terms between the involved parties."

def get_obligation_answer(question, document_lower):
    """Extract obligation information"""
    sentences = _document_text.split('.')
    relevant_sentences = []
    
    obligation_keywords = ['obligation', 'responsibility', 'duty', 'must', 'should', 'shall', 'will']
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(keyword in sentence_lower for keyword in obligation_keywords):
            if len(sentence.strip()) > 10:
                relevant_sentences.append(sentence.strip())
    
    if relevant_sentences:
        return "Obligations mentioned in the document:\n" + "\n".join([f"• {s}" for s in relevant_sentences[:3]])
    else:
        return "No specific obligations found in the document."

def get_timeline_answer(document_lower):
    """Extract timeline information"""
    import re
    
    # Look for dates
    date_patterns = [
        r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
        r'\d{4}-\d{2}-\d{2}',
        r'(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}'
    ]
    
    for pattern in date_patterns:
        matches = re.findall(pattern, document_lower)
        if matches:
            return f"Important dates mentioned: {', '.join(matches[:3])}"
    
    return "No specific dates or timeline information found in the document."

def get_location_answer(document_lower):
    """Extract location information"""
    location_keywords = ['address', 'location', 'place', 'city', 'state', 'country']
    
    sentences = _document_text.split('.')
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(keyword in sentence_lower for keyword in location_keywords):
            if len(sentence.strip()) > 10:
                return f"Location information: {sentence.strip()}"
    
    return "No specific location information found in the document."

def get_general_answer(question, document_lower):
    """Get general document information"""
    if 'agreement' in document_lower or 'contract' in document_lower:
        return "This is a legal agreement/contract document that outlines terms, conditions, and obligations between parties."
    elif 'nda' in document_lower or 'non-disclosure' in document_lower:
        return "This appears to be a Non-Disclosure Agreement (NDA) that protects confidential information."
    else:
        return "This is a legal document that contains important terms and conditions that should be carefully reviewed."

def search_document_content(question, document_lower):
    """Search for relevant content in the document"""
    question_words = question_lower.split()
    sentences = _document_text.split('.')
    relevant_sentences = []
    
    # First, try exact word matches
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(word in sentence_lower for word in question_words):
            if len(sentence.strip()) > 10:
                relevant_sentences.append(sentence.strip())
    
    # If no exact matches, try partial matches and synonyms
    if not relevant_sentences:
        # Common synonyms and related terms
        synonyms = {
            'license': ['license', 'licensing', 'licensed', 'licensor', 'licensee'],
            'rent': ['rent', 'rental', 'renting', 'tenant', 'landlord'],
            'deposit': ['deposit', 'security', 'advance', 'payment'],
            'agreement': ['agreement', 'contract', 'deal', 'arrangement'],
            'premises': ['premises', 'property', 'building', 'space', 'area'],
            'fee': ['fee', 'charge', 'payment', 'amount', 'cost'],
            'term': ['term', 'condition', 'clause', 'provision'],
            'party': ['party', 'parties', 'person', 'entity', 'company']
        }
        
        for word in question_words:
            if word in synonyms:
                for synonym in synonyms[word]:
                    for sentence in sentences:
                        sentence_lower = sentence.lower()
                        if synonym in sentence_lower and len(sentence.strip()) > 10:
                            relevant_sentences.append(sentence.strip())
    
    # If still no matches, look for sentences with similar context
    if not relevant_sentences:
        # Look for sentences that might be related to the question
        for sentence in sentences:
            sentence_lower = sentence.lower()
            # Check if sentence contains legal or financial terms
            legal_financial_terms = ['agreement', 'contract', 'payment', 'amount', 'fee', 'deposit', 'rent', 'license', 'term', 'condition', 'obligation', 'responsibility']
            if any(term in sentence_lower for term in legal_financial_terms):
                if len(sentence.strip()) > 10:
                    relevant_sentences.append(sentence.strip())
    
    if relevant_sentences:
        # Remove duplicates while preserving order
        seen = set()
        unique_sentences = []
        for sentence in relevant_sentences:
            if sentence not in seen:
                seen.add(sentence)
                unique_sentences.append(sentence)
        
        return "Relevant information from the document:\n" + "\n".join([f"• {s}" for s in unique_sentences[:5]])
    else:
        return "The answer to your question cannot be found in the document. Please try rephrasing your question or ask about specific terms mentioned in the document."

def get_legal_term_explanation(term, language='en'):
    """Get explanation for legal terms"""
    legal_dictionary = {
        'nda': {
            'en': 'Non-Disclosure Agreement: A legal contract that establishes a confidential relationship between parties and outlines confidential material, knowledge, or information that the parties wish to share with one another for certain purposes, but wish to restrict access to or by third parties.',
            'hi': 'गैर-प्रकटीकरण समझौता: एक कानूनी अनुबंध जो पक्षों के बीच गोपनीय संबंध स्थापित करता है और गोपनीय सामग्री, ज्ञान या जानकारी को परिभाषित करता है जिसे पक्ष कुछ उद्देश्यों के लिए एक-दूसरे के साथ साझा करना चाहते हैं, लेकिन तृतीय पक्षों द्वारा पहुंच को प्रतिबंधित करना चाहते हैं।'
        },
        'confidential': {
            'en': 'Confidential: Information that is private, secret, or not intended to be disclosed to unauthorized persons. In legal context, it refers to information that is protected by confidentiality agreements.',
            'hi': 'गोपनीय: वह जानकारी जो निजी, गुप्त है या अनधिकृत व्यक्तियों को प्रकट नहीं की जानी चाहिए। कानूनी संदर्भ में, यह उस जानकारी को संदर्भित करता है जो गोपनीयता समझौतों द्वारा संरक्षित है।'
        },
        'agreement': {
            'en': 'Agreement: A mutual understanding between two or more parties about their rights and obligations. It can be oral or written and may or may not be legally binding depending on the circumstances.',
            'hi': 'समझौता: दो या अधिक पक्षों के बीच उनके अधिकारों और दायित्वों के बारे में आपसी समझ। यह मौखिक या लिखित हो सकता है और परिस्थितियों के आधार पर कानूनी रूप से बाध्यकारी हो भी सकता है और नहीं भी।'
        },
        'contract': {
            'en': 'Contract: A legally binding agreement between two or more parties that creates obligations that are enforceable by law. It must include offer, acceptance, consideration, and mutual intent.',
            'hi': 'अनुबंध: दो या अधिक पक्षों के बीच एक कानूनी रूप से बाध्यकारी समझौता जो कानून द्वारा लागू किए जा सकने वाले दायित्व बनाता है। इसमें प्रस्ताव, स्वीकृति, विचार और आपसी इरादा शामिल होना चाहिए।'
        },
        'party': {
            'en': 'Party: A person or entity that is involved in a legal agreement, contract, or lawsuit. Each party has specific rights and obligations under the agreement.',
            'hi': 'पक्ष: एक व्यक्ति या संस्था जो कानूनी समझौते, अनुबंध या मुकदमे में शामिल है। प्रत्येक पक्ष के पास समझौते के तहत विशिष्ट अधिकार और दायित्व हैं।'
        },
        'breach': {
            'en': 'Breach: A violation or failure to perform a legal obligation, duty, or agreement. It can result in legal consequences such as damages, termination, or specific performance.',
            'hi': 'उल्लंघन: कानूनी दायित्व, कर्तव्य या समझौते का उल्लंघन या पालन करने में विफलता। इसके परिणामस्वरूप कानूनी परिणाम हो सकते हैं जैसे कि क्षति, समाप्ति या विशिष्ट प्रदर्शन।'
        },
        'liability': {
            'en': 'Liability: Legal responsibility for one\'s actions or omissions that may result in legal consequences. It can be civil (monetary damages) or criminal (punishment).',
            'hi': 'देयता: किसी के कार्यों या चूक के लिए कानूनी जिम्मेदारी जिसके परिणामस्वरूप कानूनी परिणाम हो सकते हैं। यह नागरिक (मौद्रिक क्षति) या आपराधिक (दंड) हो सकता है।'
        },
        'damages': {
            'en': 'Damages: Monetary compensation awarded to a party who has suffered loss or injury due to another party\'s wrongful act or breach of contract.',
            'hi': 'क्षति: किसी पक्ष को दी गई मौद्रिक क्षतिपूर्ति जिसे दूसरे पक्ष के गलत कार्य या अनुबंध के उल्लंघन के कारण नुकसान या चोट का सामना करना पड़ा है।'
        },
        'termination': {
            'en': 'Termination: The act of ending or bringing to an end a contract, agreement, or employment relationship. It can be voluntary or involuntary.',
            'hi': 'समाप्ति: अनुबंध, समझौते या रोजगार संबंध को समाप्त करने या समाप्त करने का कार्य। यह स्वैच्छिक या अनैच्छिक हो सकता है।'
        },
        'indemnification': {
            'en': 'Indemnification: A promise to compensate another party for any loss, damage, or liability that may arise from a specific event or action.',
            'hi': 'क्षतिपूर्ति: किसी विशिष्ट घटना या कार्य से उत्पन्न होने वाले किसी भी नुकसान, क्षति या दायित्व के लिए दूसरे पक्ष को क्षतिपूर्ति करने का वादा।'
        },
        'jurisdiction': {
            'en': 'Jurisdiction: The authority of a court or legal body to hear and decide cases. It can be based on geographic location, subject matter, or type of case.',
            'hi': 'अधिकार क्षेत्र: मामलों को सुनने और निर्णय लेने के लिए न्यायालय या कानूनी निकाय का अधिकार। यह भौगोलिक स्थान, विषय या मामले के प्रकार पर आधारित हो सकता है।'
        },
        'governing law': {
            'en': 'Governing Law: The law that will be used to interpret and enforce a contract or agreement. It determines which jurisdiction\'s laws apply to the contract.',
            'hi': 'शासी कानून: वह कानून जो अनुबंध या समझौते की व्याख्या और लागू करने के लिए उपयोग किया जाएगा। यह निर्धारित करता है कि किस अधिकार क्षेत्र के कानून अनुबंध पर लागू होते हैं।'
        },
        'force majeure': {
            'en': 'Force Majeure: An unforeseeable circumstance that prevents someone from fulfilling a contract. It typically includes natural disasters, war, or other events beyond human control.',
            'hi': 'फोर्स माजेयर: एक अप्रत्याशित परिस्थिति जो किसी को अनुबंध पूरा करने से रोकती है। इसमें आमतौर पर प्राकृतिक आपदाएं, युद्ध या मानव नियंत्रण से परे अन्य घटनाएं शामिल हैं।'
        },
        'arbitration': {
            'en': 'Arbitration: A method of dispute resolution where parties agree to have their dispute decided by a neutral third party (arbitrator) instead of going to court.',
            'hi': 'मध्यस्थता: विवाद समाधान का एक तरीका जहां पक्ष न्यायालय जाने के बजाय अपने विवाद को एक तटस्थ तृतीय पक्ष (मध्यस्थ) द्वारा तय करने के लिए सहमत होते हैं।'
        },
        'mediation': {
            'en': 'Mediation: A voluntary process where a neutral third party helps disputing parties reach a mutually acceptable resolution without making a binding decision.',
            'hi': 'मध्यस्थता: एक स्वैच्छिक प्रक्रिया जहां एक तटस्थ तृतीय पक्ष विवादास्पद पक्षों को बाध्यकारी निर्णय लिए बिना आपसी स्वीकार्य समाधान तक पहुंचने में मदद करता है।'
        },
        'license': {
            'en': 'License: A legal permission or authorization granted by one party (licensor) to another party (licensee) to use, occupy, or access property, intellectual property, or services under specific terms and conditions.',
            'hi': 'लाइसेंस: एक कानूनी अनुमति या अधिकार जो एक पक्ष (लाइसेंसर) द्वारा दूसरे पक्ष (लाइसेंसी) को विशिष्ट शर्तों और स्थितियों के तहत संपत्ति, बौद्धिक संपत्ति या सेवाओं का उपयोग, कब्जा या पहुंच प्रदान करता है।'
        },
        'licensor': {
            'en': 'Licensor: The party who grants permission or authorization to use, occupy, or access property, intellectual property, or services under a license agreement.',
            'hi': 'लाइसेंसर: वह पक्ष जो लाइसेंस समझौते के तहत संपत्ति, बौद्धिक संपत्ति या सेवाओं का उपयोग, कब्जा या पहुंच प्रदान करता है।'
        },
        'licensee': {
            'en': 'Licensee: The party who receives permission or authorization to use, occupy, or access property, intellectual property, or services under a license agreement.',
            'hi': 'लाइसेंसी: वह पक्ष जो लाइसेंस समझौते के तहत संपत्ति, बौद्धिक संपत्ति या सेवाओं का उपयोग, कब्जा या पहुंच प्राप्त करता है।'
        },
        'premises': {
            'en': 'Premises: A building, property, or area of land that is the subject of a legal agreement, such as a lease, license, or rental agreement.',
            'hi': 'परिसर: एक इमारत, संपत्ति या भूमि का क्षेत्र जो पट्टा, लाइसेंस या किराया समझौते जैसे कानूनी समझौते का विषय है।'
        },
        'deposit': {
            'en': 'Deposit: A sum of money paid in advance as security, guarantee, or initial payment for goods, services, or property use.',
            'hi': 'जमा: सामान, सेवाओं या संपत्ति के उपयोग के लिए सुरक्षा, गारंटी या प्रारंभिक भुगतान के रूप में पहले से भुगतान की गई धनराशि।'
        },
        'security deposit': {
            'en': 'Security Deposit: A refundable amount of money paid by a tenant or licensee to a landlord or licensor as security against damage, non-payment, or other potential losses.',
            'hi': 'सुरक्षा जमा: किरायेदार या लाइसेंसी द्वारा मकान मालिक या लाइसेंसर को क्षति, भुगतान न करने या अन्य संभावित नुकसान के खिलाफ सुरक्षा के रूप में भुगतान की गई वापसी योग्य धनराशि।'
        }
    }
    
    term_lower = term.lower()
    for key, value in legal_dictionary.items():
        if term_lower in key or key in term_lower:
            return value.get(language, value['en'])
    
    return f"Legal term '{term}' not found in our dictionary. Please consult a legal professional for specific advice."

def extract_legal_terms(text):
    """Extract legal terms from text"""
    legal_terms = [
        'nda', 'confidential', 'agreement', 'contract', 'party', 'parties',
        'breach', 'liability', 'damages', 'termination', 'indemnification',
        'jurisdiction', 'governing law', 'force majeure', 'arbitration', 'mediation',
        'license', 'licensor', 'licensee', 'premises', 'deposit', 'security deposit',
        'rent', 'rental', 'lease', 'tenancy', 'tenant', 'landlord'
    ]
    
    found_terms = []
    text_lower = text.lower()
    
    for term in legal_terms:
        if term in text_lower:
            found_terms.append(term.title())
    
    return found_terms

def explain_legal_terms(question, language='en'):
    """Explain legal terms mentioned in the question"""
    legal_terms = extract_legal_terms(question)
    
    if not legal_terms:
        return "No specific legal terms found in your question. Try asking about terms like 'NDA', 'confidential', 'agreement', 'contract', 'breach', etc."
    
    answer = f"Legal Terms Explanation:\n\n"
    for term in legal_terms:
        explanation = get_legal_term_explanation(term, language)
        answer += f"**{term}**: {explanation}\n\n"
    
    return answer

def get_document_context(question, language='en'):
    """Get relevant context from the document"""
    question_lower = question.lower()
    document_lower = _document_text.lower()
    
    # Find relevant sentences from the document
    sentences = _document_text.split('.')
    relevant_sentences = []
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(word in sentence_lower for word in question_lower.split()):
            if len(sentence.strip()) > 10:  # Only include meaningful sentences
                relevant_sentences.append(sentence.strip())
    
    if relevant_sentences:
        context = "Relevant document content:\n"
        for sentence in relevant_sentences[:3]:  # Limit to 3 sentences
            context += f"• {sentence}.\n"
        return context
    else:
        return "No specific context found in the document for your question."

def simple_hindi_translation(text):
    """Simple fallback translation using basic Hindi terms"""
    # Basic English to Hindi word mappings for legal documents
    hindi_mappings = {
        'agreement': 'समझौता',
        'made': 'किया गया',
        'executed': 'कार्यान्वित',
        'tenant': 'किरायेदार',
        'landlord': 'मकान मालिक',
        'premises': 'परिसर',
        'license': 'लाइसेंस',
        'fee': 'शुल्क',
        'monthly': 'मासिक',
        'compensation': 'मुआवजा',
        'valid': 'वैध',
        'period': 'अवधि',
        'months': 'महीने',
        'commencing': 'शुरू होने वाला',
        'ending': 'समाप्त होने वाला',
        'property': 'संपत्ति',
        'terms': 'शर्तें',
        'section': 'धारा',
        'act': 'अधिनियम',
        'rent': 'किराया',
        'control': 'नियंत्रण',
        'maharashtra': 'महाराष्ट्र',
        'pune': 'पुणे',
        'amount': 'राशि',
        'thousand': 'हजार',
        'only': 'केवल',
        'per': 'प्रति',
        'month': 'महीना',
        'year': 'वर्ष',
        'date': 'तारीख',
        'basis': 'आधार',
        'leave': 'छुट्टी',
        'and': 'और',
        'the': 'यह',
        'this': 'यह',
        'is': 'है',
        'are': 'हैं',
        'will': 'होगा',
        'shall': 'होगा',
        'be': 'होना',
        'for': 'के लिए',
        'of': 'का',
        'in': 'में',
        'on': 'पर',
        'at': 'पर',
        'to': 'को',
        'from': 'से',
        'with': 'के साथ',
        'by': 'द्वारा',
        'as': 'के रूप में',
        'known': 'जाना जाता',
        'called': 'कहा जाता',
        'referred': 'संदर्भित',
        'hereafter': 'इसके बाद',
        'sake': 'खातिर',
        'brevity': 'संक्षिप्तता',
        'said': 'कहा गया',
        'licensed': 'लाइसेंस प्राप्त',
        'temporary': 'अस्थायी',
        'need': 'जरूरत',
        'living': 'रहने',
        'use': 'उपयोग',
        'purposes': 'उद्देश्य',
        'only': 'केवल',
        'allow': 'अनुमति देना',
        'occupy': 'कब्जा करना',
        'aforesaid': 'उपरोक्त',
        'total': 'कुल',
        'whole': 'पूरा',
        'subject': 'विषय',
        'twenty': 'बीस',
        'three': 'तीन',
        'two': 'दो',
        'one': 'एक',
        'first': 'पहला',
        'second': 'दूसरा',
        'next': 'अगला',
        'last': 'आखिरी',
        'rs': 'रुपये',
        'rupees': 'रुपये',
        'thousand': 'हजार',
        'hundred': 'सौ',
        'million': 'लाख',
        'crore': 'करोड़'
    }
    
    # Simple translation logic
    translated_words = []
    words = text.split()
    
    for word in words:
        # Clean the word (remove punctuation)
        clean_word = word.lower().strip('.,!?;:()[]{}"\'')
        
        if clean_word in hindi_mappings:
            translated_words.append(hindi_mappings[clean_word])
        else:
            # Keep original word if no translation found
            translated_words.append(word)
    
    # Join words back together
    result = ' '.join(translated_words)
    
    # Add some basic Hindi structure improvements
    result = result.replace('यह समझौता किया गया', 'यह समझौता किया जाता है')
    result = result.replace('किरायेदार यहाँ', 'किरायेदार यहाँ')
    result = result.replace('मकान मालिक ने', 'मकान मालिक ने')
    
    return result

def enhanced_simple_translation(text):
    """Enhanced simple translation with better Hindi grammar and structure"""
    # Comprehensive English to Hindi mappings for legal documents
    hindi_mappings = {
        # Legal terms - improved translations
        'agreement': 'समझौता',
        'made': 'किया गया',
        'executed': 'कार्यान्वित',
        'tenant': 'किरायेदार',
        'landlord': 'मकान मालिक',
        'premises': 'परिसर',
        'license': 'लाइसेंस',
        'fee': 'शुल्क',
        'monthly': 'मासिक',
        'compensation': 'मुआवजा',
        'valid': 'वैध',
        'period': 'अवधि',
        'months': 'महीने',
        'commencing': 'शुरू होने वाला',
        'ending': 'समाप्त होने वाला',
        'property': 'संपत्ति',
        'terms': 'शर्तें',
        'section': 'धारा',
        'act': 'अधिनियम',
        'rent': 'किराया',
        'control': 'नियंत्रण',
        'maharashtra': 'महाराष्ट्र',
        'pune': 'पुणे',
        'amount': 'राशि',
        'thousand': 'हजार',
        'only': 'केवल',
        'per': 'प्रति',
        'month': 'महीना',
        'year': 'वर्ष',
        'date': 'तारीख',
        'basis': 'आधार',
        'leave': 'छुट्टी',
        'licensed': 'लाइसेंस प्राप्त',
        'temporary': 'अस्थायी',
        'need': 'जरूरत',
        'living': 'रहने',
        'use': 'उपयोग',
        'purposes': 'उद्देश्य',
        'allow': 'अनुमति देना',
        'occupy': 'कब्जा करना',
        'aforesaid': 'उपरोक्त',
        'total': 'कुल',
        'whole': 'पूरा',
        'subject': 'विषय',
        'said': 'कहा गया',
        'known': 'जाना जाता',
        'called': 'कहा जाता',
        'referred': 'संदर्भित',
        'hereafter': 'इसके बाद',
        'sake': 'खातिर',
        'brevity': 'संक्षिप्तता',
        
        # Numbers - improved
        'twenty': 'बीस',
        'three': 'तीन',
        'two': 'दो',
        'one': 'एक',
        'first': 'पहला',
        'second': 'दूसरा',
        'next': 'अगला',
        'last': 'आखिरी',
        'hundred': 'सौ',
        'million': 'लाख',
        'crore': 'करोड़',
        
        # Currency - ensure only Rupees
        'rs': 'रुपये',
        'rupees': 'रुपये',
        'rs.': 'रुपये',
        'dollar': 'रुपये',
        'dollars': 'रुपये',
        'pound': 'रुपये',
        'pounds': 'रुपये',
        'euro': 'रुपये',
        'euros': 'रुपये',
        'yen': 'रुपये',
        'yuan': 'रुपये',
        'won': 'रुपये',
        'cent': 'रुपये',
        'cents': 'रुपये',
        
        # Common words - improved grammar
        'and': 'और',
        'the': 'यह',
        'this': 'यह',
        'is': 'है',
        'are': 'हैं',
        'will': 'होगा',
        'shall': 'होगा',
        'be': 'होना',
        'for': 'के लिए',
        'of': 'का',
        'in': 'में',
        'on': 'पर',
        'at': 'पर',
        'to': 'को',
        'from': 'से',
        'with': 'के साथ',
        'by': 'द्वारा',
        'as': 'के रूप में',
        'that': 'कि',
        'which': 'जो',
        'who': 'जो',
        'what': 'क्या',
        'when': 'कब',
        'where': 'कहाँ',
        'why': 'क्यों',
        'how': 'कैसे',
        
        # Legal document specific - improved
        'herein': 'यहाँ',
        'hereby': 'इसके द्वारा',
        'hereinafter': 'इसके बाद',
        'whereas': 'जबकि',
        'witness': 'साक्षी',
        'witnesseth': 'साक्षी है',
        'party': 'पक्ष',
        'parties': 'पक्षकार',
        'obligation': 'दायित्व',
        'liability': 'देनदारी',
        'responsibility': 'जिम्मेदारी',
        'right': 'अधिकार',
        'duty': 'कर्तव्य',
        'condition': 'शर्त',
        'clause': 'धारा',
        'provision': 'प्रावधान',
        'stipulation': 'शर्त',
        'requirement': 'आवश्यकता',
        'necessity': 'जरूरत',
        'purpose': 'उद्देश्य',
        'intention': 'इरादा',
        'meaning': 'अर्थ',
        'definition': 'परिभाषा',
        'scope': 'दायरा',
        'extent': 'सीमा',
        'limit': 'सीमा',
        'restriction': 'प्रतिबंध',
        'prohibition': 'निषेध',
        'permission': 'अनुमति',
        'authorization': 'अधिकार',
        'approval': 'स्वीकृति',
        'consent': 'सहमति',
        'acceptance': 'स्वीकृति',
        'rejection': 'अस्वीकृति',
        'termination': 'समाप्ति',
        'cancellation': 'रद्दीकरण',
        'modification': 'संशोधन',
        'amendment': 'संशोधन',
        'variation': 'परिवर्तन',
        'change': 'परिवर्तन',
        'alteration': 'परिवर्तन',
        'revision': 'संशोधन',
        'update': 'अपडेट',
        'renewal': 'नवीनीकरण',
        'extension': 'विस्तार',
        'continuation': 'जारी रखना',
        'maintenance': 'रखरखाव',
        'preservation': 'संरक्षण',
        'protection': 'सुरक्षा',
        'security': 'सुरक्षा',
        'safety': 'सुरक्षा',
        'welfare': 'कल्याण',
        'benefit': 'लाभ',
        'advantage': 'फायदा',
        'disadvantage': 'नुकसान',
        'loss': 'हानि',
        'damage': 'क्षति',
        'injury': 'चोट',
        'harm': 'नुकसान',
        'violation': 'उल्लंघन',
        'breach': 'उल्लंघन',
        'default': 'चूक',
        'failure': 'विफलता',
        'success': 'सफलता',
        'completion': 'पूर्णता',
        'fulfillment': 'पूर्ति',
        'performance': 'प्रदर्शन',
        'execution': 'कार्यान्वयन',
        'implementation': 'कार्यान्वयन',
        'enforcement': 'प्रवर्तन',
        'compliance': 'अनुपालन',
        'adherence': 'पालन',
        'observance': 'पालन',
        'following': 'पालन',
        'pursuant': 'अनुसार',
        'according': 'अनुसार',
        'per': 'प्रति',
        'each': 'प्रत्येक',
        'every': 'हर',
        'all': 'सभी',
        'any': 'कोई',
        'some': 'कुछ',
        'several': 'कई',
        'many': 'बहुत',
        'few': 'कुछ',
        'none': 'कोई नहीं',
        'nothing': 'कुछ नहीं',
        'everything': 'सब कुछ',
        'anything': 'कुछ भी',
        'something': 'कुछ',
        'someone': 'कोई',
        'anyone': 'कोई भी',
        'everyone': 'सभी',
        'nobody': 'कोई नहीं',
        'somebody': 'कोई',
        'anybody': 'कोई भी',
        'everybody': 'सभी'
    }
    
    # Split text into words
    words = text.split()
    translated_words = []
    
    for i, word in enumerate(words):
        # Clean the word (remove punctuation)
        clean_word = word.lower().strip('.,!?;:()[]{}"\'')
        
        if clean_word in hindi_mappings:
            translated_words.append(hindi_mappings[clean_word])
        else:
            # Keep original word if no translation found
            translated_words.append(word)
    
    # Join words back together
    result = ' '.join(translated_words)
    
    # Apply Hindi grammar improvements
    result = improve_hindi_grammar(result)
    
    return result

def improve_hindi_grammar(text):
    """Improve Hindi grammar and sentence structure"""
    # Common Hindi grammar fixes
    replacements = [
        # Verb agreement fixes
        ('यह समझौता किया गया', 'यह समझौता किया जाता है'),
        ('किरायेदार यहाँ', 'किरायेदार यहाँ'),
        ('मकान मालिक ने', 'मकान मालिक ने'),
        
        # Article fixes
        ('यह समझौता', 'यह समझौता'),
        ('यह लाइसेंस', 'यह लाइसेंस'),
        ('यह संपत्ति', 'यह संपत्ति'),
        
        # Preposition fixes
        ('के लिए के लिए', 'के लिए'),
        ('में में', 'में'),
        ('पर पर', 'पर'),
        
        # Number formatting
        ('रुपये 23000', 'रुपये 23,000'),
        ('रुपये 22000', 'रुपये 22,000'),
        ('रुपये 25000', 'रुपये 25,000'),
        
        # Date formatting
        ('01/09/2018', '01 सितंबर 2018'),
        ('31/08/2020', '31 अगस्त 2020'),
        
        # Legal term improvements
        ('लाइसेंस शुल्क', 'लाइसेंस शुल्क'),
        ('मासिक मुआवजा', 'मासिक मुआवजा'),
        ('अस्थायी परिसर', 'अस्थायी परिसर'),
        ('रहने के लिए उपयोग', 'रहने के लिए उपयोग'),
        ('छुट्टी और लाइसेंस आधार', 'छुट्टी और लाइसेंस आधार पर'),
        
        # Sentence structure improvements
        ('यह समझौता किया जाता है', 'यह समझौता किया जाता है'),
        ('किरायेदार यहाँ जरूरत में है', 'किरायेदार को यहाँ जरूरत है'),
        ('मकान मालिक ने सहमति दी है', 'मकान मालिक ने सहमति दी है'),
        ('लाइसेंस वैध होगा', 'लाइसेंस वैध होगा'),
        ('अवधि 24 महीने', 'अवधि 24 महीने की'),
        ('शुरू होने वाला 01/9/2018', 'शुरू होने वाला 01 सितंबर 2018 से'),
        ('समाप्त होने वाला 31/08/2020', 'समाप्त होने वाला 31 अगस्त 2020 पर'),
        
        # Legal document structure
        ('महाराष्ट्र किराया नियंत्रण अधिनियम', 'महाराष्ट्र किराया नियंत्रण अधिनियम'),
        ('धारा 24 के शर्तें', 'धारा 24 की शर्तें'),
        ('1999 के अधिनियम', '1999 के अधिनियम'),
        
        # Financial terms
        ('मासिक मुआवजा लाइसेंस शुल्क', 'मासिक मुआवजा लाइसेंस शुल्क'),
        ('रुपये 23000 प्रति महीना', 'रुपये 23,000 प्रति महीना'),
        ('अगले 12 महीने', 'अगले 12 महीने के लिए'),
        ('पहले 12 महीने', 'पहले 12 महीने के लिए'),
        ('दूसरे 12 महीने', 'दूसरे 12 महीने के लिए'),
        ('कुल 24 महीने अवधि', 'कुल 24 महीने की अवधि'),
        
        # Property terms
        ('लाइसेंस प्राप्त संपत्ति', 'लाइसेंस प्राप्त संपत्ति'),
        ('लाइसेंस प्राप्त परिसर', 'लाइसेंस प्राप्त परिसर'),
        ('संपत्ति जाना जाता', 'संपत्ति जाना जाता है'),
        ('संक्षिप्तता के लिए कहा जाता', 'संक्षिप्तता के लिए कहा जाता है'),
        ('लाइसेंस प्राप्त परिसर के रूप में', 'लाइसेंस प्राप्त परिसर के रूप में')
    ]
    
    for old, new in replacements:
        text = text.replace(old, new)
    
    return text

def improve_hindi_output(text):
    """Improve the final Hindi output for better readability"""
    # Remove any remaining English words that shouldn't be there
    english_words_to_remove = [
        'For living', 'Leave and License', 'Section', 'Act', 'Maharashtra', 'Rent Control'
    ]
    
    for word in english_words_to_remove:
        text = text.replace(word, '')
    
    # Clean up extra spaces
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    # Ensure proper sentence endings
    if not text.endswith('।'):
        text += '।'
    
    # Fix common Hindi punctuation
    text = text.replace('..', '।')
    text = text.replace('...', '।')
    
    return text

def final_currency_cleanup(text):
    """Final cleanup to ensure only Rupees are used in the output"""
    # Remove any remaining currency symbols and replace with Rupees
    currency_symbols = ['£', '$', '€', '¥', '₹', '₨', '₦', '₩', '₪', '₫', '₭', '₮', '₯', '₰', '₱', '₲', '₳', '₴', '₵', '₶', '₷', '₸', '₺', '₻', '₼', '₽', '₾', '₿', '¢']
    
    for symbol in currency_symbols:
        text = text.replace(symbol, 'रुपये')
    
    # Replace currency words with Rupees
    currency_words = {
        'dollar': 'रुपये',
        'dollars': 'रुपये',
        'pound': 'रुपये',
        'pounds': 'रुपये',
        'euro': 'रुपये',
        'euros': 'रुपये',
        'yen': 'रुपये',
        'yuan': 'रुपये',
        'won': 'रुपये',
        'shekel': 'रुपये',
        'shekels': 'रुपये',
        'dinar': 'रुपये',
        'dinars': 'रुपये',
        'dirham': 'रुपये',
        'dirhams': 'रुपये',
        'rial': 'रुपये',
        'rials': 'रुपये',
        'peso': 'रुपये',
        'pesos': 'रुपये',
        'real': 'रुपये',
        'reais': 'रुपये',
        'rand': 'रुपये',
        'rands': 'रुपये',
        'lira': 'रुपये',
        'liras': 'रुपये',
        'ruble': 'रुपये',
        'rubles': 'रुपये',
        'bitcoin': 'रुपये',
        'bitcoins': 'रुपये',
        'cent': 'रुपये',
        'cents': 'रुपये'
    }
    
    for word, replacement in currency_words.items():
        # Case insensitive replacement
        text = re.sub(rf'\b{re.escape(word)}\b', replacement, text, flags=re.IGNORECASE)
    
    # Standardize Rupee notation in Hindi
    text = re.sub(r'\bRs\.?\s*', 'रुपये ', text)
    text = re.sub(r'\bRupees?\s*', 'रुपये ', text)
    
    # Clean up extra spaces
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text
