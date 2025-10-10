import os
import logging
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from dct import extract_text_from_docx, extract_text_from_pdf, summarize_text, translate_text, set_document_text

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('nyaysetu.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
MAX_FILE_SIZE = 50 * 1024 * 1024  
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_file(file):
    """Validate uploaded file"""
    if not file:
        return False, "No file provided"
    
    if file.filename == '':
        return False, "No file selected"
    
    if not allowed_file(file.filename):
        return False, f"File type not allowed. Please upload: {', '.join(ALLOWED_EXTENSIONS)}"
    
    # Check file size
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)  # Reset file pointer
    
    if file_size > MAX_FILE_SIZE:
        return False, f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
    
    return True, "File is valid"

@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring"""
    return jsonify({
        'status': 'healthy',
        'service': 'NYAYSETU Legal Document Simplifier',
        'version': '1.0.0'
    })

@app.route('/process', methods=['POST'])
def process():
    """Process uploaded document"""
    try:
        # Validate request
        if 'file' not in request.files:
            logger.warning("No file in request")
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        lang = request.form.get('lang', 'en')
        
        # Validate file
        is_valid, message = validate_file(file)
        if not is_valid:
            logger.warning(f"File validation failed: {message}")
            return jsonify({'error': message}), 400
        
        # Secure filename and save file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        logger.info(f"Processing file: {filename} for language: {lang}")
        
        # Extract text based on file type
        try:
            filename_lower = filename.lower()
            if filename_lower.endswith('.docx'):
                text = extract_text_from_docx(file_path)
            elif filename_lower.endswith('.pdf'):
                text = extract_text_from_pdf(file_path)
            elif filename_lower.endswith('.txt'):
                text = file.read().decode('utf-8')
            else:
                return jsonify({'error': 'Unsupported file type'}), 400
            
            if not text or len(text.strip()) < 10:
                return jsonify({'error': 'Document appears to be empty or contains insufficient text'}), 400
                
        except Exception as e:
            logger.error(f"Error extracting text from {filename}: {str(e)}")
            return jsonify({'error': 'Error reading document. Please ensure the file is not corrupted.'}), 500
        
        # Set document text for processing
        set_document_text(text)
        
        # Process based on language
        try:
            if lang == 'en':
                # Generate summary in English
                summary = summarize_text(text, language='en')
                logger.info(f"Summary generated for {filename}")
            elif lang == 'hi':
                # Generate summary and translate to Hindi
                summary = summarize_text(text, language='hi')
                logger.info(f"Translation completed for {filename}")
            else:
                return jsonify({'error': 'Unsupported language'}), 400
            
            # Clean up uploaded file
            try:
                os.remove(file_path)
                logger.info(f"Cleaned up file: {filename}")
            except:
                pass  # Don't fail if cleanup fails
            
            return jsonify({'summary': summary})
            
        except Exception as e:
            logger.error(f"Error processing document {filename}: {str(e)}")
            return jsonify({'error': 'Error processing document. Please try again.'}), 500
            
    except Exception as e:
        logger.error(f"Unexpected error in process endpoint: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred. Please try again.'}), 500

@app.route('/translate', methods=['POST'])
def translate():
    """Translate text to Hindi"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        text = data.get('text', '')
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        logger.info("Translating text to Hindi")
        
        try:
            translated = translate_text(text, tgt='hi')
            logger.info("Translation completed successfully")
            return jsonify({'translated_text': translated})
        except Exception as e:
            logger.error(f"Translation error: {str(e)}")
            return jsonify({'error': 'Translation failed. Please try again.'}), 500
            
    except Exception as e:
        logger.error(f"Unexpected error in translate endpoint: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred'}), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': f'File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB'}), 413

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server errors"""
    logger.error(f"Internal server error: {str(e)}")
    return jsonify({'error': 'Internal server error. Please try again later.'}), 500

if __name__ == '__main__':
    logger.info("Starting NYAYSETU Legal Document Simplifier")
    logger.info(f"Upload folder: {UPLOAD_FOLDER}")
    logger.info(f"Max file size: {MAX_FILE_SIZE // (1024*1024)}MB")
    logger.info(f"Allowed extensions: {ALLOWED_EXTENSIONS}")
    
    app.run(host='0.0.0.0', port=5000, debug=False)