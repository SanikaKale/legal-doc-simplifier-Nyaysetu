# NYAYSETU - Legal Document Simplifier

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Flask](https://img.shields.io/badge/flask-2.3.3-green)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

NYAYSETU is an AI-powered legal document simplification tool that helps make complex legal documents more accessible and understandable. It provides automatic summarization and translation capabilities for legal documents in English and Hindi.

## ✨ Features

- 📄 **Multi-Format Support**: Process PDF, DOCX, and TXT files
- 🤖 **AI-Powered Summarization**: Automatically generates concise summaries of legal documents
- 🌐 **Bilingual Support**: Translate and summarize documents in English and Hindi
- 🔒 **Secure Processing**: File validation and size limits for secure document handling
- 🎨 **Modern UI**: Clean, responsive web interface
- 🐳 **Docker Ready**: Easy deployment with Docker and Docker Compose
- 📊 **Logging**: Comprehensive logging for monitoring and debugging
- ⚡ **Health Monitoring**: Built-in health check endpoint

## 🛠️ Tech Stack

- **Backend**: Flask (Python)
- **AI Models**: 
  - Hugging Face Transformers
  - BART Large CNN (Summarization)
  - NLLB-200 / Helsinki-NLP (Translation)
- **Document Processing**: PyPDF2, python-docx
- **ML Framework**: PyTorch
- **Web Server**: Gunicorn (Production)
- **Containerization**: Docker

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM recommended (for model loading)
- 2GB+ disk space (for models and dependencies)

### Optional
- Docker and Docker Compose (for containerized deployment)

## 🚀 Installation

### Local Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd ldcs
```

2. **Create a virtual environment**
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Create necessary directories**
```bash
mkdir uploads logs
```

5. **Run the application**
```bash
python app.py
```

The application will be available at `http://localhost:5000`

### Docker Setup

1. **Build and run with Docker Compose**
```bash
docker-compose up -d
```

2. **View logs**
```bash
docker-compose logs -f
```

3. **Stop the application**
```bash
docker-compose down
```

## 📖 Usage

### Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Upload a legal document (PDF, DOCX, or TXT)
3. Select the output language (English or Hindi)
4. Click "Process Document"
5. View the generated summary or translation

### API Endpoints

#### Health Check
```http
GET /health
```
Returns the service health status.

**Response:**
```json
{
  "status": "healthy",
  "service": "NYAYSETU Legal Document Simplifier",
  "version": "1.0.0"
}
```

#### Process Document
```http
POST /process
Content-Type: multipart/form-data
```

**Parameters:**
- `file`: Document file (PDF, DOCX, or TXT)
- `lang`: Language code (`en` for English, `hi` for Hindi)

**Response:**
```json
{
  "summary": "Generated summary or translation..."
}
```

#### Translate Text
```http
POST /translate
Content-Type: application/json
```

**Request Body:**
```json
{
  "text": "Text to translate"
}
```

**Response:**
```json
{
  "translated_text": "Translated text in Hindi..."
}
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | development | Flask environment |
| `FLASK_DEBUG` | False | Debug mode |
| `MAX_FILE_SIZE` | 52428800 | Maximum file size (50MB) |
| `UPLOAD_FOLDER` | uploads | Upload directory |
| `LOG_LEVEL` | INFO | Logging level |

### File Limitations

- **Maximum file size**: 50MB
- **Supported formats**: PDF, DOCX, TXT
- **Minimum text length**: 10 characters

## 📁 Project Structure

```
ldcs/
├── app.py                  # Main Flask application
├── dct.py                  # Document processing and ML logic
├── requirements.txt        # Python dependencies
├── docker-compose.yaml     # Docker Compose configuration
├── dockerfile.dockerfile   # Docker image definition
├── nyaysetu.log           # Application logs
├── templates/
│   └── index.html         # Web interface
├── uploads/               # Temporary file storage
└── venv/                  # Virtual environment (local)
```

## 🤖 AI Models Used

### Summarization
- **Model**: `facebook/bart-large-cnn`
- **Purpose**: Generate concise summaries of legal documents
- **Language**: English

### Translation
- **Primary Model**: `facebook/nllb-200-distilled-600M`
- **Fallback Models**: 
  - `Helsinki-NLP/opus-mt-en-hi`
  - `Helsinki-NLP/opus-mt-en-hi-v2`
  - `facebook/mbart-large-50-many-to-many-mmt`
- **Purpose**: English to Hindi translation
- **Languages**: English → Hindi

The application automatically tries fallback models if the primary model fails to load.

## 🔍 Features in Detail

### Document Processing
- Extracts text from PDF, DOCX, and TXT files
- Validates file format and size
- Handles corrupted files gracefully
- Case-insensitive file extension handling

### Legal Text Analysis
- Identifies and preserves legal terms
- Maintains document context
- Handles complex legal language
- Generates structured summaries

### Multilingual Support
- English summarization
- English to Hindi translation
- Legal terminology preservation
- Context-aware translation

## 🚨 Error Handling

The application includes comprehensive error handling:
- File validation errors (400)
- Processing errors (500)
- File size limits (413)
- Endpoint not found (404)
- Detailed error logging

## 📊 Monitoring and Logging

Logs are written to:
- **File**: `nyaysetu.log`
- **Console**: Standard output
- **Format**: Timestamp, Logger Name, Level, Message

Log entries include:
- Application startup information
- File processing events
- Model loading status
- Error traces and debugging information

## 🐳 Docker Deployment

### Resource Limits
- **Memory**: 2GB minimum, 4GB maximum
- **CPU**: 1.0 core minimum, 2.0 cores maximum

### Health Check
- **Interval**: 30 seconds
- **Timeout**: 10 seconds
- **Retries**: 3
- **Start Period**: 60 seconds

### Volumes
- `./uploads:/app/uploads` - Document storage
- `./logs:/app/logs` - Log files

## 🔒 Security Considerations

- File size validation (50MB limit)
- Secure filename handling
- Allowed file extension whitelist
- Temporary file cleanup after processing
- No file persistence after processing

## 🛣️ Roadmap

Future enhancements:
- [ ] Support for more Indian languages
- [ ] Batch document processing
- [ ] Document comparison features
- [ ] Export summaries to different formats
- [ ] User authentication and document history
- [ ] API rate limiting
- [ ] Advanced legal term glossary

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- Sanika Kale

## 🙏 Acknowledgments

- Hugging Face for the Transformers library
- Facebook AI for BART and NLLB models
- Helsinki-NLP for translation models
- Flask community for the web framework

---
Screenshots:


<img width="1914" height="968" alt="Screenshot 2025-10-10 180908" src="https://github.com/user-attachments/assets/c4e5c568-bcf1-4727-a139-695dbc3b048b" />


<img width="1657" height="884" alt="Screenshot 2025-10-10 181129" src="https://github.com/user-attachments/assets/1b633125-204e-468b-abb6-04c42be93c60" />


<img width="1917" height="971" alt="Screenshot 2025-10-10 181141" src="https://github.com/user-attachments/assets/f02138ae-de6d-4e8c-a227-4ae8e68edfca" />


<img width="1916" height="926" alt="Screenshot 2025-10-10 181204" src="https://github.com/user-attachments/assets/48d6ef2a-6028-4e2e-ada3-d9cf5b0b945f" />


<img width="1916" height="941" alt="Screenshot 2025-10-10 181642" src="https://github.com/user-attachments/assets/0e8e2969-6780-4f7e-a8ca-d21875d565a5" />


<img width="1919" height="969" alt="Screenshot 2025-10-10 183319" src="https://github.com/user-attachments/assets/68492cd5-682f-4dff-8f58-609e77ff3c1f" />
