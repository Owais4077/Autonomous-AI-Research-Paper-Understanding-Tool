# Research Paper Analysis Agent

An autonomous Streamlit web application that analyzes research papers using Retrieval-Augmented Generation (RAG) with Google Gemini AI.

## Features

- **PDF Upload**: Upload research paper PDFs for analysis
- **RAG Pipeline**: Extracts text, creates embeddings, and performs semantic search
- **Structured Analysis**: Generates detailed reports on paper overview, contributions, datasets, methodology, results, weaknesses, future work, and impact
- **Peer Reviewer Mode**: Provides critical analysis like a conference reviewer
- **Google Gemini Integration**: Uses Google's Gemini 1.5 Flash model for analysis

## Prerequisites

- Python 3.8+
- Google API Key (from Google AI Studio)

## Installation

1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up your Google API key:
   - Option 1: Create a `.env` file in the project root:
     ```
     GOOGLE_API_KEY=your_api_key_here
     ```
   - Option 2: Enter the key directly in the app's sidebar

## Usage

1. Run the application:
   ```bash
   streamlit run app.py
   ```
2. Open your browser to `http://localhost:8501`
3. Enter your Google API key in the sidebar
4. Upload a PDF research paper
5. Select analysis mode (Standard Analysis or Peer Reviewer)
6. View the generated structured report

## Analysis Modes

### Standard Analysis
Provides a comprehensive breakdown including:
- Paper overview (title, domain, problem, motivation)
- Key contributions
- Datasets used
- Methodology summary
- Results and findings
- Weaknesses and limitations
- Future work ideas
- Practical and research impact

### Peer Reviewer Mode
Offers critical evaluation covering:
- Strengths
- Weaknesses
- Novelty assessment
- Soundness evaluation
- Clarity review
- Future scope

## Dependencies

- streamlit: Web app framework
- langchain: LLM orchestration
- langchain-community: Community integrations
- langchain-google-genai: Google Gemini integration
- langchain-text-splitters: Text splitting utilities
- pypdf: PDF text extraction
- faiss-cpu: Vector database
- python-dotenv: Environment variable management

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Ensure all dependencies are installed with `pip install -r requirements.txt`

2. **API Key Errors**: Verify your Google API key is valid and has Gemini API access

3. **PDF Processing Errors**: Ensure the PDF is not corrupted and contains extractable text

4. **Memory Issues**: Large PDFs may require more RAM; try smaller files or increase system memory

### Pydantic Warning
If you see a Pydantic V1 compatibility warning with Python 3.14+, this is harmless and doesn't affect functionality.

## Architecture

The app uses a RAG pipeline:
1. PDF text extraction using PyPDFLoader
2. Text chunking with RecursiveCharacterTextSplitter
3. Embedding generation with GoogleGenerativeAIEmbeddings
4. Vector storage in FAISS
5. Retrieval of top-k relevant chunks
6. Prompt engineering for structured analysis
7. LLM generation with Gemini 1.5 Flash

## Security Notes

- API keys are handled securely and not stored permanently
- Uploaded PDFs are processed temporarily and cleaned up after analysis
- No data is sent to external servers except Google Gemini API

## Contributing

Feel free to submit issues or pull requests for improvements.

## License

This project is open-source. Please check individual dependency licenses.