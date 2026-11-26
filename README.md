# DocuMind: A Multimodal RAG-Based Intelligent Document Assistant

## Project Overview

DocuMind is an AI-powered intelligent document assistant designed to help users interact with and understand their documents through natural language queries.

The system uses a Retrieval-Augmented Generation (RAG) approach to retrieve relevant information from uploaded documents and generate context-aware responses.

It aims to simplify document analysis, information retrieval, and learning through an interactive interface.

## Key Features

- **Document Upload:** Upload and process documents for intelligent analysis.
- **Multimodal Document Processing:** Support for extracting information from document text, scanned pages, tables, images, and diagrams.
- **OCR Integration:** Extract text from scanned documents using Optical Character Recognition.
- **Semantic Search:** Retrieve relevant document information using vector embeddings and FAISS.
- **AI-Powered Question Answering:** Ask questions about uploaded documents using natural language.
- **Source References:** Provide page-level references to support retrieved information.
- **AI Study Mode:** Generate learning materials from uploaded documents.
- **Quiz Generation:** Create multiple-choice questions for practice.
- **Flashcards:** Generate flashcards for revision.
- **Question Generation:** Generate short-answer and long-answer questions.
- **Chapter Summaries:** Generate study-oriented summaries.
- **Audio Summaries:** Convert generated summaries into audio.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM Integration | Ollama |
| Vector Database | FAISS |
| Embedding Model | Sentence Transformers |
| OCR | Tesseract |
| Document Processing | PyMuPDF |
| Data Processing | NumPy, Pandas |
| Audio Generation | Piper TTS |

## Project Structure

```text
DocuMind/
│
├── app.py
├── study_mode.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dishasingh220/Documind.git
```

### 2. Navigate to the Project Folder

```bash
cd Documind
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Install and Configure Required Tools

The application also requires:

- Ollama installed and running.
- The language models configured in the application.
- Tesseract OCR installed and accessible.
- The required Piper voice model for audio generation.

These tools and their model files are not included in this repository.

### 6. Run the Application

```bash
streamlit run app.py
```

## Project Objective

The primary objective of DocuMind is to make document understanding more interactive and efficient by combining document processing, semantic retrieval, and AI-powered generation in one platform.

## Future Scope

- Improved support for additional document formats.
- Enhanced multimodal information extraction.
- Better retrieval accuracy and response quality.
- Additional learning and revision features.
- Improved deployment and scalability.

## Project Category

Artificial Intelligence, Natural Language Processing, Information Retrieval, and Retrieval-Augmented Generation (RAG).

---

**Developed as a Final Year Academic Project.**
