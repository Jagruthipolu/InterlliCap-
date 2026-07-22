# IntelliCap AI

**IntelliCap AI** is an AI-powered web application that ingests, organizes, analyzes, searches, and compares image datasets. The platform combines state-of-the-art computer vision and natural language processing models with efficient metadata storage and semantic search to provide an intelligent image management experience.

Built with **Streamlit**, **OpenAI CLIP**, **Salesforce BLIP**, **Sentence Transformers**, **SQLite**, **ChromaDB**, and **Plotly**, IntelliCap AI supports both a full deep-learning pipeline and a lightweight demo mode for quick testing.
---
## Features

### Multi-Domain Image Classification (CLIP)

Automatically classifies uploaded images into one of the supported domains:

* 🌾 Agriculture
* 🏥 Medical
* 🍔 Food
* 👕 Fashion
* 🛰️ Satellite
* 🏭 Industrial
* ❓ General / Unknown

Zero-shot classification enables domain prediction without training a custom classifier.
---
### AI Image Captioning (BLIP)

Generates natural language captions describing uploaded images.

Example:

> *"A healthy green crop field under sunlight."*

These captions are later used for semantic search and comparison.
---
### Semantic Image Search

Search your image collection using natural language.

Example queries:

* `green crops`
* `damaged leaves`
* `medical equipment`
* `industrial machinery`

The system:

* Generates captions using BLIP
* Converts captions into 384-dimensional embeddings using **all-MiniLM-L6-v2**
* Stores embeddings in **ChromaDB**
* Retrieves the most semantically similar images
* Joins metadata from SQLite for fast results
---
### Image Comparison

Compare two uploaded images side by side.

Features include:

* Visual cosine similarity using CLIP image embeddings
* Similarity progress bar
* Shared concept extraction
* Caption comparison
* Domain comparison
### Analytics Dashboard

Interactive Plotly dashboards visualize dataset statistics including:

* Domain distribution
* Processing time
* Average file size
* Caption length
* Image resolution metrics
* Dataset summaries
---
### Metadata Management

Every processed image stores:

* Filename
* File path
* Domain
* Classification confidence
* AI-generated caption
* Processing time
* File size
* Resolution
* Timestamp

SQLite is used for persistent structured storage.
---
### Production & Demo Mode

Two execution modes are available.

#### Demo Mode

Fast CPU-friendly mode using:

* Rule-based domain prediction
* Deterministic mock embeddings

Ideal for:

* Demonstrations
* Offline testing
* Low-resource systems

#### Production Mode

Runs the complete AI pipeline using:

* OpenAI CLIP
* Salesforce BLIP
* Sentence Transformers

Models are downloaded automatically on first use and cached locally.
---
# Project Structure

```text
aiml proj/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── uploads/
│   └── test_uploads/
│
├── database/
│   ├── db_manager.py
│   └── chroma_manager.py
│
├── pipeline/
│   ├── models.py
│   └── orchestrator.py
│
├── reports/
│   └── report_generator.py
│
└── scratch/
    └── verify_pipeline.py
```

---

# Architecture

```text
                Upload Image
                      │
                      ▼
            Image Validation
                      │
                      ▼
          CLIP Domain Classification
                      │
                      ▼
         BLIP Caption Generation
                      │
                      ▼
 Sentence Transformer Embedding
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
     SQLite Database        ChromaDB Index
          │                       │
          └───────────┬───────────┘
                      ▼
          Semantic Search Results
                      │
                      ▼
       Analytics & Image Comparison
```
# Technology Stack

| Category          | Technologies                             |
| ----------------- | ---------------------------------------- |
| Frontend          | Streamlit                                |
| Computer Vision   | OpenAI CLIP                              |
| Image Captioning  | Salesforce BLIP                          |
| Embeddings        | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Database   | ChromaDB                                 |
| Metadata Database | SQLite                                   |
| Visualization     | Plotly                                   |
| Image Processing  | Pillow                                   |
| Reporting         | Pandas                                   |

---

# Installation

Clone the repository:

```bash
git clone https://github.com/Jagruthipolu/InterlliCap-.git
cd InterlliCap-
```

Create a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Application

Start the Streamlit server:

```bash
python -m streamlit run app.py --server.port 8501
```

Open your browser:

```
http://localhost:8501
```

---

# Demo Mode

Enable **Demo Mode** from the Streamlit sidebar.

Benefits:

* Fast startup
* No model downloads
* CPU-friendly
* Great for presentations and testing

Disable Demo Mode to use the full AI pipeline.

---

# Verification

Run the automated verification suite:

```bash
python scratch/verify_pipeline.py
```

Expected output:

```text
--- Running IntelliCap AI Pipeline Verification ---

SQLite Database Initialized

ChromaDB Initialized

Pipeline Processing Successful

Semantic Search Successful

Image Comparison Successful

ALL PIPELINE CHECKS PASSED SUCCESSFULLY
```

---

# Core Modules

### `app.py`

Main Streamlit application.

Responsibilities:

* Multi-page UI
* Upload handling
* Semantic search
* Analytics dashboard
* Image comparison
* Session management
* Theme styling

---

### `pipeline/models.py`

Loads AI models.

Includes:

* CLIP
* BLIP
* Sentence Transformers
* Mock Engine (Demo Mode)

---

### `pipeline/orchestrator.py`

Coordinates the processing pipeline.

Steps:

1. Validate image
2. Resize while preserving aspect ratio
3. Predict domain
4. Generate caption
5. Create embedding
6. Save metadata
7. Store vector embedding

---

### `database/db_manager.py`

SQLite CRUD operations for image metadata.

---

### `database/chroma_manager.py`

Handles ChromaDB vector storage and semantic retrieval.

---

### `reports/report_generator.py`

Exports processed metadata into CSV reports using Pandas.

---

# Example Workflow

1. Upload an image.
2. IntelliCap classifies its domain.
3. BLIP generates an AI caption.
4. Metadata is stored in SQLite.
5. Caption embeddings are indexed in ChromaDB.
6. Search images using natural language.
7. Compare images using CLIP similarity.
8. Explore analytics through interactive dashboards.

---

# Future Enhancements

* User authentication
* Batch image processing
* Cloud storage integration
* REST API support
* OCR for document images
* Face detection and recognition
* Multi-language caption generation
* Docker deployment
* CI/CD pipeline
* Model fine-tuning support

---

# License

This project is intended for educational, research, and demonstration purposes.

---

# Author

**Jagruthi Polu**

GitHub: https://github.com/Jagruthipolu

---

## Screenshots

You can include screenshots here:

* Home Page
* Image Upload
* Semantic Search
* Analytics Dashboard
* Image Comparison

---

## Acknowledgements

This project leverages several outstanding open-source technologies:

* OpenAI CLIP
* Salesforce BLIP
* Sentence Transformers
* ChromaDB
* Streamlit
* Plotly
* Pillow
* SQLite
* Pandas
