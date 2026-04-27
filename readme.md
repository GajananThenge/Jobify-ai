# Jobify AI 🚀
### Intelligent Resume-to-Job Matching Engine

Jobify AI is a modern job search platform that eliminates manual searching. Instead of typing keywords, users simply **upload their resume**, and the engine uses AI to analyze their skills and experience to find the most relevant job opportunities instantly.

---

## 🛠 Features
- **Smart Parsing**: Automatically extracts skills, experience, and titles from PDF/Docx resumes.
- **Semantic Matching**: Uses **AiMatch** technology to understand the *context* of a candidate's profile, not just keywords.
- **LLM Reranking**: Leverages Large Language Models to rank job listings by relevancy scores.
- **Fast Search**: Powered by vector embeddings for near-instant results.

## 🏗 Project Structure
- `/parsers`: Logic for resume text extraction.
- `/matcher`: The **AiMatch** core (Semantic similarity & LLM Reranking).
- `/schemas`: Data models for jobs and candidates.
- `app.py`: Main entry point (Streamlit UI).

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com
cd Jobify-ai
```

### 2. Set up a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app.py
```

## 🧪 Tech Stack
- **Language**: Python 3.9+
- **AI/ML**: OpenAI / Sentence-Transformers (Semantic Matching)
- **Frontend**: Streamlit
- **Data Handling**: Pandas, PyPDF2

## 📝 Roadmap
- [ ] Multi-language resume support.
- [ ] Integration with LinkedIn/Indeed APIs.
- [ ] Automated cover letter generation based on matches.

---
**Developed by [Gajanan Thenge](https://github.com)**
