# StudyBuddy – AI-Powered Personal Study Assistant

An AI-powered study assistant built with Python, Gemini, Groq, and Streamlit. StudyBuddy helps students understand concepts, practise quizzes, summarize content, create flashcards, and ask questions from their own study notes.

## Project Overview

StudyBuddy is designed to make self-learning easier through an interactive AI-powered application.

The project was developed in four stages:

- **Week 1:** First LLM API integration and AI chatbot.
- **Week 2:** Prompt templates and conversation memory.
- **Week 3:** Retrieval-Augmented Generation (RAG) for answering questions from personal notes.
- **Week 4:** Streamlit user interface, evaluation, and guardrails.

The application combines a terminal-based chatbot with a graphical Streamlit interface.

## Key Features

### 1. AI Chat Assistant
- Ask questions and receive AI-generated responses.
- Gemini integration with Groq fallback in the terminal chatbot.
- Subject-focused conversations.
- Conversation history management.
- Clear conversation functionality.

### 2. Explain Concepts
- Get explanations of difficult topics.
- Receive structured and easy-to-understand answers.
- Use subject context to support learning.

### 3. Quiz Generator
- Generate questions for practice.
- Test understanding of different topics.
- Receive AI-generated quiz content.

### 4. Summarizer
- Convert longer study content into concise summaries.
- Focus on important concepts and key points.

### 5. Flashcards
- Generate question-and-answer flashcards.
- Use them for quick revision.

### 6. Personal Notes – RAG
- Ask questions using personal study notes.
- Retrieve relevant information using semantic similarity.
- Display relevant source information.
- Avoid answering when the available notes do not sufficiently support a question.
- Reuse cached embeddings to reduce repeated API requests.

Supported note formats in the Streamlit interface include TXT and PDF.

### 7. Conversation Memory
- Maintain conversation context.
- Store recent messages.
- Limit conversation history to avoid unnecessarily large prompts.
- Save and load conversations in the terminal application.

### 8. Guardrails
- Apply input checks and topic restrictions.
- Provide polite responses when a request is outside the application's permitted scope.
- Display an AI-generated content warning.
- Encourage users to verify important information.

### 9. Evaluation
- Includes an evaluation question dataset.
- Uses keyword-based checks to assess expected answer coverage.
- Supports local evaluation and live RAG evaluation.
- Displays evaluation results in the Streamlit interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Gemini | AI responses and embeddings |
| Groq | Backup LLM provider in the terminal chatbot |
| Streamlit | Graphical user interface |
| google-genai | Gemini API integration |
| groq | Groq API integration |
| python-dotenv | Environment variable management |
| JSON | Conversation, cache, and evaluation data |
| Cosine Similarity | Semantic similarity calculation |
| pypdf | PDF text extraction |

## Project Structure

```text
StudyBuddy/
│
├── app.py
├── main.py
├── prompts.py
├── conversation.py
├── rag.py
├── evaluate.py
├── eval_questions.json
│
├── notes/
│   ├── python_notes.txt
│   ├── java_notes.txt
│   └── dbms_notes.txt
│
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

Generated files such as conversation history, embedding cache, feedback, and evaluation results may be created locally when the application runs. Private files and API keys are excluded from Git.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saipallavi-07/StudyBuddy.git
```

### 2. Open the project directory

```bash
cd StudyBuddy
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure API keys

Create a `.env` file in the project directory.

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Keep your actual API keys private. Never upload the `.env` file to GitHub.

## Running the Application

### Streamlit Interface

```bash
streamlit run app.py
```

### Terminal Chatbot

```bash
python main.py
```

## Terminal Chatbot Commands

| Command | Description |
|---|---|
| `/help` | Display available commands |
| `/subject` | Set or change the subject |
| `/explain` | Explain a concept |
| `/quiz` | Generate quiz questions |
| `/summarize` | Summarize content |
| `/flashcards` | Generate flashcards |
| `/notes` | Work with study notes |
| `/save` | Save conversation |
| `/load` | Load saved conversation |
| `/clear` | Clear conversation history |
| `/exit` | Exit the application |

## RAG Implementation

The personal notes question-answering system follows a Retrieval-Augmented Generation pipeline.

1. Load study notes.
2. Divide the content into smaller chunks.
3. Generate embeddings for the chunks.
4. Store and reuse embeddings through a JSON cache.
5. Convert the user's question into an embedding.
6. Calculate cosine similarity.
7. Retrieve the most relevant chunks.
8. Generate an answer using the retrieved context.
9. Display relevant source information.

### RAG Configuration

| Parameter | Value |
|---|---:|
| Chunk size | 500 |
| Chunk overlap | 50 |
| Top-K retrieval | 3 |
| Minimum similarity | 0.55 |
| Embedding model | gemini-embedding-001 |

## Evaluation Results

The project includes an evaluation dataset containing nine test questions covering Python, Java, and DBMS.

**Recorded live RAG evaluation – December 12, 2026**

| Metric | Result |
|---|---:|
| Total test questions | 9 |
| Passed | 9 |
| Failed | 0 |
| Pass percentage | 100% |

The evaluation uses automated keyword-based checks. This result indicates that all nine recorded test cases passed those checks; it does not independently guarantee factual correctness for every response.

Run the local evaluation:

```bash
python evaluate.py
```

Run live RAG evaluation:

```bash
python evaluate.py --live
```

Live evaluation requires working API access and may be affected by provider quotas or service availability.

## Error Handling and Reliability

- Handles missing API keys and invalid inputs.
- Includes API error handling.
- Uses retry logic for temporary service errors in the RAG workflow.
- Uses cached embeddings to reduce repeated embedding requests.
- Provides fallback handling in the terminal chatbot when Gemini is unavailable and Groq is configured.

API providers may enforce free-tier usage limits. Availability and quota are not guaranteed.

## Limitations

- AI-generated responses may contain inaccuracies.
- RAG answers depend on the quality and coverage of uploaded or stored notes.
- Live AI features require API connectivity.
- Free API quotas may limit usage.
- Automated evaluation checks do not replace manual answer verification.

## Future Enhancements

- More advanced evaluation methods.
- Improved document retrieval and ranking.
- Additional learning and revision tools.
- Enhanced accessibility and multilingual support.
- Further improvements to the user interface.

## Conclusion

StudyBuddy brings together AI chat, prompt engineering, conversation memory, personal-notes question answering, and evaluation in one study assistant.

The project demonstrates the practical use of Large Language Models, Retrieval-Augmented Generation, semantic search, and Streamlit to support student learning.

## Author

**Developed as part of the SkillMe Generative AI Internship.**

GitHub: https://github.com/saipallavi-07/StudyBuddy