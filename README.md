# StudyBuddy – AI Study Assistant

## Overview

StudyBuddy is a Python-based AI-powered study assistant designed to help students understand, practice, and revise academic concepts through an interactive terminal interface.

It integrates **Google Gemini as the primary Large Language Model (LLM)** and **Groq as a backup provider**. If Gemini is temporarily unavailable or cannot complete a request, StudyBuddy attempts to generate the response using Groq.

The application combines AI-powered explanations, interactive quizzes, note summarization, flashcards, and conversation memory in one learning assistant.

## Features

- **AI Chat:** Ask academic questions and receive clear, student-friendly explanations.
- **Subject Focus:** Set a subject to receive more relevant responses.
- **Conversation Memory:** Maintain context across multiple messages during a session.
- **Prompt Templates:** Use reusable prompts for structured explanations and quizzes.
- **Topic Explanations:** Generate organized explanations with definitions, important points, and examples.
- **Interactive Quiz Mode:** Generate multiple-choice questions, receive immediate feedback, and track scores.
- **Summarizer:** Convert study notes into concise summaries, detailed summaries, bullet points, or definitions.
- **Flashcards:** Generate question-and-answer cards for revision.
- **Save and Load:** Save conversation history locally and restore it in a later session.
- **Automatic Provider Fallback:** Switch to Groq when Gemini cannot complete a request and fallback is available.
- **Input Validation and Error Handling:** Handle invalid inputs and provider-related errors.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini API | Primary AI provider |
| Groq API | Backup AI provider |
| google-genai | Gemini API integration |
| groq | Groq API integration |
| python-dotenv | Environment variable management |

## Project Structure

```text
StudyBuddy/
│
├── main.py
├── prompts.py
├── conversation.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── conversation_history.json  (created locally when saving)
```

**Note:** The `.env` file stores API credentials and is created locally. It must never be committed to GitHub. The virtual environment, Python cache files, and local conversation history are also excluded using `.gitignore`.

## Requirements

- Python 3.10 or later
- Internet connection
- At least one valid API key (Gemini or Groq)
- Both API keys for automatic provider fallback

## API Key Configuration

StudyBuddy supports two LLM providers.

**Google Gemini API**

Get an API key from: https://ai.google.dev/gemini-api/docs

**Groq API**

Get an API key from: https://console.groq.com/docs

API availability, quotas, and usage limits depend on the respective providers.

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/saipallavi-07/StudyBuddy.git
cd StudyBuddy
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder values with your actual API keys.

You can configure either provider independently. Configuring both enables automatic fallback between Gemini and Groq.

**Security:** Never upload your `.env` file or expose API keys in source code. If a key is accidentally exposed, revoke it and generate a replacement.

### Step 6: Run the Application

```bash
python main.py
```

## Available Commands

| Command | Description |
|---|---|
| `/help` | Display available commands |
| `/subject` | Change the current subject focus |
| `/explain <topic>` | Generate a structured explanation |
| `/quiz` | Start an interactive quiz |
| `/quiz <topic>` | Generate a quiz for a specific topic |
| `/summarize` | Summarize study notes |
| `/flashcards` | Generate flashcards for revision |
| `/save` | Save the current conversation |
| `/load` | Restore a previously saved conversation |
| `/clear` | Clear current conversation history |
| `/exit` or `/quit` | Exit the application |

Users can also enter study-related questions directly.

**Summarizer:** Enter your study notes in the terminal and type `/done` on a new line when finished. Then select the preferred summary format.

## Example Usage

```text
WELCOME TO STUDYBUDDY
Your AI Study Assistant

Optional subject focus: Python

Subject focus: Python

You: What is Python?

Connecting to Gemini...

StudyBuddy (Gemini):
Python is a high-level programming language
known for its readability and simplicity.

You: /explain OOP

Connecting to Gemini...

StudyBuddy (Gemini):
[Structured explanation of Object-Oriented Programming]

You: /save

Conversation saved successfully!

You: /load

Conversation loaded successfully!
```

## Conversation Memory

StudyBuddy maintains conversation context using a dedicated `Conversation` class.

- A system prompt defines the assistant's behavior.
- User and assistant messages are stored with their respective roles.
- Recent conversation messages are included when generating responses.
- The conversation history retains the latest 10 user and assistant messages while preserving the system prompt.
- `/clear` resets the current conversation.
- `/save` and `/load` provide local conversation persistence.

## LLM Provider Fallback Mechanism

StudyBuddy follows a primary-and-backup provider architecture.

1. **Primary – Gemini:** The application first attempts to process the request using Google Gemini.
2. **Backup – Groq:** If Gemini cannot complete the request, the application attempts to use Groq when its API key is configured.
3. **Error Handling:** If neither provider is available, the application displays an appropriate error message.

Provider availability, rate limits, and response limits depend on the respective API services.

## Input Limits

The application applies the following character limits:

| Input Type | Maximum Length |
|---|---:|
| Regular chat questions | 3,000 characters |
| Study notes | 12,000 characters |
| Prepared prompts | 15,000 characters |

These are application-level character limits and are separate from API token limits.

## Future Enhancements

- Graphical user interface.
- Persistent learning progress tracking.
- Additional learning and revision features.
- Integration with more LLM providers.

## Author

**Developed as part of the SkillMe Generative AI Internship.**

---

*StudyBuddy – Learn. Practice. Revise.*