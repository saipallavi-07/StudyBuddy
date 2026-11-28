# StudyBuddy – AI Study Assistant

## Overview

StudyBuddy is a Python-based AI-powered study assistant designed to help students learn, understand, and revise academic concepts effectively. It provides an interactive terminal-based interface where users can ask questions, generate quizzes, summarize study notes, and create flashcards.

The application integrates **Google Gemini as the primary Large Language Model (LLM)** and **Groq as a backup provider**. If Gemini is unable to complete a request, StudyBuddy automatically attempts to process it using Groq, improving application reliability.

## Features

- **AI Chat:** Ask academic questions and receive clear, informative, and easy-to-understand explanations.
- **Subject Focus:** Set or change the subject to receive more relevant, context-aware responses.
- **Conversation History:** Maintain conversation context throughout the current session.
- **Quiz Mode:** Generate multiple-choice questions based on a selected topic and difficulty level, evaluate answers, and display final scores.
- **Summarizer:** Convert study notes into short summaries, detailed summaries, bullet points, or important definitions.
- **Flashcards:** Generate question-and-answer cards and track learning progress using Known, Revise, and Skip options.
- **Automatic Provider Fallback:** Use Groq as a backup when Gemini cannot complete a request.
- **Input Validation and Error Handling:** Validate user inputs and provide helpful messages for configuration and provider-related errors.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini API | Primary AI response generation |
| Groq API | Backup AI response generation |
| google-genai | Gemini API integration |
| groq | Groq API integration |
| python-dotenv | Secure environment variable management |

## Project Structure

```text
StudyBuddy/
│
├── main.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** The `.env` file contains local API credentials and must not be committed to version control. The virtual environment (`venv/`) is created locally and should also be excluded from the repository.

## Requirements

Before running StudyBuddy, ensure that you have:

- Python 3.10 or later
- An active internet connection
- At least one API key (Gemini or Groq)
- Both API keys for automatic provider fallback

## API Key Configuration

StudyBuddy supports two LLM providers.

**1. Google Gemini API**

Obtain an API key from:
https://ai.google.dev/gemini-api/docs

**2. Groq API**

Obtain an API key from:
https://console.groq.com/docs

Both providers may have usage limits, quotas, and availability restrictions depending on their current policies.

## Installation and Setup

Follow these steps to install and run StudyBuddy locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/saipallavi-07/StudyBuddy.git
cd StudyBuddy
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual repository URL.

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

Create a `.env` file in the root directory of the project and add your API keys:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder values with your actual API keys.

You can configure either provider independently. However, configuring both enables automatic fallback between Gemini and Groq.

**Security Notice:** Never upload your `.env` file, expose API keys in source code, or share credentials publicly. If an API key is accidentally exposed, revoke it and generate a replacement.

### Step 6: Run the Application

```bash
python main.py
```

## Available Commands

StudyBuddy provides the following commands for interactive learning:

| Command | Description |
|---|---|
| `/help` | Display available commands and instructions |
| `/subject` | Change the current subject focus |
| `/quiz` | Generate a topic-based multiple-choice quiz |
| `/summarize` | Summarize user-provided study notes |
| `/flashcards` | Generate flashcards for revision |
| `/clear` | Clear the current conversation history |
| `/exit` | Exit the application |
| `/quit` | Exit the application |
| `quit` | Exit the application |
| `exit` | Exit the application |

Users can also enter study-related questions directly without using a command.

**Summarizer Instructions:** Paste your study notes into the terminal and enter `/done` on a new line when finished. Select the preferred summary format to generate the result.

## Example Usage

After launching the application, users can select a subject and interact with StudyBuddy.

```text
WELCOME TO STUDYBUDDY
Your AI Study Assistant

Optional subject focus: Python

Subject focus: Python

You: Explain Python

Connecting to Gemini...

StudyBuddy (Gemini):
Python is a high-level, interpreted programming
language known for its readability and simplicity.

You: /quiz

Enter quiz topic: Python

Select difficulty:
1. Easy
2. Medium
3. Hard
```

The application provides interactive responses and learning activities through the terminal.

## LLM Provider Fallback Mechanism

StudyBuddy uses a primary-and-backup provider architecture to improve reliability.

1. **Primary Provider – Gemini:** The application first attempts to process user requests using Google Gemini.
2. **Backup Provider – Groq:** If Gemini cannot complete a request, the application attempts the same request using Groq, provided its API key is configured.
3. **Error Handling:** If neither provider can complete the request, StudyBuddy displays an appropriate error message.

Provider availability, rate limits, quotas, and response limits depend on the respective API services.

If a response reaches the Groq output-token limit, the application displays a warning when the API reports that condition.

## Input Limits

To manage request sizes, StudyBuddy applies the following application-level character limits:

| Input Type | Maximum Length |
|---|---:|
| Regular chat questions | 3,000 characters |
| Study notes | 12,000 characters |
| Prepared prompts | 15,000 characters |

These limits are application-level character restrictions and are separate from the token limits imposed by the API providers.

## Future Enhancements

Potential improvements include:

- A graphical user interface for easier interaction.
- Persistent learning progress and study history.
- Additional learning and revision features.
- More LLM provider integrations.

## Author

**Developed as part of the SkillMe Generative AI Internship.**

---

*StudyBuddy – Learn. Practice. Revise.*