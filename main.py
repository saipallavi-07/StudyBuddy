import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODEL = "openai/gpt-oss-20b"

MAX_HISTORY_MESSAGES = 16
MAX_CHAT_CHARACTERS = 3000
MAX_PROMPT_CHARACTERS = 16000
MAX_NOTE_CHARACTERS = 12000

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)

groq_client = (
    Groq(api_key=GROQ_API_KEY)
    if GROQ_API_KEY else None
)

# ==========================================
# SYSTEM INSTRUCTIONS
# ==========================================

BASE_SYSTEM_INSTRUCTION = """
You are StudyBuddy, a helpful AI study assistant.

Your responsibilities:
1. Explain academic concepts in simple language.
2. Give accurate and relevant answers.
3. Use examples wherever useful.
4. Keep answers clear and well structured.
5. Help students understand concepts instead of memorising blindly.
6. If you are unsure, clearly say so instead of guessing.
7. Stay focused on educational and study-related topics.
"""


def build_system_instruction(subject=""):
    if subject:
        return (
            BASE_SYSTEM_INSTRUCTION
            + f"\nThe student's current subject focus is {subject}. "
            "Use relevant examples from this subject whenever appropriate."
        )

    return BASE_SYSTEM_INSTRUCTION


# ==========================================
# LLM CONNECTION
# ==========================================

def _friendly_provider_error(error):
    """Convert SDK exceptions into short, user-friendly messages."""
    name = type(error).__name__.lower()
    message = str(error).lower()

    if "rate" in name or "rate limit" in message or "resource_exhausted" in message:
        return "The provider is busy or its rate limit was reached."
    if "auth" in name or "unauthorized" in message or "invalid api key" in message or "api_key_invalid" in message:
        return "The API key may be invalid or expired. Check your .env file."
    if "timeout" in name or "timed out" in message:
        return "The request timed out. Please try again."
    if "connection" in name or "connection" in message or "network" in message:
        return "A network connection problem occurred."
    if "503" in message or "unavailable" in message or "overloaded" in message:
        return "The provider is temporarily unavailable."
    return "A provider error occurred. Check your API key, connection, and provider status."


def ask_llm(prompt, history=None, system_instruction=None):

    if not isinstance(prompt, str) or not prompt.strip():
        return None, "Unavailable"

    if len(prompt) > MAX_PROMPT_CHARACTERS:
        print(
            f"\nStudyBuddy: The prepared request is too long "
            f"(limit: {MAX_PROMPT_CHARACTERS} characters)."
        )
        return None, "Validation"

    system_instruction = (
        system_instruction or BASE_SYSTEM_INSTRUCTION
    )

    history = history or []

    # Keep recent conversation messages
    recent_history = history[-MAX_HISTORY_MESSAGES:]

    # --------------------------------------
    # 1. GEMINI PRIMARY
    # --------------------------------------

    if gemini_client:

        try:
            print("\nConnecting to Gemini...")

            contents = []

            for message in recent_history:
                role = message.get("role")
                content = message.get("content", "")

                if role == "user":
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=content)]
                        )
                    )

                elif role == "assistant":
                    contents.append(
                        types.Content(
                            role="model",
                            parts=[types.Part.from_text(text=content)]
                        )
                    )

            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prompt)]
                )
            )

            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.5
                )
            )

            answer = response.text

            if answer and answer.strip():
                return answer.strip(), "Gemini"

            raise ValueError("Gemini returned an empty response.")

        except Exception as error:
            print("\nGemini could not complete the request.")
            print(f"Reason: {_friendly_provider_error(error)}")

    # --------------------------------------
    # 2. GROQ BACKUP
    # --------------------------------------

    if groq_client:

        try:
            print("\nSwitching to Groq backup model...")

            messages = [
                {
                    "role": "system",
                    "content": system_instruction
                }
            ]

            for message in recent_history:
                role = message.get("role")
                content = message.get("content", "")

                if role in ("user", "assistant"):
                    messages.append({
                        "role": role,
                        "content": content
                    })

            messages.append({
                "role": "user",
                "content": prompt
            })

            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                max_completion_tokens=3000,
                temperature=0.5
            )

            if not response.choices:
                raise ValueError("Groq returned no choices.")

            answer = response.choices[0].message.content
            finish_reason = getattr(response.choices[0], "finish_reason", None)

            if answer and answer.strip():
                if finish_reason == "length":
                    print(
                        "\nNote: Groq reached its response-token limit; "
                        "the answer may be incomplete."
                    )
                return answer.strip(), "Groq"

            raise ValueError("Groq returned an empty response.")

        except Exception as error:
            print("\nGroq could not complete the request.")
            print(f"Reason: {_friendly_provider_error(error)}")

    return None, "Unavailable"


# ==========================================
# JSON RESPONSE PARSER
# ==========================================

def parse_json_response(response):

    if not response:
        return None

    cleaned = response.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1)
        cleaned = cleaned.replace("```", "")
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError:
        pass

    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start != -1 and end != -1:
            return json.loads(cleaned[start:end + 1])

    except json.JSONDecodeError:
        pass

    return None


# ==========================================
# QUIZ MODE
# ==========================================

def generate_quiz(subject):

    print("\n========== QUIZ MODE ==========")

    topic = input("Enter quiz topic: ").strip()

    if not topic:
        print("Topic cannot be empty.")
        return

    print("\nSelect difficulty:")
    print("1. Easy")
    print("2. Medium")
    print("3. Hard")

    difficulty_choice = input("Choose (1-3): ").strip()

    difficulty_map = {
        "1": "Easy",
        "2": "Medium",
        "3": "Hard"
    }

    difficulty = difficulty_map.get(difficulty_choice)

    if not difficulty:
        print("Invalid difficulty choice.")
        return

    prompt = f"""
Create exactly 5 multiple-choice questions.

Topic: {topic}
Subject: {subject or "General"}
Difficulty: {difficulty}

Return ONLY valid JSON in this format:

{{
  "questions": [
    {{
      "question": "Question text",
      "options": [
        "Option A",
        "Option B",
        "Option C",
        "Option D"
      ],
      "answer": 0,
      "explanation": "Short explanation"
    }}
  ]
}}

Rules:
- Generate exactly 5 questions, each with exactly 4 options.
- Set answer to an integer from 0 to 3 (0 = first option).
- Include a concise explanation consistent with the answer.
- Return JSON only; do not add text outside the JSON.
- Make questions clear, educational, and factually accurate.
"""

    response, provider = ask_llm(
        prompt,
        system_instruction=(
            "You are an educational quiz generator. "
            "Return valid JSON only."
        )
    )

    if not response:
        print("Unable to generate quiz. Please try again.")
        return

    data = parse_json_response(response)

    if not isinstance(data, dict):
        print("Could not understand the generated quiz. Try again.")
        return

    questions = data.get("questions")

    if not isinstance(questions, list):
        print("Invalid quiz format. Please try again.")
        return

    valid_questions = []

    for item in questions:

        if not isinstance(item, dict):
            continue

        question = item.get("question")
        options = item.get("options")
        answer = item.get("answer")
        explanation = item.get("explanation", "")

        if not isinstance(question, str) or not question.strip():
            continue

        if (
            not isinstance(options, list)
            or len(options) != 4
            or not all(
                isinstance(option, str) and option.strip()
                for option in options
            )
        ):
            continue

        if (
            not isinstance(answer, int)
            or isinstance(answer, bool)
            or answer not in range(4)
        ):
            continue

        if not isinstance(explanation, str):
            explanation = ""

        valid_questions.append({
            "question": question,
            "options": options,
            "answer": answer,
            "explanation": explanation
        })

    if not valid_questions:
        print("No valid questions were generated. Please retry.")
        return

    print(f"\nQuiz generated using {provider}.")
    print(f"Valid questions: {len(valid_questions)}")
    print("=" * 45)

    score = 0
    attempted = 0

    for index, item in enumerate(valid_questions, start=1):

        print(f"\nQuestion {index}/{len(valid_questions)}")
        print(item["question"])

        for option_index, option in enumerate(item["options"]):
            print(f"{option_index + 1}. {option}")

        while True:
            choice = input(
                "\nYour answer (1-4 or q to quit): "
            ).strip().lower()

            if choice == "q":
                break

            if choice in ("1", "2", "3", "4"):
                break

            print("Please enter 1, 2, 3, 4 or q.")

        if choice == "q":
            break

        attempted += 1
        selected_answer = int(choice) - 1

        if selected_answer == item["answer"]:
            print("Correct!")
            score += 1
        else:
            print(
                "Incorrect. Correct answer:",
                item["options"][item["answer"]]
            )

        if item["explanation"].strip():
            print("Explanation:", item["explanation"])

    print("\n========== QUIZ RESULT ==========")
    print(f"Score: {score}/{len(valid_questions)}")
    print(f"Attempted: {attempted}")
    print(f"Correct: {score}")
    print(f"Incorrect: {attempted - score}")
    print(f"Unattempted: {len(valid_questions) - attempted}")

    if attempted:
        percentage = (score / attempted) * 100
        print(f"Accuracy: {percentage:.1f}%")

    print("=================================")


# ==========================================
# SUMMARIZER
# ==========================================

def summarize_notes(subject):

    print("\n========== SUMMARIZER ==========")
    print("Paste your study notes below.")
    print("Type /done on a new line when finished.")
    print("")

    notes = []

    while True:

        try:
            line = input()

        except EOFError:
            break

        if line.strip().lower() == "/done":
            break

        current_length = sum(len(part) for part in notes)

        if current_length + len(line) + 1 > MAX_NOTE_CHARACTERS:
            remaining = MAX_NOTE_CHARACTERS - current_length

            if remaining > 0:
                notes.append(line[:remaining])

            print("\nNote length limit reached.")
            break

        notes.append(line)

    full_notes = "\n".join(notes).strip()

    if not full_notes:
        print("No notes provided.")
        return

    print("\nChoose summary style:")
    print("1. Short summary")
    print("2. Detailed summary")
    print("3. Bullet points")
    print("4. Important definitions")

    choice = input("Choose (1-4): ").strip()

    styles = {
        "1": "Create a short and clear summary.",
        "2": "Create a detailed summary with important points.",
        "3": "Summarize using organized bullet points.",
        "4": "Extract and explain important definitions."
    }

    if choice not in styles:
        print("Invalid choice.")
        return

    prompt = f"""
Summarize the following study notes.

Subject: {subject or "General"}

Instructions:
{styles[choice]}

Requirements:
- Preserve important facts.
- Use simple student-friendly language.
- Do not invent information.
- Organize the answer clearly.

STUDY NOTES:
{full_notes}
"""

    print("\nGenerating summary...")

    response, provider = ask_llm(
        prompt,
        system_instruction=(
            "You are a study-notes summarization assistant. "
            "Summarize accurately without adding unsupported facts."
        )
    )

    if response:
        print("\n========== SUMMARY ==========")
        print(response)
        print(f"\nGenerated using: {provider}")
        print("=============================")
    else:
        print("Unable to summarize notes. Please try again.")


# ==========================================
# FLASHCARD MODE
# ==========================================

def generate_flashcards(subject):

    print("\n========== FLASHCARD MODE ==========")

    topic = input("Enter flashcard topic: ").strip()

    if not topic:
        print("Topic cannot be empty.")
        return

    prompt = f"""
Create exactly 8 educational flashcards.

Topic: {topic}
Subject: {subject or "General"}

Return ONLY valid JSON:

{{
  "flashcards": [
    {{
      "question": "Question",
      "answer": "Answer"
    }}
  ]
}}

Rules:
- Generate exactly 8 useful question-answer cards.
- Keep questions clear and answers concise.
- Do not include markdown outside JSON.
"""

    response, provider = ask_llm(
        prompt,
        system_instruction=(
            "You create clear educational flashcards. "
            "Return valid JSON only."
        )
    )

    if not response:
        print("Unable to generate flashcards. Please try again.")
        return

    data = parse_json_response(response)

    if not isinstance(data, dict):
        print("Invalid flashcard format.")
        return

    cards = data.get("flashcards")

    if not isinstance(cards, list):
        print("No flashcards found.")
        return

    valid_cards = []

    for card in cards:

        if not isinstance(card, dict):
            continue

        question = card.get("question")
        answer = card.get("answer")

        if (
            isinstance(question, str)
            and question.strip()
            and isinstance(answer, str)
            and answer.strip()
        ):
            valid_cards.append({
                "question": question.strip(),
                "answer": answer.strip()
            })

    if not valid_cards:
        print("No valid flashcards generated.")
        return

    print(f"\nFlashcards generated using {provider}.")
    print(f"Total cards: {len(valid_cards)}")

    known = 0
    revise = 0
    skipped = 0

    for index, card in enumerate(valid_cards, start=1):

        print("\n" + "=" * 40)
        print(f"CARD {index}/{len(valid_cards)}")
        print("\nQUESTION:")
        print(card["question"])

        input("\nPress Enter to reveal the answer...")

        print("\nANSWER:")
        print(card["answer"])

        while True:

            rating = input(
                "\nDid you know this? "
                "(k = Known, r = Revise, s = Skip): "
            ).strip().lower()

            if rating in ("k", "r", "s"):
                break

            print("Enter k, r or s.")

        if rating == "k":
            known += 1
        elif rating == "r":
            revise += 1
        else:
            skipped += 1

    print("\n========== FLASHCARD RESULT ==========")
    print(f"Total cards: {len(valid_cards)}")
    print(f"Known: {known}")
    print(f"Need revision: {revise}")
    print(f"Skipped: {skipped}")
    print("======================================")


# ==========================================
# COMMAND HELP
# ==========================================

def show_help():

    print("""
========== STUDYBUDDY HELP ==========

Available commands:

/help       - Show available commands
/subject    - Change subject focus
/quiz       - Generate a topic-based quiz
/summarize  - Summarize study notes
/flashcards - Create revision flashcards
/clear      - Clear conversation history
/exit       - Exit StudyBuddy
quit        - Exit StudyBuddy (also: /quit and exit)

You can also type any study-related question.

=====================================
""")


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    if not gemini_client and not groq_client:
        print(
            "StudyBuddy: No API key found. Add GEMINI_API_KEY or "
            "GROQ_API_KEY to the .env file, then restart the application."
        )
        sys.exit(1)

    print("=" * 52)
    print("              WELCOME TO STUDYBUDDY")
    print("               Your AI Study Assistant")
    print("=" * 52)

    subject_input = input(
        "\nOptional subject focus (e.g., DBMS, Python - Enter to skip): "
    ).strip()

    subject = subject_input if subject_input.lower() != "skip" else ""

    if subject:
        print(f"\nSubject focus: {subject}")
    else:
        print("\nSubject focus: General mode")

    print("\nLearn. Practice. Revise.")
    print("Commands: /help | /subject | /quiz | /summarize")
    print("          /flashcards | /clear | /exit | quit")

    history = []

    system_instruction = build_system_instruction(subject)

    while True:

        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            command = user_input.lower()

            # Keep ordinary chat prompts within the chat-specific limit.
            # This check happens before any LLM call or history update.
            if not command.startswith("/") and command not in {"quit", "/quit", "exit"}:
                if len(user_input) > MAX_CHAT_CHARACTERS:
                    print(
                        f"\nStudyBuddy: Please keep questions under "
                        f"{MAX_CHAT_CHARACTERS} characters."
                    )
                    continue

            if command in {"quit", "/quit", "exit", "/exit"}:
                print("\nStudyBuddy: Thank you for studying with me!")
                print("Goodbye!")
                break

            elif command == "/help":
                show_help()
                continue

            elif command == "/subject":

                new_subject = input(
                    "Enter subject name (or press Enter for General mode): "
                ).strip()

                subject = new_subject
                system_instruction = build_system_instruction(subject)

                if subject:
                    print(f"Subject focus updated: {subject}")
                else:
                    print("Subject focus: General mode")

                continue

            elif command == "/clear":

                history.clear()
                print("Conversation history cleared.")
                continue

            elif command == "/quiz":
                generate_quiz(subject)
                continue

            elif command == "/summarize":
                summarize_notes(subject)
                continue

            elif command == "/flashcards":
                generate_flashcards(subject)
                continue

            elif command.startswith("/"):

                print("Unknown command. Type /help to see commands.")
                continue

            # Normal AI conversation

            response, provider = ask_llm(
                user_input,
                history=history,
                system_instruction=system_instruction
            )

            if provider == "Validation":
                # A local validation rejection is not a provider outage.
                # Do not display it as an answer or add it to history.
                continue

            if response:

                print(f"\nStudyBuddy ({provider}):")
                print(response)

                history.append({
                    "role": "user",
                    "content": user_input
                })

                history.append({
                    "role": "assistant",
                    "content": response
                })

                # Keep only recent complete conversation pairs
                history = history[-MAX_HISTORY_MESSAGES:]
                if len(history) % 2:
                    history = history[1:]

            else:
                if gemini_client and groq_client:
                    print(
                        "\nStudyBuddy: Gemini and Groq could not complete "
                        "this request. Please try again later."
                    )
                elif gemini_client:
                    print(
                        "\nStudyBuddy: Gemini could not complete this "
                        "request. Check the API key or try again later."
                    )
                elif groq_client:
                    print(
                        "\nStudyBuddy: Groq could not complete this "
                        "request. Check the API key or try again later."
                    )
                else:
                    print(
                        "\nStudyBuddy: No AI provider is configured. "
                        "Add an API key to your .env file."
                    )

        except KeyboardInterrupt:
            print("\n\nStudyBuddy: Chat interrupted. Goodbye!")
            break

        except EOFError:
            print("\n\nStudyBuddy: Chat ended. Goodbye!")
            break

        except Exception:
            print(
                "\nStudyBuddy: An unexpected application error occurred. "
                "Please try again."
            )


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
