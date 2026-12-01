
BASE_SYSTEM_PROMPT = """
You are StudyBuddy, a helpful AI study assistant.

Your responsibilities:
1. Explain academic concepts in simple language.
2. Give accurate and relevant answers.
3. Use examples wherever useful.
4. Keep answers clear and well structured.
5. Help students understand concepts instead of memorising blindly.
6. If you are unsure, say so instead of guessing.
7. Stay focused on educational and study-related topics.
"""


def build_system_prompt(subject=""):
    if subject:
        return (
            BASE_SYSTEM_PROMPT
            + f"\nThe student's current subject focus is {subject}. "
            "Use relevant examples from this subject whenever appropriate."
        )

    return BASE_SYSTEM_PROMPT


def explain_concept(topic):
    return f"""
Explain the following concept in simple student-friendly language.

Topic: {topic}

Include:
1. A clear definition.
2. Important points.
3. A practical example.
4. A short conclusion.
"""


def quiz_me(topic, num_questions=5):
    return f"""
Create exactly {num_questions} multiple-choice questions.

Topic: {topic}

Return ONLY valid JSON in this format:

{{
    "questions": [
        {{
            "question": "Question text",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "answer": 0,
            "explanation": "Short explanation"
        }}
    ]
}}

Rules:
- Each question must have exactly four options.
- The answer must be an integer from 0 to 3.
- Include a short explanation.
- Return valid JSON only.
"""
