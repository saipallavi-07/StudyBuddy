import json
import sys
from datetime import datetime
from pathlib import Path

import rag

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = BASE_DIR / "eval_questions.json"
NOTES_DIR = BASE_DIR / "notes"
RESULTS_FILE = BASE_DIR / "evaluation_results.json"
SUBJECT_FILES = {
    "python": "python_notes.txt",
    "java": "java_notes.txt",
    "dbms": "dbms_notes.txt",
}


def save_report(run_type, results):
    passed = sum(1 for item in results if item.get("passed"))
    total = len(results)
    failed = total - passed
    report = {
        "run_type": run_type,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "pass_percentage": round((passed / total * 100), 1) if total else 0,
        },
        "results": results,
        "note": "Automated keyword and source checks are indicators, not proof of factual correctness.",
    }
    RESULTS_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def load_questions():
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError("eval_questions.json was not found.")
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or len(questions) < 8:
        raise ValueError("At least 8 evaluation questions are required.")
    for item in questions:
        if not isinstance(item, dict) or not all(k in item for k in ("id", "category", "question", "expected_keywords")):
            raise ValueError("An evaluation question has missing required fields.")
        if not isinstance(item["expected_keywords"], list) or not item["expected_keywords"]:
            raise ValueError(f"Question {item.get('id')} must have expected_keywords as a non-empty list.")
    return questions


def local_check(questions):
    print("\nSTUDYBUDDY LOCAL EVALUATION\n" + "=" * 45)
    results = []
    for item in questions:
        category = str(item["category"]).lower()
        filename = SUBJECT_FILES.get(category)
        note_path = NOTES_DIR / filename if filename else None
        exists = bool(note_path and note_path.is_file())
        valid_question = bool(str(item["question"]).strip())
        passed = exists and valid_question
        error = None if passed else (f"Missing note file: {filename}" if not exists else "Empty question")
        results.append({
            "id": item["id"], "category": item["category"],
            "question": item["question"], "passed": passed,
            "keyword_matches": "Not tested (local mode)",
            "source_verified": exists, "matched_keywords": [], "error": error,
        })
        print(f"{'PASS' if passed else 'FAIL'} | {item['id']} | {category.title()} | {error or 'Note file found'}")
    report = save_report("Local configuration", results)
    print("\n" + "=" * 45)
    print(f"Configuration checks passed: {report['summary']['passed']}")
    print(f"Configuration checks failed: {report['summary']['failed']}")
    print("Note: Local checks do not test AI answer quality.")
    print(f"Saved report: {RESULTS_FILE.name}")
    return report["summary"]["failed"] == 0


def live_evaluation(questions):
    print("\nSTUDYBUDDY LIVE RAG EVALUATION\n" + "=" * 55)
    print("Live tests may consume your configured AI API quota.\n")
    index = rag.build_notes_index()
    results = []

    for item in questions:
        question = item["question"]
        category = str(item["category"]).lower()
        expected_file = SUBJECT_FILES.get(category)
        keywords = [str(word).lower() for word in item["expected_keywords"]]
        print(f"\nTest {item['id']}: {question}")
        try:
            answer, sources = rag.answer_question(question, index=index)
            answer_text = str(answer).lower()
            source_text = str(sources).lower()
            matched = [word for word in keywords if word in answer_text]
            score = len(matched) / len(keywords)
            source_verified = bool(expected_file and expected_file.lower() in source_text)
            answer_valid = bool(answer_text.strip()) and "not covered in my notes" not in answer_text and "couldn't" not in answer_text
            passed = answer_valid and score >= 0.5 and source_verified
            result = {
                "id": item["id"], "category": item["category"], "question": question,
                "passed": passed, "keyword_matches": f"{len(matched)}/{len(keywords)}",
                "source_verified": source_verified, "matched_keywords": matched,
                "error": None if passed else "Answer, keyword threshold, or expected source check did not pass.",
            }
            print(f"Result: {'PASS' if passed else 'FAIL'}")
            print(f"Keyword matches: {len(matched)}/{len(keywords)}")
            print(f"Source verified: {source_verified}")
        except Exception as error:
            result = {
                "id": item["id"], "category": item["category"], "question": question,
                "passed": False, "keyword_matches": "N/A", "source_verified": False,
                "matched_keywords": [], "error": str(error)[:300],
            }
            print(f"Result: ERROR - {str(error)[:200]}")
        results.append(result)

    report = save_report("Live RAG", results)
    summary = report["summary"]
    print("\n" + "=" * 55)
    print("FINAL LIVE EVALUATION REPORT\n" + "=" * 55)
    print(f"Total tests: {summary['total']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Pass percentage: {summary['pass_percentage']:.1f}%")
    print(f"Saved report: {RESULTS_FILE.name}")
    return summary["failed"] == 0


def main():
    try:
        questions = load_questions()
        success = live_evaluation(questions) if "--live" in sys.argv else local_check(questions)
        sys.exit(0 if success else 1)
    except Exception as error:
        print(f"\nEvaluation setup error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
