# EduMind AI — Generative AI (Groq) Documentation

## Why Groq?
- Fast inference via **OpenAI-compatible Groq Cloud API** (`groq` official Python SDK).
- Generous **free developer tier** for academic projects.
- Default model: **`llama-3.3-70b-versatile`** (configurable via `GROQ_MODEL`).

## Configuration (`.env`)
Copy `.env.example` to `.env` in the project root (never commit `.env` to Git):

```env
GROQ_API_KEY=gsk_your_actual_groq_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TIMEOUT_SECONDS=25
```

Get a key from https://console.groq.com/keys. Credentials are read **strictly server-side** via `os.environ` and are never exposed to frontend JavaScript.

## Service Layer (`apps/ai_services/generative_ai/client.py`)
| Function | Inputs | Validation / Output |
| :--- | :--- | :--- |
| `generate_study_notes(...)` | `subject, topic, academic_level, detail_level, student_context` | Structured headings: Intro, Concepts, Definitions, Examples, Takeaways |
| `generate_mcqs(...)` | `subject, topic, difficulty, num_questions (1–10), student_context` | Groq JSON mode + **Pydantic** `MCQSet` validation (4 options, `correct_index` 0–3, explanation) |
| `explain_concept(...)` | `concept, subject, academic_level, student_context` | Plain-language explanation, step-by-step breakdown, examples, summary |
| `summarize_content(...)` | `text (30–12,000 chars), subject, academic_level` | Summary strictly from provided text, main points, definitions, revision notes |
| `answer_educational_query(...)` | `question, subject, academic_level, student_context` | Step-by-step reasoning, examples, admits insufficient info |

## Minimal Personalization
Only non-sensitive educational fields are sent to Groq:
- `semester`
- `weak_subject` (lowest-scoring subject title)
- `learning_preference` (optional, explicitly entered by user)

No passwords, emails, or roll numbers are sent to the LLM API.

## Error Handling Policy
- **No fabricated AI responses:** If `GROQ_API_KEY` is missing, rate-limited, timed out, or unreachable, the service returns `{"ok": False, "error": "...", "error_type": "..."}` and Django displays a clear error alert.
- Handles `RateLimitError`, `APITimeoutError`, `APIConnectionError`, `APIStatusError`, `ValidationError`, and empty responses cleanly.
