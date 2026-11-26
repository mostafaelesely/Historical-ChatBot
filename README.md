# Historical-ChatBot

A chatbot that answers **as if a historical figure were alive**. Pick a character, ask a question in Arabic, and get an in-character answer, with an optional audio reply.

The characters live in a JSON file (name, short bio, question/answer pairs, a fallback reply and optional audio file names), so adding a new figure means adding data, not code.

## How it works

1. `exam.json` holds each character: `اسم` (name), `تعريف` (bio), `أسئلة_وأجوبة` (Q&A pairs), and `رد_غير_مفهوم` (fallback reply).
2. The user's question is matched to the closest stored question with fuzzy string matching (`fuzzywuzzy`, similarity threshold 70).
3. If there is a match, the stored answer (and its audio file, if any) is returned. If not, the character's fallback reply is returned.
4. The code also loads a BERT question-answering model (`deepset/bert-base-uncased-squad2`) through Hugging Face Transformers.

## What is in the repo

| File | Purpose |
| --- | --- |
| `main.py` | FastAPI service with a `POST /ask` endpoint (`character_name`, `question`). |
| `chat2.py` | Streamlit chat interface with a character list and audio playback. |
| `exam.json` | Character data. |
| `requirements.txt` | Python dependencies. |

## Run the API

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"character_name": "عمرو بن العاص", "question": "اتولدت امتي يا عمرو؟"}'
```

Response:

```json
{
  "question": "اتولدت امتي يا عمرو؟",
  "answer": "اتولدت سنة 573 ميلادي في مكة",
  "audio_file": "حكم مصر.mp3"
}
```

## Tech

Python, FastAPI, Streamlit, Hugging Face Transformers, fuzzywuzzy.

## Author

Mostafa Elesely, [LinkedIn](https://www.linkedin.com/in/mostafa-elesely-4b86ab318/)
