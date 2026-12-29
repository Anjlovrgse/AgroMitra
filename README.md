# AgroMitra

Farmer assistant for Indian government farming schemes.

**Try it: [agromitra-coral.vercel.app](https://agromitra-coral.vercel.app)** (create a free account to ask questions)

Ask a question about Indian farming schemes or crop practices in plain language, and get an answer drawn from the source documents.

The assistant searches a set of agriculture PDFs for the passages closest to your question, then passes them to an LLM with instructions to answer only from that text. The API returns the passages with each answer, so you can check it.

<!-- Add a screenshot: save it as docs/screenshot.png, then uncomment the next line. -->
<!-- ![Chat screen showing a question and its answer](docs/screenshot.png) -->

## How it works

```mermaid
flowchart LR
    A[PDF documents] --> B[Extract text]
    B --> C[Split into chunks]
    C --> D[(FAISS index)]
    Q[Question] --> E[Embed question]
    E --> D
    D --> F[Top 4 passages]
    F --> G[gpt-oss-20b on Groq]
    G --> H[Answer and sources]
```

- **Embeddings:** `all-MiniLM-L6-v2` (384 dimensions), run with ONNX Runtime
- **Search:** FAISS over 2,050 chunks of about 500 characters each
- **Answers:** `openai/gpt-oss-20b` through the Groq API. Groq retires models from time to time; set `GROQ_MODEL` in `.env` to use another one
- **Backend:** Flask, with accounts and question history in SQLite on a PC or Postgres online
- **Frontend:** one HTML page with chat, a scheme directory, FAQs and light and dark themes

Without a Groq key the app still runs, and returns the matching passages instead of a written answer.

## Setup

You need **Python 3.10, 3.11 or 3.12**.

```bash
git clone https://github.com/Anjlovrgse/AgroMitra.git
cd AgroMitra

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

To get written answers, create a file named `.env` in the project folder with a [Groq API key](https://console.groq.com/keys):

```
GROQ_API_KEY=your_key_here
SECRET_KEY=any_long_random_text
```

`SECRET_KEY` signs logins. Without it, everyone has to log in again each time the server restarts.

Never commit this file.

## Run

```bash
python app.py
```

The first start downloads the embedding model (about 90 MB). Then open `http://127.0.0.1:5000` in your browser and create an account.

You can also call the API directly:

```bash
curl -X POST http://127.0.0.1:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I apply for a Kisan Credit Card?"}'
```

## API

| Method | Endpoint | Purpose |
| :-- | :-- | :-- |
| POST | `/ask` | Answer a question, with its source passages |
| POST | `/search` | Return matching passages without the LLM |
| POST | `/register` | Create an account |
| POST | `/login` | Check a username and password |
| GET | `/history` | List your own recent questions (needs a login token) |
| GET | `/stats` | Show index details |
| GET | `/api` | List the endpoints |
| GET | `/health` | Check that each component loaded |

## Project structure

```
AgroMitra/
├── app.py                 Flask server: page, questions, search, accounts
├── embedder.py            Turns text into search vectors
├── frontend/              Web page and its images
├── data/
│   ├── schemes/           Source PDFs
│   ├── processed/         Text extracted from the PDFs
│   └── vector_db/         Search index
├── scripts/
│   ├── extract_text.py    PDFs to text
│   ├── build_vector_db.py Text to search index
│   ├── test_rag.py        Try search and answers in the terminal
│   └── test_api.py        Check a running server
├── requirements.txt       Packages the app needs
└── vercel.json            Settings for putting it online
```

## Put it online with Vercel

1. Import this repository in Vercel. Leave **Root Directory** empty.
2. In the project's **Storage** tab, create a Neon Postgres database and connect it. This adds `DATABASE_URL`. SQLite can't be used, because Vercel doesn't keep files that the app writes.
3. In **Settings > Environment Variables**, add `GROQ_API_KEY`.
4. Redeploy.

Each build downloads the search model. Online, asking a question needs a login, so that visitors can't use up your Groq allowance anonymously.

## Use your own documents

1. Put the PDFs in `data/schemes/`.
2. Add their file names to `target_pdfs` in `scripts/extract_text.py`.
3. Rebuild the index:

```bash
pip install -r scripts/requirements.txt
python scripts/extract_text.py
python scripts/build_vector_db.py
```

Scanned PDFs need OCR first, because the script only reads text that is already in the file.

## Limitations

- This is a learning project. Anyone can create an account on a public site, and there is no limit on login attempts or on questions per user.
- `python app.py` starts Flask's development server, which is only for your own computer. On a PC, `/ask` works without a login.
- Answers are only as current as the PDFs. Confirm eligibility and deadlines with the official scheme website.
- The documents and the interface are in English only.
