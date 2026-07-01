# AI-Powered Document Assistant

A Streamlit application that:

- uploads one PDF;
- extracts text page by page;
- creates overlapping chunks;
- generates semantic embeddings;
- retrieves the most relevant sections;
- answers with Groq using only document evidence;
- stores chat history during the current Streamlit session;
- returns a clear message when the answer is unavailable.

## Project structure

```text
AI_Document_Assistant/
├── app.py
├── requirements.txt
├── .gitignore
└── .streamlit/
    ├── config.toml
    └── secrets.toml.example
```

## 1. Create a Groq API key

Create a key in the Groq Console. Never commit the key to GitHub.

## 2. Configure the key locally

Copy:

```text
.streamlit/secrets.toml.example
```

to:

```text
.streamlit/secrets.toml
```

Then add your real key:

```toml
GROQ_API_KEY = "gsk_your_real_key"
```

## 3. Create a virtual environment

### Windows PowerShell

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## 4. Install and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud deployment

1. Push this project to a GitHub repository.
2. Do not upload `.streamlit/secrets.toml`.
3. Create a new app in Streamlit Community Cloud.
4. Select the repository, branch, and `app.py`.
5. Open the app's **Secrets** settings.
6. Add:

```toml
GROQ_API_KEY = "gsk_your_real_key"
```

7. Deploy the app.

## Important PDF limitation

`pypdf` extracts an existing text layer. It does not perform OCR. A scanned
image-only PDF should first be converted into a searchable PDF using an OCR
tool.

## How “answer not available” works

The app uses two checks:

1. It calculates semantic relevance and keyword overlap. Clearly unrelated
   questions are rejected before calling the LLM.
2. The LLM is instructed to output `NOT_FOUND` unless the retrieved PDF
   context explicitly supports the answer.

The user sees:

```text
The answer is not available in the uploaded document.
```

The **Not-found sensitivity** slider can be lowered when valid answers are
being rejected, or raised when unrelated questions are being answered.
