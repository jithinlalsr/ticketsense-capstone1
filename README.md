# TicketSense

TicketSense provides a local API for classifying and handling support tickets.

## Run locally

From the project directory, create a Python 3.12 virtual environment and install dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Add your Groq API key to a `.env` file in the project directory:

```text
GROQ_API_KEY=your_api_key
```

If `.env` already exists, update it instead of replacing it. Keep your key private.

Start the API:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try the API, or check its health:

```bash
curl http://127.0.0.1:8000/healthz
```

Press `Ctrl+C` to stop the server. Groq API calls require an available quota.
