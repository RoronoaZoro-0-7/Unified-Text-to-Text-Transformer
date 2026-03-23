# Multitask Transformer App

This repo now includes:

- `backend/`: FastAPI inference service for your custom multitask transformer checkpoint
- `frontend/`: Next.js + TypeScript frontend ready for Vercel
- `multitask_transformer.pth`: the trained model weights exported from your notebook

## Project structure

```text
.
|-- LLM.ipynb
|-- multitask_transformer.pth
|-- backend
|   |-- app
|   |   |-- api
|   |   |-- core
|   |   |-- main.py
|   |   `-- schemas.py
|   `-- requirements.txt
|-- frontend
|   |-- app
|   `-- package.json
`-- render.yaml
```

## Backend local run

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

The API will start on `http://localhost:8000`.

Available endpoints:

- `GET /`
- `GET /api/health`
- `POST /api/predict`

Example request:

```json
{
  "task": "translation",
  "text": "Hello, how are you?",
  "temperature": 0.9,
  "top_p": 0.9,
  "max_new_tokens": 50
}
```

For question answering:

```json
{
  "task": "question_answering",
  "text": "What is this paragraph about?",
  "context": "Paste the source passage here."
}
```

## Frontend local run

```bash
cd frontend
npm install
copy .env.example .env.local
npm run dev
```

Set `NEXT_PUBLIC_API_URL` in `.env.local` to your backend URL.

## Deploy backend to Render

1. Push this repo to GitHub.
2. In Render, create a new Web Service from the repo.
3. Use the `render.yaml` blueprint or point Render at `backend/`.
4. Set:
   - `MODEL_WEIGHTS_PATH=../multitask_transformer.pth`
   - `TOKENIZER_NAME=t5-small`
   - `ALLOWED_ORIGINS=https://your-frontend-domain.vercel.app`
5. Deploy.

## Deploy frontend to Vercel

1. Import the same repo into Vercel.
2. Set the project root to `frontend/`.
3. Add environment variable:
   - `NEXT_PUBLIC_API_URL=https://your-render-service.onrender.com`
4. Deploy.

## Notes

- The backend uses the exact custom transformer architecture from `LLM.ipynb`.
- The tokenizer comes from Hugging Face `t5-small`, matching the notebook setup.
- For Render, make sure the `.pth` file is committed to the repo or otherwise available at the configured path.


## Python version

Use Python 3.11 for the backend. This avoids `sentencepiece` install failures that can happen on newer Python versions such as 3.13.
