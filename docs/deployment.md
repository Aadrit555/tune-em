# Production Deployment Architecture

Tune-EM separates the static frontend (`tune.aadrit.space`) from the Python/FastAPI inference service:

1. **Static Frontend (`wrangler.jsonc` / `frontend/dist`)**
   - Built via `cd frontend && npm ci && npm run build`.
   - Set `VITE_API_BASE_URL=https://api.aadrit.space` (your deployed FastAPI HTTPS origin) in Cloudflare Workers Build variables.
   - Without `VITE_API_BASE_URL`, `/api/*` is only proxied during local `vite` dev (`127.0.0.1:5173 -> 127.0.0.1:8000`).

2. **Inference Service (`Dockerfile` / `anydecision.serving.app`)**
   - `create_app()` fails closed (`503 model_not_ready`) unless an engine or `ANYDECISION_MODEL` is configured.
   - `ANYDECISION_ENV=production` rejects `mock` unless explicitly overridden in non-production environments.
   - Build & run:
     ```bash
     docker build -t tune-em-api .
     docker run -p 8000:8000 -e ANYDECISION_MODEL=Qwen/Qwen2.5-0.5B-Instruct tune-em-api
     ```
   - Smoke check:
     ```bash
     curl -f https://api.aadrit.space/health
     curl -f https://api.aadrit.space/model
     ```
