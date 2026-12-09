# tune-em frontend

Live at **[tune.aadrit.space](https://tune.aadrit.space)**.

Black, minimal, ASCII-terrain dashboard for the `anydecision` probabilistic decision runtime (Vite + React).

## Local Development

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The dev server auto-starts `python -m anydecision serve --port 8000 --model sshleifer/tiny-gpt2` if port `8000` is not already listening.

## Features

- **Dashboard**: Project overview, links, embedded demo clip (`public/demo-clip.mp4`), recommended models (`Qwen/Qwen2.5-0.5B-Instruct`, `sshleifer/tiny-gpt2`, `Qwen/Qwen2.5-7B-Instruct`, or custom `org/model`), and one-click `.bat` / `.sh` PC runner scripts.
- **Console**: Live `L0` / `L1` / `L2` `POST /decide` execution with probability distribution bars, choice margin, and predictive entropy.
- **Pipeline**: Visual walkthrough of `prompt -> logits -> softmax -> L1 -> L2 -> abstain`.

## Architecture & Deployment

- **Static frontend (`wrangler.jsonc`)**: Deployed to `https://tune.aadrit.space` as static assets (`dist/`). Static hosting does not run Python inference; set `VITE_API_BASE_URL` at build time to point the Console at a separately deployed FastAPI `anydecision` service, or use the downloaded local runner script (`run-tune-em.bat` / `run-tune-em.sh`) on your PC.
- **Dev-only launcher (`vite.config.js`)**: Binds strictly to `127.0.0.1`, verifies loopback socket peer address (`127.0.0.1` / `::1`), checks same-origin headers, requires `x-tune-em: 1`, and is excluded from production builds (`npm run build`).
