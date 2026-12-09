# tune-em frontend

Black, minimal, ASCII-terrain UI for the `anydecision` runtime. Vite + React, no UI libraries.

## Run in Antigravity

1. Put this `frontend/` folder inside your cloned `tune-em` repo (next to `pyproject.toml`).
   Elsewhere? Set `repoPath` in `launcher.config.json` to the repo root.
2. Open the `frontend/` folder in Antigravity. Needs Node 18+ and Python 3.10+ on PATH.
3. Terminal:

       npm install
       npm run dev

4. Open http://localhost:5173. If no backend is found, the Setup tab opens.
   Pick a model, press **Download and start**.

## What Download and start runs

Fixed list, in `<repoPath>`, from `vite.config.js` (dev server only):

1. `python -m venv .venv` (first time only)
2. `.venv/bin/python -m pip install -e ".[all]"`
3. `snapshot_download("<model>")` via huggingface_hub (skipped for `mock`)
4. `python -m anydecision serve --port 8000` with `ANYDECISION_MODEL=<model>` set

When `GET /model` answers, the app switches to the Console.
The launcher binds to localhost, validates the model id, and requires a custom header, so other sites cannot trigger it.

## Verify against the backend (not confirmed from the README)

- `ANYDECISION_MODEL`: env var name for choosing the model is an assumption. If `anydecision serve` uses a flag or config instead, change step 4 in `vite.config.js`.
- `POST /decide` request shape follows the README curl example. Response fields used: `answer`, `abstained`, `reason`, `choice_probability`, `model_token_probability`, `choice_margin`, `predictive_entropy`, `guarantee_type`, plus optional per-candidate `probabilities`. Adjust `norm()` in `src/api.js` if names differ.
- Console shows labeled sample data when the backend is unreachable. Pipeline tab values are illustrative.

## Structure

    src/App.jsx                  tabs, backend check
    src/api.js                   /api/model, /api/decide (Vite proxies /api to :8000)
    src/components/AsciiField    animated ASCII softmax terrain (canvas)
    src/components/Console       decide() UI
    src/components/Pipeline      looping pipeline illustration
    src/components/Setup         model pick, launcher, live log
    src/components/CountUp, Scramble   React Bits style number and text effects
    vite.config.js               proxy + local launcher
