# HirePost Studio v2 — High-Scale Free Cloud AI Poster & Auto-Publisher

## Key v2 Upgrades
- True async concurrency (`httpx.AsyncClient`) for 20-30 simultaneous users
- 5-tier free AI waterfall with automatic 429/410 cooldowns:
  1. Cloudflare Workers AI (`@cf/google/gemma-4-26b-a4b-it`, `@cf/qwen/qwen3.8-27b`, `@cf/openai/gpt-oss-120b`)
  2. Groq (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`)
  3. Mistral (`mistral-small-latest`)
  4. OpenRouter Free (`openrouter/free`)
  5. Google Gemini (`gemini-3.5-flash-lite`, `gemini-3.8-flash`) — reserved for screenshots & scanned PDFs
- Browser-side PDF text extraction (`pdf.js`) so 95% of PDFs run on the high-capacity text waterfall
- SHA-256 24h JD cache (0 tokens on repeat runs)
- Office-Wi-Fi-safe per-user daily limits (45/day signed-in LinkedIn user, 3/day guest preview)
- Strict CORS, CSRF origin verification, 6 MB upload guard, and security headers
