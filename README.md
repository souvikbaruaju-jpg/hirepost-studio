# HirePost Studio — Multi-User LinkedIn Hiring Poster & Auto-Publisher

## Quick Deploy to Render (5 Minutes)
1. Push this folder to a GitHub repository.
2. In Render, click **New + -> Web Service** and connect the repository.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Set Environment Variables in Render:
   - `LINKEDIN_CLIENT_ID`
   - `LINKEDIN_CLIENT_SECRET`
   - `APP_BASE_URL` (e.g. `https://hirepost-studio.onrender.com`)
   - `SESSION_SECRET` (any random 32+ char string)
   - `GEMINI_API_KEY` (from Google AI Studio)
6. In LinkedIn Developer Portal -> Your App -> **Auth** tab -> **Authorized redirect URLs for your app**, add:
   `https://<your-render-url>/auth/linkedin/callback`
