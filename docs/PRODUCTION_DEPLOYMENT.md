# Production deployment checklist

## Render backend

Set these environment variables in the Render web service. Do not commit real values to Git.

| Variable | Required value |
|---|---|
| `GROQ_API_KEY` | A valid Groq API key from the Groq Console |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` (or another model currently enabled for the account) |
| `GROQ_TIMEOUT_SECONDS` | `25` |
| `MONGODB_URI` | Existing MongoDB Atlas connection string |
| `CORS_ORIGINS` | Include `https://smartfarme.vercel.app` |

After saving environment variables, trigger a redeploy or restart the Render service.

Verify the public health endpoint:

```text
https://smart-farm-ai-integrated-system.onrender.com/api/health
```

The JSON response should include:

```json
{
  "assistant": {
    "configured": true,
    "api_key_configured": true,
    "timeout_valid": true,
    "model": "llama-3.3-70b-versatile"
  }
}
```

The health endpoint reports only whether a key is present; it never returns the secret. If `api_key_configured` is false, the chat endpoint will return HTTP 503 with `AI_NOT_CONFIGURED`. If it is true but the key is rejected or the provider is unavailable, the chat endpoint reports a provider error instead.

## Vercel frontend

Use the `frontend` directory as the Vercel project's Root Directory.

- Framework preset: Vite
- Build command: `npm run build`
- Output directory: `dist`
- Install command: `npm install`
- Environment variable: `VITE_API_BASE_URL=https://smart-farm-ai-integrated-system.onrender.com/api`

The SPA rewrite is already defined in `frontend/vercel.json`. Redeploy after changing Vercel project settings or environment variables.
