const configuredApiBase = (import.meta.env.VITE_API_BASE_URL || "").trim();
const API_BASE = (configuredApiBase || "/api").replace(/\\/$/, "");

export async function apiRequest(path, options = {}) {
  if (import.meta.env.PROD && !configuredApiBase) {
    throw new Error(
      "The Smart Farm API URL is not configured. Set VITE_API_BASE_URL in the Vercel project to your deployed backend URL ending in /api, then redeploy."
    );
  }

  let response;
  try {
    response = await fetch(`${API_BASE}${path.startsWith("/") ? path : `/${path}`}`, options);
  } catch {
    throw new Error("Cannot reach the Smart Farm API. Check the backend URL and whether the backend service is running.");
  }

  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    if (!response.ok) {
      throw new Error(`The Smart Farm API returned HTTP ${response.status}. Check the API URL and backend deployment.`);
    }
    throw new Error("The configured API URL did not return JSON. Make sure VITE_API_BASE_URL points to the FastAPI backend and ends with /api.");
  }

  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    const message = typeof detail === "string"
      ? detail
      : detail?.error || data.error || `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data;
}

export { API_BASE };
