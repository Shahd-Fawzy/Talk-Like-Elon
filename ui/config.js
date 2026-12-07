// The ONE place to set the API URL.
//   ""  -> same origin (use this when the UI is served by FastAPI at /ui/)
//   or a full URL, e.g. "https://<codespace>-8000.app.github.dev"
// The "API URL" box on the page overrides this value for the current browser.
window.APP_CONFIG = {
  API_URL: "",
  REQUEST_TIMEOUT_MS: 180000, // CPU inference can be slow
};