(() => {
  const CFG = window.APP_CONFIG || { API_URL: "", REQUEST_TIMEOUT_MS: 180000 };
  const $ = (id) => document.getElementById(id);
  const apiInput = $("apiUrl"), question = $("question"), counter = $("counter");
  const maxTokens = $("maxTokens"), temperature = $("temperature"), seed = $("seed");
  const askBtn = $("askBtn"), spinner = $("spinner"), banner = $("errorBanner");

  // Priority: value saved from the page box > config.js
  const saved = localStorage.getItem("elon_api_url");
  apiInput.value = saved !== null ? saved : CFG.API_URL;
  apiInput.addEventListener("change", () => localStorage.setItem("elon_api_url", apiInput.value.trim()));
  const apiBase = () => apiInput.value.trim().replace(/\/+$/, ""); // "" = same origin

  maxTokens.addEventListener("input", () => $("maxTokensVal").textContent = maxTokens.value);
  temperature.addEventListener("input", () => $("temperatureVal").textContent = parseFloat(temperature.value));
  question.addEventListener("input", () => {
    const n = question.value.length;
    counter.textContent = n + " / 2000";
    counter.classList.toggle("bad", n > 2000);
  });
  question.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) ask(); });

  const showError = (msg) => { banner.textContent = msg; banner.classList.add("show"); };
  const clearError = () => { banner.classList.remove("show"); banner.textContent = ""; };

  async function fetchWithTimeout(url, options) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), CFG.REQUEST_TIMEOUT_MS);
    try { return await fetch(url, { ...options, signal: ctrl.signal }); }
    finally { clearTimeout(timer); }
  }

  function describeNetworkError(err) {
    if (err.name === "AbortError")
      return "The request timed out. The model may be busy on CPU. Try again or lower max_new_tokens.";
    return "Cannot reach the API at " + (apiBase() || location.origin) + ".\n" +
           "Check that: (1) uvicorn is running, (2) port 8000 is Public in Codespaces, " +
           "(3) the API URL is correct, (4) CORS is enabled if the UI is not served by the API.";
  }

  function describeHttpError(status, body) {
    let detail = "";
    if (body && body.detail) {
      detail = Array.isArray(body.detail)
        ? body.detail.map(d => (d.loc ? d.loc.slice(1).join(".") + ": " : "") + d.msg).join("\n")
        : String(body.detail);
    }
    if (status === 422) return "Invalid request (422):\n" + detail;
    if (status === 404) return "Endpoint not found (404). Is the API URL correct?";
    if (status >= 500) return "Server error (" + status + "). " + (detail || "The model failed to answer.");
    return "API returned status " + status + ". " + detail;
  }

  $("checkBtn").addEventListener("click", async () => {
    const s = $("apiStatus");
    s.className = "status"; s.textContent = "Checking...";
    try {
      const r = await fetchWithTimeout(apiBase() + "/health", {});
      if (!r.ok) throw new Error("status " + r.status);
      const h = await r.json();
      s.className = "status ok";
      s.textContent = "Connected: " + h.model + " (" + h.quantization + ", base " + h.base_model + ")";
    } catch (err) {
      s.className = "status bad";
      s.textContent = (err.message || "").startsWith("status")
        ? "API answered with " + err.message + ". Check the URL."
        : describeNetworkError(err).split("\n")[0];
    }
  });

  async function ask() {
    clearError();
    const q = question.value.trim();
    if (!q) return showError("Please type a question first.");
    if (q.length > 2000) return showError("The question is longer than 2000 characters.");

    const payload = {
      question: q,
      max_new_tokens: parseInt(maxTokens.value, 10),
      temperature: parseFloat(temperature.value),
    };
    if (seed.value.trim() !== "") payload.seed = parseInt(seed.value, 10);

    askBtn.disabled = true; spinner.classList.add("show");
    $("askStatus").textContent = "Thinking... (CPU, this can take a while)";
    try {
      const r = await fetchWithTimeout(apiBase() + "/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      let body = null;
      try { body = await r.json(); } catch (_) {}
      if (!r.ok) return showError(describeHttpError(r.status, body));
      if (!body || typeof body.answer !== "string") return showError("The API returned an unexpected response.");
      addMessage(q, body.answer, body.latency_ms, payload);
      question.value = ""; question.dispatchEvent(new Event("input"));
    } catch (err) {
      showError(describeNetworkError(err));
    } finally {
      askBtn.disabled = false; spinner.classList.remove("show");
      $("askStatus").textContent = "";
    }
  }
  askBtn.addEventListener("click", ask);

  // textContent only, so model output can never inject HTML
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function addMessage(q, a, latencyMs, p) {
    const empty = $("empty"); if (empty) empty.remove();
    const wrap = el("div", "msg");
    const qBox = el("div", "q"); qBox.append(el("div", "who", "You"), el("div", "text", q));
    const aBox = el("div", "a"); aBox.append(el("div", "who", "Elon (AI)"), el("div", "text", a));
    const ok = typeof latencyMs === "number";
    const meta = el("div", "meta");
    meta.append(
      el("span", "pill", "latency " + (ok ? latencyMs + " ms (" + (latencyMs / 1000).toFixed(2) + " s)" : "n/a")),
      el("span", "", "max_new_tokens=" + p.max_new_tokens + "  temperature=" + p.temperature +
        (p.seed !== undefined ? "  seed=" + p.seed : ""))
    );
    aBox.append(meta);
    wrap.append(qBox, aBox);
    $("history").prepend(wrap);
  }

  $("clearBtn").addEventListener("click", () => {
    const e = el("div", "empty", "No questions yet. Ask something above.");
    e.id = "empty";
    $("history").replaceChildren(e);
    clearError();
  });
})();