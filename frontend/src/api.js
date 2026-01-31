const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export async function analyzeText(text) {
  const res = await fetch(`${API_BASE}/analyze-text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  return res.json();
}

export async function analyzeAudio(file, modelSize) {
  const form = new FormData();
  form.append("file", file);

  const res = await fetch(`${API_BASE}/analyze-audio?model_size=${encodeURIComponent(modelSize)}`, {
    method: "POST",
    body: form,
  });
  return res.json();
}
