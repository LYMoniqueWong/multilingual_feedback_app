import { useState } from "react";
import { analyzeText, analyzeAudio } from "./api";

const SAMPLE_TEXT =
  "I went to the store.\n然后我看见一个很可爱的公仔。\nThen I bought it.";

function downloadJson(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [tab, setTab] = useState("text");
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [modelSize, setModelSize] = useState("base");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  async function runText() {
    setLoading(true);
    setResult(null);
    try {
      const r = await analyzeText(text);
      setResult(r);
    } finally {
      setLoading(false);
    }
  }

  async function runAudio() {
    if (!file) return;
    setLoading(true);
    setResult(null);
    try {
      const r = await analyzeAudio(file, modelSize);
      setResult(r);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div
      style={{
        maxWidth: 980,
        margin: "40px auto",
        padding: "0 16px",
        fontFamily: "system-ui",
      }}
    >
      <h1>Multilingual Feedback v2 (FastAPI + React)</h1>

      <div style={{ display: "flex", gap: 12, marginBottom: 16 }}>
        <button onClick={() => setTab("text")} disabled={tab === "text"}>
          Text
        </button>
        <button onClick={() => setTab("audio")} disabled={tab === "audio"}>
          Audio
        </button>
      </div>

      {tab === "text" && (
        <div style={{ display: "grid", gap: 12 }}>
          <div
            style={{
              display: "flex",
              gap: 12,
              alignItems: "center",
              flexWrap: "wrap",
            }}
          >
            <button onClick={() => setText(SAMPLE_TEXT)} disabled={loading}>
              Load sample text
            </button>
            <button onClick={() => setText("")} disabled={loading}>
              Clear
            </button>
            <span style={{ color: "#666" }}>
              Tip: try mixing English + 中文 in one line.
            </span>
          </div>

          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={8}
            placeholder="Paste text here (English + 中文)…"
            style={{ width: "100%", padding: 10 }}
          />

          <button
            onClick={runText}
            disabled={loading || !text.trim()}
          >
            {loading ? "Analyzing..." : "Analyze text"}
          </button>
        </div>
      )}

      {tab === "audio" && (
        <div style={{ display: "grid", gap: 12 }}>
          <input
            type="file"
            accept=".wav,.mp3,.m4a,.mp4"
            onChange={(e) =>
              setFile(e.target.files ? e.target.files[0] : null)
            }
          />

          <label>
            Whisper model size:{" "}
            <select
              value={modelSize}
              onChange={(e) => setModelSize(e.target.value)}
            >
              <option value="tiny">tiny</option>
              <option value="base">base</option>
              <option value="small">small</option>
            </select>
          </label>

          <button
            onClick={runAudio}
            disabled={!file || loading}
          >
            {loading ? "Analyzing..." : "Transcribe + Analyze audio"}
          </button>
        </div>
      )}

      {result && (
        <div
          style={{
            marginTop: 24,
            padding: 16,
            border: "1px solid #ddd",
            borderRadius: 12,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 12,
            }}
          >
            <h2 style={{ margin: 0 }}>Results</h2>
            <button
              onClick={() =>
                downloadJson(
                  result,
                  result.mode === "audio" ? "analysis_audio.json" : "analysis_text.json"
                )
              }
            >
              Download JSON
            </button>
          </div>

          {result.mode === "text" && (
            <div style={{ display: "grid", gap: 16, marginTop: 12 }}>
              {/* Segments */}
              <div>
                <h3 style={{ marginBottom: 8 }}>Segments</h3>
                <div style={{ display: "grid", gap: 8 }}>
                  {result.segments?.map((s) => {
                    const tag =
                      s.lang === "ZH" && s.zh_variant ? `ZH (${s.zh_variant})` : s.lang;
                    return (
                      <div
                        key={s.idx}
                        style={{
                          padding: 10,
                          border: "1px solid #eee",
                          borderRadius: 10,
                        }}
                      >
                        <div style={{ fontWeight: 600 }}>
                          [{s.idx}] {tag}
                        </div>
                        <div>{s.text}</div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Code-switch summary */}
              <div>
                <h3 style={{ marginBottom: 8 }}>Code-switch summary</h3>
                <div>Total segments: {result.segments?.length ?? 0}</div>
                <div>Switch count: {result.switches?.length ?? 0}</div>

                {(result.switches?.length ?? 0) > 0 && (
                  <div style={{ marginTop: 8 }}>
                    <div style={{ fontWeight: 600, marginBottom: 6 }}>
                      Switch points (segment index):
                    </div>
                    <ul style={{ marginTop: 0 }}>
                      {result.switches.map((sw, i) => (
                        <li key={i}>
                          at <b>{sw.at_segment}</b>: {sw.from} → {sw.to}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {result.mode === "audio" && (
            <div style={{ display: "grid", gap: 16, marginTop: 12 }}>
              {/* Whisper language */}
              <div>
                <h3 style={{ marginBottom: 8 }}>Whisper</h3>
                <div>
                  Global language guess: <b>{result.whisper_language ?? "unknown"}</b>
                </div>
              </div>

              {/* Active rates */}
              {result.active_rates && (
                <div>
                  <h3 style={{ marginBottom: 8 }}>Active (per-language) speaking rate</h3>
                  <div>
                    English active rate:{" "}
                    <b>{result.active_rates.en_wpm_active?.toFixed(1)}</b> words/min (EN
                    time: <b>{result.active_rates.en_duration_sec?.toFixed(1)}</b>s, words:{" "}
                    <b>{result.active_rates.en_word_count}</b>)
                  </div>
                  <div>
                    Chinese active rate:{" "}
                    <b>{result.active_rates.zh_cpm_active?.toFixed(1)}</b> chars/min (ZH
                    time: <b>{result.active_rates.zh_duration_sec?.toFixed(1)}</b>s, chars:{" "}
                    <b>{result.active_rates.zh_char_count}</b>)
                  </div>
                </div>
              )}

              {/* Transcript */}
              <div>
                <h3 style={{ marginBottom: 8 }}>Transcript (with timestamps)</h3>
                <div style={{ display: "grid", gap: 8 }}>
                  {result.segments?.map((s) => {
                    const tag =
                      s.lang === "ZH" && s.zh_variant ? `ZH (${s.zh_variant})` : s.lang;
                    const start = typeof s.start === "number" ? s.start.toFixed(2) : "?";
                    const end = typeof s.end === "number" ? s.end.toFixed(2) : "?";
                    return (
                      <div
                        key={s.idx}
                        style={{
                          padding: 10,
                          border: "1px solid #eee",
                          borderRadius: 10,
                        }}
                      >
                        <div style={{ fontWeight: 600 }}>
                          [{s.idx}] {start}–{end}s | {tag}
                        </div>
                        <div>{s.text}</div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Code-switch summary */}
              <div>
                <h3 style={{ marginBottom: 8 }}>Code-switch summary</h3>
                <div>Total segments: {result.segments?.length ?? 0}</div>
                <div>Switch count: {result.switches?.length ?? 0}</div>

                {(result.switches?.length ?? 0) > 0 && (
                  <div style={{ marginTop: 8 }}>
                    <div style={{ fontWeight: 600, marginBottom: 6 }}>
                      Switches (approx.):
                    </div>
                    <ul style={{ marginTop: 0 }}>
                      {result.switches.map((sw, i) => (
                        <li key={i}>
                          ~{Number(sw.time_sec ?? 0).toFixed(2)}s: {sw.from} → {sw.to}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>

              {/* Fluency */}
              {result.fluency && (
                <div>
                  <h3 style={{ marginBottom: 8 }}>Fluency stats</h3>
                  <div>Duration: {result.fluency.duration_sec?.toFixed(1)}s</div>
                  <div>
                    Overall English rate (over full clip):{" "}
                    {result.fluency.english_wpm?.toFixed(1)} words/min
                  </div>
                  <div>
                    Overall Chinese rate (over full clip):{" "}
                    {result.fluency.chinese_cpm?.toFixed(1)} chars/min
                  </div>
                  <div>
                    Long pauses (&gt;{result.fluency.long_pause_threshold_sec?.toFixed(1)}s):{" "}
                    {result.fluency.long_pause_count}
                  </div>
                  <div>Filler count (rough): {result.fluency.filler_count}</div>
                </div>
              )}
            </div>
          )}


          {/* Raw JSON (collapsible) */}
          <details style={{ marginTop: 16 }}>
            <summary style={{ cursor: "pointer" }}>Show raw JSON</summary>
            <pre style={{ whiteSpace: "pre-wrap", marginTop: 10 }}>
              {JSON.stringify(result, null, 2)}
            </pre>
          </details>
        </div>
      )}
    </div>
  );
}
