// ========================
// SELECTORES BÁSICOS
// ========================
const imgInput = document.getElementById("img");
const btnAnalyze = document.getElementById("btn-analyze");
const imgError = document.getElementById("img-error");
const imgPreview = document.getElementById("img-preview");
const commentsInput = document.getElementById("comments");
const tmBox = document.getElementById("tm-box");
const reportBox = document.getElementById("report-box");
const btnCopyReport = document.getElementById("btn-copy-report");

const chatBox = document.getElementById("chat-box");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const chatError = document.getElementById("chat-error");

let currentImageBase64 = null;

// ========================
// FUNCIÓN: convertir imagen a base64 (data URL)
// ========================
imgInput.addEventListener("change", () => {
  imgError.style.display = "none";
  imgError.textContent = "";

  const file = imgInput.files[0];
  if (!file) {
    btnAnalyze.disabled = true;
    imgPreview.innerHTML = '<span class="placeholder">Vista previa de la imagen.</span>';
    currentImageBase64 = null;
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    const dataUrl = e.target.result;
    currentImageBase64 = dataUrl;

    imgPreview.innerHTML = "";
    const img = document.createElement("img");
    img.src = dataUrl;
    imgPreview.appendChild(img);

    btnAnalyze.disabled = false;
  };
  reader.readAsDataURL(file);
});

// ========================
// HANDLER: submit de análisis
// ========================
const imgForm = document.getElementById("img-form");
imgForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  imgError.style.display = "none";
  imgError.textContent = "";

  if (!currentImageBase64) {
    imgError.textContent = "Primero selecciona una imagen.";
    imgError.style.display = "block";
    return;
  }

  btnAnalyze.disabled = true;
  btnAnalyze.textContent = "Analizando...";

  // Estados de carga
  tmBox.innerHTML = '<span class="placeholder">Clasificando anillo…</span>';
  reportBox.innerHTML = '<span class="placeholder">Generando reporte IA…</span>';

  try {
    // 1) /classify
    const classifyRes = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: currentImageBase64 }),
    });

    const classifyData = await classifyRes.json();
    if (!classifyRes.ok) {
      throw new Error(classifyData.error || "Error al clasificar la imagen.");
    }

    const className = classifyData.class_name || "Desconocido";
    const conf = classifyData.confidence != null
      ? (classifyData.confidence * 100).toFixed(1) + "%"
      : "N/A";

    tmBox.innerHTML = `<strong>Clase:</strong> ${className}<br><strong>Confianza:</strong> ${conf}`;

    // 2) /analyze
    const comments = commentsInput.value || "";
    const analyzeRes = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_base64: currentImageBase64,
        comments: comments,
      }),
    });

    const analyzeData = await analyzeRes.json();
    if (!analyzeRes.ok) {
      throw new Error(analyzeData.error || "Error al analizar la imagen.");
    }

    const riskPct = analyzeData.risk_pct ?? 50;
    const riskLevel = analyzeData.risk_level || "Medio";
    const reportMd = analyzeData.report_md || "";

    const header = `<p><strong>Riesgo estimado:</strong> ${riskPct.toFixed
      ? riskPct.toFixed(1)
      : riskPct}% · ${riskLevel}</p>`;

    const reportHtml = header + markdownToHtml(reportMd);
    reportBox.innerHTML = reportHtml;

    btnCopyReport.disabled = false;
    btnCopyReport.onclick = () => {
      navigator.clipboard.writeText(reportMd || "").then(
        () => {
          btnCopyReport.textContent = "Copiado";
          setTimeout(() => {
            btnCopyReport.textContent = "Copiar reporte";
          }, 1200);
        },
        () => {
          btnCopyReport.textContent = "Error al copiar";
          setTimeout(() => {
            btnCopyReport.textContent = "Copiar reporte";
          }, 1200);
        }
      );
    };
  } catch (err) {
    console.error(err);
    imgError.textContent = err.message;
    imgError.style.display = "block";
    tmBox.innerHTML = '<span class="placeholder">No se pudo obtener la clasificación.</span>';
    reportBox.innerHTML =
      '<span class="placeholder">No se pudo generar el reporte. Intenta de nuevo.</span>';
    btnCopyReport.disabled = true;
  } finally {
    btnAnalyze.disabled = !currentImageBase64;
    btnAnalyze.textContent = "Analizar imagen";
  }
});

// ========================
// CHAT TÉCNICO
// ========================
chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  chatError.style.display = "none";
  chatError.textContent = "";

  const msg = chatInput.value.trim();
  if (!msg) return;

  // Añadir mensaje del usuario
  appendChatBubble(msg, "user");
  chatInput.value = "";

  // Placeholder de respuesta
  const pendingId = appendChatBubble("Escribiendo respuesta…", "bot", true);

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Error en el chat técnico.");
    }

    // Reemplazar el placeholder por la respuesta real
    replaceChatBubble(pendingId, data.reply, "bot");
  } catch (err) {
    console.error(err);
    chatError.textContent = err.message;
    chatError.style.display = "block";
    replaceChatBubble(pendingId, "Hubo un error al obtener la respuesta.", "bot");
  }
});

function appendChatBubble(text, who = "bot", pending = false) {
  const row = document.createElement("div");
  row.classList.add("chat-row");
  row.classList.add(who === "user" ? "chat-row-user" : "chat-row-bot");

  const bubble = document.createElement("div");
  bubble.classList.add("chat-bubble");
  bubble.classList.add(who === "user" ? "chat-bubble-user" : "chat-bubble-bot");
  bubble.textContent = text;

  const id = "msg-" + Date.now() + "-" + Math.random().toString(36).slice(2);
  bubble.dataset.msgId = id;

  row.appendChild(bubble);
  chatBox.appendChild(row);
  chatBox.scrollTop = chatBox.scrollHeight;

  if (pending) {
    return id;
  }
  return null;
}

function replaceChatBubble(msgId, text, who = "bot") {
  const bubbles = chatBox.querySelectorAll("[data-msg-id]");
  bubbles.forEach((b) => {
    if (b.dataset.msgId === msgId) {
      b.textContent = text;
      b.className = ""; // reset classes
      b.classList.add("chat-bubble");
      b.classList.add(who === "user" ? "chat-bubble-user" : "chat-bubble-bot");
    }
  });
  chatBox.scrollTop = chatBox.scrollHeight;
}

// ========================
// MARCADOR: Markdown muy simple -> HTML
// ========================
function markdownToHtml(md) {
  if (!md) return "";

  let html = md;

  // Líneas separadas
  html = html.replace(/\n{2,}/g, "</p><p>");
  html = "<p>" + html + "</p>";

  // Negritas **texto**
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");

  // Guiones - item
  html = html.replace(/<p>- (.+?)<\/p>/g, "<ul><li>$1</li></ul>");

  return html;
}
