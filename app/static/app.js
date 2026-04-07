const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const runBtn = document.getElementById("runBtn");
const clearBtn = document.getElementById("clearBtn");
const statusText = document.getElementById("statusText");
const latencyText = document.getElementById("latencyText");
const inputPreview = document.getElementById("inputPreview");
const outputPreview = document.getElementById("outputPreview");
const downloadBtn = document.getElementById("downloadBtn");

let currentFile = null;

function setStatus(text) {
  statusText.textContent = text;
}

function resetOutput() {
  outputPreview.removeAttribute("src");
  outputPreview.style.display = "none";
  downloadBtn.classList.add("hidden");
  latencyText.textContent = "-- ms";
}

function setInputPreview(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    inputPreview.src = e.target.result;
    inputPreview.style.display = "block";
  };
  reader.readAsDataURL(file);
}

function handleFile(file) {
  if (!file) return;
  currentFile = file;
  setInputPreview(file);
  resetOutput();
  runBtn.disabled = false;
  setStatus(`Loaded: ${file.name}`);
}

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files?.[0];
  handleFile(file);
});

fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  handleFile(file);
});

clearBtn.addEventListener("click", () => {
  currentFile = null;
  fileInput.value = "";
  inputPreview.removeAttribute("src");
  inputPreview.style.display = "none";
  resetOutput();
  runBtn.disabled = true;
  setStatus("Waiting for upload");
});

runBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  runBtn.disabled = true;
  setStatus("Restoring...");

  const formData = new FormData();
  formData.append("file", currentFile);

  try {
    const res = await fetch("/api/restore", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Unknown error");
    }

    outputPreview.src = data.restored;
    outputPreview.style.display = "block";
    downloadBtn.href = data.restored;
    downloadBtn.classList.remove("hidden");
    latencyText.textContent = `${data.latency_ms} ms`;
    setStatus(`Done (${data.device})`);
  } catch (err) {
    setStatus(`Failed: ${err.message}`);
  } finally {
    runBtn.disabled = false;
  }
});
