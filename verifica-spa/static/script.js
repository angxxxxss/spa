const uploadBtn = document.getElementById("uploadBtn");
const trainBtn = document.getElementById("trainBtn");
const datasetFile = document.getElementById("datasetFile");
const previewSection = document.getElementById("previewSection");
const trainSection = document.getElementById("trainSection");
const resultsSection = document.getElementById("resultsSection");

uploadBtn.addEventListener("click", async () => {
  const file = datasetFile.files[0];
  if (!file) {
    alert("Seleziona un file prima di caricare!");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch("/upload", { method: "POST", body: formData });
  const data = await res.json();
  showPreview(data.preview);
});

function showPreview(preview) {
  previewSection.style.display = "block";
  trainSection.style.display = "block";
  const table = document.getElementById("previewTable");
  table.innerHTML = "";

  const header = document.createElement("tr");
  Object.keys(preview[0]).forEach(key => {
    const th = document.createElement("th");
    th.textContent = key;
    header.appendChild(th);
  });
  table.appendChild(header);

  preview.forEach(row => {
    const tr = document.createElement("tr");
    Object.values(row).forEach(value => {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    });
    table.appendChild(tr);
  });
}

trainBtn.addEventListener("click", async () => {
  const file = datasetFile.files[0];
  const algorithm = document.getElementById("algorithmSelect").value;
  if (!file || !algorithm) {
    alert("Carica un file e seleziona un algoritmo!");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("algorithm", algorithm);

  const res = await fetch("/train", { method: "POST", body: formData });
  const result = await res.json();

  showResults(result);
});

function showResults(result) {
  resultsSection.style.display = "block";
  document.getElementById("bestParams").textContent = JSON.stringify(result.best_params, null, 2);
  document.getElementById("classReport").textContent = JSON.stringify(result.classification_report, null, 2);
  document.getElementById("confMatrix").textContent = JSON.stringify(result.confusion_matrix, null, 2);
}

