const fileInput = document.getElementById('fileInput');
const submitBtn = document.getElementById('submitBtn');
const apiKeyInput = document.getElementById('apiKey');
const preview = document.getElementById('preview');
const loading = document.getElementById('loading');
const errorDiv = document.getElementById('error');
const resultDiv = document.getElementById('result');
const predGrade = document.getElementById('predGrade');
const warnings = document.getElementById('warnings');
const probBars = document.getElementById('probBars');
const heatmap = document.getElementById('heatmap');

fileInput.addEventListener('change', () => {
    const file = fileInput.files[0];
    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = 'block';
    }
});

submitBtn.addEventListener('click', async () => {
    const file = fileInput.files[0];
    if (!file) {
        showError("Please select a file.");
        return;
    }
    
    errorDiv.style.display = 'none';
    resultDiv.style.display = 'none';
    loading.style.display = 'block';
    submitBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "X-API-Key": apiKeyInput.value
            },
            body: formData
        });

        if (!response.ok) {
            let err = {};
            try {
                err = await response.json();
            } catch (e) {
                // Ignore parse error
            }
            throw new Error(err.detail || `HTTP Error ${response.status}`);
        }

        const data = await response.json();
        
        predGrade.innerText = data.label;
        
        warnings.innerText = "";
        if (data.warnings && data.warnings.length > 0) {
            warnings.innerText = data.warnings.join("\n");
            warnings.style.display = 'block';
        } else {
            warnings.style.display = 'none';
        }
        
        probBars.innerHTML = "";
        for (let i=0; i<5; i++) {
            const key = `KL${i}`;
            const val = data.probabilities[key];
            const pct = Math.round(val * 100);
            
            const row = document.createElement("div");
            row.innerText = `${key}: `;
            const container = document.createElement("div");
            container.className = "bar-container";
            const bar = document.createElement("div");
            bar.className = "bar";
            bar.style.width = Math.max(pct, 1) + "%";
            bar.innerText = pct + "%";
            container.appendChild(bar);
            row.appendChild(container);
            probBars.appendChild(row);
        }
        
        heatmap.src = "data:image/png;base64," + data.gradcam_base64;
        heatmap.style.display = "block";
        resultDiv.style.display = 'block';
        
    } catch (e) {
        showError(e.message);
    } finally {
        loading.style.display = 'none';
        submitBtn.disabled = false;
    }
});

function showError(msg) {
    errorDiv.innerText = msg;
    errorDiv.style.display = 'block';
}
