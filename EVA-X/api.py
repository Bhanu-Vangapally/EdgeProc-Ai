import io
import os
import base64
import tempfile
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from models.detector import DiseaseDetector

app = FastAPI(
    title="Chest X-ray Disease Detection API",
    description="FastAPI endpoint for multi-label chest X-ray disease detection using the EVA-X backbone.",
    version="1.0.0"
)

# Mount figs directory if it exists to serve original logo/pipeline assets
if os.path.exists("figs"):
    app.mount("/figs", StaticFiles(directory="figs"), name="figs")

# Initialize detector (loads configuration)
detector = DiseaseDetector(config_path="configs/config.yaml")

@app.on_event("startup")
def startup_event():
    print("Loading DiseaseDetector model...")
    detector.load_model()
    print("Model loaded successfully.")

@app.get("/", response_class=HTMLResponse)
def read_root():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EVA-X Chest X-ray Disease Detector</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #090d16;
            --card-bg: rgba(17, 24, 39, 0.7);
            --border-color: rgba(255, 255, 255, 0.08);
            --accent-cyan: #00f2fe;
            --accent-blue: #4facfe;
            --text-primary: #f3f4f6;
            --text-secondary: #9ca3af;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            overflow-x: hidden;
            background-image: 
                radial-gradient(at 10% 20%, rgba(0, 242, 254, 0.05) 0px, transparent 50%),
                radial-gradient(at 90% 80%, rgba(79, 172, 254, 0.05) 0px, transparent 50%);
        }

        header {
            width: 100%;
            max-width: 1200px;
            padding: 2.5rem 1.5rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }

        .logo-container {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }

        h1 {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-shadow: 0 0 40px rgba(0, 242, 254, 0.15);
        }

        p.subtitle {
            color: var(--text-secondary);
            font-size: 1.1rem;
            max-width: 600px;
            font-weight: 300;
        }

        main {
            width: 100%;
            max-width: 1200px;
            padding: 0 1.5rem 3rem 1.5rem;
            display: grid;
            grid-template-columns: 1fr;
            gap: 2rem;
        }

        @media (min-width: 900px) {
            main {
                grid-template-columns: 1.1fr 0.9fr;
            }
        }

        .card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            padding: 2rem;
            backdrop-filter: blur(20px);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            display: flex;
            flex-direction: column;
            transition: transform 0.3s ease, border-color 0.3s ease;
        }

        .card:hover {
            border-color: rgba(0, 242, 254, 0.2);
        }

        .upload-area {
            border: 2px dashed rgba(255, 255, 255, 0.15);
            border-radius: 16px;
            padding: 3rem 1.5rem;
            text-align: center;
            cursor: pointer;
            position: relative;
            transition: all 0.3s ease;
            background: rgba(255, 255, 255, 0.02);
            flex-grow: 1;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            gap: 1rem;
        }

        .upload-area:hover, .upload-area.dragover {
            border-color: var(--accent-cyan);
            background: rgba(0, 242, 254, 0.03);
            box-shadow: inset 0 0 20px rgba(0, 242, 254, 0.05);
        }

        .upload-icon {
            font-size: 3rem;
            background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .upload-text {
            color: var(--text-secondary);
            font-size: 0.95rem;
        }

        .upload-text span {
            color: var(--accent-cyan);
            font-weight: 600;
        }

        #file-input {
            display: none;
        }

        .preview-container {
            display: none;
            width: 100%;
            height: 100%;
            flex-direction: column;
            gap: 1.5rem;
        }

        .image-wrapper {
            position: relative;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border-color);
            aspect-ratio: 1;
            background: #000;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .image-wrapper img {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
        }

        .btn {
            background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue));
            border: none;
            color: #090d16;
            padding: 1rem 2rem;
            border-radius: 12px;
            font-weight: 700;
            cursor: pointer;
            font-size: 1rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 20px rgba(0, 242, 254, 0.3);
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.5rem;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 30px rgba(0, 242, 254, 0.5);
            filter: brightness(1.1);
        }

        .btn:active {
            transform: translateY(0);
        }

        .btn:disabled {
            background: #272e3f;
            color: #6b7280;
            cursor: not-allowed;
            box-shadow: none;
            transform: none;
        }

        .results-container {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            height: 100%;
            justify-content: center;
        }

        .empty-state {
            text-align: center;
            color: var(--text-secondary);
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 1rem;
            padding: 4rem 1rem;
        }

        .empty-state-icon {
            font-size: 4rem;
            opacity: 0.3;
        }

        .prediction-item {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            margin-bottom: 1.25rem;
            animation: slideIn 0.4s ease forwards;
            opacity: 0;
            transform: translateY(10px);
        }

        @keyframes slideIn {
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .prediction-info {
            display: flex;
            justify-content: space-between;
            font-weight: 600;
            font-size: 1rem;
        }

        .progress-bar-bg {
            height: 8px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 4px;
            overflow: hidden;
        }

        .progress-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--accent-cyan), var(--accent-blue));
            border-radius: 4px;
            width: 0;
            transition: width 1s cubic-bezier(0.1, 0.8, 0.3, 1);
            box-shadow: 0 0 10px rgba(0, 242, 254, 0.5);
        }

        .visualization-tabs {
            display: none;
            flex-direction: column;
            gap: 1rem;
        }

        .tabs-header {
            display: flex;
            gap: 0.5rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.5rem;
        }

        .tab-btn {
            background: none;
            border: none;
            color: var(--text-secondary);
            padding: 0.5rem 1rem;
            cursor: pointer;
            font-weight: 600;
            font-size: 0.95rem;
            transition: all 0.2s ease;
            border-bottom: 2px solid transparent;
        }

        .tab-btn:hover {
            color: var(--text-primary);
        }

        .tab-btn.active {
            color: var(--accent-cyan);
            border-bottom-color: var(--accent-cyan);
        }

        .tab-content {
            display: none;
            aspect-ratio: 1;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border-color);
            background: #000;
            justify-content: center;
            align-items: center;
        }

        .tab-content.active {
            display: flex;
        }

        .tab-content img {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
        }

        .loader {
            display: none;
            border: 3px solid rgba(255, 255, 255, 0.05);
            border-top: 3px solid var(--accent-cyan);
            border-radius: 50%;
            width: 24px;
            height: 24px;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .logo-image {
            height: 40px;
            filter: drop-shadow(0 0 8px rgba(0, 242, 254, 0.3));
        }

        footer {
            margin-top: auto;
            padding: 2rem;
            text-align: center;
            color: var(--text-secondary);
            font-size: 0.85rem;
            border-top: 1px solid var(--border-color);
            width: 100%;
        }
    </style>
</head>
<body>
    <header>
        <div class="logo-container">
            <img src="/figs/logo.png" alt="EVA-X Logo" class="logo-image" onerror="this.src='https://huggingface.co/MapleF/eva_x/raw/main/figs/logo.png'">
            <h1>EVA-X</h1>
        </div>
        <p class="subtitle">A Foundation Model for Chest X-ray Disease Detection. Upload a scan for dynamic prediction and Grad-CAM interpretability overlay.</p>
    </header>

    <main>
        <!-- Left Side: Image Upload/Preview -->
        <div class="card">
            <div id="upload-stage" class="upload-area">
                <div class="upload-icon">📥</div>
                <div class="upload-text">
                    <p>Drag and drop your Chest X-ray here</p>
                    <p>or <span>browse files</span></p>
                </div>
                <input type="file" id="file-input" accept="image/*">
            </div>

            <div id="preview-stage" class="preview-container">
                <div class="image-wrapper">
                    <img id="image-preview" src="" alt="Image Preview">
                </div>
                <div style="display: flex; gap: 1rem;">
                    <button id="cancel-btn" class="btn" style="background: rgba(255, 255, 255, 0.05); color: var(--text-primary); box-shadow: none;">Change Image</button>
                    <button id="analyze-btn" class="btn" style="flex-grow: 1;">
                        <span id="analyze-btn-text">Analyze X-ray</span>
                        <div id="btn-loader" class="loader"></div>
                    </button>
                </div>
            </div>
        </div>

        <!-- Right Side: Predictions / Grad-CAM -->
        <div class="card" id="results-card">
            <div class="results-container" id="results-empty">
                <div class="empty-state">
                    <div class="empty-state-icon">🩺</div>
                    <h3>Waiting for Analysis</h3>
                    <p>Upload a Chest X-ray image and click "Analyze X-ray" to see predictions and activation heatmaps.</p>
                </div>
            </div>

            <div class="results-container" id="results-content" style="display: none;">
                <h3 style="font-size: 1.25rem; font-weight: 600; border-bottom: 1px solid var(--border-color); padding-bottom: 0.75rem;">Model Predictions</h3>
                <div id="predictions-list" style="margin-top: 1rem; max-height: 250px; overflow-y: auto;">
                    <!-- Filled by JS -->
                </div>

                <div class="visualization-tabs" id="viz-container" style="margin-top: 1rem;">
                    <div class="tabs-header">
                        <button class="tab-btn active" data-tab="tab-overlay">Grad-CAM Overlay</button>
                        <button class="tab-btn" data-tab="tab-heatmap">Heatmap</button>
                    </div>
                    <div class="tab-content active" id="tab-overlay">
                        <img id="img-overlay" src="" alt="Grad-CAM Overlay">
                    </div>
                    <div class="tab-content" id="tab-heatmap">
                        <img id="img-heatmap" src="" alt="Grad-CAM Heatmap">
                    </div>
                </div>
            </div>
        </div>
    </main>

    <footer>
        &copy; 2026 EVA-X Chest X-ray Analysis. Built on npj Digital Medicine Foundation Backbone.
    </footer>

    <script>
        const uploadArea = document.getElementById('upload-stage');
        const fileInput = document.getElementById('file-input');
        const previewStage = document.getElementById('preview-stage');
        const imagePreview = document.getElementById('image-preview');
        const cancelBtn = document.getElementById('cancel-btn');
        const analyzeBtn = document.getElementById('analyze-btn');
        const analyzeBtnText = document.getElementById('analyze-btn-text');
        const btnLoader = document.getElementById('btn-loader');
        
        const resultsEmpty = document.getElementById('results-empty');
        const resultsContent = document.getElementById('results-content');
        const predictionsList = document.getElementById('predictions-list');
        const vizContainer = document.getElementById('viz-container');
        const imgOverlay = document.getElementById('img-overlay');
        const imgHeatmap = document.getElementById('img-heatmap');

        let selectedFile = null;

        // Upload interaction
        uploadArea.addEventListener('click', () => fileInput.click());

        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                handleFile(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        function handleFile(file) {
            if (!file.type.startsWith('image/')) {
                alert('Please upload an image file.');
                return;
            }
            selectedFile = file;
            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                uploadArea.style.display = 'none';
                previewStage.style.display = 'flex';
                
                // Clear any old results when new image loaded
                resultsContent.style.display = 'none';
                resultsEmpty.style.display = 'flex';
            };
            reader.readAsDataURL(file);
        }

        cancelBtn.addEventListener('click', () => {
            selectedFile = null;
            fileInput.value = '';
            uploadArea.style.display = 'flex';
            previewStage.style.display = 'none';
            resultsContent.style.display = 'none';
            resultsEmpty.style.display = 'flex';
        });

        // Tabs logic
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                
                btn.classList.add('active');
                document.getElementById(btn.dataset.tab).classList.add('active');
            });
        });

        // Form Submit
        analyzeBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            // Loading state
            analyzeBtn.disabled = true;
            analyzeBtnText.textContent = 'Processing...';
            btnLoader.style.display = 'block';

            const formData = new FormData();
            formData.append('file', selectedFile);

            try {
                const response = await fetch('/predict_ui', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    throw new Error('Analysis failed.');
                }

                const data = await response.json();
                displayResults(data);
            } catch (err) {
                alert('An error occurred during analysis: ' + err.message);
            } finally {
                analyzeBtn.disabled = false;
                analyzeBtnText.textContent = 'Analyze X-ray';
                btnLoader.style.display = 'none';
            }
        });

        function displayResults(data) {
            resultsEmpty.style.display = 'none';
            resultsContent.style.display = 'flex';

            // Populate Predictions list
            predictionsList.innerHTML = '';
            if (data.predictions.length === 0) {
                predictionsList.innerHTML = '<div style="color: var(--text-secondary);">No diseases identified above threshold.</div>';
            } else {
                data.predictions.forEach((pred, index) => {
                    const item = document.createElement('div');
                    item.className = 'prediction-item';
                    item.style.animationDelay = `${index * 0.1}s`;

                    const pct = (pred.probability * 100).toFixed(1);
                    item.innerHTML = `
                        <div class="prediction-info">
                            <span>${pred.disease}</span>
                            <span>${pct}%</span>
                        </div>
                        <div class="progress-bar-bg">
                            <div class="progress-bar-fill" style="width: ${pct}%"></div>
                        </div>
                    `;
                    predictionsList.appendChild(item);
                });
            }

            // Set images
            if (data.overlay && data.heatmap) {
                imgOverlay.src = data.overlay;
                imgHeatmap.src = data.heatmap;
                vizContainer.style.display = 'flex';
            } else {
                vizContainer.style.display = 'none';
            }
        }
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)

@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
        raise HTTPException(
            status_code=400, 
            detail="Unsupported image format. Supported formats: PNG, JPG, JPEG, TIFF, BMP."
        )
        
    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        
        result = detector.predict(image)
        return JSONResponse(content={"predictions": result["predictions"]})
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {str(e)}"
        )

@app.post("/predict_ui")
async def predict_ui_endpoint(file: UploadFile = File(...)):
    """
    Inference endpoint specifically for the web frontend.
    Runs predictions, computes Grad-CAM, and returns base64 images.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
        raise HTTPException(
            status_code=400, 
            detail="Unsupported image format."
        )
        
    # Write incoming upload to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
        
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Run inference and generate visuals
            result = detector.predict_with_heatmap(tmp_path, save_dir=tmpdir)
            
            heatmap_path = os.path.join(tmpdir, "heatmap.png")
            overlay_path = os.path.join(tmpdir, "overlay.png")
            
            heatmap_b64 = ""
            overlay_b64 = ""
            
            if os.path.exists(heatmap_path):
                with open(heatmap_path, "rb") as f:
                    heatmap_b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")
                    
            if os.path.exists(overlay_path):
                with open(overlay_path, "rb") as f:
                    overlay_b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")
                    
            return JSONResponse(content={
                "predictions": result["predictions"],
                "heatmap": heatmap_b64,
                "overlay": overlay_b64
            })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Web inference error: {str(e)}"
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
