"""
API REST - Comprobante de Pago Analyzer
========================================
Endpoints:
  POST /api/v1/analyze        → Analiza un comprobante (imagen o PDF)
  GET  /api/v1/health         → Estado del servicio
  GET  /api/v1/docs           → Documentación de la API (JSON)
  GET  /api/v1/demo           → Demo UI en HTML
"""

import os
import uuid
import logging
from pathlib import Path
from datetime import datetime
from functools import wraps

from flask import Flask, request, jsonify, render_template_string

from models.extractor import ComprobanteModel

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("/tmp/comprobante_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".pdf"}
MAX_FILE_SIZE_MB = 20

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024

# Carga el modelo una vez al inicio
logger.info("Cargando ComprobanteModel...")
model = ComprobanteModel()
logger.info("Modelo listo.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def api_response(data: dict, status_code: int = 200):
    resp = jsonify(data)
    resp.status_code = status_code
    resp.headers["Content-Type"] = "application/json; charset=utf-8"
    return resp


def require_file(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "file" not in request.files:
            return api_response(
                {"error": "No se encontró el campo 'file' en la solicitud.", "code": "NO_FILE"},
                400,
            )
        file = request.files["file"]
        if file.filename == "":
            return api_response(
                {"error": "El nombre del archivo está vacío.", "code": "EMPTY_FILENAME"},
                400,
            )
        if not allowed_file(file.filename):
            return api_response(
                {
                    "error": f"Tipo de archivo no permitido. Permitidos: {', '.join(ALLOWED_EXTENSIONS)}",
                    "code": "INVALID_EXTENSION",
                },
                415,
            )
        return f(file, *args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.route("/api/v1/health", methods=["GET"])
def health():
    """Estado del servicio."""
    return api_response({
        "status": "ok",
        "service": "Comprobante Analyzer API",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "model_ready": model is not None,
    })


@app.route("/api/v1/analyze", methods=["POST"])
@require_file
def analyze(file):
    """
    Analiza un comprobante de pago.

    Request:
        multipart/form-data con campo 'file' (imagen o PDF)

    Response:
        {
          "request_id": "...",
          "status": "procesado" | "pendiente" | "error",
          "confidence_score": 0.0 - 1.0,
          "confidence_breakdown": { ... },
          "comprobante": {
            "tipo_comprobante": "...",
            "numero_comprobante": "...",
            "nombre_emisor": "...",
            "ruc_emisor": "...",
            "nombre_receptor": "...",
            "dni_receptor": "...",
            "fecha": "...",
            "hora": "...",
            "monto_total": "..."
          },
          "metadata": { ... }
        }
    """
    request_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix.lower()
    temp_path = UPLOAD_DIR / f"{request_id}{ext}"

    try:
        file.save(str(temp_path))
        logger.info(f"[{request_id}] Archivo guardado: {temp_path}")

        result = model.process(str(temp_path))
        result["request_id"] = request_id

        status_code = 200 if result["status"] != "error" else 422
        return api_response(result, status_code)

    except Exception as e:
        logger.exception(f"[{request_id}] Error inesperado: {e}")
        return api_response(
            {
                "request_id": request_id,
                "error": str(e),
                "code": "INTERNAL_ERROR",
                "status": "error",
                "confidence_score": 0.0,
                "comprobante": {},
            },
            500,
        )
    finally:
        # Limpieza del archivo temporal
        if temp_path.exists():
            temp_path.unlink()
            logger.info(f"[{request_id}] Archivo temporal eliminado.")


@app.route("/api/v1/docs", methods=["GET"])
def api_docs():
    """Documentación de la API en JSON (OpenAPI-style simplificado)."""
    return api_response({
        "info": {
            "title": "Comprobante Analyzer API",
            "version": "1.0.0",
            "description": "API para análisis y extracción de datos de comprobantes de pago (facturas, boletas, recibos) usando OCR + ML.",
        },
        "endpoints": [
            {
                "path": "/api/v1/health",
                "method": "GET",
                "description": "Verifica el estado del servicio.",
                "response": {"status": "ok", "model_ready": True},
            },
            {
                "path": "/api/v1/analyze",
                "method": "POST",
                "description": "Analiza un comprobante de pago.",
                "request": {
                    "content_type": "multipart/form-data",
                    "fields": {
                        "file": "Archivo de imagen (jpg, png, bmp, tiff, webp) o PDF (max 20MB)"
                    },
                },
                "response_fields": {
                    "request_id": "UUID único de la solicitud",
                    "status": "procesado | pendiente | error",
                    "confidence_score": "Score de confianza global (0.0 - 1.0)",
                    "confidence_breakdown": {
                        "ocr_confidence": "Confianza del OCR (0-1)",
                        "classifier_score": "Score del clasificador ML (0-1)",
                        "entity_scores": "Scores por campo extraído",
                    },
                    "comprobante": {
                        "tipo_comprobante": "FACTURA | BOLETA | RECIBO | NOTA DE VENTA",
                        "numero_comprobante": "Número o código del comprobante",
                        "nombre_emisor": "Nombre del emisor/vendedor",
                        "ruc_emisor": "RUC o ID fiscal del emisor",
                        "nombre_receptor": "Nombre del receptor/comprador",
                        "dni_receptor": "DNI u ID del receptor",
                        "fecha": "Fecha de emisión",
                        "hora": "Hora de emisión",
                        "monto_total": "Monto total",
                    },
                    "metadata": {
                        "archivo": "Nombre del archivo procesado",
                        "procesado_en": "Timestamp de procesamiento (ISO 8601)",
                        "tiempo_procesamiento_ms": "Tiempo de procesamiento en milisegundos",
                        "texto_extraido_chars": "Caracteres de texto extraídos por OCR",
                    },
                },
            },
        ],
    })


# ---------------------------------------------------------------------------
# Demo UI
# ---------------------------------------------------------------------------

DEMO_HTML = """
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Comprobante Analyzer — Demo</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e2e8f0; min-height: 100vh; }
  
  .header { background: linear-gradient(135deg, #1e293b, #0f172a); border-bottom: 1px solid #1e3a5f; padding: 24px 40px; display: flex; align-items: center; gap: 16px; }
  .header-icon { width: 40px; height: 40px; background: linear-gradient(135deg, #3b82f6, #1d4ed8); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 20px; }
  .header h1 { font-size: 22px; font-weight: 700; color: #f1f5f9; }
  .header p { font-size: 13px; color: #64748b; margin-top: 2px; }

  .container { max-width: 1100px; margin: 40px auto; padding: 0 24px; }

  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }

  .card { background: #1e293b; border: 1px solid #2d3748; border-radius: 16px; padding: 28px; }
  .card h2 { font-size: 16px; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 20px; }

  .drop-zone { border: 2px dashed #334155; border-radius: 12px; padding: 48px 24px; text-align: center; cursor: pointer; transition: all 0.2s; position: relative; }
  .drop-zone:hover, .drop-zone.dragover { border-color: #3b82f6; background: rgba(59,130,246,0.05); }
  .drop-zone .icon { font-size: 48px; margin-bottom: 16px; }
  .drop-zone p { color: #64748b; font-size: 14px; }
  .drop-zone strong { color: #94a3b8; display: block; margin-bottom: 8px; font-size: 16px; }
  #fileInput { position: absolute; inset: 0; opacity: 0; cursor: pointer; }

  .preview-img { max-width: 100%; border-radius: 8px; margin-top: 16px; display: none; max-height: 280px; object-fit: contain; }

  .btn { display: block; width: 100%; padding: 14px; background: linear-gradient(135deg, #3b82f6, #1d4ed8); border: none; border-radius: 10px; color: white; font-size: 15px; font-weight: 600; cursor: pointer; margin-top: 16px; transition: opacity 0.2s; }
  .btn:hover { opacity: 0.9; }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }

  .status-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 20px; font-size: 13px; font-weight: 600; }
  .status-procesado { background: rgba(34,197,94,0.15); color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
  .status-pendiente { background: rgba(251,191,36,0.15); color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
  .status-error { background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

  .confidence-bar { background: #0f172a; border-radius: 8px; height: 8px; margin: 8px 0; overflow: hidden; }
  .confidence-fill { height: 100%; border-radius: 8px; background: linear-gradient(90deg, #3b82f6, #06b6d4); transition: width 0.6s ease; }

  .fields-grid { display: grid; gap: 12px; margin-top: 16px; }
  .field-item { background: #0f172a; border-radius: 8px; padding: 12px 16px; border-left: 3px solid #334155; }
  .field-item.has-value { border-left-color: #3b82f6; }
  .field-label { font-size: 11px; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
  .field-value { font-size: 14px; color: #e2e8f0; margin-top: 4px; font-weight: 500; }
  .field-value.empty { color: #475569; font-style: italic; }

  .score-row { display: flex; justify-content: space-between; align-items: center; margin: 6px 0; font-size: 13px; }
  .score-name { color: #94a3b8; }
  .score-val { font-weight: 600; color: #60a5fa; }

  .loading { text-align: center; padding: 40px; }
  .spinner { display: inline-block; width: 40px; height: 40px; border: 3px solid #334155; border-top-color: #3b82f6; border-radius: 50%; animation: spin 0.8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  .raw-text { background: #0f172a; border-radius: 8px; padding: 16px; font-size: 12px; color: #64748b; font-family: monospace; white-space: pre-wrap; max-height: 200px; overflow-y: auto; margin-top: 16px; border: 1px solid #1e293b; }

  .placeholder { text-align: center; padding: 60px 20px; color: #475569; }
  .placeholder .big-icon { font-size: 64px; margin-bottom: 16px; opacity: 0.3; }

  @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>

<div class="header">
  <div class="header-icon">📄</div>
  <div>
    <h1>Comprobante Analyzer</h1>
    <p>OCR + ML para extracción de datos de comprobantes de pago</p>
  </div>
</div>

<div class="container">
  <div class="grid">
    <!-- Panel izquierdo: Upload -->
    <div class="card">
      <h2>📤 Subir Comprobante</h2>
      <div class="drop-zone" id="dropZone">
        <input type="file" id="fileInput" accept=".jpg,.jpeg,.png,.bmp,.tiff,.tif,.webp,.pdf">
        <div class="icon">🗂️</div>
        <strong>Arrastra tu archivo aquí</strong>
        <p>o haz clic para seleccionar</p>
        <p style="margin-top:8px; font-size:12px;">JPG, PNG, BMP, TIFF, WEBP, PDF · Máx. 20MB</p>
      </div>
      <img id="previewImg" class="preview-img" alt="Preview">
      <button class="btn" id="analyzeBtn" onclick="analyzeFile()" disabled>
        Analizar Comprobante
      </button>
    </div>

    <!-- Panel derecho: Resultados -->
    <div class="card" id="resultPanel">
      <h2>📊 Resultados</h2>
      <div class="placeholder">
        <div class="big-icon">🔍</div>
        <p>Sube un comprobante para ver los resultados aquí</p>
      </div>
    </div>
  </div>
</div>

<script>
let selectedFile = null;

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const previewImg = document.getElementById('previewImg');
const analyzeBtn = document.getElementById('analyzeBtn');

fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  handleFile(e.dataTransfer.files[0]);
});

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  analyzeBtn.disabled = false;
  
  if (file.type.startsWith('image/')) {
    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src = e.target.result;
      previewImg.style.display = 'block';
    };
    reader.readAsDataURL(file);
  } else {
    previewImg.style.display = 'none';
  }
  
  dropZone.querySelector('strong').textContent = file.name;
  dropZone.querySelector('p').textContent = (file.size / 1024).toFixed(1) + ' KB';
}

async function analyzeFile() {
  if (!selectedFile) return;
  
  const panel = document.getElementById('resultPanel');
  panel.innerHTML = '<h2>📊 Resultados</h2><div class="loading"><div class="spinner"></div><p style="margin-top:16px;color:#64748b">Analizando comprobante...</p></div>';
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch('/api/v1/analyze', { method: 'POST', body: formData });
    const data = await res.json();
    renderResult(data, panel);
  } catch(err) {
    panel.innerHTML = `<h2>📊 Resultados</h2><div style="color:#f87171;padding:20px;">Error: ${err.message}</div>`;
  } finally {
    analyzeBtn.disabled = false;
  }
}

function renderResult(data, panel) {
  const statusClass = `status-${data.status}`;
  const statusEmoji = { procesado: '✅', pendiente: '⚠️', error: '❌' }[data.status] || '❓';
  const score = ((data.confidence_score || 0) * 100).toFixed(1);
  const bd = data.confidence_breakdown || {};
  const c = data.comprobante || {};

  const fields = [
    { label: 'Tipo de Comprobante', value: c.tipo_comprobante, icon: '📋' },
    { label: 'N° Comprobante', value: c.numero_comprobante, icon: '🔢' },
    { label: 'Nombre Emisor', value: c.nombre_emisor, icon: '🏢' },
    { label: 'RUC Emisor', value: c.ruc_emisor, icon: '🆔' },
    { label: 'Nombre Receptor', value: c.nombre_receptor, icon: '👤' },
    { label: 'RUC Receptor', value: c.ruc_receptor, icon: '🆔' },
    { label: 'DNI Receptor', value: c.dni_receptor, icon: '🪪' },
    { label: 'Fecha', value: c.fecha, icon: '📅' },
    { label: 'Hora', value: c.hora, icon: '🕐' },
    { label: 'Monto Total', value: c.monto_total, icon: '💰' },
    { label: 'Concepto', value: c.concepto, icon: '📝' },
  ];

  const fieldsHTML = fields.map(f => `
    <div class="field-item ${f.value ? 'has-value' : ''}">
      <div class="field-label">${f.icon} ${f.label}</div>
      <div class="field-value ${f.value ? '' : 'empty'}">${f.value || 'No detectado'}</div>
    </div>
  `).join('');

  const entityScores = bd.entity_scores || {};
  const scoresHTML = Object.entries(entityScores).map(([k, v]) => `
    <div class="score-row">
      <span class="score-name">${k.replace(/_/g, ' ')}</span>
      <span class="score-val">${(v*100).toFixed(0)}%</span>
    </div>
  `).join('');

  const meta = data.metadata || {};

  panel.innerHTML = `
    <h2>📊 Resultados</h2>
    
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:20px;">
      <span class="status-badge ${statusClass}">${statusEmoji} ${data.status?.toUpperCase()}</span>
      <span style="font-size:12px; color:#475569">${meta.procesado_en ? new Date(meta.procesado_en).toLocaleString('es') : ''}</span>
    </div>
    
    <div style="margin-bottom:20px;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span style="font-size:13px; color:#94a3b8; font-weight:600;">CONFIANZA GLOBAL</span>
        <span style="font-size:20px; font-weight:800; color:${score >= 60 ? '#4ade80' : score >= 30 ? '#fbbf24' : '#f87171'}">${score}%</span>
      </div>
      <div class="confidence-bar"><div class="confidence-fill" style="width:${score}%"></div></div>
      <div style="display:flex; gap:16px; margin-top:10px;">
        <div class="score-row" style="flex:1;"><span class="score-name">OCR</span><span class="score-val">${((bd.ocr_confidence||0)*100).toFixed(0)}%</span></div>
        <div class="score-row" style="flex:1;"><span class="score-name">Clasificador ML</span><span class="score-val">${((bd.classifier_score||0)*100).toFixed(0)}%</span></div>
      </div>
    </div>

    <h2 style="margin-bottom:16px;">🗂️ Datos Extraídos</h2>
    <div class="fields-grid">${fieldsHTML}</div>

    ${scoresHTML ? `
    <h2 style="margin-top:20px; margin-bottom:12px;">🎯 Scores por Campo</h2>
    <div style="background:#0f172a; border-radius:8px; padding:12px 16px;">${scoresHTML}</div>
    ` : ''}

    ${data.raw_text_preview ? `
    <h2 style="margin-top:20px; margin-bottom:8px;">📝 Texto OCR (preview)</h2>
    <div class="raw-text">${data.raw_text_preview.replace(/</g,'&lt;').replace(/>/g,'&gt;')}</div>
    ` : ''}

    ${meta.tiempo_procesamiento_ms ? `
    <p style="margin-top:16px; font-size:12px; color:#475569; text-align:right;">
      ⏱️ Procesado en ${meta.tiempo_procesamiento_ms} ms · ${meta.texto_extraido_chars || 0} chars extraídos
    </p>` : ''}
  `;
}
</script>
</body>
</html>
"""


@app.route("/api/v1/demo", methods=["GET"])
@app.route("/", methods=["GET"])
def demo_ui():
    """Interfaz demo."""
    return DEMO_HTML


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def request_entity_too_large(e):
    return api_response(
        {"error": f"Archivo demasiado grande. Máximo {MAX_FILE_SIZE_MB}MB.", "code": "FILE_TOO_LARGE"},
        413,
    )


@app.errorhandler(404)
def not_found(e):
    return api_response({"error": "Endpoint no encontrado.", "code": "NOT_FOUND"}, 404)


@app.errorhandler(405)
def method_not_allowed(e):
    return api_response({"error": "Método HTTP no permitido.", "code": "METHOD_NOT_ALLOWED"}, 405)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Iniciando Comprobante Analyzer API en http://0.0.0.0:8000")
    app.run(host="0.0.0.0", port=8000, debug=False)