# 📄 Comprobante Analyzer API

Sistema de análisis automático de comprobantes de pago usando **OCR + Machine Learning**.
Detecta y extrae campos clave de facturas, boletas, recibos y cualquier tipo de comprobante
desde **imágenes** (JPG, PNG, BMP, TIFF, WEBP) o **PDF**.

---

## 🧠 Arquitectura del modelo

```
Archivo (imagen/PDF)
        │
        ▼
┌─────────────────────┐
│  Preprocesamiento   │  → OpenCV: escala grises, denoising,
│  de imagen (CV2)    │    binarización adaptativa, deskew
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  OCR - Tesseract    │  → Texto + confidence score por palabra
│  (pytesseract)      │
└─────────┬───────────┘
          │
          ├──────────────────────────────────────┐
          ▼                                      ▼
┌──────────────────────┐              ┌────────────────────────┐
│  Clasificador ML     │              │  Extractor de Entidades│
│  TF-IDF + LogReg     │              │  Regex + Heurísticas   │
│  (scikit-learn)      │              │  por campo             │
│  ¿Es comprobante?    │              │                        │
└──────────┬───────────┘              └───────────┬────────────┘
           │                                      │
           └──────────────┬───────────────────────┘
                          ▼
              ┌───────────────────────┐
              │  Score de Confianza   │
              │  Compuesto (4 pesos): │
              │  30% OCR confidence   │
              │  25% Clasificador ML  │
              │  25% Keywords         │
              │  20% Entity scores    │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │  Estado del resultado │
              │  procesado / pendiente│
              │  / error              │
              └───────────────────────┘
```

### Componentes clave

| Componente | Tecnología | Función |
|---|---|---|
| Preprocesamiento | OpenCV | Mejora calidad imagen para OCR |
| OCR | Tesseract 5 | Extracción de texto |
| Clasificador | TF-IDF + Logistic Regression | ¿Es un comprobante válido? |
| Extractor | Regex + Heurísticas NLP | Campos estructurados |
| Score | Función compuesta ponderada | Confianza 0-100% |

---

## 🚀 Instalación y ejecución

### 1. Requisitos del sistema

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr poppler-utils

# macOS
brew install tesseract poppler

# Para idiomas adicionales (español, etc.)
sudo apt-get install tesseract-ocr-spa
```

### 2. Instalar dependencias Python

```bash
pip install -r requirements.txt
```

### 3. Ejecutar el servidor

```bash
python main.py
```

El servidor queda disponible en:
- **Demo UI**: http://localhost:8000/
- **API Docs**: http://localhost:8000/api/v1/docs
- **Health**: http://localhost:8000/api/v1/health

---

## 📡 API Reference

### `POST /api/v1/analyze`

Analiza un comprobante de pago.

**Request:**
```
Content-Type: multipart/form-data
Campo: file (imagen o PDF, máx. 20MB)
```

**Ejemplo con curl:**
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "file=@mi_factura.jpg"
```

**Ejemplo con Python:**
```python
import requests

with open("comprobante.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/analyze",
        files={"file": f}
    )
    
data = response.json()
print(f"Status: {data['status']}")
print(f"Confianza: {data['confidence_score'] * 100:.1f}%")
print(f"Emisor: {data['comprobante']['nombre_emisor']}")
print(f"Total: {data['comprobante']['monto_total']}")
```

**Response (200 OK):**
```json
{
  "request_id": "a1b2c3d4-...",
  "status": "procesado",
  "confidence_score": 0.8234,
  "confidence_breakdown": {
    "ocr_confidence": 0.8934,
    "classifier_score": 0.7821,
    "entity_scores": {
      "numero_comprobante": 0.9,
      "fecha": 0.9,
      "hora": 0.85,
      "monto_total": 0.85,
      "ruc_emisor": 0.95,
      "nombre_emisor": 0.8,
      "nombre_receptor": 0.75,
      "tipo_comprobante": 0.9
    }
  },
  "comprobante": {
    "tipo_comprobante": "FACTURA",
    "numero_comprobante": "F001-00001234",
    "nombre_emisor": "MEGA DISTRIBUCIONES EIRL",
    "ruc_emisor": "20123456789",
    "nombre_receptor": "JUAN CARLOS MENDOZA",
    "dni_receptor": "45678901",
    "fecha": "15/03/2024",
    "hora": "10:35:22",
    "monto_total": "1121.00"
  },
  "metadata": {
    "archivo": "factura.jpg",
    "extension": ".jpg",
    "procesado_en": "2024-06-15T10:30:45.123Z",
    "tiempo_procesamiento_ms": 1450.32,
    "texto_extraido_chars": 394
  },
  "raw_text_preview": "MEGA DISTRIBUCIONES EIRL\nRUC: 20123456789..."
}
```

### Estados del comprobante

| Estado | Condición | Descripción |
|---|---|---|
| `procesado` | Confianza ≥ 60% + tiene fecha o monto | Documento analizado exitosamente |
| `pendiente` | Confianza entre 30% y 60% | Extracción parcial, revisión recomendada |
| `error` | Confianza < 30% o fallo OCR | No se pudo procesar el documento |

### `GET /api/v1/health`

```json
{
  "status": "ok",
  "service": "Comprobante Analyzer API",
  "version": "1.0.0",
  "timestamp": "2024-06-15T10:30:45Z",
  "model_ready": true
}
```

---

## 📊 Resultados de pruebas

| Tipo | Status | Confianza | Campos detectados |
|---|---|---|---|
| FACTURA | ✅ procesado | 81.1% | 7/9 |
| BOLETA | ✅ procesado | 76.6% | 6/9 |
| RECIBO | ✅ procesado | 64.9% | 7/9 |

---

## 📁 Estructura del proyecto

```
comprobante_api/
├── main.py                  # Punto de entrada
├── requirements.txt         # Dependencias
├── README.md
├── models/
│   ├── __init__.py
│   └── extractor.py         # Modelo ML + extractor de entidades
├── api/
│   ├── __init__.py
│   └── app.py               # API Flask + Demo UI
└── tests/
    └── test_model.py        # Pruebas con imágenes sintéticas
```

---

## 🔧 Personalización

### Agregar nuevos patrones de extracción

En `models/extractor.py`, modificar el diccionario `PATTERNS`:

```python
PATTERNS["mi_campo"] = [
    r"MI_KEYWORD\s*[:\-]?\s*(.{3,50})",
]
```

### Entrenar con datos reales

```python
from models.extractor import ComprobanteClassifier

clf = ComprobanteClassifier()
# Agregar más muestras positivas/negativas en _build_and_train()
```

### Migrar a FastAPI (cuando esté disponible)

```bash
pip install fastapi uvicorn python-multipart
```

Luego el código es compatible — solo cambiar el decorador `@app.route` por `@app.post` y usar `UploadFile` de FastAPI.

---

## 📝 Formatos soportados

- **Imágenes**: JPG, JPEG, PNG, BMP, TIFF, TIF, WEBP
- **Documentos**: PDF (convertido a imagen automáticamente)
- **Tamaño máximo**: 20 MB

## 🌎 Tipos de comprobantes detectados

- Facturas electrónicas (Perú, México, Argentina, Colombia)
- Boletas de venta
- Recibos de pago
- Tickets de venta
- Notas de venta
- Vouchers / Comprobantes bancarios
- Invoices (inglés)
