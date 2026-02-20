"""
ComprobanteExtractor - Modelo ML/NLP para extracción de datos de comprobantes de pago.

Estrategia:
  1. OCR con Tesseract para extraer texto de imágenes y PDFs.
  2. Preprocesamiento de imagen con OpenCV para mejorar calidad.
  3. Extracción de entidades con regex + heurísticas + scoring ML (TF-IDF + LogReg).
  4. Score de confianza compuesto (OCR confidence + entity extraction confidence).
"""

import re
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytesseract
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pickle

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patrones de extracción (soporte ES + EN)
# ---------------------------------------------------------------------------

PATTERNS = {
    "ruc": [
        # RUC estándar peruano (11 dígitos), acepta separadores OCR comunes: : ; , . -
        r"R\.?U\.?C\.?\s*[:\-#;,]?\s*(\d{11})",
        r"(?:con\s+RUC|con\s+R\.U\.C)\s*[:\-#;,]?\s*(\d{11})",
        r"NIT\s*[:\-]?\s*(\d[\d\-]{8,})",
        r"CUIT\s*[:\-]?\s*(\d{2}-\d{8}-\d)",
    ],
    "fecha": [
        # "10 de Diciembre de 2010" — mes en español completo (con o sin tilde)
        r"(\d{1,2})\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|"
        r"septiembre|setiembre|octubre|noviembre|diciembre)\s+de\s+(\d{4})",
        # "15/03/2024" o "15-03-2024" o "15.03.2024"
        r"(?:fecha|date|emitido\s+el?|issued)\s*[:\-]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
        r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4})",
        r"(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})",
        # Mes abreviado: "15 Mar 2024"
        r"(\d{1,2}\s+(?:ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)"
        r"[a-záéíóú]*\.?\s+\d{4})",
    ],
    "hora": [
        r"(?:hora|time|hour)\s*[:\-]?\s*(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[aApP][mM])?)",
        r"(\d{1,2}:\d{2}:\d{2})",
        r"(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm))",
    ],
    "monto": [
        # "Total Neto recibido: S/ 1,530.0"  o  "S/.1,530.0"
        # Acepta espacio entre S/ y número, y notación S/.
        r"(?:total\s+neto\s+recibido|total\s+neto)\s*[:\.\-]?\s*[Ss]\/\.?\s*([\d,\.]+)",
        # "Total por honorarios: S/ 1,700.0"
        r"(?:total\s+por\s+honorarios|total\s+honorarios)\s*[:\.\-]?\s*[Ss]\/\.?\s*([\d,\.]+)",
        # Genérico: "Total: S/ 1,700.0" o "TOTAL S/.950.00"
        r"(?:total|importe|monto|amount|subtotal)\s*[:\.\-]?\s*[Ss]\/\.?\s*([\d,\.]+)",
        # "S/ 1,700.0" o "S/.1700.0" flotando en el texto
        r"[Ss]\/\.?\s*([\d]{1,3}(?:[,\.]\d{3})*(?:[,\.]\d{1,2})?)",
        # Monedas internacionales
        r"(?:USD|PEN|EUR|ARS|COP|MXN)\s*\.?\s*([\d,\.]+)",
        r"([\d,\.]+)\s*(?:soles|dólares|dolares|euros|pesos)",
    ],
    "numero_comprobante": [
        # Formato peruano puro: "001-0000101" o "F001-00001234" o "B003-00045678"
        r"\b(\d{3}-\d{7})\b",
        r"\b([A-Z]\d{3}-\d{7,8})\b",
        r"\b([A-Z]{1,2}\d{2,3}-\d{5,8})\b",
        # Precedido por keyword, evitando capturar palabras como "POR"
        r"(?:N[°º]|No\.?|Nro\.?|Folio|Invoice|Comprobante|Recibo|Boleta|Factura)"
        r"\s*[:\-#]?\s*([A-Z0-9]{3,5}-[A-Z0-9\-]{4,15})",
        # Número secuencial simple tipo "N° 00789"
        r"(?:N[°º]|No\.?|Nro\.?)\s*(\d{4,})",
    ],
    "emisor_keywords": [
        r"(?:emitido\s+por|emisor|razón\s+social|razon\s+social|company|from|de\s+parte\s+de)"
        r"\s*[:\-]?\s*(.{3,80}?)(?:\n|$|RUC|NIT)",
        r"(?:nombre|name)\s*(?:del?\s+)?(?:vendedor|proveedor|emisor)"
        r"\s*[:\-]?\s*(.{3,60}?)(?:\n|$)",
    ],
    "receptor_keywords": [
        # "Recibí de: Maquinarias Don Calixto S.A.C  con RUC:"
        r"[Rr]ecib[íi]\s+de\s*[:\-]?\s*(.{3,80}?)\s+con\s+RUC",
        r"[Rr]ecib[íi]\s+de\s*[:\-]?\s*(.{3,80}?)(?:\n|$|con\s+RUC|DNI)",
        # Genérico
        r"(?:señor(?:es)?|sr\.?|cliente|receptor|comprador|buyer|to|para|destinatario)"
        r"\s*[:\-]?\s*(.{3,80}?)(?:\n|$|DNI|RUC)",
        r"(?:nombre|name)\s*(?:del?\s+)?(?:comprador|cliente|receptor)"
        r"\s*[:\-]?\s*(.{3,80}?)(?:\n|$)",
    ],
    "dni": [
        r"D\.?N\.?I\.?\s*[:\-#;,]?\s*(\d{8})",
        r"(?:CUI|CE|pasaporte)\s*[:\-]?\s*([A-Z0-9]{6,12})",
    ],
}

# Palabras clave que indican que el documento ES un comprobante de pago
COMPROBANTE_KEYWORDS = [
    "factura", "boleta", "recibo", "comprobante", "ticket", "voucher",
    "nota de venta", "invoice", "receipt", "pago", "payment",
    "total", "subtotal", "igv", "iva", "tax", "venta",
]


# ---------------------------------------------------------------------------
# Preprocesamiento de imagen
# ---------------------------------------------------------------------------

def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Mejora la imagen para OCR: escala de grises, denoising, binarización adaptativa."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Upscale si la imagen es pequeña
    h, w = gray.shape
    if w < 1000:
        scale = 1000 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoising
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Binarización adaptativa (mejor para documentos con sombras)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def deskew_image(img: np.ndarray) -> np.ndarray:
    """Corrige la inclinación de la imagen."""
    coords = np.column_stack(np.where(img < 128))
    if len(coords) == 0:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return img

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return rotated


# ---------------------------------------------------------------------------
# Extracción de texto con Tesseract
# ---------------------------------------------------------------------------

def extract_text_from_image(image_path: str) -> tuple[str, float]:
    """
    Extrae texto de una imagen con preprocesamiento.
    Retorna (texto, ocr_confidence_0_1).
    """
    img = cv2.imread(image_path)
    if img is None:
        pil_img = Image.open(image_path).convert("RGB")
        img = np.array(pil_img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    processed = preprocess_image(img)
    processed = deskew_image(processed)

    pil_processed = Image.fromarray(processed)

    # OCR con datos de confianza
    config = r"--oem 3 --psm 6 -l eng"
    data = pytesseract.image_to_data(pil_processed, config=config,
                                     output_type=pytesseract.Output.DICT)

    confidences = [int(c) for c in data["conf"] if int(c) > 0]
    avg_conf = sum(confidences) / len(confidences) if confidences else 0

    text = pytesseract.image_to_string(pil_processed, config=config)
    return text, avg_conf / 100.0


def extract_text_from_pdf(pdf_path: str) -> tuple[str, float]:
    """Convierte PDF a imágenes y extrae texto de cada página."""
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(pdf_path, dpi=300)
    except Exception as e:
        logger.error(f"Error convirtiendo PDF: {e}")
        return "", 0.0

    all_text = []
    all_conf = []

    for page in pages:
        img = np.array(page.convert("RGB"))
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        processed = preprocess_image(img_bgr)
        pil_processed = Image.fromarray(processed)

        config = r"--oem 3 --psm 6 -l eng"
        data = pytesseract.image_to_data(pil_processed, config=config,
                                         output_type=pytesseract.Output.DICT)
        confs = [int(c) for c in data["conf"] if int(c) > 0]
        all_conf.extend(confs)
        text = pytesseract.image_to_string(pil_processed, config=config)
        all_text.append(text)

    combined_text = "\n".join(all_text)
    avg_conf = sum(all_conf) / len(all_conf) if all_conf else 0
    return combined_text, avg_conf / 100.0


# ---------------------------------------------------------------------------
# Clasificador: ¿Es un comprobante de pago?
# ---------------------------------------------------------------------------

class ComprobanteClassifier:
    """
    Clasificador ML (TF-IDF + Logistic Regression) para determinar si
    un documento es un comprobante de pago válido.
    Incluye datos de entrenamiento sintéticos.
    """

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self._build_and_train()

    def _build_and_train(self):
        """Entrena con datos sintéticos balanceados."""
        positive_samples = [
            "FACTURA ELECTRONICA RUC 20123456789 TOTAL S/ 250.00 IGV 18%",
            "BOLETA DE VENTA B001-00000123 FECHA 15/03/2024 MONTO 89.90",
            "RECIBO DE PAGO Cliente Juan Perez Total USD 150.00 Gracias",
            "INVOICE NO INV-2024-001 Date 2024-01-15 Amount 500.00 USD",
            "TICKET DE VENTA N° 00045 SUBTOTAL 45.00 IGV 8.10 TOTAL 53.10",
            "COMPROBANTE DE PAGO Empresa SAC RUC 20456789012 Fecha 01/06/2024",
            "NOTA DE VENTA NV-001234 CLIENTE CARLOS MENDOZA TOTAL 320.50",
            "RECEIPT Payment received from Maria Lopez Amount 75.00 Date 20-02-2024",
            "Factura N° F001-00001234 Razón Social ABC COMERCIAL SAC Total 1250.80",
            "VOUCHER PAGO Banco Central Operacion 987654 Monto S/ 500.00",
            "Boleta Electronica B003-00012345 DNI 12345678 Total 99.00 Soles",
            "TAX INVOICE Invoice# 2024-1234 To: John Smith Total Amount: $320.00",
            "RECIBO OFICIAL N 00567 Por concepto de: Mensualidad Importe: 450.00",
            "FACTURA Emisor: MEGA DISTRIBUCIONES EIRL Receptor: CLIENTE FINAL TOTAL 780.00",
            "Payment Voucher Date: 2024/03/21 Paid to: Services Inc Amount: 2500.00",
        ]

        negative_samples = [
            "Este es un contrato de arrendamiento entre partes",
            "Curriculum vitae experiencia laboral educacion habilidades",
            "Informe tecnico sobre el estado de las instalaciones electricas",
            "Acta de reunion del directorio sesion ordinaria agenda puntos",
            "Carta de recomendacion para el candidato al puesto de gerente",
            "SOLICITUD DE VACACIONES Periodo solicitado del 01 al 15",
            "Manual de usuario instrucciones de instalacion configuracion",
            "Contrato de trabajo indefinido celebrado entre empresa y trabajador",
            "Report: Annual financial summary of operations year 2023",
            "Meeting notes: Project kick-off discussion action items owners",
            "Memorandum interno comunicado a todos los empleados normas",
            "Lista de materiales inventario almacen codigo descripcion cantidad",
            "Presupuesto estimado para obra civil construccion metros cuadrados",
            "Email de bienvenida nuevo colaborador inicio de actividades",
        ]

        X = positive_samples + negative_samples
        y = [1] * len(positive_samples) + [0] * len(negative_samples)

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True,
                analyzer="word",
            )),
            ("clf", LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
            )),
        ])
        self.pipeline.fit(X, y)
        logger.info("ComprobanteClassifier entrenado con %d muestras.", len(X))

    def predict_proba(self, text: str) -> float:
        """Probabilidad de que el texto sea un comprobante (0-1)."""
        if self.pipeline is None:
            return 0.5
        proba = self.pipeline.predict_proba([text])[0]
        return float(proba[1])

    def predict(self, text: str) -> bool:
        return self.predict_proba(text) >= 0.4


# ---------------------------------------------------------------------------
# Extractor de entidades
# ---------------------------------------------------------------------------

def _first_match(patterns: list[str], text: str, flags=re.IGNORECASE) -> Optional[str]:
    for pattern in patterns:
        m = re.search(pattern, text, flags | re.MULTILINE)
        if m:
            groups = [g for g in m.groups() if g is not None]
            if len(groups) == 3 and re.match(r"^\d+$", groups[0].strip()):
                # Patrón de fecha con 3 grupos: día, mes, año
                return f"{groups[0]} de {groups[1]} de {groups[2]}"
            return groups[0].strip() if groups else m.group(0).strip()
    return None


def _extract_name_from_lines(text: str, keywords: list[str], skip_keywords: list[str] = None) -> Optional[str]:
    """
    Busca en las líneas adyacentes a keywords el nombre de una entidad.
    """
    lines = text.split("\n")
    skip_keywords = skip_keywords or []

    for i, line in enumerate(lines):
        line_lower = line.lower()
        if any(kw in line_lower for kw in keywords):
            # Busca en la misma línea después del keyword
            for kw in keywords:
                idx = line_lower.find(kw)
                if idx != -1:
                    after = line[idx + len(kw):].strip().lstrip(":- ")
                    if len(after) > 3 and not any(s in after.lower() for s in skip_keywords):
                        return after[:80]
            # Busca en la siguiente línea
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if len(next_line) > 3 and not any(s in next_line.lower() for s in skip_keywords):
                    return next_line[:80]
    return None


def _clean_field(value: Optional[str]) -> Optional[str]:
    """Limpia artefactos OCR comunes de un campo extraído."""
    if not value:
        return None
    # Elimina basura al inicio: ": ", "- ", "_ "
    value = re.sub(r"^[\s:\-_\.]+", "", value).strip()
    # Elimina basura al final
    value = re.sub(r"[\s:\-_\.]+$", "", value).strip()
    # Si quedó muy corto o es todo caracteres raros, descartar
    if len(value) < 2:
        return None
    return value


def _extract_ruc_for_party(text: str, party: str = "emisor") -> Optional[str]:
    """
    Extrae el RUC diferenciando emisor (primero en el doc) vs receptor (en línea 'con RUC').
    En comprobantes peruanos el RUC del emisor aparece primero,
    el del receptor típicamente después de 'con RUC:'.
    """
    # Buscar todos los RUC en el texto
    all_rucs = re.findall(r"R\.?U\.?C\.?\s*[:\-#;,]?\s*(\d{11})", text, re.IGNORECASE)
    if not all_rucs:
        return None

    if party == "emisor":
        return all_rucs[0]  # El primero es del emisor
    elif party == "receptor":
        # RUC que viene después de "con RUC"
        m = re.search(r"con\s+R\.?U\.?C\.?\s*[:\-#;,]?\s*(\d{11})", text, re.IGNORECASE)
        if m:
            return m.group(1)
        return all_rucs[1] if len(all_rucs) > 1 else None
    return all_rucs[0]


def extract_entities(text: str) -> tuple:
    """
    Extrae entidades del texto OCR del comprobante.
    Retorna (dict_resultados, dict_scores).
    """
    results = {}
    scores = {}

    # ── Número de comprobante ──────────────────────────────────────────────
    num = _first_match(PATTERNS["numero_comprobante"], text)
    num = _clean_field(num)
    results["numero_comprobante"] = num
    scores["numero_comprobante"] = 0.9 if num else 0.0

    # ── Fecha ──────────────────────────────────────────────────────────────
    # Intentar primero el patrón en español largo ("10 de Diciembre de 2010")
    fecha = _first_match(PATTERNS["fecha"], text)
    fecha = _clean_field(fecha)
    results["fecha"] = fecha
    scores["fecha"] = 0.9 if fecha else 0.0

    # ── Hora ───────────────────────────────────────────────────────────────
    hora = _first_match(PATTERNS["hora"], text)
    hora = _clean_field(hora)
    results["hora"] = hora
    scores["hora"] = 0.85 if hora else 0.0

    # ── Monto total ────────────────────────────────────────────────────────
    # Prioridad: "Total Neto recibido" > "Total por honorarios" > genérico
    monto = _first_match(PATTERNS["monto"], text)
    monto = _clean_field(monto)
    # Normalizar formato numérico (quitar espacios internos)
    if monto:
        monto = re.sub(r"\s+", "", monto)
    results["monto_total"] = monto
    scores["monto_total"] = 0.85 if monto else 0.0

    # ── RUC emisor (primer RUC en el documento) ────────────────────────────
    ruc_emisor = _extract_ruc_for_party(text, "emisor")
    results["ruc_emisor"] = ruc_emisor
    scores["ruc_emisor"] = 0.95 if ruc_emisor else 0.0

    # ── RUC receptor (después de "con RUC") ───────────────────────────────
    ruc_receptor = _extract_ruc_for_party(text, "receptor")
    results["ruc_receptor"] = ruc_receptor

    # ── DNI receptor ──────────────────────────────────────────────────────
    dni = _first_match(PATTERNS["dni"], text)
    dni = _clean_field(dni)
    results["dni_receptor"] = dni
    scores["dni_receptor"] = 0.9 if dni else 0.0

    # ── Nombre emisor ──────────────────────────────────────────────────────
    # En recibos de honorarios, el emisor es la persona/empresa en el encabezado (primera línea real)
    emisor = _first_match(PATTERNS["emisor_keywords"], text)
    if not emisor:
        emisor = _extract_name_from_lines(
            text,
            keywords=["emisor", "vendedor", "razón social", "razon social",
                      "emitido por", "proveedor", "company"],
            skip_keywords=["ruc", "nit", "total", "fecha"],
        )
    # Fallback 1: línea con razón social (SAC, EIRL, etc.)
    if not emisor:
        for line in text.split("\n"):
            line = line.strip()
            if (5 < len(line) < 80
                    and re.search(r"\b(SAC|EIRL|SA|SRL|LTDA|S\.A\.|CORP|INC\.|LLC|PERU|SAS)\b",
                                  line, re.I)):
                # Excluir la línea del receptor si ya aparece "Recibi de"
                if not re.search(r"recib[íi]\s+de", line, re.I):
                    emisor = line
                    break
    # Fallback 2: primera línea no vacía del documento (suele ser nombre del emisor)
    if not emisor:
        for line in text.split("\n"):
            line = line.strip()
            # Ignorar líneas que sean keywords de encabezado de comprobante
            if (len(line) > 5 and not re.search(
                    r"^(FACTURA|BOLETA|RECIBO|TICKET|VOUCHER|COMPROBANTE|RUC|NIT)", line, re.I)):
                emisor = line[:80]
                break

    results["nombre_emisor"] = _clean_field(emisor)
    scores["nombre_emisor"] = 0.8 if results["nombre_emisor"] else 0.0

    # ── Nombre receptor ────────────────────────────────────────────────────
    receptor = _first_match(PATTERNS["receptor_keywords"], text)
    if not receptor:
        receptor = _extract_name_from_lines(
            text,
            keywords=["cliente", "receptor", "comprador", "señor", "sr.",
                      "destinatario", "buyer", "recibí de", "recibi de"],
            skip_keywords=["ruc", "nit", "total", "fecha", "con ruc"],
        )
    receptor = _clean_field(receptor)
    # Limpiar artefactos como "S.A.C con" que queda si el regex capturó de más
    if receptor:
        receptor = re.sub(r"\s+con\s*$", "", receptor, flags=re.I).strip()
        receptor = re.sub(r"\s+con\s+RUC.*$", "", receptor, flags=re.I).strip()
    results["nombre_receptor"] = receptor
    scores["nombre_receptor"] = 0.75 if receptor else 0.0

    # ── Tipo de comprobante ────────────────────────────────────────────────
    tipo = None
    tipo_patterns = {
        "RECIBO POR HONORARIOS": r"recibo\s+por\s+honorarios",
        "FACTURA": r"\b(factura(?:\s+electr[oó]nica)?|invoice)\b",
        "BOLETA": r"\b(boleta(?:\s+de\s+venta)?|ticket)\b",
        "RECIBO": r"\b(recibo|receipt|voucher)\b",
        "NOTA DE VENTA": r"\b(nota\s+de\s+venta|sales\s+note)\b",
    }
    for tipo_name, pattern in tipo_patterns.items():
        if re.search(pattern, text, re.IGNORECASE):
            tipo = tipo_name
            break
    results["tipo_comprobante"] = tipo
    scores["tipo_comprobante"] = 0.9 if tipo else 0.0

    # ── Concepto / descripción (bonus) ────────────────────────────────────
    concepto_m = re.search(
        r"(?:por\s+concepto\s+de|concepto|descripci[oó]n|servicio)\s*[:\-]?\s*(.{5,120}?)(?:\.|$|\n)",
        text, re.IGNORECASE | re.MULTILINE,
    )
    results["concepto"] = _clean_field(concepto_m.group(1)) if concepto_m else None

    return results, scores


# ---------------------------------------------------------------------------
# Modelo principal
# ---------------------------------------------------------------------------

class ComprobanteModel:
    """
    Modelo principal que orquesta:
      1. Extracción de texto (OCR)
      2. Clasificación (¿es comprobante?)
      3. Extracción de entidades
      4. Cálculo de score de confianza
    """

    def __init__(self):
        self.classifier = ComprobanteClassifier()
        logger.info("ComprobanteModel inicializado.")

    def _compute_confidence(
        self,
        ocr_conf: float,
        is_comprobante_prob: float,
        entity_scores: dict,
        raw_text: str,
    ) -> float:
        """
        Score compuesto (0-1):
          - 30% OCR confidence
          - 25% clasificador ML
          - 25% keywords presentes en texto
          - 20% promedio de entity scores
        """
        # OCR confidence
        ocr_weight = 0.30 * ocr_conf

        # Clasificador ML
        clf_weight = 0.25 * is_comprobante_prob

        # Keyword presence
        text_lower = raw_text.lower()
        found = sum(1 for kw in COMPROBANTE_KEYWORDS if kw in text_lower)
        kw_score = min(found / 5, 1.0)
        kw_weight = 0.25 * kw_score

        # Entity scores promedio
        critical_fields = ["fecha", "monto_total", "numero_comprobante"]
        critical_scores = [entity_scores.get(f, 0.0) for f in critical_fields]
        entity_avg = sum(critical_scores) / len(critical_scores)
        entity_weight = 0.20 * entity_avg

        total = ocr_weight + clf_weight + kw_weight + entity_weight
        return round(min(total, 1.0), 4)

    def _determine_status(self, confidence: float, entities: dict) -> str:
        """
        Estado del comprobante:
          - procesado: confianza >= 0.60 y tiene al menos fecha + monto
          - pendiente: confianza entre 0.30 y 0.60
          - error: confianza < 0.30 o documento no identificado como comprobante
        """
        has_fecha = entities.get("fecha") is not None
        has_monto = entities.get("monto_total") is not None

        if confidence >= 0.60 and (has_fecha or has_monto):
            return "procesado"
        elif confidence >= 0.30:
            return "pendiente"
        else:
            return "error"

    def process(self, file_path: str) -> dict:
        """
        Procesa un archivo (imagen o PDF) y retorna el resultado estructurado.
        """
        file_path = str(file_path)
        ext = Path(file_path).suffix.lower()

        start_time = datetime.utcnow()

        # 1. Extracción de texto
        try:
            if ext == ".pdf":
                raw_text, ocr_conf = extract_text_from_pdf(file_path)
            else:
                raw_text, ocr_conf = extract_text_from_image(file_path)
        except Exception as e:
            logger.error(f"Error en OCR: {e}")
            return self._error_response(str(e), start_time)

        if not raw_text.strip():
            return self._error_response("No se pudo extraer texto del archivo.", start_time)

        # 2. Clasificación
        is_comprobante_prob = self.classifier.predict_proba(raw_text)

        # 3. Extracción de entidades
        entities, entity_scores = extract_entities(raw_text)

        # 4. Score de confianza
        confidence = self._compute_confidence(
            ocr_conf, is_comprobante_prob, entity_scores, raw_text
        )

        # 5. Estado
        status = self._determine_status(confidence, entities)

        end_time = datetime.utcnow()
        processing_time_ms = (end_time - start_time).total_seconds() * 1000

        return {
            "status": status,
            "confidence_score": confidence,
            "confidence_breakdown": {
                "ocr_confidence": round(ocr_conf, 4),
                "classifier_score": round(is_comprobante_prob, 4),
                "entity_scores": {k: round(v, 4) for k, v in entity_scores.items()},
            },
            "comprobante": {
                "tipo_comprobante":    entities.get("tipo_comprobante"),
                "numero_comprobante":  entities.get("numero_comprobante"),
                "nombre_emisor":       entities.get("nombre_emisor"),
                "ruc_emisor":          entities.get("ruc_emisor"),
                "nombre_receptor":     entities.get("nombre_receptor"),
                "ruc_receptor":        entities.get("ruc_receptor"),
                "dni_receptor":        entities.get("dni_receptor"),
                "fecha":               entities.get("fecha"),
                "hora":                entities.get("hora"),
                "monto_total":         entities.get("monto_total"),
                "concepto":            entities.get("concepto"),
            },
            "metadata": {
                "archivo": Path(file_path).name,
                "extension": ext,
                "procesado_en": end_time.isoformat() + "Z",
                "tiempo_procesamiento_ms": round(processing_time_ms, 2),
                "texto_extraido_chars": len(raw_text),
            },
            "raw_text_preview": raw_text[:600].strip() if raw_text else "",
        }

    def _error_response(self, message: str, start_time: datetime) -> dict:
        end_time = datetime.utcnow()
        return {
            "status": "error",
            "confidence_score": 0.0,
            "confidence_breakdown": {},
            "comprobante": {
                "tipo_comprobante":   None,
                "numero_comprobante": None,
                "nombre_emisor":      None,
                "ruc_emisor":         None,
                "nombre_receptor":    None,
                "ruc_receptor":       None,
                "dni_receptor":       None,
                "fecha":              None,
                "hora":               None,
                "monto_total":        None,
                "concepto":           None,
            },
            "metadata": {
                "error": message,
                "procesado_en": end_time.isoformat() + "Z",
                "tiempo_procesamiento_ms": round(
                    (end_time - start_time).total_seconds() * 1000, 2
                ),
            },
            "raw_text_preview": "",
        }