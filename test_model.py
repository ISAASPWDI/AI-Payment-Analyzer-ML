"""
test_model.py - Prueba del modelo con imágenes sintéticas de comprobantes.
Genera imágenes de comprobante de prueba y verifica la extracción de entidades.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import tempfile
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path


def create_synthetic_receipt(output_path: str, variant: str = "factura") -> str:
    """Genera una imagen sintética de comprobante de pago para pruebas."""
    
    receipts = {
        "factura": {
            "lines": [
                ("MEGA DISTRIBUCIONES EIRL", 18, True),
                ("RUC: 20123456789", 13, False),
                ("Av. Comercial 456, Lima - Peru", 12, False),
                ("", 12, False),
                ("FACTURA ELECTRONICA", 16, True),
                ("F001-00001234", 14, True),
                ("", 12, False),
                ("FECHA: 15/03/2024", 12, False),
                ("HORA: 10:35:22", 12, False),
                ("", 12, False),
                ("CLIENTE: JUAN CARLOS MENDOZA", 12, False),
                ("DNI: 45678901", 12, False),
                ("", 12, False),
                ("DESCRIPCION          CANT    PRECIO", 11, False),
                ("-" * 45, 11, False),
                ("Servicio Consultoria  1      800.00", 11, False),
                ("Materiales           2      150.00", 11, False),
                ("-" * 45, 11, False),
                ("SUBTOTAL:                   950.00", 12, False),
                ("IGV (18%):                  171.00", 12, False),
                ("TOTAL:                    S/ 1121.00", 14, True),
                ("", 12, False),
                ("Gracias por su preferencia", 11, False),
            ]
        },
        "boleta": {
            "lines": [
                ("TIENDA NATURISTA SAC", 18, True),
                ("RUC: 20987654321", 13, False),
                ("Jr. Salud 789, Miraflores", 12, False),
                ("", 12, False),
                ("BOLETA DE VENTA", 16, True),
                ("B003-00045678", 14, True),
                ("", 12, False),
                ("Fecha: 01/06/2024", 12, False),
                ("Hora: 16:20:00", 12, False),
                ("", 12, False),
                ("Sr./Sra.: MARIA ELENA TORRES", 12, False),
                ("", 12, False),
                ("Aceite de oliva          x2  45.00", 11, False),
                ("Vitamina C               x3  30.00", 11, False),
                ("Semillas de chia        x1   15.90", 11, False),
                ("-" * 40, 11, False),
                ("TOTAL A PAGAR: S/ 90.90", 13, True),
                ("", 12, False),
                ("Pago con efectivo: S/ 100.00", 11, False),
                ("Vuelto: S/ 9.10", 11, False),
            ]
        },
        "recibo": {
            "lines": [
                ("RECIBO DE PAGO", 20, True),
                ("N° 00789", 14, True),
                ("", 12, False),
                ("Empresa: SERVICIOS DIGITALES PERU SAC", 12, False),
                ("RUC: 20456123789", 12, False),
                ("", 12, False),
                ("Recibido de: CARLOS ESPINOZA FLORES", 12, False),
                ("DNI: 12345678", 12, False),
                ("", 12, False),
                ("Concepto: Servicio de internet mensual", 11, False),
                ("Periodo: Junio 2024", 11, False),
                ("", 12, False),
                ("Fecha de pago: 05/06/2024", 12, False),
                ("Hora: 09:15 AM", 12, False),
                ("", 12, False),
                ("=" * 40, 12, False),
                ("IMPORTE: USD 45.00", 15, True),
                ("=" * 40, 12, False),
                ("Metodo de pago: Transferencia bancaria", 11, False),
            ]
        },
    }
    
    receipt_data = receipts.get(variant, receipts["factura"])
    lines = receipt_data["lines"]
    
    # Canvas
    width = 500
    padding = 30
    line_heights = []
    for text, size, bold in lines:
        line_heights.append(size + 8)
    total_height = sum(line_heights) + padding * 2 + 20
    
    img = Image.new("RGB", (width, total_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Intentar usar fuente del sistema
    try:
        font_normal = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        font_dict = {}
        for _, size, _ in lines:
            if size not in font_dict:
                try:
                    font_dict[size] = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
                    font_dict[(size, True)] = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
                except:
                    font_dict[size] = ImageFont.load_default()
                    font_dict[(size, True)] = ImageFont.load_default()
    except:
        font_dict = {}
    
    def get_font(size, bold):
        key = (size, True) if bold else size
        return font_dict.get(key, ImageFont.load_default())
    
    # Dibujar header de empresa (fondo azul)
    header_lines = [(t, s, b) for t, s, b in lines[:3] if t]
    draw.rectangle([0, 0, width, 70], fill=(21, 76, 141))
    
    y = padding
    for i, (text, size, bold) in enumerate(lines):
        font = get_font(size, bold)
        
        # Color de texto
        if i < 3:  # header
            color = (255, 255, 255)
        elif bold:
            color = (30, 30, 30)
        else:
            color = (60, 60, 60)
        
        if text:
            # Centrar algunas líneas
            if bold or "TOTAL" in text or "FACTURA" in text or "BOLETA" in text or "RECIBO" in text:
                try:
                    bbox = draw.textbbox((0, 0), text, font=font)
                    text_width = bbox[2] - bbox[0]
                    x = (width - text_width) // 2
                except:
                    x = padding
            else:
                x = padding
            
            draw.text((x, y), text, fill=color, font=font)
        
        y += line_heights[i]
    
    # Agregar ruido ligero (realismo)
    img_array = np.array(img)
    noise = np.random.normal(0, 3, img_array.shape).astype(np.int16)
    img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)
    
    img.save(output_path, quality=95)
    return output_path


def run_tests():
    """Ejecuta pruebas sobre imágenes sintéticas."""
    import sys
    sys.path.insert(0, "/home/claude/comprobante_api")
    
    from models.extractor import ComprobanteModel
    
    model = ComprobanteModel()
    results_summary = []
    
    variants = ["factura", "boleta", "recibo"]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        for variant in variants:
            print(f"\n{'='*60}")
            print(f"PRUEBA: {variant.upper()}")
            print('='*60)
            
            img_path = os.path.join(tmpdir, f"test_{variant}.png")
            create_synthetic_receipt(img_path, variant)
            
            result = model.process(img_path)
            
            print(f"Status:           {result['status']}")
            print(f"Confidence Score: {result['confidence_score']:.4f} ({result['confidence_score']*100:.1f}%)")
            print(f"\nConfidence Breakdown:")
            bd = result.get("confidence_breakdown", {})
            print(f"  OCR confidence:    {bd.get('ocr_confidence', 0):.4f}")
            print(f"  Classifier score:  {bd.get('classifier_score', 0):.4f}")
            
            print(f"\nComprobante extraído:")
            c = result["comprobante"]
            for field, value in c.items():
                status_icon = "✅" if value else "❌"
                print(f"  {status_icon} {field:25s}: {value or '(no detectado)'}")
            
            meta = result.get("metadata", {})
            print(f"\nMetadata:")
            print(f"  Chars extraídos: {meta.get('texto_extraido_chars', 0)}")
            print(f"  Tiempo:          {meta.get('tiempo_procesamiento_ms', 0):.1f} ms")
            
            results_summary.append({
                "variant": variant,
                "status": result["status"],
                "confidence": result["confidence_score"],
                "fields_detected": sum(1 for v in c.values() if v is not None),
                "total_fields": len(c),
            })
    
    print(f"\n{'='*60}")
    print("RESUMEN DE PRUEBAS")
    print('='*60)
    for r in results_summary:
        status_ok = "✅" if r["status"] in ("procesado", "pendiente") else "❌"
        print(f"{status_ok} {r['variant']:10s} | Status: {r['status']:10s} | "
              f"Confianza: {r['confidence']*100:5.1f}% | "
              f"Campos: {r['fields_detected']}/{r['total_fields']}")
    
    return results_summary


if __name__ == "__main__":
    print("Generando comprobantes de prueba y ejecutando el modelo...")
    results = run_tests()
    print("\n✅ Pruebas completadas.")
