"""
Punto de entrada principal del servidor.
Ejecutar: python main.py
"""

import sys
import os

# Añadir directorio raíz al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.app import app
import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("  COMPROBANTE ANALYZER API")
    logger.info("  Servidor: http://0.0.0.0:8000")
    logger.info("  Demo UI:  http://localhost:8000/")
    logger.info("  API Docs: http://localhost:8000/api/v1/docs")
    logger.info("  Health:   http://localhost:8000/api/v1/health")
    logger.info("=" * 60)
    app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
