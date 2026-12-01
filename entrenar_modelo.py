"""Reentrena el motor Creatives KPIs y guarda el artefacto en modelo/artefacto_modelo.json.

Uso (local o en Colab):
    python entrenar_modelo.py --library Base_de_dato_10-11-2026_1.xlsx --tags plop123_1.xlsx

Luego sube el archivo modelo/artefacto_modelo.json al repositorio. La app también permite
reentrenar desde la barra lateral y descargar el artefacto sin usar la línea de comandos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.entrenamiento import entrenar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", required=True, help="Planilla Kantar con hoja Library (mean scores)")
    parser.add_argument("--tags", required=True, help="Planilla con hojas REGISTRO TAGEO KANTAR y REGISTRO SUTIDO AI")
    parser.add_argument("--salida", default="modelo/artefacto_modelo.json")
    args = parser.parse_args()

    artefacto = entrenar(args.library, args.tags, progreso=lambda f, m: print(f"[{f:4.0%}] {m}"))
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(artefacto, ensure_ascii=False), encoding="utf-8")
    for pilar, d in artefacto["pilares"].items():
        r2 = d["r2_oos"]
        print(f"{pilar:<11} modelo={d['modelo_elegido']:<10} R² OOS={r2[d['modelo_elegido']]['r2']:.3f} "
              f"(solo controles {r2['controles']['r2']:.3f})  tags con coeficiente={len(d['coef_tags'])}")
    print(f"Artefacto guardado en {salida} ({salida.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
