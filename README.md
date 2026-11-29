# ElectroMag Lab

Simulador interactivo de fundamentos de electromagnetismo basado en el proyecto académico.

## Requisitos
- Python 3.10 o superior
- Conexión a internet solo para instalar las dependencias (la aplicación funciona localmente)

## Instalación en Windows
1. Descomprime la carpeta.
2. Abre CMD o PowerShell en la carpeta `electromag_lab`.
3. Crea un entorno virtual (recomendado):
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```
4. Instala dependencias:
   ```bash
   pip install -r requirements.txt
   ```
5. Inicia el simulador:
   ```bash
   streamlit run app.py
   ```
6. Se abrirá en el navegador. Si no ocurre automáticamente, entra a `http://localhost:8501`.

## Módulos incluidos
- Campo magnético: conductor rectilíneo, espira circular y solenoide largo.
- Fuerza de Lorentz: trayectoria 3D mediante integración numérica de la ecuación de movimiento.
- Ley de Biot–Savart: integración numérica de segmentos de corriente para una o dos espiras.
- Laboratorio comparativo: relaciones entre variables físicas.

## Alcance y supuestos
- Unidades del Sistema Internacional.
- Modelo principal magnetostático, en vacío.
- El conductor rectilíneo se aproxima como infinito.
- La expresión del solenoide es la aproximación de solenoide largo.
- La trayectoria de Lorentz considera campo magnético uniforme, sin campo eléctrico ni efectos relativistas.
- Biot–Savart discretiza el conductor en segmentos rectos; el error depende de la resolución.

## Nota para el informe
El simulador complementa el desarrollo teórico y permite variar parámetros. Los resultados numéricos deben presentarse junto con sus supuestos y unidades.
