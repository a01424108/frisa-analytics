import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from openai import AzureOpenAI
import base64
import os 

# ==========================
# CONFIGURACIÓN AZURE OPENAI
# ==========================

endpoint = "https://proyecto-bigapps.openai.azure.com/"
deployment = "gpt-4o"  # nombre del deployment en Azure
subscription_key = os.getenv("AZURE_OPENAI_KEY")  # <-- PON AQUÍ TU LLAVE
api_version = "2024-12-01-preview"

client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=subscription_key,
)

# ==========================
# CARGA MODELO PANDA (XGBoost)
# ==========================

FEATURES_TOP10 = [
    "RGSMaximo",
    "Estandar_rolas",
    "TiempoEnOperacion_rolas",
    "RGSModa",
    "MaxFuerzaAxial",
    "MedidaMaquinaAltura",
    "FuerzaRadialPromedio",
    "TiempoEquipoActivo",
    "MaxFuerzaRadial",
    "ConsecutivoEstandar_maquinados",
]

try:
    panda_pipeline = joblib.load("modelo_panda_xgb.joblib")
    print("Modelo estructurado de Panda cargado correctamente.")
except Exception as e:
    panda_pipeline = None
    print("NO se pudo cargar modelo_panda_xgb.joblib:", e)


# ==========================
# FLASK APP
# ==========================
app = Flask(__name__)
CORS(app)


# ==========================
# HELPER: imagen → data URL
# ==========================
def file_to_data_url(file_storage):
    """
    Convierte el archivo de imagen recibido (FileStorage) a un data URL base64,
    para poder mandarlo a GPT-4o como 'image_url'.
    """
    raw_bytes = file_storage.read()
    base64_str = base64.b64encode(raw_bytes).decode("utf-8")
    mime_type = file_storage.mimetype or "image/jpeg"
    return f"data:{mime_type};base64,{base64_str}"


# ==========================
# RUTAS DE PÁGINAS
# ==========================

@app.route("/")
def home():
    # Landing (Home)
    return render_template("landing.html")


@app.route("/app")
def analyzer_page():
    # Página principal del analizador
    return render_template("analyzer.html")


# ==========================
# ENDPOINT IMAGEN + GPT (/analyze)
# ==========================
# Espera: FormData con campos:
#   - image: archivo
#   - prompt: texto opcional
#
# Devuelve JSON:
#   { "analysis": "texto en español" }

@app.route("/analyze", methods=["POST"])
def analyze_ring():
    if "image" not in request.files:
        return jsonify({"error": "No se recibió ninguna imagen (campo 'image')."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "El archivo no tiene nombre."}), 400

    try:
        data_url = file_to_data_url(image_file)
        extra_prompt = request.form.get("prompt", "").strip()

        user_text = (
            "Eres un experto en control de calidad de anillos de acero para uso industrial. "
            "Analiza cuidadosamente el anillo de la imagen y proporciona un reporte en español, "
            "con los siguientes puntos:\n"
            "1. Descripción general del anillo (forma, color, acabado).\n"
            "2. Posibles defectos visibles (porosidad, grietas, rayones, deformaciones, corrosión, etc.).\n"
            "3. Evaluación visual de la calidad del anillo (alta, media, baja) con justificación.\n"
            "4. Recomendaciones: ¿el anillo parece apto para uso, requiere retrabajo o debería descartarse?\n"
        )

        if extra_prompt:
            user_text += "\nInformación adicional proporcionada por el usuario:\n" + extra_prompt

        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un ingeniero metalúrgico especializado en análisis visual de anillos de acero. "
                        "Responde SIEMPRE en español, de forma clara y estructurada."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            max_tokens=800,
        )

        analysis = response.choices[0].message.content
        return jsonify({"analysis": analysis})

    except Exception as e:
        print("Error al llamar a Azure OpenAI en /analyze:", e)
        return jsonify({"error": "Ocurrió un error al analizar la imagen."}), 500


# ==========================
# ENDPOINT CSV /analyze_data
# ==========================
# Espera FormData con:
#   - file: archivo CSV
# Devuelve:
#   {
#     "summary": {...},
#     "results": [
#         {"row_index": int, "prob_panda": float, "label": "Pandeamiento probable"|"Sin pandeamiento"}
#     ]
#   }

@app.route("/analyze_data", methods=["POST"])
def analyze_data():
    if panda_pipeline is None:
        return jsonify({"error": "El modelo estructurado de Panda no está disponible en el servidor."}), 500

    if "file" not in request.files:
        return jsonify({"error": "No se recibió ningún archivo CSV (campo 'file')."}), 400

    csv_file = request.files["file"]
    if csv_file.filename == "":
        return jsonify({"error": "El archivo CSV no tiene nombre."}), 400

    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print("Error leyendo CSV:", e)
        return jsonify({"error": "No se pudo leer el CSV. Verifica el formato."}), 400

    total_rows = len(df)

    # Verificar columnas requeridas
    missing = [c for c in FEATURES_TOP10 if c not in df.columns]
    if missing:
        return jsonify({
            "error": "Faltan columnas requeridas para el modelo.",
            "missing_columns": missing,
            "total_filas_archivo": total_rows,
        }), 400

    # Filtrar filas con datos completos
    df_features = df[FEATURES_TOP10].copy()
    df_features_clean = df_features.dropna()
    idx = df_features_clean.index.tolist()

    if len(df_features_clean) == 0:
        return jsonify({
            "error": "No hay filas con datos completos para las columnas requeridas.",
            "total_filas_archivo": total_rows,
        }), 400

    try:
        proba = panda_pipeline.predict_proba(df_features_clean)[:, 1]
    except Exception as e:
        print("Error al predecir con el modelo Panda:", e)
        return jsonify({"error": "Error al usar el modelo de pandeamiento."}), 500

    results = []
    piezas_con_pandeamiento = 0

    for i_row, p in zip(idx, proba):
        label = "Pandeamiento probable" if p >= 0.5 else "Sin pandeamiento"
        if p >= 0.5:
            piezas_con_pandeamiento += 1

        results.append({
            "row_index": int(i_row),
            "prob_panda": float(p),
            "label": label,
        })

    summary = {
        "total_filas_archivo": int(total_rows),
        "filas_evaluadas": int(len(df_features_clean)),
        "piezas_con_pandeamiento_probable": int(piezas_con_pandeamiento),
    }

    return jsonify({"summary": summary, "results": results})


# ==========================
# ENDPOINT CHAT TÉCNICO /chat
# ==========================

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Falta el campo 'message'."}), 400

    try:
        system_msg = (
            "Eres un ingeniero de procesos de FRISA especializado en forja, tratamiento térmico "
            "y calidad de anillos de acero. Responde SIEMPRE en español, con explicaciones claras, "
            "técnicas y enfocadas en ayudar al usuario a interpretar resultados del analizador."
        )

        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": message},
            ],
            max_tokens=350,
        )

        reply = response.choices[0].message.content.strip()
        return jsonify({"reply": reply})

    except Exception as e:
        print("Error en /chat:", e)
        return jsonify({"error": "Ocurrió un error en el chat técnico."}), 500


# ==========================
# MAIN
# ==========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # Render asigna el puerto en la variable PORT
    app.run(host="0.0.0.0", port=port, debug=False)

