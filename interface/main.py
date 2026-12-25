import csv
import hashlib
import os
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

API = os.environ.get("WASTE_API_URL", "http://127.0.0.1:8000").rstrip("/")
SAMPLE = Path(__file__).resolve().parents[1] / "data/dataset-resized/glass/glass1.jpg"
LABELS = {
    "cardboard": "Carton", "glass": "Verre", "metal": "Métal",
    "paper": "Papier", "plastic": "Plastique", "trash": "Autres déchets",
}


SORTING_GUIDANCE = {
    "cardboard": "Collecte des papiers et cartons, si le carton est propre et sec.",
    "glass": "Collecte du verre pour les bouteilles et bocaux en verre.",
    "metal": "Collecte des emballages recyclables pour les canettes et boîtes métalliques.",
    "paper": "Collecte des papiers et cartons, si le papier est propre et sec.",
    "plastic": "Consultez les consignes de collecte des emballages plastiques.",
    "trash": "Identifiez le déchet avant de choisir une collecte ou un point de dépôt.",
}


def fetch(path, **kwargs):
    method = requests.post if "files" in kwargs else requests.get
    try:
        response = method(f"{API}{path}", timeout=15, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as error:
        try:
            detail = error.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        st.error(detail if isinstance(detail, str) else "Requête refusée par l’API.")
    except (requests.RequestException, ValueError):
        st.error("L’API est indisponible. Vérifiez que FastAPI est démarrée.")
    return None


def is_uncertain(result):
    best, runner_up = result["top_3"][:2]
    margin = best["probability"] - runner_up["probability"]
    return best["probability"] < 0.50 or margin < 0.10


def csv_history(history):
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["date", "fichier", "categorie", "confiance", "avis"])
    for item in history:
        name = item["name"]
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        result = item["result"]
        writer.writerow([item["date"], name, LABELS[result["predicted_class"]],
                         round(result["confidence"], 4), item["feedback"]])
    return stream.getvalue().encode("utf-8-sig")


st.set_page_config(page_title="Tri des déchets", page_icon=":material/recycling:", layout="wide")
st.session_state.setdefault("section", "Accueil")
st.session_state.setdefault("history", [])
st.session_state.setdefault("use_sample", False)

st.title("Tri des déchets")
section = st.segmented_control(
    "Navigation", ["Accueil", "Prédiction", "Historique", "Modèle"], key="section",
)
history = st.session_state.history

if section == "Accueil":
    st.header("Identifier un matériau")
    st.write("Photographiez un seul déchet pour connaître son matériau probable et obtenir une indication de tri.")
    st.button("Analyser une photo", type="primary",
              on_click=lambda: st.session_state.update(section="Prédiction", use_sample=False))
    if SAMPLE.is_file():
        st.image(str(SAMPLE), width=280, caption="Exemple de TrashNet", alt="Déchet en verre sur fond blanc.")
        st.button("Essayer l’exemple", key="demo",
                  on_click=lambda: st.session_state.update(section="Prédiction", use_sample=True))

elif section == "Prédiction":
    st.header("Analyser une photo")
    image_column, result_column = st.columns([2, 3], gap="large")
    with image_column:
        source = st.segmented_control(
            "Source de l’image", ["Importer", "Prendre une photo"], default="Importer",
            key="image_source", on_change=lambda: st.session_state.pop("last_auto_upload", None),
        )
        if source == "Prendre une photo":
            uploaded = st.camera_input(
                "Webcam", key="waste_camera",
                help="Autorisez la caméra dans le navigateur, puis prenez une photo du déchet.",
                on_change=lambda: st.session_state.pop("last_auto_upload", None),
            )
            if uploaded is None:
                st.stop()
        else:
            uploaded = st.file_uploader(
                "Photo ou capture d’écran", type=["jpg", "jpeg", "png", "webp"],
                help="Sur téléphone, choisissez une photo dans votre galerie.",
                max_upload_size=8, key="waste_image",
                on_change=lambda: st.session_state.pop("last_auto_upload", None),
            )
        if uploaded is not None:
            content, name = uploaded.getvalue(), uploaded.name
        elif st.session_state.use_sample and SAMPLE.is_file():
            content, name = SAMPLE.read_bytes(), SAMPLE.name
        else:
            st.info("Ajoutez une photo pour commencer.")
            st.stop()
        try:
            with Image.open(BytesIO(content)) as preview:
                if preview.width * preview.height > 16_000_000:
                    st.error("L’image dépasse 16 mégapixels.")
                    st.stop()
                if source != "Prendre une photo":
                    preview.thumbnail((460, 460))
                    st.image(preview.convert("RGB"), alt="Photo du déchet à analyser.")
        except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
            st.error("Ce fichier ne peut pas être ouvert comme image.")
            st.stop()

        content_id = hashlib.sha256(content).hexdigest()
        manual_prediction = st.button("Lancer l’analyse", type="primary", key="predict")
        auto_prediction = uploaded is not None and st.session_state.get("last_auto_upload") != content_id
        if auto_prediction:
            st.session_state["last_auto_upload"] = content_id
        if manual_prediction or auto_prediction:
            with st.spinner("Analyse de la photo…"):
                result = fetch("/predict", files={"file": (name, content)})
            if result is not None:
                history.append({"date": datetime.now().astimezone().isoformat(timespec="seconds"),
                                "name": name, "id": content_id, "result": result, "feedback": ""})

    with result_column:
        if history and history[-1]["id"] == content_id:
            latest = history[-1]
            result = latest["result"]
            label = LABELS[result["predicted_class"]]
            st.header("Résultats")
            category, confidence, latency = st.columns(3)
            uncertain = is_uncertain(result)
            category.metric("Catégorie", "Incertaine" if uncertain else label)
            confidence.metric("Confiance", f'{result["confidence"]:.1%}')
            latency.metric("Temps API", f'{result["processing_ms"]:.1f} ms')
            if uncertain:
                runner_up = LABELS[result["top_3"][1]["class"]]
                st.warning(f"Résultat incertain. Les principales hypothèses sont {label.lower()} et {runner_up.lower()}.")
            else:
                st.write(f"Le modèle suggère la catégorie **{label.lower()}**.")
                guidance = SORTING_GUIDANCE[result["predicted_class"]]
                st.write(f"**Tri suggéré** · {guidance}")
                st.caption("Les consignes de collecte varient selon la commune.")
            if result["predicted_class"] in {"paper", "cardboard"}:
                st.caption("Les briques alimentaires ne constituent pas une catégorie du modèle.")
            st.write("**Les trois catégories les plus probables**")
            for item in result["top_3"]:
                st.write(f'{LABELS[item["class"]]} · {item["probability"]:.1%}')
            chart_data = pd.DataFrame({
                "Catégorie": [LABELS[item["class"]] for item in result["probabilities"]],
                "Probabilité": [round(100 * item["probability"], 1) for item in result["probabilities"]],
            })
            st.echarts_chart({
                "dataset": {"source": chart_data},
                "grid": {"left": 108, "right": 25, "bottom": 30},
                "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value} %"}},
                "yAxis": {"type": "category", "inverse": True}, "tooltip": {},
                "series": [{"type": "bar", "encode": {"x": "Probabilité", "y": "Catégorie"}}],
            }, height=250, alt=f"{label} est la catégorie la plus probable, à {result['confidence']:.1%}.")
            feedback = st.segmented_control("La catégorie proposée est-elle correcte ?",
                                           ["Correcte", "Incorrecte"], default=latest["feedback"] or None,
                                           key=f"feedback_{len(history)}")
            if feedback:
                latest["feedback"] = feedback

elif section == "Historique":
    st.header("Historique de la session")
    if not history:
        st.info("Aucune analyse dans cette session.")
    else:
        for item in reversed(history):
            result = item["result"]
            with st.container(border=True):
                st.text(item["name"])
                label = LABELS[result["predicted_class"]]
                if is_uncertain(result):
                    label = f"Incertaine · première hypothèse : {label}"
                st.write(f'{label} · confiance {result["confidence"]:.1%}')
                st.caption(item["date"] + (f' · {item["feedback"]}' if item["feedback"] else ""))
        st.download_button("Exporter le CSV", csv_history(history), "predictions.csv", "text/csv", key="csv")

elif section == "Modèle":
    st.header("Informations sur le modèle")
    info = fetch("/model-info")
    if info:
        st.write(f'{info["framework"]} · {info["architecture"]} · entrée {info["image_size"]} × {info["image_size"]}')
        st.write(", ".join(LABELS[label] for label in info["classes"]))
        if info["metrics"]:
            accuracy, f1 = st.columns(2)
            accuracy.metric("Exactitude sur le test", f'{info["metrics"]["test_accuracy"]:.1%}')
            f1.metric("Macro F1 sur le test", f'{info["metrics"]["test_macro_f1"]:.1%}')
        for limit in info["limits"]:
            st.write(f"• {limit}")
        st.caption(info["disclosure"])
