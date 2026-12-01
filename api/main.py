"""
FastAPI Server — WhatsApp Webhook + USSD + Inference Queue
"""
import base64
import io
import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import redis
from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from twilio.twiml.messaging_response import MessagingResponse

from ml.infer import DiseaseClassifier, PestDetector, TreatmentRAG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ASSETS_DIR = BASE_DIR / "ml" / "assets"


class Settings(BaseSettings):
    redis_url: str = "redis://localhost:6379/0"
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_whatsapp_number: str = "whatsapp:+14155238886"
    africas_talking_username: str = "sandbox"
    africas_talking_api_key: str = ""
    disease_model_path: str = str(ML_ASSETS_DIR / "models" / "disease_mobilenetv3.onnx")
    disease_labels_path: str = str(ML_ASSETS_DIR / "label_maps" / "disease_classes.yaml")
    pest_model_path: str = str(ML_ASSETS_DIR / "models" / "pest_yolov8n.onnx")
    treatment_kb_path: str = str(ML_ASSETS_DIR / "knowledge" / "treatments.yaml")
    open_meteo_base: str = "https://api.open-meteo.com/v1/forecast"
    piper_model_dir: str = str(ML_ASSETS_DIR / "tts")
    max_image_mb: int = 5
    queue_ttl: int = 300

    class Config:
        env_file = str(BASE_DIR / "api" / ".env")
        extra = "ignore"

settings = Settings()

redis_client: Optional[redis.Redis] = None
disease_clf: Optional[DiseaseClassifier] = None
pest_det: Optional[PestDetector] = None
rag: Optional[TreatmentRAG] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global redis_client, disease_clf, pest_det, rag
    redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    try:
        disease_clf = DiseaseClassifier(settings.disease_model_path, settings.disease_labels_path)
        pest_det = PestDetector(settings.pest_model_path)
        rag = TreatmentRAG(settings.treatment_kb_path)
        logger.info("ML models loaded")
    except Exception as e:
        logger.warning(f"ML models not loaded (expected in dev): {e}")
    yield
    if redis_client:
        redis_client.close()

app = FastAPI(title="Crop Intelligence API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class InferenceRequest(BaseModel):
    image_base64: str
    crop: Optional[str] = None
    lang: str = "en"
    farmer_id: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None

class InferenceResponse(BaseModel):
    request_id: str
    disease: dict
    pests: list
    treatment: str
    weather_advice: Optional[str] = None
    audio_url: Optional[str] = None

class USSDRequest(BaseModel):
    sessionId: str
    serviceCode: str
    phoneNumber: str
    text: str

def get_weather_advice(lat: float, lon: float, lang: str = "en") -> str:
    """Fetch weather from Open-Meteo and generate farming advice"""
    try:
        params = {
            "latitude": lat, "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean,windspeed_10m_max",
            "timezone": "auto", "forecast_days": 3
        }
        resp = httpx.get(settings.open_meteo_base, params=params, timeout=10)
        data = resp.json()
        daily = data.get("daily", {})
        if not daily:
            return ""
        advice_parts = []
        for i in range(min(3, len(daily.get("time", [])))):
            date = daily["time"][i]
            rain = daily["precipitation_sum"][i]
            humidity = daily["relative_humidity_2m_mean"][i]
            wind = daily["windspeed_10m_max"][i]
            if rain > 10:
                advice_parts.append(f"{date}: Heavy rain ({rain}mm) — delay spraying, ensure drainage")
            elif rain > 2:
                advice_parts.append(f"{date}: Light rain ({rain}mm) — good for soil moisture")
            else:
                advice_parts.append(f"{date}: Dry — irrigate if soil dry")
            if humidity > 80:
                advice_parts.append("High humidity — watch for fungal disease")
            if wind > 20:
                advice_parts.append("Strong winds — stake tall crops")
        return " | ".join(advice_parts)
    except Exception as e:
        logger.warning(f"Weather fetch failed: {e}")
        return ""

async def generate_tts(text: str, lang: str, request_id: str) -> Optional[str]:
    """Generate TTS audio with Piper, return local path"""
    try:
        from piper import PiperVoice
        model_path = os.path.join(settings.piper_model_dir, f"{lang}.onnx")
        if not os.path.exists(model_path):
            return None
        voice = PiperVoice.load(model_path)
        output_path = os.path.join(tempfile.gettempdir(), f"{request_id}.wav")
        with open(output_path, "wb") as f:
            voice.synthesize(text, f)
        return output_path
    except Exception as e:
        logger.warning(f"TTS failed: {e}")
        return None

async def process_inference(req: InferenceRequest, request_id: str) -> InferenceResponse:
    """Run ML inference + weather + TTS"""
    img_bytes = io.BytesIO(base64.b64decode(req.image_base64))
    image = Image.open(img_bytes).convert("RGB")
    img_array = np.array(image)

    disease_result = disease_clf.predict(img_array) if disease_clf else {"class_name": "model_unavailable", "confidence": 0}
    pest_results = pest_det.predict(img_array) if pest_det else []
    crop = req.crop or (disease_result["class_name"].split("_")[0] if "_" in disease_result["class_name"] else "unknown")
    treatment = rag.get_treatment(crop, disease_result["class_name"], req.lang) if rag else "Model unavailable"

    weather_advice = get_weather_advice(req.lat, req.lon, req.lang) if req.lat and req.lon else None
    audio_path = await generate_tts(f"{disease_result['class_name']}. {treatment}. {weather_advice or ''}", req.lang, request_id) if disease_clf else None

    return InferenceResponse(
        request_id=request_id,
        disease=disease_result,
        pests=pest_results,
        treatment=treatment,
        weather_advice=weather_advice,
        audio_url=f"/audio/{request_id}.wav" if audio_path else None
    )

@app.post("/infer", response_model=InferenceResponse)
async def infer_endpoint(req: InferenceRequest, background: BackgroundTasks):
    request_id = str(uuid.uuid4())[:8]
    result = await process_inference(req, request_id)
    if redis_client:
        redis_client.setex(f"result:{request_id}", settings.queue_ttl, result.model_dump_json())
    return result

@app.post("/whatsapp")
async def whatsapp_webhook(
    request: Request,
    Body: str = Form(""),
    MediaUrl0: str = Form(""),
    MediaContentType0: str = Form(""),
    From: str = Form(""),
    background: BackgroundTasks = None
):
    """Twilio WhatsApp webhook — handles text + image"""
    resp = MessagingResponse()
    farmer_id = From.replace("whatsapp:", "")

    if MediaUrl0 and MediaContentType0.startswith("image/"):
        try:
            async with httpx.AsyncClient() as client:
                img_resp = await client.get(MediaUrl0, timeout=15)
                img_resp.raise_for_status()
                img_b64 = base64.b64encode(img_resp.content).decode()
        except Exception as e:
            resp.message(f"Failed to download image: {e}")
            return Response(content=str(resp), media_type="application/xml")

        request_id = str(uuid.uuid4())[:8]
        lang = (redis_client.get(f"farmer:{farmer_id}:lang") if redis_client else None) or "en"
        crop = redis_client.get(f"farmer:{farmer_id}:crop") if redis_client else None
        result = await process_inference(InferenceRequest(
            image_base64=img_b64,
            crop=crop,
            farmer_id=farmer_id,
            lang=lang,
        ), request_id)

        msg = "🌱 *Crop Analysis*\n"
        msg += f"Disease: {result.disease['class_name']} ({result.disease['confidence']:.0%})\n"
        if result.pests:
            msg += f"Pests: {', '.join([p['class_name'] for p in result.pests])}\n"
        msg += f"Treatment: {result.treatment}\n"
        if result.weather_advice:
            msg += f"Weather: {result.weather_advice}\n"
        msg += f"Reply *HELP* for more info. ID: {request_id}"

        resp.message(msg)
        if result.audio_url:
            resp.message(result.audio_url).media(result.audio_url)
    else:
        # Text-only: help menu or crop selection
        if Body.strip().upper() in ["HELP", "START", "MENU"]:
            resp.message(
                "🌾 *Crop Intelligence Bot*\n"
                "Send a photo of your crop for instant disease/pest diagnosis + treatment.\n\n"
                "Commands:\n"
                "• Send photo — get diagnosis\n"
                "• CROP [name] — set your crop (e.g., CROP wheat)\n"
                "• WEATHER — 3-day forecast for your location\n"
                "• LANG [hi/bn/ta/te/mr/kn/gu/en] — change language\n"
                "• HELP — show this menu"
            )
        elif Body.strip().upper().startswith("CROP "):
            crop = Body.strip()[5:].lower()
            if redis_client:
                redis_client.set(f"farmer:{farmer_id}:crop", crop)
            resp.message(f"Crop set to: {crop.title()}")
        elif Body.strip().upper() == "WEATHER":
            # TODO: get farmer location from profile
            resp.message("Share your location first (WhatsApp > Attach > Location)")
        elif Body.strip().upper().startswith("LANG "):
            lang = Body.strip()[5:].lower()
            if redis_client:
                redis_client.set(f"farmer:{farmer_id}:lang", lang)
            resp.message(f"Language set to: {lang}")
        else:
            resp.message("Send a crop photo for diagnosis. Type HELP for commands.")

    return Response(content=str(resp), media_type="application/xml")

@app.post("/ussd")
async def ussd_endpoint(request: Request):
    """Africa's Talking USSD callback"""
    form = await request.form()
    phone = form.get("phoneNumber")
    text = form.get("text", "").strip()

    # USSD menu state machine
    menu = text.split("*") if text else [""]
    level = len(menu)

    response_text = "CON "
    if level == 1 and menu[0] == "":
        response_text += "Welcome to Crop Intelligence\n1. Diagnose crop\n2. Weather forecast\n3. Change language\n4. Help"
    elif level == 1 and menu[0] == "1":
        response_text += "Send crop photo via WhatsApp for diagnosis.\nOr select crop:\n1. Wheat\n2. Rice\n3. Maize\n4. Cotton\n5. Tomato\n0. Back"
    elif level == 2 and menu[0] == "1" and menu[1] in ["1","2","3","4","5"]:
        crops = ["wheat","rice","maize","cotton","tomato"]
        crop = crops[int(menu[1])-1]
        if redis_client:
            redis_client.set(f"farmer:{phone}:crop", crop)
        response_text = f"END Crop set to {crop}. Send photo via WhatsApp for diagnosis."
    elif level == 1 and menu[0] == "2":
        response_text += "Enter your district for 3-day forecast:\n0. Back"
    elif level == 2 and menu[0] == "2":
        if redis_client:
            redis_client.set(f"farmer:{phone}:district", menu[1])
        response_text = "END District saved. Weather via WhatsApp."
    elif level == 1 and menu[0] == "3":
        response_text += "Select language:\n1. English\n2. Hindi\n3. Bengali\n4. Tamil\n5. Telugu\n0. Back"
    elif level == 2 and menu[0] == "3" and menu[1] in ["1","2","3","4","5"]:
        langs = ["en","hi","bn","ta","te"]
        lang = langs[int(menu[1])-1]
        if redis_client:
            redis_client.set(f"farmer:{phone}:lang", lang)
        response_text = f"END Language set to {lang}."
    else:
        response_text = "END Invalid option. Dial *USSD_CODE# again."

    return Response(content=response_text, media_type="text/plain")

@app.get("/audio/{filename}")
async def serve_audio(filename: str):
    path = os.path.join(tempfile.gettempdir(), Path(filename).name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return Response(content=f.read(), media_type="audio/wav")
    raise HTTPException(404, "Audio not found")

@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": disease_clf is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
