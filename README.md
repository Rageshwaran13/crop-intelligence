# Crop Intelligence — Smallholder Farmer AI Assistant

**ML Empowerment Build Challenge 4.0 Submission**

## Problem
500M+ smallholder farmers lose 30-40% yield to preventable disease/pest/weather. No access to agronomic AI. Extension services reach <10%.

## Solution
WhatsApp/USSD bot: farmer sends crop photo → ML diagnoses disease + gives treatment + weather-adjusted planting calendar → voice reply in local language. Offline-first, zero-cloud option.

## Architecture
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Farmer     │────▶│  WhatsApp   │────▶│  API Gateway│
│  (Photo)    │     │  / USSD     │     │  (FastAPI)  │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                                │
                    ┌─────────────┐             │
                    │  Weather/   │◀────────────┤
                    │  Soil APIs  │             │
                    └─────────────┘             │
                                                ▼
                    ┌─────────────┐     ┌─────────────┐
                    │  TTS/STT    │◀────│  ML Engine  │
                    │  (Local)    │     │  (CNN+RAG)  │
                    └─────────────┘     └─────────────┘
```

## Tech Stack
- **ML**: MobileNetV3 (disease classification), YOLOv8 (pest detection), RAG for treatment retrieval
- **API**: FastAPI + Redis queue + SQLite (offline sync)
- **Delivery**: Twilio WhatsApp API, Africa's Talking USSD, on-device TTS (Piper/Coqui)
- **Languages**: Hindi, Bengali, Tamil, Telugu, Marathi, Kannada, Gujarati, English

## MVP Scope (3 weeks)
- [ ] Disease classifier: 15 top crops × 5 diseases each (PlantVillage dataset)
- [ ] Pest detector: 20 major pests (IP102 dataset)
- [ ] Weather integration: Open-Meteo (free, no key)
- [ ] WhatsApp webhook + media handling
- [ ] USSD flow (Africa's Talking sandbox)
- [ ] Offline SQLite sync + conflict resolution
- [ ] Voice replies in 3 languages (Piper TTS)
- [ ] Demo web UI for judges

## Impact Metrics
- Farmers reached: target 10K in pilot
- Yield increase: target 15-25%
- Pesticide reduction: target 30%
- Cost per farmer/year: <$2

## Repository Structure
```
crop-intelligence/
├── ml/              # Training, inference, model export
├── api/             # FastAPI server, webhooks, queue
├── web/             # Demo dashboard (React + Vite)
├── assets/          # Model weights, label maps, audio samples
├── docs/            # Devpost writeup, architecture diagrams
└── tests/           # Unit + integration tests
```

## Quick Start
```bash
# API server
cd api && pip install -r requirements.txt && uvicorn main:app --reload

# ML inference test
cd ml && python infer.py --image test.jpg --crop wheat --lang hi

# Web demo
cd web && npm install && npm run dev
```

## License
MIT — Built for ML Empowerment Build Challenge 4.0