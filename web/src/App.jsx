import React, { useState, useRef, useEffect } from 'react'
import { Camera, Image, Loader2, AlertCircle, CheckCircle, MapPin, CloudRain, Sun, Wind, HelpCircle, Mic, Volume2, X } from 'lucide-react'

const CROPS = ['wheat', 'rice', 'maize', 'cotton', 'tomato', 'potato', 'onion', 'chili', 'soybean', 'groundnut', 'sugarcane', 'banana', 'mango', 'citrus', 'grape']
const LANGUAGES = [{code: 'en', name: 'English'}, {code: 'hi', name: 'हिन्दी'}, {code: 'bn', name: 'বাংলা'}, {code: 'ta', name: 'தமிழ்'}, {code: 'te', name: 'తెలుగు'}, {code: 'mr', name: 'मराठी'}, {code: 'kn', name: 'ಕನ್ನಡ'}, {code: 'gu', name: 'ગુજરાતી'}]

function App() {
  const [step, setStep] = useState('upload') // upload, analyzing, results
  const [image, setImage] = useState(null)
  const [preview, setPreview] = useState(null)
  const [crop, setCrop] = useState('wheat')
  const [lang, setLang] = useState('en')
  const [location, setLocation] = useState({lat: null, lon: null})
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const fileInputRef = useRef(null)

  useEffect(() => {
    if (navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        pos => setLocation({lat: pos.coords.latitude, lon: pos.coords.longitude}),
        () => {}, {timeout: 5000}
      )
    }
  }, [])

  const handleFile = (file) => {
    if (!file.type.startsWith('image/')) return
    if (file.size > 5 * 1024 * 1024) { setError('Image must be under 5MB'); return }
    setImage(file)
    setPreview(URL.createObjectURL(file))
    setError(null)
  }

  const analyze = async () => {
    if (!image) return
    setLoading(true); setError(null); setStep('analyzing')
    const b64 = await new Promise(resolve => {
      const reader = new FileReader()
      reader.onload = () => resolve(reader.result.split(',')[1])
      reader.readAsDataURL(image)
    })
    try {
      const resp = await fetch('/api/infer', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({image_base64: b64, crop, lang, lat: location.lat, lon: location.lon})
      })
      if (!resp.ok) throw new Error('Analysis failed')
      const data = await resp.json()
      setResult(data)
      setStep('results')
    } catch (e) {
      setError(e.message)
      setStep('upload')
    } finally { setLoading(false) }
  }

  const reset = () => { setStep('upload'); setImage(null); setPreview(null); setResult(null); setError(null) }

  if (step === 'upload') return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-yellow-50 flex flex-col items-center p-4 md:p-8">
      <header className="w-full max-w-md text-center mb-8">
        <h1 className="text-3xl md:text-4xl font-bold text-green-800">Crop Intelligence</h1>
        <p className="text-green-600 mt-2">AI-powered crop diagnosis for farmers</p>
      </header>
      <main className="w-full max-w-md bg-white rounded-2xl shadow-lg p-6 md:p-8">
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">Your Crop</label>
            <select value={crop} onChange={e => setCrop(e.target.value)} className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent">
              {CROPS.map(c => <option key={c} value={c}>{c.charAt(0).toUpperCase() + c.slice(1)}</option>)}
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">Language</label>
            <select value={lang} onChange={e => setLang(e.target.value)} className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent">
              {LANGUAGES.map(l => <option key={l.code} value={l.code}>{l.name}</option>)}
            </select>
          </div>
          <div className="border-2 border-dashed border-gray-300 rounded-xl p-8 text-center hover:border-green-400 transition-colors">
            <input type="file" ref={fileInputRef} accept="image/*" capture="environment" className="hidden" onChange={e => handleFile(e.target.files[0])} />
            <button onClick={() => fileInputRef.current?.click()} className="w-full" disabled={loading}>
              <Camera className="mx-auto text-gray-400 mb-3" size={48} />
              <p className="text-gray-600 mb-2">Tap to capture or upload crop photo</p>
              <p className="text-sm text-gray-400">Max 5MB • JPG/PNG</p>
            </button>
            {preview && (
              <div className="mt-4 relative">
                <img src={preview} alt="Preview" className="max-h-64 mx-auto rounded-lg" />
                <button onClick={reset} className="absolute top-2 right-2 text-gray-400 hover:text-red-500"><X size={20} /></button>
              </div>
            )}
          </div>
          {error && <div className="text-red-600 text-sm text-center">{error}</div>}
          <button onClick={analyze} disabled={!image || loading} className="w-full bg-green-600 text-white py-3 rounded-lg font-medium hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2">
            {loading ? <Loader2 className="animate-spin" size={20} /> : <> <Image size={20} /> Analyze Crop </>}
          </button>
        </div>
      </main>
      <footer className="w-full max-w-md text-center text-sm text-gray-500 mt-6">
        <p>Powered by ML Empowerment Build Challenge 4.0</p>
      </footer>
    </div>
  )

  if (step === 'analyzing') return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-yellow-50 flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-lg p-8 text-center max-w-md">
        <Loader2 className="mx-auto text-green-600 animate-spin" size={64} />
        <h2 className="text-xl font-semibold text-gray-800 mt-4">Analyzing your crop...</h2>
        <p className="text-gray-500 mt-2">Detecting diseases, pests & fetching weather advice</p>
      </div>
    </div>
  )

  if (step === 'results' && result) return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-yellow-50 flex flex-col items-center p-4 md:p-8">
      <header className="w-full max-w-2xl text-center mb-6">
        <h1 className="text-2xl md:text-3xl font-bold text-green-800">Analysis Complete</h1>
        <p className="text-green-600 mt-1">Request ID: {result.request_id}</p>
      </header>
      <main className="w-full max-w-2xl space-y-4">
        <div className="bg-white rounded-2xl shadow-lg p-6">
          <div className="flex items-center gap-3 mb-4 p-4 bg-green-50 rounded-xl">
            <CheckCircle className="text-green-600" size={28} />
            <div>
              <p className="font-semibold text-green-800">Disease: {result.disease.class_name}</p>
              <p className="text-green-600">Confidence: {(result.disease.confidence * 100).toFixed(0)}%</p>
            </div>
          </div>
          {result.pests.length > 0 && (
            <div className="mb-4 p-4 bg-yellow-50 rounded-xl border border-yellow-200">
              <div className="flex items-center gap-2 text-yellow-800 mb-2">
                <AlertCircle size={20} /> <span className="font-semibold">Pests Detected ({result.pests.length})</span>
              </div>
              <ul className="space-y-1">
                {result.pests.map((p, i) => (
                  <li key={i} className="text-sm text-yellow-700 flex justify-between">
                    <span>{p.class_name} ({(p.confidence * 100).toFixed(0)}%)</span>
                    <span className="font-mono">[{p.bbox.join(', ')}]</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="mb-4 p-4 bg-blue-50 rounded-xl border border-blue-200">
            <div className="font-semibold text-blue-800 mb-2">Treatment Advice</div>
            <p className="text-blue-700 whitespace-pre-wrap">{result.treatment}</p>
          </div>
          {result.weather_advice && (
            <div className="mb-4 p-4 bg-purple-50 rounded-xl border border-purple-200">
              <div className="flex items-center gap-2 text-purple-800 mb-2">
                <CloudRain size={20} /> <span className="font-semibold">3-Day Weather Advice</span>
              </div>
              <p className="text-purple-700 text-sm">{result.weather_advice}</p>
            </div>
          )}
          {result.audio_url && (
            <div className="flex items-center gap-3 p-4 bg-gray-50 rounded-xl">
              <button className="bg-green-600 text-white p-3 rounded-full hover:bg-green-700"><Volume2 size={24} /></button>
              <audio controls src={result.audio_url} className="flex-1" />
            </div>
          )}
        </div>
        <button onClick={reset} className="w-full bg-gray-100 text-gray-700 py-3 rounded-lg font-medium hover:bg-gray-200 flex items-center justify-center gap-2">
          <Camera size={20} /> Analyze Another Crop
        </button>
      </main>
    </div>
  )

  return null
}

export default App