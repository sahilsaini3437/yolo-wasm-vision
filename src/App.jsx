import { useState, useEffect, useRef } from 'react'
import * as ort from 'onnxruntime-web'
import { Camera, AlertTriangle, Activity, Terminal } from 'lucide-react'
import { preprocessJS, renderBoxes } from './utils/yolo'
import { postprocess } from './utils/postprocess'
import './App.css'

// Set wasm paths
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

function App() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  // Fix: Use useRef for the model session storage, NOT [val, setVal] = useRef()
  const modelRef = useRef(null) 
  
  const [loading, setLoading] = useState({ status: 'idle', msg: 'Waiting...' })
  const [stats, setStats] = useState({ fps: 0, inference: 0 })
  const [logs, setLogs] = useState([])

  const addLog = (msg) => {
    const time = new Date().toLocaleTimeString().split(' ')[0];
    setLogs(prev => [`[${time}] ${msg}`, ...prev].slice(0, 8)); // keep last 8
    console.log(`[${time}] ${msg}`);
  };
  
  // Load Model
  useEffect(() => {
    const loadModel = async () => {
      setLoading({ status: 'loading', msg: 'Loading YOLOv8n WASM...' });
      addLog('Starting model load...');
      
      try {
        const modelPath = "/model/yolov8n.onnx"; 
        addLog(`Fetching model from ${modelPath}`);
        
        const session = await ort.InferenceSession.create(modelPath, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        
        modelRef.current = session; // Correct assignment
        addLog('Model session created successfully');
        setLoading({ status: 'ready', msg: 'Model Ready. Starting Camera...' });
        startCamera();
      } catch (e) {
        const err = `Error: ${e.message}`;
        addLog(err);
        setLoading({ status: 'error', msg: err });
        console.error(e);
      }
    };
    
    loadModel();
  }, []);

  const startCamera = async () => {
    addLog('Requesting camera access...');
    try {
      if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: "environment",
            width: { ideal: 640 },
            height: { ideal: 640 }
          }
        });
        videoRef.current.srcObject = stream;
        addLog('Camera stream active');
        
        videoRef.current.onloadedmetadata = () => {
           addLog(`Video metadata loaded: ${videoRef.current.videoWidth}x${videoRef.current.videoHeight}`);
        };
      } else {
        addLog('navigator.mediaDevices not supported');
      }
    } catch(e) {
      addLog(`Camera Error: ${e.message}`);
    }
  };

  // Inference Loop
  useEffect(() => {
    if (loading.status !== 'ready') return;
    
    let animationId;
    let lastTime = 0;
    let frameCount = 0;
    
    const detect = async (time) => {
      // Use modelRef.current
      if (!videoRef.current || !canvasRef.current || !modelRef.current) return;
      if (videoRef.current.readyState !== 4) {
        animationId = requestAnimationFrame(detect);
        return;
      }
      
      // Log first frame
      if (frameCount === 0) addLog('Starting inference loop...');

      const start = performance.now();
      
      const modelWidth = 640;
      const modelHeight = 640;
      
      try {
        // 1. Preprocess
        const input = preprocessJS(videoRef.current, modelWidth, modelHeight);
        
        // 2. Inference
        const feeds = { images: input };
        const results = await modelRef.current.run(feeds); // Use modelRef.current
        
        // 3. Postprocess
        const output = results[Object.keys(results)[0]]; // usually "output0"
        const boxes = postprocess(output, 0.25, modelWidth, modelHeight); // thresh 0.25
        
        // Log detections occasionally
        if (frameCount % 60 === 0 && boxes.length > 0) {
           addLog(`Detected ${boxes.length} objects`);
        }
        
        // 4. Render
        const ctx = canvasRef.current.getContext('2d');
        canvasRef.current.width = videoRef.current.videoWidth;
        canvasRef.current.height = videoRef.current.videoHeight;
        
        const ratios = [
          canvasRef.current.width / modelWidth,
          canvasRef.current.height / modelHeight
        ];
        
        renderBoxes(
          canvasRef.current, 
          boxes.map(b => b.slice(0, 4)), // coords
          boxes.map(b => b[4]), // scores
          boxes.map(b => b[5]), // classes
          ratios
        );

        input.dispose();
      } catch (err) {
        addLog(`Inference error: ${err.message}`);
        console.error(err);
      }
      
      const end = performance.now();
      const fps = 1000 / (end - lastTime);
      lastTime = end;
      frameCount++;
      
      setStats({
        fps: Math.round(fps),
        inference: Math.round(end - start)
      });
      
      animationId = requestAnimationFrame(detect);
    };
    
    animationId = requestAnimationFrame(detect);
    return () => cancelAnimationFrame(animationId);
  }, [loading.status]);

  return (
    <div className="min-h-screen bg-gray-900 text-white font-sans overflow-hidden relative">
      {/* Header */}
      <nav className="absolute top-0 w-full z-10 p-4 flex justify-between items-center bg-gradient-to-b from-black/80 to-transparent">
        <div className="flex items-center gap-2">
           <div className="p-2 bg-blue-600 rounded-lg">
             <Camera size={20} />
           </div>
           <div>
             <h1 className="font-bold text-lg leading-none">YOLO Vision</h1>
             <p className="text-xs text-gray-400">WASM / ONNX Runtime</p>
           </div>
        </div>
        <div className="flex gap-4 text-xs font-mono">
           <div className="bg-black/50 px-3 py-1 rounded backdrop-blur border border-white/10">
             FPS: <span className="text-green-400">{stats.fps}</span>
           </div>
           <div className="bg-black/50 px-3 py-1 rounded backdrop-blur border border-white/10">
             Inference: <span className="text-blue-400">{stats.inference}ms</span>
           </div>
        </div>
      </nav>

      {/* Main Viewport */}
      <div className="relative w-full h-screen flex items-center justify-center bg-black">
        {loading.status === 'error' && (
          <div className="text-red-500 flex flex-col items-center gap-2 px-4 text-center">
            <AlertTriangle size={48} />
            <p>{loading.msg}</p>
          </div>
        )}
        
        {loading.status !== 'error' && (
          <>
             <video 
               ref={videoRef}
               autoPlay
               playsInline
               muted
               className="absolute inset-0 w-full h-full object-cover"
             />
             <canvas 
               ref={canvasRef}
               className="absolute inset-0 w-full h-full object-cover pointer-events-none"
             />
          </>
        )}
        
        {/* Loading Overlay */}
        {loading.status === 'loading' && (
           <div className="absolute inset-0 flex items-center justify-center bg-black/80 z-20">
             <div className="flex flex-col items-center gap-4 animate-pulse">
               <Activity size={48} className="text-blue-500" />
               <p className="text-xl font-medium text-gray-200">{loading.msg}</p>
             </div>
           </div>
        )}

        {/* Debug Console Overlay */}
        <div className="absolute bottom-20 left-4 z-30 font-mono text-[10px] text-green-400 pointer-events-none opacity-80 max-w-[80%]">
          {logs.map((log, i) => (
            <div key={i} className="bg-black/60 px-2 py-0.5 rounded mb-1 w-fit backdrop-blur-sm">
              {log}
            </div>
          ))}
        </div>
      </div>
      
      {/* Footer */}
      <div className="absolute bottom-6 left-1/2 -translate-x-1/2 text-center z-10 opacity-50 text-xs w-full">
        <p>Running entirely in-browser. No data sent to server.</p>
      </div>
    </div>
  )
}

export default App
