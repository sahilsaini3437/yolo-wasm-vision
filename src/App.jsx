import { useState, useEffect, useRef } from 'react'
import * as ort from 'onnxruntime-web'
import { Camera, AlertTriangle, Activity, Github } from 'lucide-react'
import { preprocessJS, renderBoxes } from './utils/yolo'
import { postprocess } from './utils/postprocess'
import './App.css'

// Set wasm paths
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

function App() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const [model, setModel] = useRef(null)
  const [loading, setLoading] = useState({ status: 'idle', msg: 'Waiting...' })
  const [stats, setStats] = useState({ fps: 0, inference: 0 })
  
  // Load Model
  useEffect(() => {
    const loadModel = async () => {
      setLoading({ status: 'loading', msg: 'Loading YOLOv8n WASM...' });
      try {
        // Using CDN for reliability in demo, but code supports local 'public/model/yolov8n.onnx' too
        const modelPath = "/model/yolov8n.onnx"; 
        const session = await ort.InferenceSession.create(modelPath, {
          executionProviders: ['wasm'], // WebGPU is experimental, stick to WASM for stability
          graphOptimizationLevel: 'all'
        });
        
        setModel.current = session;
        setLoading({ status: 'ready', msg: 'Model Ready. Starting Camera...' });
        startCamera();
      } catch (e) {
        setLoading({ status: 'error', msg: `Error: ${e.message}` });
        console.error(e);
      }
    };
    
    loadModel();
  }, []);

  const startCamera = async () => {
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "environment",
          width: { ideal: 640 }, // Match model size for speed
          height: { ideal: 640 }
        }
      });
      videoRef.current.srcObject = stream;
    }
  };

  // Inference Loop
  useEffect(() => {
    if (loading.status !== 'ready') return;
    
    let animationId;
    let lastTime = 0;
    
    const detect = async (time) => {
      if (!videoRef.current || !canvasRef.current || !setModel.current) return;
      if (videoRef.current.readyState !== 4) {
        animationId = requestAnimationFrame(detect);
        return;
      }

      const start = performance.now();
      
      const modelWidth = 640;
      const modelHeight = 640;
      
      // 1. Preprocess
      const input = preprocessJS(videoRef.current, modelWidth, modelHeight);
      
      // 2. Inference
      const feeds = { images: input };
      const results = await setModel.current.run(feeds);
      
      // 3. Postprocess
      const output = results[Object.keys(results)[0]]; // usually "output0"
      const boxes = postprocess(output, 0.25, modelWidth, modelHeight); // thresh 0.25
      
      // 4. Render
      const ctx = canvasRef.current.getContext('2d');
      // Clear handled in renderBoxes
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
      
      const end = performance.now();
      const fps = 1000 / (end - lastTime);
      lastTime = end;
      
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
          <div className="text-red-500 flex flex-col items-center gap-2">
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
      </div>
      
      {/* Footer */}
      <div className="absolute bottom-6 left-1/2 -translate-x-1/2 text-center z-10 opacity-50 text-xs">
        <p>Running entirely in-browser. No data sent to server.</p>
      </div>
    </div>
  )
}

export default App
