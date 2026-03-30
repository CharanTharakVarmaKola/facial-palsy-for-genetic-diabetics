import React, { useEffect, useRef, useCallback } from 'react';
import { useCamera } from '../hooks/useCamera';
import type { AnalysisResponse } from '../types/analysis';

interface CameraFeedProps {
  onFrameExtracted: (base64: string) => void;
  latestResult: AnalysisResponse | null;
  framePending: boolean;
}

export const CameraFeed: React.FC<CameraFeedProps> = ({ onFrameExtracted, latestResult, framePending }) => {
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const extractionCanvasRef = useRef<HTMLCanvasElement>(document.createElement('canvas')); // Offscreen

  const processFrameCb = useCallback((videoCanvas: HTMLCanvasElement) => {
     const offCanvas = extractionCanvasRef.current;
     if (!offCanvas) return;
     
     offCanvas.width = videoCanvas.width;
     offCanvas.height = videoCanvas.height;
     const ctx = offCanvas.getContext('2d');
     if (ctx) {
         ctx.drawImage(videoCanvas, 0, 0, offCanvas.width, offCanvas.height);
         const base64 = offCanvas.toDataURL('image/jpeg', 0.8);
         onFrameExtracted(base64);
     }
  }, [onFrameExtracted]);
  
  const { videoRef, canvasRef, error } = useCamera(processFrameCb, framePending);

  const drawOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas || !latestResult || latestResult.status !== 'success' || !latestResult.landmarks) return;
    
    // Ensure canvas dimensions match video
    if (videoRef.current && (canvas.width !== videoRef.current.videoWidth || canvas.height !== videoRef.current.videoHeight)) {
        canvas.width = videoRef.current.videoWidth;
        canvas.height = videoRef.current.videoHeight;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    const landmarks = latestResult.landmarks; // array of [x, y, z] vectors
    
    // 1. Draw Midline (Forehead 10 to Chin 152)
    const midlineTop = landmarks[10];
    const midlineBottom = landmarks[152];
    
    if (midlineTop && midlineBottom) {
        ctx.beginPath();
        const startX = midlineTop[0] * canvas.width;
        const startY = midlineTop[1] * canvas.height;
        const endX = midlineBottom[0] * canvas.width;
        const endY = midlineBottom[1] * canvas.height;
        ctx.moveTo(startX, startY);
        ctx.lineTo(endX, endY);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
        ctx.setLineDash([5, 5]);
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);
    }
    
    // 2. Draw Landmark Points (colored by individual asymmetry contribution)
    // Map each landmark to its asymmetry value from the 17-dimensional symmetry vector
    const symmetry_vector = latestResult.metrics?.symmetry_vector || [];
    
    // Bilateral pairs and their indices in symmetry_vector (from landmark_analysis.py)
    const bilateralPairs = [
      { indices: [105, 334], symIdx: 0 },   // Brow
      { indices: [107, 336], symIdx: 1 },   // Brow
      { indices: [65, 295], symIdx: 2 },    // Brow
      { indices: [55, 285], symIdx: 3 },    // Brow
      { indices: [159, 386], symIdx: 4 },   // Eyelid
      { indices: [145, 374], symIdx: 5 },   // Eyelid
      { indices: [133, 362], symIdx: 6 },   // Eyelid
      { indices: [98, 327], symIdx: 7 },    // Nasal
      { indices: [64, 294], symIdx: 8 },    // Nasal
      { indices: [205, 425], symIdx: 9 },   // Nasolabial
      { indices: [212, 432], symIdx: 10 },  // Nasolabial
      { indices: [61, 291], symIdx: 11 },   // Oral
      { indices: [78, 308], symIdx: 12 },   // Oral
      { indices: [95, 324], symIdx: 13 },   // Oral
      { indices: [50, 280], symIdx: 14 },  // Cheek
      { indices: [123, 352], symIdx: 15 },  // Cheek
      { indices: [116, 345], symIdx: 16 },  // Extra
    ];
    
    // Build map: landmark index -> asymmetry value
    const landmarkAsymmetry = new Map<number, number>();
    bilateralPairs.forEach(({ indices, symIdx }) => {
      const asym = symmetry_vector[symIdx] || 0;
      indices.forEach(idx => landmarkAsymmetry.set(idx, asym));
    });
    
    landmarks.forEach((pt, idx) => {
        const x = pt[0] * canvas.width;
        const y = pt[1] * canvas.height;
        ctx.beginPath();
        ctx.arc(x, y, 2.5, 0, 2 * Math.PI);
        // Color by individual asymmetry contribution (green=symmetric, red=asymmetric)
        const asym = landmarkAsymmetry.get(idx) || 0;
        const red = Math.min(255, asym * 255 * 3);
        const green = Math.max(50, 255 - (asym * 255 * 2));
        ctx.fillStyle = `rgb(${Math.round(red)}, ${Math.round(green)}, 50)`;
        ctx.fill();
    });
    
    // 3. Draw connected line segments for bilateral pairs
    // Normally we query specific pairs (e.g., inner brow L/R: 55, 285)
    // We visualize just a few keys for demonstration
    const pairs = [[105, 334], [61, 291], [159, 386], [145, 374], [205, 425]];
    pairs.forEach(pair => {
       const left = landmarks[pair[0]];
       const right = landmarks[pair[1]];
       
       if (left && right) {
           const lx = left[0] * canvas.width;
           const ly = left[1] * canvas.height;
           const rx = right[0] * canvas.width;
           const ry = right[1] * canvas.height;
           
           ctx.beginPath();
           ctx.moveTo(lx, ly);
           ctx.lineTo(rx, ry);
           
           // Highlight difference with line width
           const diffY = Math.abs(ly - ry);
           ctx.lineWidth = 1 + (diffY / 10);
           ctx.strokeStyle = `rgba(255, 0, 0, ${Math.min(1.0, diffY / 50)})`;
           ctx.stroke();
       }
    });
    
    // 4. Draw Colored Contour Overlays (Eyes, Brow, Nasolabial, Oral)
    // Drawing a simple ellipse at the mouth as example
    const leftMouth = landmarks[61];
    const rightMouth = landmarks[291];
    if (leftMouth && rightMouth) {
        ctx.beginPath();
        const mx = ((leftMouth[0] + rightMouth[0]) / 2) * canvas.width;
        const my = ((leftMouth[1] + rightMouth[1]) / 2) * canvas.height;
        const rx = Math.abs(rightMouth[0] - leftMouth[0]) * canvas.width / 2;
        const ry = rx * 0.4; // roughly
        ctx.ellipse(mx, my, rx, ry, 0, 0, 2 * Math.PI);
        
        ctx.fillStyle = `rgba(0, 150, 255, ${Math.min(0.5, (latestResult.metrics?.oral_commissure_displacement || 0) * 10)})`;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = "rgba(0, 150, 255, 0.8)";
        ctx.stroke();
    }
    
  }, [latestResult, videoRef]);

  useEffect(() => {
     let animationId: number;
     const tick = () => {
         drawOverlay();
         animationId = requestAnimationFrame(tick);
     };
     tick();
     return () => cancelAnimationFrame(animationId);
  }, [drawOverlay]);

  return (
    <div className="camera-container" style={{ position: 'relative', width: '100%', maxWidth: '1280px', margin: '0 auto', overflow: 'hidden', borderRadius: '16px' }}>
      {error && <div className="camera-error">{error}</div>}
      <video
        ref={videoRef}
        muted
        playsInline
        style={{ width: '100%', height: 'auto', display: 'block' }}
      />
      {/* Hidden extraction logic canvas */}
      <canvas ref={canvasRef} style={{ display: 'none' }} />
      {/* Overlay Canvas */}
      <canvas
        ref={overlayCanvasRef}
        style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', zIndex: 10, pointerEvents: 'none' }}
      />
    </div>
  );
};
