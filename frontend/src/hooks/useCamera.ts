import { useRef, useEffect, useState } from 'react';

export const useCamera = (onFrame: (canvas: HTMLCanvasElement) => void, framePending: boolean) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isCameraReady, setIsCameraReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const droppedFramesRef = useRef(0);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let animationFrameId: number;
    let lastTime = 0;
    const fpsInterval = 1000 / 15; // 15 FPS target

    const startCamera = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
        }

        setIsCameraReady(true);
      } catch (err) {
        setError('Failed to access camera.');
        console.error('Camera error:', err);
      }
    };

    const processFrame = (time: number) => {
      if (!lastTime) lastTime = time;
      const elapsed = time - lastTime;

      if (elapsed > fpsInterval) {
        lastTime = time - (elapsed % fpsInterval);

        // Frame drop mechanism: skip if previous frame still pending
        if (framePending) {
          droppedFramesRef.current++;
          if (droppedFramesRef.current % 30 === 0) {
            console.warn(`[FRAME DROP] ${droppedFramesRef.current} frames dropped due to slow inference`);
          }
        } else if (videoRef.current && canvasRef.current && isCameraReady) {
          const video = videoRef.current;
          const canvas = canvasRef.current;
          
          if (video.videoWidth > 0 && video.videoHeight > 0) {
            if (canvas.width !== video.videoWidth) {
              canvas.width = video.videoWidth;
              canvas.height = video.videoHeight;
            }

            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            if (ctx) {
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            }
            onFrame(canvas);
          }
        }
      }
      animationFrameId = requestAnimationFrame(processFrame);
    };

    startCamera();
    animationFrameId = requestAnimationFrame(processFrame);

    return () => {
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
      cancelAnimationFrame(animationFrameId);
    };
  }, [isCameraReady, onFrame, framePending]);

  return { videoRef, canvasRef, isCameraReady, error };
};
