import { useRef, useEffect, useState } from 'react';

export const useCamera = (onFrame: (canvas: HTMLCanvasElement) => void) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isCameraReady, setIsCameraReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let animationFrameId: number;
    let lastTime = 0;
    const fpsInterval = 1000 / 15; // 15 FPS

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

        if (videoRef.current && canvasRef.current && isCameraReady) {
          const video = videoRef.current;
          const canvas = canvasRef.current;
          
          if (video.videoWidth > 0 && video.videoHeight > 0) {
            // Match canvas dimensions to video
            if (canvas.width !== video.videoWidth) {
              canvas.width = video.videoWidth;
              canvas.height = video.videoHeight;
            }

            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            if (ctx) {
                // We don't draw the video on extraction canvas here because we extract frame separately or draw it.
                // Wait, we need an extraction canvas to get the frame and a display canvas for overlay.
                // We'll use an offscreen canvas for extraction to keep overlay canvas clear.
            }
            // Trigger callback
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
  }, [isCameraReady, onFrame]);

  return { videoRef, canvasRef, isCameraReady, error };
};
