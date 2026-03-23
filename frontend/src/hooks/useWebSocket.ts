import { useEffect, useState, useCallback, useRef } from 'react';
import { io, Socket } from 'socket.io-client';
import { AnalysisResponse } from '../types/analysis';

const SOCKET_URL = import.meta.env.VITE_WEBSOCKET_URL || 'http://localhost:8000';

export const useWebSocket = () => {
  const socketRef = useRef<Socket | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [latestResult, setLatestResult] = useState<AnalysisResponse | null>(null);
  
  // History for Recharts
  const [history, setHistory] = useState<{time: string, confidence: number}[]>([]);
  
  // For Recording
  const [isRecording, setIsRecording] = useState(false);
  const sessionBuffer = useRef<AnalysisResponse[]>([]);

  useEffect(() => {
    socketRef.current = io(SOCKET_URL + '/ws/analyze', {
      transports: ['websocket'],
    });

    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => setIsConnected(false));
    
    socketRef.current.on('result', (data: AnalysisResponse) => {
      setLatestResult(data);
      
      if (isRecording) {
         sessionBuffer.current.push(data);
      }

      if (data.status === 'success' && data.confidence !== undefined) {
        setHistory(prev => {
          const now = new Date().toLocaleTimeString();
          const newHistory = [...prev, { time: now, confidence: data.confidence! * 100 }];
          return newHistory.slice(-120); // Keep last 120 elements
        });
      }
    });

    return () => {
      socketRef.current?.disconnect();
    };
  }, [isRecording]);

  const sendFrame = useCallback((base64Frame: string) => {
    if (socketRef.current && isConnected) {
      socketRef.current.emit('frame', base64Frame);
    }
  }, [isConnected]);
  
  const startRecording = () => {
      sessionBuffer.current = [];
      setIsRecording(true);
  };
  
  const stopRecording = async () => {
      setIsRecording(false);
      
      const buffer = sessionBuffer.current;
      if (buffer.length === 0) return;
      
      const successfulFrames = buffer.filter(b => b.status === 'success');
      if (successfulFrames.length === 0) return;
      
      const meanConfidence = successfulFrames.reduce((acc, curr) => acc + (curr.confidence || 0), 0) / successfulFrames.length;
      const maxAsym = Math.max(...successfulFrames.map(f => f.metrics?.symmetry_score || 0));
      
      const gradeCounts: Record<string, number> = {};
      successfulFrames.forEach(f => {
         const g = f.predicted_grade || 'Unknown';
         gradeCounts[g] = (gradeCounts[g] || 0) + 1;
      });
      const dominantGrade = Object.entries(gradeCounts).sort((a,b) => b[1] - a[1])[0][0];
      
      const summary = {
          mean_confidence: meanConfidence,
          max_asymmetry_score: maxAsym,
          dominant_grade: dominantGrade,
          frame_count: buffer.length,
          timestamp: new Date().toISOString()
      };
      
      try {
          // Pointing to HTTP backend endpoint, not ws config
          const REST_URL = SOCKET_URL;
          await fetch(`${REST_URL}/session_summaries`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(summary)
          });
          console.log("Summary saved to Supabase", summary);
      } catch (e) {
          console.error("Failed to POST summary", e);
      }
  };

  return { isConnected, latestResult, sendFrame, history, isRecording, startRecording, stopRecording };
};
