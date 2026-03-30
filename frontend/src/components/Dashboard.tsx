import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import type { AnalysisResponse } from '../types/analysis';
import { Activity, AlertTriangle, Eye, ArrowUpDown, AlignLeft } from 'lucide-react';

interface DashboardProps {
  latestResult: AnalysisResponse | null;
  history: { time: string; confidence: number }[];
  isRecording: boolean;
  onStartRecording: () => void;
  onStopRecording: () => void;
}

export const Dashboard: React.FC<DashboardProps> = ({ latestResult, history, isRecording, onStartRecording, onStopRecording }) => {
  if (!latestResult || latestResult.status !== 'success' || !latestResult.metrics) {
    return (
      <div className="dashboard-loading">
        <Activity className="spinner" size={48} />
        <p>Waiting for face detection and analysis...</p>
      </div>
    );
  }

  const { predicted_grade, confidence = 0, metrics, low_quality_detection } = latestResult;
  
  // Format metrics
  const confPct = Math.round(confidence * 100);
  const strokeDashoffset = 251.2 - (251.2 * confPct) / 100; // Circular progress stroke 2 * pi * r (r=40)
  
  const getGradeSeverityLabel = (grade: string | undefined) => {
    switch (grade) {
      case 'Normal': return 'Normal / No Palsy';
      case 'I': return 'Normal Function';
      case 'II': return 'Mild Dysfunction';
      case 'III': return 'Moderate Dysfunction';
      case 'IV': return 'Moderately Severe Dysfunction';
      case 'V': return 'Severe Dysfunction';
      case 'VI': return 'Total Paralysis';
      default: return 'Evaluating...';
    }
  };

  return (
    <div className="dashboard-container">
      {/* Inference Mode Badge */}
      {latestResult?.inference_mode && (
        <div className={`inference-mode-badge ${latestResult.inference_mode}`}>
          {latestResult.inference_mode === 'neural' ? 'NEURAL ENGINE' : 'SYMMETRY ENGINE'}
        </div>
      )}

      {low_quality_detection && (
        <div className="alert-banner">
          <AlertTriangle size={18} />
          <span>Low detection quality. Ensure your face is clearly visible and centered.</span>
        </div>
      )}

      {/* Top Cards Section */}
      <div className="top-cards">
        
        {/* HB Grade Card */}
        <div className="card hb-card">
          <h4>House-Brackmann Grade</h4>
          <div className="grade-badge">
            <span className="grade-value">{predicted_grade}</span>
          </div>
          <p className="severity-label">{getGradeSeverityLabel(predicted_grade)}</p>
        </div>

        {/* Confidence Ring */}
        <div className="card ring-card">
          <h4>Palsy Confidence</h4>
          <div className="progress-ring-container">
            <svg className="progress-ring" width="100" height="100">
              <circle stroke="rgba(255,255,255,0.1)" strokeWidth="8" fill="transparent" r="40" cx="50" cy="50"/>
              <circle
                className="progress-ring-circle"
                stroke={confPct > 70 ? '#ef4444' : confPct > 40 ? '#f59e0b' : '#10b981'}
                strokeWidth="8"
                strokeDasharray="251.2 251.2"
                strokeDashoffset={strokeDashoffset}
                strokeLinecap="round"
                fill="transparent"
                r="40" cx="50" cy="50"
              />
            </svg>
            <div className="ring-text">{confPct}%</div>
          </div>
        </div>

        {/* Action Controls */}
        <div className="card action-card">
            <h4>Session Recording</h4>
            <p>Log clinical session data to database for further review.</p>
            {!isRecording ? (
                <button className="btn-primary" onClick={onStartRecording}>Start Session</button>
            ) : (
                <button className="btn-danger" onClick={onStopRecording}>Stop & Save Session</button>
            )}
        </div>
      </div>

      {/* Metrics Row */}
      <div className="metrics-grid">
        <div className="metric-box">
          <ArrowUpDown size={20} className="metric-icon" />
          <div className="metric-data">
            <span className="metric-label">Brow Asymmetry</span>
            <span className="metric-value">{(metrics.brow_elevation_asymmetry * 100).toFixed(2)}%</span>
            <div className="bar-bg"><div className="bar-fill" style={{width: `${Math.min(100, metrics.brow_elevation_asymmetry * 500)}%`}}></div></div>
          </div>
        </div>
        
        <div className="metric-box">
          <AlignLeft size={20} className="metric-icon" />
          <div className="metric-data">
            <span className="metric-label">Nasolabial Angle Diff</span>
            <span className="metric-value">{(metrics.nasolabial_angle_difference * 100).toFixed(2)}°</span>
            <div className="bar-bg"><div className="bar-fill" style={{width: `${Math.min(100, metrics.nasolabial_angle_difference * 500)}%`}}></div></div>
          </div>
        </div>

        <div className="metric-box">
          <AlignLeft size={20} className="metric-icon" />
          <div className="metric-data">
            <span className="metric-label">Oral Commissure Drop</span>
            <span className="metric-value">{(metrics.oral_commissure_displacement * 100).toFixed(2)}%</span>
            <div className="bar-bg"><div className="bar-fill" style={{width: `${Math.min(100, metrics.oral_commissure_displacement * 500)}%`}}></div></div>
          </div>
        </div>

        <div className="metric-box">
          <Eye size={20} className="metric-icon" />
          <div className="metric-data">
            <span className="metric-label">Eye Aperture Ratio</span>
            <span className="metric-value">{(metrics.eye_aperture_ratio).toFixed(3)}</span>
            <div className="bar-bg"><div className="bar-fill" style={{width: `${Math.min(100, Math.abs(1 - metrics.eye_aperture_ratio) * 500)}%`}}></div></div>
          </div>
        </div>
      </div>

      {/* Time Series Chart */}
      <div className="chart-container card">
        <h4>Confidence Trend (Real-Time)</h4>
        <div className="chart-wrapper">
          <ResponsiveContainer width="100%" height={250}>
            <LineChart data={history} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
              <XAxis dataKey="time" stroke="rgba(255,255,255,0.5)" tick={{fill: 'rgba(255,255,255,0.5)'}} minTickGap={30} />
              <YAxis stroke="rgba(255,255,255,0.5)" tick={{fill: 'rgba(255,255,255,0.5)'}} domain={[0, 100]} />
              <Tooltip contentStyle={{backgroundColor: '#1f2937', border: 'none', borderRadius: '8px', color: '#fff'}} />
              <Line type="monotone" dataKey="confidence" stroke="#8b5cf6" strokeWidth={3} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
