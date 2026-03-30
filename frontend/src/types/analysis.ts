export interface Point3D {
  0: number; // x
  1: number; // y
  2: number; // z
}

export interface MetricData {
  brow_elevation_asymmetry: number;
  nasolabial_angle_difference: number;
  oral_commissure_displacement: number;
  eye_aperture_ratio: number;
  symmetry_score: number;
  symmetry_vector: number[];
}

export interface AnalysisResponse {
  status: 'success' | 'no_face_detected' | 'error' | 'rate_limited';
  predicted_grade?: string;
  confidence?: number;
  low_quality_detection?: boolean;
  metrics?: MetricData;
  landmarks?: number[][]; // [x, y, z] array from backend
  timestamp?: string;
  error?: string;
  inference_mode?: 'neural' | 'symmetry';
  retry_after_ms?: number;
  movement_asymmetry_ratio?: {
    oral: number;
    brow: number;
    eye: number;
  };
}
