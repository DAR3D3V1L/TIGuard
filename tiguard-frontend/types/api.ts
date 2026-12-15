/**
 * TIGuard API Type Definitions
 * Mirrors backend schemas for full type safety
 */

export type VerdictType = 'benign' | 'malicious';
export type ImpactType = 'high' | 'medium' | 'low';

/**
 * Request sent to /api/v1/detect
 */
export interface DetectRequest {
  text: string;
  source?: string;
}

/**
 * SHAP feature attribution data
 */
export interface SHAPFeature {
  dimension: number;
  contribution: number;
  direction: 'positive' | 'negative';
  interpretation: string;
}

/**
 * Complete detection response from backend
 */
export interface SentenceLevelRisk {
  sentence: string;
  score: number;
  cues: string[];
}

export interface DetectResponse {
  verdict: VerdictType;
  confidence: number;
  latency_ms: number;
  shap_score: number | null;
  heuristic_score: number | null;
  fused_score: number | null;
  top_features: SHAPFeature[];
  top_sentence?: SentenceLevelRisk | null;
  reasons: string[];
  model_version: string;
  source: string;
}

/**
 * Health endpoint response
 */
export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  version: string;
  timestamp: string;
}

/**
 * Ready endpoint response
 */
export interface ReadyResponse {
  ready: boolean;
  models_loaded: Record<string, boolean>;
  message: string;
}

/**
 * Error response from API
 */
export interface ErrorResponse {
  detail: string;
  error_code?: string;
  timestamp?: string;
}

/**
 * Statistics for dashboard display
 */
export interface DashboardStats {
  totalTests: number;
  avgLatency: number;
  verdictDistribution: {
    benign: number;
    suspicious: number;
    malicious: number;
  };
  modelAccuracy: number;
}

/**
 * Recent detection item for history/analytics
 */
export interface RecentDetection {
  id: string;
  text: string;
  verdict: VerdictType;
  confidence: number;
  timestamp: string;
  source: string;
}
