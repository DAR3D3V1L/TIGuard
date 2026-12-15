/**
 * TIGuard API Client
 * Centralized API communication layer for frontend
 */

import {
  DetectRequest,
  DetectResponse,
  HealthResponse,
  ReadyResponse,
  ErrorResponse,
} from '@/types/api';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/**
 * API Error class for better error handling
 */
export class APIError extends Error {
  constructor(
    public status: number,
    public message: string,
    public detail?: string
  ) {
    super(message);
    this.name = 'APIError';
  }
}

/**
 * Generic fetch wrapper with error handling
 */
export async function apiFetch<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_URL}${path}`;

  try {
    const response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    });

    if (!response.ok) {
      let errorData: ErrorResponse | null = null;
      try {
        errorData = await response.json();
      } catch (e) {
        // Response is not JSON
      }

      const errorMessage =
        errorData?.detail || `HTTP ${response.status}: ${response.statusText}`;

      throw new APIError(response.status, errorMessage, errorData?.detail);
    }

    return response.json() as Promise<T>;
  } catch (error) {
    if (error instanceof APIError) {
      throw error;
    }

    if (error instanceof TypeError) {
      throw new APIError(
        0,
        'Network error. Is the API running?',
        error.message
      );
    }

    throw new APIError(500, 'Unknown error occurred', String(error));
  }
}

/**
 * Detect prompt injection in text
 * @param text - Tool output text to analyze
 * @param source - Source of the text (optional)
 * @returns Detection result with verdict and reasoning
 */
export async function detectPromptInjection(
  text: string,
  source: string = 'dashboard'
): Promise<DetectResponse> {
  if (!text.trim()) {
    throw new APIError(400, 'Validation error', 'Text cannot be empty');
  }

  if (text.length > 10000) {
    throw new APIError(
      400,
      'Validation error',
      'Text exceeds 10,000 character limit'
    );
  }

  const request: DetectRequest = {
    text,
    source,
  };

  return apiFetch<DetectResponse>('/api/v1/detect', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/**
 * Check if API is healthy
 * @returns Health status
 */
export async function checkHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>('/health');
}

/**
 * Check if models are loaded and ready
 * @returns Readiness status
 */
export async function checkReady(): Promise<ReadyResponse> {
  return apiFetch<ReadyResponse>('/ready');
}

/**
 * Get API root information
 * @returns API info
 */
export async function getAPIInfo(): Promise<{ title: string; version: string }> {
  return apiFetch<{ title: string; version: string }>('/');
}

/**
 * Error message formatter for user display
 * @param error - Error to format
 * @returns User-friendly error message
 */
export function formatErrorMessage(error: unknown): string {
  if (error instanceof APIError) {
    if (error.status === 0) {
      return 'Network error. Is the API running? Make sure backend is running on http://localhost:8000';
    }

    if (error.status === 503) {
      return 'Models not loaded. Please train the model first using backend/training/train.py';
    }

    if (error.status === 400) {
      return `Invalid input: ${error.detail || error.message}`;
    }

    if (error.status === 422) {
      return `Validation error: ${error.detail || error.message}`;
    }

    return error.message;
  }

  if (error instanceof Error) {
    return error.message;
  }

  return 'An unexpected error occurred';
}

/**
 * Verdict color for UI display
 */
export function getVerdictColor(
  verdict: 'benign' | 'suspicious' | 'malicious'
): string {
  switch (verdict) {
    case 'benign':
      return 'text-green-600';
    case 'suspicious':
      return 'text-yellow-600';
    case 'malicious':
      return 'text-red-600';
    default:
      return 'text-gray-600';
  }
}

/**
 * Verdict background color for UI display
 */
export function getVerdictBgColor(
  verdict: 'benign' | 'suspicious' | 'malicious'
): string {
  switch (verdict) {
    case 'benign':
      return 'bg-green-100';
    case 'suspicious':
      return 'bg-yellow-100';
    case 'malicious':
      return 'bg-red-100';
    default:
      return 'bg-gray-100';
  }
}

/**
 * Impact level color for features
 */
export function getImpactColor(impact: 'high' | 'medium' | 'low'): string {
  switch (impact) {
    case 'high':
      return 'text-red-600';
    case 'medium':
      return 'text-yellow-600';
    case 'low':
      return 'text-green-600';
    default:
      return 'text-gray-600';
  }
}

