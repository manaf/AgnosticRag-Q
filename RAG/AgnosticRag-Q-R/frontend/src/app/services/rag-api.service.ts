import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { BehaviorSubject, Observable } from 'rxjs';
import { environment } from '../../environments/environment';
import {
  Settings,
  QueryParams,
  QueryResponse,
  BuildIndexParams,
  ModelsResponse,
  ChatMessage,
  CollectionInfo,
} from '../models/api.models';

@Injectable({ providedIn: 'root' })
export class RagApiService {
  private baseUrl = environment.apiBaseUrl;

  /** Stores the last full query response so the Results page can display it. */
  private lastQueryResult = new BehaviorSubject<QueryResponse | null>(null);
  lastQueryResult$ = this.lastQueryResult.asObservable();

  /** Persists chat messages across navigation. */
  chatMessages: ChatMessage[] = [];

  /** Persists streaming state across navigation so the loading indicator survives route changes. */
  chatLoading = false;
  chatAbortController: AbortController | null = null;

  /** Cached settings (loaded once, updated on apply/reset). */
  private settingsCache = new BehaviorSubject<Settings | null>(null);
  settings$ = this.settingsCache.asObservable();

  constructor(private http: HttpClient) {}

  setLastQueryResult(result: QueryResponse): void {
    this.lastQueryResult.next(result);
  }

  isImageProvider(provider: string): boolean {
    return provider === 'colpali' || provider === 'colqwen';
  }

  getImageUrl(filename: string): string {
    return `${this.baseUrl}/files/image?filename=${encodeURIComponent(filename)}`;
  }

  /** Returns the correct provider string for known image model names, or '' if not an image model. */
  detectEmbeddingProvider(model: string): string {
    const m = (model || '').toLowerCase();
    if (m.startsWith('vidore/colpali')) return 'colpali';
    if (m.startsWith('vidore/colqwen')) return 'colqwen';
    return '';
  }

  updateSettingsCache(s: Settings): void {
    this.settingsCache.next(s);
  }

  // ── Core ──────────────────────────────────────────

  health(): Observable<any> {
    return this.http.get(`${this.baseUrl}/health`);
  }

  getSettings(): Observable<Settings> {
    return this.http.get<Settings>(`${this.baseUrl}/settings`);
  }

  updateSettings(patch: Partial<Settings>): Observable<Settings> {
    return this.http.post<Settings>(`${this.baseUrl}/settings`, patch);
  }

  resetSettings(): Observable<Settings> {
    return this.http.post<Settings>(`${this.baseUrl}/settings/reset`, {});
  }

  // ── Qdrant ────────────────────────────────────────

  pingQdrant(): Observable<any> {
    return this.http.get(`${this.baseUrl}/ping/qdrant`);
  }

  pingQdrantWithInfo(): Observable<any> {
    return this.http.get(`${this.baseUrl}/ping/qdrantWithInfo`);
  }

  listCollections(): Observable<any> {
    return this.http.get(`${this.baseUrl}/qdrant/collections`);
  }

  getCollectionsInfo(): Observable<{ collections: CollectionInfo[] }> {
    return this.http.get<{ collections: CollectionInfo[] }>(`${this.baseUrl}/qdrant/collections/info`);
  }

  // ── Index ─────────────────────────────────────────

  buildIndex(params?: BuildIndexParams): Observable<any> {
    return this.http.post(`${this.baseUrl}/index/build`, params || {});
  }

  // ── Query ─────────────────────────────────────────

  query(params: QueryParams): Observable<QueryResponse> {
    return this.http.post<QueryResponse>(`${this.baseUrl}/query`, params);
  }

  /**
   * Streaming query using Server-Sent Events (SSE).
   * Calls /query_stream and yields token-by-token via a callback.
   * Returns the final full payload when the "done" event fires.
   */
  async queryStream(
    params: QueryParams,
    onToken: (token: string) => void,
    signal?: AbortSignal,
  ): Promise<QueryResponse> {
    const res = await fetch(`${this.baseUrl}/query_stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
      signal,
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(err || `HTTP ${res.status}`);
    }
    return this._readSseStream(res, onToken);
  }

  /**
   * Image-based streaming search using Server-Sent Events (SSE).
   * Sends the image as multipart form data to /query_image_stream.
   * Works only when the embedding provider is colpali or colqwen.
   */
  async queryImageStream(
    params: { query?: string; app_id?: string; session_id?: string; user_id?: string; collection_prefix?: string; topk_retrieve?: number; topk_use?: number },
    imageFile: File,
    onToken: (token: string) => void,
    signal?: AbortSignal,
  ): Promise<QueryResponse> {
    const fd = new FormData();
    fd.append('image', imageFile);
    if (params.query) fd.append('query', params.query);
    if (params.app_id) fd.append('app_id', params.app_id);
    if (params.session_id) fd.append('session_id', params.session_id);
    if (params.user_id) fd.append('user_id', params.user_id);
    if (params.collection_prefix) fd.append('collection_prefix', params.collection_prefix);
    if (params.topk_retrieve != null) fd.append('topk_retrieve', String(params.topk_retrieve));
    if (params.topk_use != null) fd.append('topk_use', String(params.topk_use));

    const res = await fetch(`${this.baseUrl}/query_image_stream`, {
      method: 'POST',
      body: fd,
      signal,
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(err || `HTTP ${res.status}`);
    }
    return this._readSseStream(res, onToken);
  }

  /** Shared SSE frame parser used by queryStream and queryImageStream. */
  private async _readSseStream(
    res: Response,
    onToken: (token: string) => void,
  ): Promise<QueryResponse> {
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finalPayload: QueryResponse | null = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Parse SSE frames from the buffer
      const parts = buffer.split('\n\n');
      buffer = parts.pop()!; // keep incomplete frame

      for (const frame of parts) {
        let eventType = '';
        let data = '';
        for (const line of frame.split('\n')) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7).trim();
          } else if (line.startsWith('data: ')) {
            data = line.slice(6);
          }
        }

        if (eventType === 'token' && data) {
          try {
            const parsed = JSON.parse(data);
            onToken(parsed.t || '');
          } catch {}
        } else if (eventType === 'done' && data) {
          try {
            finalPayload = JSON.parse(data) as QueryResponse;
          } catch {}
        } else if (eventType === 'error' && data) {
          let msg = data;
          try { msg = JSON.parse(data).message || data; } catch {}
          await reader.cancel();
          throw new Error(msg);
        }
      }
    }

    if (!finalPayload) {
      throw new Error('Stream ended without a done event');
    }
    return finalPayload;
  }

  // ── Logs & Results ────────────────────────────────

  getLogs(limit = 200, offset = 0): Observable<any[]> {
    const p = new HttpParams()
      .set('limit', limit)
      .set('offset', offset);
    return this.http.get<any[]>(`${this.baseUrl}/logs`, { params: p });
  }

  clearLogs(): Observable<any> {
    return this.http.delete(`${this.baseUrl}/logs`);
  }

  getResults(limit = 100, offset = 0): Observable<any[]> {
    const p = new HttpParams()
      .set('limit', limit)
      .set('offset', offset);
    return this.http.get<any[]>(`${this.baseUrl}/results`, { params: p });
  }

  clearResults(): Observable<any> {
    return this.http.delete(`${this.baseUrl}/results`);
  }

  // ── History ───────────────────────────────────────

  historyLast(
    appId: string, userId: string, sessionId: string, n = 5,
  ): Observable<any> {
    const p = new HttpParams()
      .set('app_id', appId)
      .set('user_id', userId)
      .set('session_id', sessionId)
      .set('n', n);
    return this.http.get(`${this.baseUrl}/history/last`, { params: p });
  }

  historyClear(
    appId: string, userId: string, sessionId: string,
  ): Observable<any> {
    const p = new HttpParams()
      .set('app_id', appId)
      .set('user_id', userId)
      .set('session_id', sessionId);
    return this.http.post(`${this.baseUrl}/history/clear`, null, { params: p });
  }

  // ── Models ────────────────────────────────────────

  getMainModels(provider: string): Observable<ModelsResponse> {
    return this.http.get<ModelsResponse>(
      `${this.baseUrl}/models/main/${provider}`,
    );
  }

  getEmbeddingModels(provider: string): Observable<ModelsResponse> {
    return this.http.get<ModelsResponse>(
      `${this.baseUrl}/models/embedding/${provider}`,
    );
  }
}
