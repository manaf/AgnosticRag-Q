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
} from '../models/api.models';

@Injectable({ providedIn: 'root' })
export class RagApiService {
  private baseUrl = environment.apiBaseUrl;

  /** Stores the last full query response so the Results page can display it. */
  private lastQueryResult = new BehaviorSubject<QueryResponse | null>(null);
  lastQueryResult$ = this.lastQueryResult.asObservable();

  /** Persists chat messages across navigation. */
  chatMessages: ChatMessage[] = [];

  /** Cached settings (loaded once, updated on apply/reset). */
  private settingsCache = new BehaviorSubject<Settings | null>(null);
  settings$ = this.settingsCache.asObservable();

  constructor(private http: HttpClient) {}

  setLastQueryResult(result: QueryResponse): void {
    this.lastQueryResult.next(result);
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

  // ── Index ─────────────────────────────────────────

  buildIndex(params?: BuildIndexParams): Observable<any> {
    return this.http.post(`${this.baseUrl}/index/build`, params || {});
  }

  // ── Query ─────────────────────────────────────────

  query(params: QueryParams): Observable<QueryResponse> {
    return this.http.post<QueryResponse>(`${this.baseUrl}/query`, params);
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
