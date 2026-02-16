
import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { QueryRequest, QueryResponse } from '../models/query.model';

@Injectable({ providedIn: 'root' })
export class RagService {

  private apiUrl = 'http://localhost:8000';

  constructor(private http: HttpClient) {}

  query(request: QueryRequest): Observable<QueryResponse> {
    return this.http.post<QueryResponse>(`${this.apiUrl}/query`, request);
  }

  getLogs(): Observable<any> {
    return this.http.get(`${this.apiUrl}/logs`);
  }

  getHistory(): Observable<any> {
    return this.http.get(`${this.apiUrl}/history`);
  }
}
