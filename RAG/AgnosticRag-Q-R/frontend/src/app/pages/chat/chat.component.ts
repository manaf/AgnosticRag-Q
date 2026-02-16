import { ChangeDetectorRef, Component, ElementRef, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs/operators';
import { RagApiService } from '../../services/rag-api.service';
import { ChatMessage, Settings } from '../../models/api.models';

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './chat.component.html',
  styleUrl: './chat.component.css',
})
export class ChatComponent {
  @ViewChild('chatContainer') chatContainer!: ElementRef;

  get messages(): ChatMessage[] {
    return this.api.chatMessages;
  }
  queryText = '';
  loading = false;
  buildingIndex = false;
  pingingQdrant = false;
  statusMessage = '';
  settings: Settings | null = null;

  constructor(private api: RagApiService, private cdr: ChangeDetectorRef) {
    this.api.settings$.subscribe((s) => (this.settings = s));
  }

  sendQuery(): void {
    const q = this.queryText.trim();
    if (!q || this.loading) return;

    this.messages.push({
      role: 'user',
      content: q,
      timestamp: new Date().toLocaleTimeString(),
    });
    this.queryText = '';
    this.loading = true;
    this.scrollToBottom();

    const params: any = { query: q };
    if (this.settings) {
      params.app_id = this.settings.app_id;
      params.session_id = this.settings.session_id;
      params.user_id = this.settings.user_id;
    }

    this.api.query(params).pipe(
      finalize(() => {
        this.loading = false;
        this.scrollToBottom();
      })
    ).subscribe({
      next: (res) => {
        const answer = res.result?.answer || res.answer || 'No answer returned.';
        this.messages.push({
          role: 'assistant',
          content: answer,
          timestamp: new Date().toLocaleTimeString(),
        });
        console.log('Query response:', res, new Date().toLocaleTimeString(), this.loading);
        // this.api.setLastQueryResult(res);
        this.loading = false;
        console.log('Query response:', res, new Date().toLocaleTimeString(), this.loading);
        this.cdr.detectChanges();          // ← this usually solves exactly your problem
        this.scrollToBottom();
        this.api.setLastQueryResult(res);
      },
      error: (err) => {
        const detail = err.error?.detail || err.message || 'Query failed';
        this.messages.push({
          role: 'assistant',
          content: `Error: ${detail}`,
          timestamp: new Date().toLocaleTimeString(),
        });
        this.loading = false;
        this.scrollToBottom();
      },
    });
  }

  onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.sendQuery();
    }
  }

  buildIndex(): void {
    this.buildingIndex = true;
    this.statusMessage = 'Building index...';
    this.api.buildIndex()
      .pipe(finalize(() => this.buildingIndex = false))
      .subscribe({
        next: (res) => {
          this.statusMessage = `Index built: ${res.upserted} vectors in "${res.collection}"`;
        },
        error: (err) => {
          this.statusMessage = `Index error: ${err.error?.detail || err.message}`;
        },
      });
  }

  pingQdrant(): void {
    this.pingingQdrant = true;
    this.statusMessage = 'Pinging Qdrant...';
    this.api.pingQdrantWithInfo()
      .pipe(finalize(() => {
        this.pingingQdrant = false;
      }))
      .subscribe({
        next: (res) => {
          this.statusMessage = `Qdrant OK: ${res.collections_info || JSON.stringify(res)}`;
        },
        error: (err) => {
          this.statusMessage = `Qdrant error: ${err.error?.detail || err.message}`;
        },
      });
  }

  private scrollToBottom(): void {
    setTimeout(() => {
      if (this.chatContainer) {
        const el = this.chatContainer.nativeElement;
        el.scrollTop = el.scrollHeight;
      }
    }, 50);
  }
}
