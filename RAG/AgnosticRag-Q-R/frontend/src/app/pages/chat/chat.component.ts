import { Component, ElementRef, ViewChild, NgZone, ChangeDetectorRef } from '@angular/core';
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

  private abortController: AbortController | null = null;

  constructor(
    private api: RagApiService,
    private zone: NgZone,
    private cdr: ChangeDetectorRef,
  ) {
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

    // Create a placeholder assistant message for streaming tokens
    const assistantMsg: ChatMessage = {
      role: 'assistant',
      content: '',
      timestamp: new Date().toLocaleTimeString(),
    };
    this.messages.push(assistantMsg);
    this.scrollToBottom();

    this.abortController = new AbortController();

    this.api.queryStream(
      params,
      (token: string) => {
        this.zone.run(() => {
          assistantMsg.content += token;
          this.cdr.detectChanges();
          this.scrollToBottom();
        });
      },
      this.abortController.signal,
    ).then((res) => {
      this.zone.run(() => {
        // Ensure final answer is complete
        const finalAnswer = res.result?.answer || res.answer || assistantMsg.content;
        if (finalAnswer && finalAnswer !== assistantMsg.content) {
          assistantMsg.content = finalAnswer;
        }
        assistantMsg.timestamp = new Date().toLocaleTimeString();
        this.api.setLastQueryResult(res);
        this.loading = false;
        this.abortController = null;
        this.cdr.detectChanges();
        this.scrollToBottom();
      });
    }).catch((err) => {
      this.zone.run(() => {
        if (err.name === 'AbortError') {
          assistantMsg.content += '\n[Cancelled]';
        } else {
          const detail = err.message || 'Query failed';
          assistantMsg.content = `Error: ${detail}`;
        }
        this.loading = false;
        this.abortController = null;
        this.cdr.detectChanges();
        this.scrollToBottom();
      });
    });
  }

  stopStreaming(): void {
    if (this.abortController) {
      this.abortController.abort();
    }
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
