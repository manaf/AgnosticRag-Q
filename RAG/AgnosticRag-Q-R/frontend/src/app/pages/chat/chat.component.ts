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
  @ViewChild('fileInput') fileInputRef!: ElementRef<HTMLInputElement>;

  get messages(): ChatMessage[] {
    return this.api.chatMessages;
  }
  queryText = '';
  loading = false;
  buildingIndex = false;
  pingingQdrant = false;
  statusMessage = '';
  settings: Settings | null = null;

  imageResults: any[] = [];

  /** File chosen for image-based search (colpali/colqwen only). */
  attachedImage: File | null = null;
  /** Data-URL preview of the attached image, shown in the input area and user bubble. */
  attachedImagePreview: string | null = null;

  private abortController: AbortController | null = null;

  private static readonly IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif']);

  get isImageMode(): boolean {
    return this.api.isImageProvider(this.settings?.embedding_provider ?? '');
  }

  isImageFile(filename: string): boolean {
    const ext = filename?.toLowerCase().slice(filename.lastIndexOf('.'));
    return ChatComponent.IMAGE_EXTS.has(ext);
  }

  getFileName(path: string): string {
    return path?.split(/[\\/]/).pop() ?? path;
  }

  openImage(filename: string): void {
    window.open(this.api.getImageUrl(filename), '_blank');
  }

  onImgError(event: Event): void {
    const img = event.target as HTMLImageElement;
    img.style.display = 'none';
    const thumb = img.parentElement;
    if (thumb) thumb.classList.add('img-fallback');
  }

  constructor(
    public api: RagApiService,
    private zone: NgZone,
    private cdr: ChangeDetectorRef,
  ) {
    this.api.settings$.subscribe((s) => (this.settings = s));
  }

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    this.attachedImage = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      this.zone.run(() => {
        this.attachedImagePreview = e.target?.result as string;
        this.cdr.detectChanges();
      });
    };
    reader.readAsDataURL(file);
    // reset input so the same file can be re-selected
    input.value = '';
  }

  clearAttachment(): void {
    this.attachedImage = null;
    this.attachedImagePreview = null;
  }

  sendQuery(): void {
    const q = this.queryText.trim();
    const imageFile = this.attachedImage;
    if ((!q && !imageFile) || this.loading) return;

    const imagePreview = this.attachedImagePreview;
    this.messages.push({
      role: 'user',
      content: q || '[Image search]',
      timestamp: new Date().toLocaleTimeString(),
      imageAttachment: imagePreview ?? undefined,
    });
    this.queryText = '';
    this.clearAttachment();
    this.loading = true;
    this.scrollToBottom();

    const params: any = { query: q };
    if (this.settings) {
      params.app_id = this.settings.app_id;
      params.session_id = this.settings.session_id;
      params.user_id = this.settings.user_id;
      if (this.settings.enable_muvera_for_multi_vector_image) {
        params.enable_muvera_for_multi_vector_image = true;
      }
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

    const onToken = (token: string) => {
      this.zone.run(() => {
        assistantMsg.content += token;
        this.cdr.detectChanges();
        this.scrollToBottom();
      });
    };

    const streamPromise = imageFile
      ? this.api.queryImageStream(params, imageFile, onToken, this.abortController.signal)
      : this.api.queryStream(params, onToken, this.abortController.signal);

    streamPromise.then((res) => {
      this.zone.run(() => {
        // Ensure final answer is complete
        const finalAnswer = res.result?.answer || res.answer || assistantMsg.content;
        if (finalAnswer && finalAnswer !== assistantMsg.content) {
          assistantMsg.content = finalAnswer;
        }
        assistantMsg.timestamp = new Date().toLocaleTimeString();
        this.api.setLastQueryResult(res);
        // Extract image hits — only keep those within 80% of the top score, store on the message
        const hits: any[] = res.result?.hits ?? res.result?.selected ?? [];
        const imageHits = hits.filter((h: any) => this.isImageFile(h.source_file ?? ''));
        const topScore: number = imageHits.reduce((m: number, h: any) => Math.max(m, h.score ?? 0), 0);
        assistantMsg.imageResults = imageHits.filter((h: any) => (h.score ?? 0) >= topScore * 0.8);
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
      .pipe(finalize(() => {
        this.buildingIndex = false;
        this.cdr.detectChanges();
      }))
      .subscribe({
        next: (res) => {
          this.statusMessage = `Index built: ${res.upserted} vectors in "${res.collection}"`;
          this.cdr.detectChanges();
        },
        error: (err) => {
          this.statusMessage = `Index error: ${err.error?.detail || err.message}`;
          this.cdr.detectChanges();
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
