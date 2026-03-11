import { Component, ElementRef, ViewChild, NgZone, ChangeDetectorRef, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs/operators';
import { RagApiService } from '../../services/rag-api.service';
import { ChatMessage, CollectionInfo, Settings } from '../../models/api.models';

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './chat.component.html',
  styleUrl: './chat.component.css',
})
export class ChatComponent implements OnInit {
  @ViewChild('chatContainer') chatContainer!: ElementRef;
  @ViewChild('fileInput') fileInputRef!: ElementRef<HTMLInputElement>;

  get messages(): ChatMessage[] {
    return this.api.chatMessages;
  }
  queryText = '';
  buildingIndex = false;
  pingingQdrant = false;
  statusMessage = '';
  settings: Settings | null = null;

  /** Proxy to service so loading state survives navigation. */
  get loading(): boolean { return this.api.chatLoading; }
  set loading(v: boolean) { this.api.chatLoading = v; }

  imageResults: any[] = [];

  /** Available Qdrant collections with type/model metadata. */
  collections: CollectionInfo[] = [];
  selectedCollection: CollectionInfo | null = null;
  collectionsLoading = false;

  /** File chosen for image-based search (colpali/colqwen only). */
  attachedImage: File | null = null;
  /** Data-URL preview of the attached image, shown in the input area and user bubble. */
  attachedImagePreview: string | null = null;

  private get abortController(): AbortController | null { return this.api.chatAbortController; }
  private set abortController(v: AbortController | null) { this.api.chatAbortController = v; }

  private static readonly IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif']);

  get isImageMode(): boolean {
    if (this.selectedCollection) {
      return this.selectedCollection.type === 'image';
    }
    return this.api.isImageProvider(this.settings?.embedding_provider ?? '');
  }

  isImageFile(filename: string): boolean {
    const ext = filename?.toLowerCase().slice(filename.lastIndexOf('.'));
    return ChatComponent.IMAGE_EXTS.has(ext);
  }

  getFileName(path: string): string {
    return path?.split(/[\\/]/).pop() ?? path;
  }

  /** Replace absolute file paths in AI answer text with just the filename. */
  cleanContent(text: string): string {
    if (!text) return text;
    return text.replace(/(?:[A-Za-z]:[\\/]|\/)[^\s|"']+/g, (match) => {
      return match.split(/[\\/]/).pop() ?? match;
    });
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
    this.api.settings$.subscribe((s) => {
      this.settings = s;
      // Pre-select the collection that matches the current collection_prefix setting
      if (s && this.collections.length > 0) {
        this._syncSelectedCollection(s.collection_prefix);
      }
    });
    this.loadCollections();
  }

  ngOnInit(): void {
    // When navigating back to chat while a stream is running, refresh the view
    // so the loading indicator appears immediately rather than waiting for the next token.
    if (this.api.chatLoading) {
      this.cdr.detectChanges();
      this.scrollToBottom();
    }
  }

  loadCollections(): void {
    this.collectionsLoading = true;
    const previousName = this.selectedCollection?.name;
    this.api.getCollectionsInfo().subscribe({
      next: (res) => {
        this.collections = res.collections;
        // After refresh: keep the same collection if it still exists,
        // otherwise fall back to matching on settings collection_prefix.
        if (previousName) {
          const same = this.collections.find(c => c.name === previousName);
          if (same) {
            this.selectedCollection = same;
          } else {
            this._syncSelectedCollection(this.settings?.collection_prefix ?? '', true);
          }
        } else {
          // Initial load: silently sync settings to match the collection's provider/model
          this._syncSelectedCollection(this.settings?.collection_prefix ?? '', true);
        }
        this.collectionsLoading = false;
        this.cdr.detectChanges();
      },
      error: () => {
        this.collectionsLoading = false;
        this.cdr.detectChanges();
      },
    });
  }

  private _syncSelectedCollection(prefix: string, silentSync = false): void {
    if (!prefix) return;
    const match = this.collections.find((c) => c.prefix === prefix || c.name === prefix);
    if (!match) return;
    this.selectedCollection = match;

    if (!silentSync) return;
    // On page load: silently patch settings if the collection's provider/model differ
    const needsSync =
      (match.embedding_model && this.settings?.embedding_model !== match.embedding_model) ||
      (match.provider && this.settings?.embedding_provider !== match.provider);
    if (!needsSync) return;

    const patch: Partial<any> = { collection_prefix: match.prefix };
    if (match.embedding_model) patch['embedding_model'] = match.embedding_model;
    if (match.provider) patch['embedding_provider'] = match.provider;
    if (match.type === 'image' && match.muvera !== undefined) {
      patch['enable_muvera_for_multi_vector_image'] = match.muvera;
    }
    this.api.updateSettings(patch).subscribe({
      next: (updated) => this.api.updateSettingsCache(updated),
    });
  }

  /** Called by the select (change) event — looks up the collection by name and delegates. */
  onCollectionChange(event: Event): void {
    const name = (event.target as HTMLSelectElement).value;
    const col = this.collections.find(c => c.name === name);
    if (col) this.selectCollection(col);
  }

  toggleMuvera(event: Event): void {
    const checked = (event.target as HTMLInputElement).checked;
    this.api.updateSettings({ enable_muvera_for_multi_vector_image: checked } as any).subscribe({
      next: (updated) => {
        this.api.updateSettingsCache(updated);
        this.cdr.detectChanges();
      },
    });
  }

  selectCollection(col: CollectionInfo): void {
    this.selectedCollection = col;
    // Clear any attached image when switching to a non-image collection
    if (col.type !== 'image') {
      this.attachedImage = null;
      this.attachedImagePreview = null;
    }

    // Always update collection_prefix.
    // Update embedding_model + provider for every collection type (backend detects provider for all).
    // For image collections also sync the muvera flag.
    const patch: Partial<any> = { collection_prefix: col.prefix };
    if (col.embedding_model) {
      patch['embedding_model'] = col.embedding_model;
    }
    if (col.provider) {
      patch['embedding_provider'] = col.provider;
    }
    if (col.type === 'image' && col.muvera !== undefined) {
      patch['enable_muvera_for_multi_vector_image'] = col.muvera;
    }

    this.statusMessage = `Switching to "${col.name}"…`;
    this.api.updateSettings(patch).subscribe({
      next: (updated) => {
        this.api.updateSettingsCache(updated);
        const modelLabel = col.embedding_model || col.model_slug || col.provider || '?';
        const muvLabel = col.type === 'image' ? `  |  muvera: ${col.muvera ? 'on' : 'off'}` : '';
        this.statusMessage = `Collection: ${col.name}  |  model: ${modelLabel} auto-selected${muvLabel}`;
        this.cdr.detectChanges();
      },
      error: (err) => {
        this.statusMessage = `Failed to switch collection: ${err.error?.detail || err.message}`;
        this.cdr.detectChanges();
      },
    });
  }

  collectionLabel(col: CollectionInfo): string {
    const icon = col.type === 'image' ? '🖼 ' : col.type === 'text' ? '📄 ' : '';
    const pts = col.points_count != null ? ` (${col.points_count})` : '';
    return `${icon}${col.name}${pts}`;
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
