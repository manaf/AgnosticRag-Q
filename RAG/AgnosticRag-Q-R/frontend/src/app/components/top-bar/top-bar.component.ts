import { Component, OnInit, OnDestroy, ChangeDetectorRef } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';
import { RagApiService } from '../../services/rag-api.service';
import { ThemeService } from '../../services/theme.service';
import { Settings } from '../../models/api.models';

@Component({
  selector: 'app-top-bar',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './top-bar.component.html',
  styleUrl: './top-bar.component.css',
})
export class TopBarComponent implements OnInit, OnDestroy {
  settings: Settings | null = null;

  embeddingModels: string[] = [];
  mainModels: string[] = [];
  translateModels: string[] = [];
  rewriteModels: string[] = [];

  providers = ['ollama', 'openai', 'gemini'];
  embeddingProviders = ['ollama', 'openai', 'gemini', 'colpali', 'colqwen'];

  private _sub?: Subscription;

  get isImageMode(): boolean {
    return this.api.isImageProvider(this.settings?.embedding_provider ?? '');
  }

  constructor(private api: RagApiService, public theme: ThemeService, private cdr: ChangeDetectorRef) {}

  ngOnInit(): void {
    // Subscribe to settings changes (covers cache hit + live updates from other components)
    this._sub = this.api.settings$.subscribe((s) => {
      if (s) {
        this.settings = s;
        this.loadModels('embedding', s.embedding_provider);
        this.loadModels('main', s.main_provider);
        this.loadModels('translate', s.translate_provider);
        this.loadModels('rewrite', s.rewrite_provider);
      }
    });
    // Always fetch fresh settings from backend
    this.api.getSettings().subscribe((s) => {
      this.settings = s;
      this.api.updateSettingsCache(s);
    });
  }

  ngOnDestroy(): void {
    this._sub?.unsubscribe();
  }

  /** Hardcoded model lists for image providers (no server-side listing needed). */
  private static readonly IMAGE_MODELS: Record<string, string[]> = {
    colpali: ['vidore/colpali-v1.3', 'vidore/colpali-v1.2'],
    colqwen: ['vidore/colqwen2.5-v0.2', 'vidore/colqwen2-v1.0'],
  };

  loadModels(role: string, provider: string): void {
    // For image embedding providers, use hardcoded model lists
    if (role === 'embedding' && TopBarComponent.IMAGE_MODELS[provider]) {
      this.embeddingModels = TopBarComponent.IMAGE_MODELS[provider];
      this.cdr.detectChanges();
      return;
    }

    const isEmbedding = role === 'embedding';
    const call = isEmbedding
      ? this.api.getEmbeddingModels(provider)
      : this.api.getMainModels(provider);

    call.subscribe({
      next: (res) => {
        let list = res.models || [];
        // Ensure the currently selected model is always in the list
        const current = this._currentModelForRole(role);
        if (current && !list.includes(current)) {
          list = [current, ...list];
        }
        if (role === 'embedding') this.embeddingModels = list;
        else if (role === 'main') this.mainModels = list;
        else if (role === 'translate') this.translateModels = list;
        else if (role === 'rewrite') this.rewriteModels = list;
        this.cdr.detectChanges();
      },
      error: () => {
        // If fetching fails, at least show the currently selected model
        const current = this._currentModelForRole(role);
        const fallback = current ? [current] : [];
        if (role === 'embedding') this.embeddingModels = fallback;
        else if (role === 'main') this.mainModels = fallback;
        else if (role === 'translate') this.translateModels = fallback;
        else if (role === 'rewrite') this.rewriteModels = fallback;
        this.cdr.detectChanges();
      },
    });
  }

  private _currentModelForRole(role: string): string {
    if (!this.settings) return '';
    if (role === 'embedding') return this.settings.embedding_model || '';
    if (role === 'main') return this.settings.main_model || '';
    if (role === 'translate') return (this.settings as any).translate_model || '';
    if (role === 'rewrite') return (this.settings as any).rewrite_model || '';
    return '';
  }

  onProviderChange(role: string, provider: string): void {
    if (!this.settings) return;
    const key = `${role}_provider` as keyof Settings;
    (this.settings as any)[key] = provider;
    this.loadModels(role, provider);
    this.api.updateSettings({ [key]: provider } as any).subscribe((s) => {
      this.settings = s;
      this.api.updateSettingsCache(s);
    });
  }

  onModelChange(role: string, model: string): void {
    if (!this.settings) return;
    const key = `${role}_model` as keyof Settings;
    (this.settings as any)[key] = model;

    // Auto-detect provider for image embedding models (ColPali / ColQwen)
    if (role === 'embedding') {
      const detected = this.api.detectEmbeddingProvider(model);
      if (detected && detected !== this.settings.embedding_provider) {
        this.onProviderChange('embedding', detected);
        return; // onProviderChange already calls updateSettings
      }
    }

    this.api.updateSettings({ [key]: model } as any).subscribe((s) => {
      this.settings = s;
      this.api.updateSettingsCache(s);
    });
  }
}
