import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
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
export class TopBarComponent implements OnInit {
  settings: Settings | null = null;

  embeddingModels: string[] = [];
  mainModels: string[] = [];
  translateModels: string[] = [];
  rewriteModels: string[] = [];

  providers = ['ollama', 'openai', 'gemini'];
  embeddingProviders = ['ollama', 'openai', 'gemini', 'colpali', 'colqwen'];

  get isImageMode(): boolean {
    return this.api.isImageProvider(this.settings?.embedding_provider ?? '');
  }

  constructor(private api: RagApiService, public theme: ThemeService) {}

  ngOnInit(): void {
    // Use cached settings immediately if available
    this.api.settings$.subscribe((s) => {
      if (s) {
        this.settings = s;
        this.loadModels('embedding', s.embedding_provider);
        this.loadModels('main', s.main_provider);
        this.loadModels('translate', s.translate_provider);
        this.loadModels('rewrite', s.rewrite_provider);
      }
    });
    // Always fetch fresh settings
    this.api.getSettings().subscribe((s) => {
      this.settings = s;
      this.api.updateSettingsCache(s);
      this.loadModels('embedding', s.embedding_provider);
      this.loadModels('main', s.main_provider);
      this.loadModels('translate', s.translate_provider);
      this.loadModels('rewrite', s.rewrite_provider);
    });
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
      return;
    }

    const isEmbedding = role === 'embedding';
    const call = isEmbedding
      ? this.api.getEmbeddingModels(provider)
      : this.api.getMainModels(provider);

    call.subscribe({
      next: (res) => {
        const list = res.models || [];
        if (role === 'embedding') this.embeddingModels = list;
        else if (role === 'main') this.mainModels = list;
        else if (role === 'translate') this.translateModels = list;
        else if (role === 'rewrite') this.rewriteModels = list;
      },
      error: () => {
        // If fetching fails, keep empty list
      },
    });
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
