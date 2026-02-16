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

  constructor(private api: RagApiService, public theme: ThemeService) {}

  ngOnInit(): void {
    // Use cached settings immediately if available
    this.api.settings$.subscribe((s) => {
      if (s && !this.settings) {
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

  loadModels(role: string, provider: string): void {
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
    this.api.updateSettings({ [key]: model } as any).subscribe((s) => {
      this.settings = s;
      this.api.updateSettingsCache(s);
    });
  }
}
