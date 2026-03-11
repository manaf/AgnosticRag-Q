import { Component, OnInit, OnDestroy, ChangeDetectorRef } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs/operators';
import { Subscription } from 'rxjs';
import { RagApiService } from '../../services/rag-api.service';
import { Settings } from '../../models/api.models';

@Component({
  selector: 'app-settings',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './settings.component.html',
  styleUrl: './settings.component.css',
})
export class SettingsComponent implements OnInit, OnDestroy {
  settings: Settings | null = null;
  saving = false;
  statusMessage = '';
  loadError = '';
  providers = ['ollama', 'openai', 'gemini'];
  embeddingProviders = ['ollama', 'openai', 'gemini', 'colpali', 'colqwen'];

  private _settingsSub?: Subscription;

  /** Active tab in the Answer Prompt section: 'text' | 'image' */
  activePromptTab: 'text' | 'image' = 'text';

  get isImageMode(): boolean {
    const p = this.settings?.embedding_provider ?? '';
    return p === 'colpali' || p === 'colqwen';
  }

  // Track which sections are collapsed
  sections: Record<string, boolean> = {
    rag: true,
    chunking: true,
    csv: true,
    prompts: false,
    llm: true,
    image: false,
    environment: true,
    ids: true,
    history: true,
  };

  constructor(private api: RagApiService, private cdr: ChangeDetectorRef) {}

  ngOnInit(): void {
    // Show cached settings immediately to avoid "Loading..." flicker
    this._settingsSub = this.api.settings$.subscribe((s) => {
      if (s && !this.settings) {
        this.settings = { ...s };
        this.cdr.detectChanges();
      }
    });
    this.loadSettings();
  }

  ngOnDestroy(): void {
    this._settingsSub?.unsubscribe();
  }

  loadSettings(): void {
    this.loadError = '';
    this.api.getSettings().subscribe({
      next: (s) => {
        this.settings = { ...s };
        this.api.updateSettingsCache(s);
      },
      error: (err) => {
        this.loadError = `Cannot reach backend: ${err.message || 'Connection refused'}. Make sure the API is running on ${window.location.protocol}//localhost:8000`;
      },
    });
  }

  applySettings(): void {
    if (!this.settings || this.saving) return;
    this.saving = true;
    this.statusMessage = 'Saving...';
    this.api.updateSettings(this.settings).pipe(
      finalize(() => {
        this.saving = false;
        this.cdr.detectChanges();
      }),
    ).subscribe({
      next: (s) => {
        this.settings = { ...s };
        this.api.updateSettingsCache(s);
        this.statusMessage = 'Settings saved.';
      },
      error: (err) => {
        this.statusMessage = `Save failed: ${err.error?.detail || err.message}`;
      },
    });
  }

  resetSettings(): void {
    if (this.saving) return;
    this.saving = true;
    this.statusMessage = 'Resetting...';
    this.api.resetSettings().pipe(
      finalize(() => {
        this.saving = false;
        this.cdr.detectChanges();
      }),
    ).subscribe({
      next: (s) => {
        this.settings = { ...s };
        this.api.updateSettingsCache(s);
        this.statusMessage = 'Settings reset to defaults.';
      },
      error: (err) => {
        this.statusMessage = `Reset failed: ${err.error?.detail || err.message}`;
      },
    });
  }

  pingRedis(): void {
    this.api.health().subscribe({
      next: () => {
        this.statusMessage = 'Redis / API health: OK';
      },
      error: (err) => {
        this.statusMessage = `Health check failed: ${err.message}`;
      },
    });
  }

  toggleSection(key: string): void {
    this.sections[key] = !this.sections[key];
  }
}
