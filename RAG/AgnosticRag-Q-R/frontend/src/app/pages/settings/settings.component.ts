import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RagApiService } from '../../services/rag-api.service';
import { Settings } from '../../models/api.models';

@Component({
  selector: 'app-settings',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './settings.component.html',
  styleUrl: './settings.component.css',
})
export class SettingsComponent implements OnInit {
  settings: Settings | null = null;
  saving = false;
  statusMessage = '';
  providers = ['ollama', 'openai', 'gemini'];

  // Track which sections are collapsed
  sections: Record<string, boolean> = {
    rag: true,
    chunking: true,
    csv: true,
    prompts: false,
    llm: true,
    environment: true,
    ids: true,
    history: true,
  };

  constructor(private api: RagApiService) {}

  ngOnInit(): void {
    // Show cached settings immediately to avoid "Loading..." flicker
    this.api.settings$.subscribe((s) => {
      if (s && !this.settings) {
        this.settings = { ...s };
      }
    });
    this.loadSettings();
  }

  loadSettings(): void {
    this.api.getSettings().subscribe({
      next: (s) => {
        this.settings = { ...s };
        this.api.updateSettingsCache(s);
      },
      error: (err) => {
        this.statusMessage = `Failed to load settings: ${err.message}`;
      },
    });
  }

  applySettings(): void {
    if (!this.settings || this.saving) return;
    this.saving = true;
    this.statusMessage = 'Saving...';
    this.api.updateSettings(this.settings).subscribe({
      next: (s) => {
        this.settings = { ...s };
        this.api.updateSettingsCache(s);
        this.statusMessage = 'Settings saved.';
        this.saving = false;
      },
      error: (err) => {
        this.statusMessage = `Save failed: ${err.error?.detail || err.message}`;
        this.saving = false;
      },
    });
  }

  resetSettings(): void {
    if (this.saving) return;
    this.saving = true;
    this.statusMessage = 'Resetting...';
    this.api.resetSettings().subscribe({
      next: (s) => {
        this.settings = { ...s };
        this.api.updateSettingsCache(s);
        this.statusMessage = 'Settings reset to defaults.';
        this.saving = false;
      },
      error: (err) => {
        this.statusMessage = `Reset failed: ${err.error?.detail || err.message}`;
        this.saving = false;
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
