import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RagApiService } from '../../services/rag-api.service';
import { Settings, HistoryTurn } from '../../models/api.models';
import { filter, take } from 'rxjs/operators';

@Component({
  selector: 'app-history',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './history.component.html',
  styleUrl: './history.component.css',
})
export class HistoryComponent implements OnInit {
  turns: HistoryTurn[] = [];
  loading = false;
  settings: Settings | null = null;
  errorMessage = '';

  constructor(private api: RagApiService) {
    this.api.settings$.subscribe((s) => (this.settings = s));
  }

  ngOnInit(): void {
    // If settings are already cached, refresh immediately
    if (this.settings) {
      this.refresh();
      return;
    }
    // Otherwise, load settings first then refresh
    this.loading = true;
    this.api.getSettings().subscribe({
      next: (s) => {
        this.settings = s;
        this.api.updateSettingsCache(s);
        this.refresh();
      },
      error: (err) => {
        this.loading = false;
        this.errorMessage = `Failed to load settings: ${err.message}`;
      },
    });
  }

  refresh(): void {
    if (!this.settings) return;
    this.loading = true;
    this.errorMessage = '';
    this.api
      .historyLast(
        this.settings.app_id,
        this.settings.user_id,
        this.settings.session_id,
        this.settings.history_turns || 10,
      )
      .subscribe({
        next: (res) => {
          this.turns = res.items || [];
          this.loading = false;
        },
        error: (err) => {
          this.turns = [];
          this.loading = false;
          this.errorMessage = `Failed to load history: ${err.error?.detail || err.message}`;
        },
      });
  }

  clearHistory(): void {
    if (!this.settings) return;
    this.api
      .historyClear(
        this.settings.app_id,
        this.settings.user_id,
        this.settings.session_id,
      )
      .subscribe({
        next: () => {
          this.turns = [];
        },
      });
  }
}
