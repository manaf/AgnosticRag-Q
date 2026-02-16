import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RagApiService } from '../../services/rag-api.service';
import { Settings, HistoryTurn } from '../../models/api.models';

@Component({
  selector: 'app-history',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './history.component.html',
})
export class HistoryComponent implements OnInit {
  turns: HistoryTurn[] = [];
  loading = false;
  settings: Settings | null = null;

  constructor(private api: RagApiService) {
    this.api.settings$.subscribe((s) => (this.settings = s));
  }

  ngOnInit(): void {
    this.refresh();
  }

  refresh(): void {
    if (!this.settings) return;
    this.loading = true;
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
        error: () => {
          this.turns = [];
          this.loading = false;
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
