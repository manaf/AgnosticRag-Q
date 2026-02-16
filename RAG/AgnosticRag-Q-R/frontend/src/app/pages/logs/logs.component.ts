import { Component, ElementRef, OnDestroy, OnInit, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RagApiService } from '../../services/rag-api.service';
import { Subscription, interval, switchMap } from 'rxjs';

@Component({
  selector: 'app-logs',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './logs.component.html',
  styleUrl: './logs.component.css',
})
export class LogsComponent implements OnInit, OnDestroy {
  @ViewChild('logsContainer') logsContainer!: ElementRef;

  logs: string[] = [];
  errorMessage = '';
  private pollSub?: Subscription;

  constructor(private api: RagApiService) {}

  ngOnInit(): void {
    this.fetchLogs();
    this.pollSub = interval(5000)
      .pipe(switchMap(() => this.api.getLogs(200)))
      .subscribe({
        next: (data) => {
          this.errorMessage = '';
          this.handleLogs(data);
        },
        error: (err) => {
          this.errorMessage = `Polling failed: ${err.error?.detail || err.message}`;
        },
      });
  }

  ngOnDestroy(): void {
    this.pollSub?.unsubscribe();
  }

  fetchLogs(): void {
    this.errorMessage = '';
    this.api.getLogs(200).subscribe({
      next: (data) => this.handleLogs(data),
      error: (err) => {
        this.errorMessage = `Failed to load logs: ${err.error?.detail || err.message}`;
      },
    });
  }

  clearLogs(): void {
    this.api.clearLogs().subscribe({
      next: () => {
        this.logs = [];
        this.errorMessage = '';
      },
    });
  }

  private handleLogs(data: any): void {
    const items = Array.isArray(data) ? data : data?.items;
    if (Array.isArray(items)) {
      this.logs = items.map((entry: any) =>
        typeof entry === 'string' ? entry : (entry.line || JSON.stringify(entry)),
      );
    }
    this.scrollToBottom();
  }

  private scrollToBottom(): void {
    setTimeout(() => {
      if (this.logsContainer) {
        const el = this.logsContainer.nativeElement;
        el.scrollTop = el.scrollHeight;
      }
    }, 50);
  }
}
