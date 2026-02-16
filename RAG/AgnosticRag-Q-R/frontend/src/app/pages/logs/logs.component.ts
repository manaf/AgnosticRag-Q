import { Component, ElementRef, OnDestroy, OnInit, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RagApiService } from '../../services/rag-api.service';
import { Subscription, interval, switchMap } from 'rxjs';

@Component({
  selector: 'app-logs',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './logs.component.html',
})
export class LogsComponent implements OnInit, OnDestroy {
  @ViewChild('logsContainer') logsContainer!: ElementRef;

  logs: string[] = [];
  private pollSub?: Subscription;

  constructor(private api: RagApiService) {}

  ngOnInit(): void {
    this.fetchLogs();
    this.pollSub = interval(5000)
      .pipe(switchMap(() => this.api.getLogs(200)))
      .subscribe({
        next: (data) => this.handleLogs(data),
      });
  }

  ngOnDestroy(): void {
    this.pollSub?.unsubscribe();
  }

  fetchLogs(): void {
    this.api.getLogs(200).subscribe({
      next: (data) => this.handleLogs(data),
    });
  }

  clearLogs(): void {
    this.api.clearLogs().subscribe({
      next: () => {
        this.logs = [];
      },
    });
  }

  private handleLogs(data: any): void {
    if (Array.isArray(data)) {
      this.logs = data.map((entry: any) =>
        typeof entry === 'string' ? entry : JSON.stringify(entry),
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
