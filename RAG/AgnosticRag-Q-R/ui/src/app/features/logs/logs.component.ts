
import { Component, OnInit } from '@angular/core';
import { RagService } from '../../core/services/rag.service';
import { CommonModule } from '@angular/common';

@Component({
  standalone: true,
  imports: [CommonModule],
  selector: 'app-logs',
  template: `
  <div style="padding:20px">
    <h2>Logs</h2>
    <pre>{{logs | json}}</pre>
  </div>`
})
export class LogsComponent implements OnInit {

  logs: any;

  constructor(private ragService: RagService) {}

  ngOnInit() {
    this.ragService.getLogs().subscribe(data => this.logs = data);
  }
}
