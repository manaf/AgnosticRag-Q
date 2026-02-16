
import { Component, OnInit } from '@angular/core';
import { RagService } from '../../core/services/rag.service';
import { CommonModule } from '@angular/common';

@Component({
  standalone: true,
  imports: [CommonModule],
  selector: 'app-history',
  template: `
  <div style="padding:20px">
    <h2>History</h2>
    <pre>{{history | json}}</pre>
  </div>`
})
export class HistoryComponent implements OnInit {

  history: any;

  constructor(private ragService: RagService) {}

  ngOnInit() {
    this.ragService.getHistory().subscribe(data => this.history = data);
  }
}
