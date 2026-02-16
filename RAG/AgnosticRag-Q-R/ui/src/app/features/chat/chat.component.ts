
import { Component } from '@angular/core';
import { RagService } from '../../core/services/rag.service';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';

@Component({
  imports: [CommonModule, FormsModule],
  standalone: true,
  selector: 'app-chat',
  templateUrl: './chat.component.html'
})
export class ChatComponent {

  message = '';
  chatHistory: any[] = [];
  loading = false;

  constructor(private ragService: RagService) {}

  send() {
    if (!this.message) return;

    const userMessage = { role: 'user', content: this.message };
    this.chatHistory.push(userMessage);

    this.loading = true;

    this.ragService.query({ query: this.message }).subscribe(res => {
      this.chatHistory.push({ role: 'bot', content: res.answer });
      this.loading = false;
      this.message = '';
    });
  }
}
