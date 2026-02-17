// import { Component } from '@angular/core';
// import { HttpClient, HttpClientModule } from '@angular/common/http';
// import { FormsModule } from '@angular/forms';
// import { CommonModule } from '@angular/common';

// @Component({
//   standalone: true,
//   imports: [FormsModule, HttpClientModule, CommonModule],
//   selector: 'app-root',
//   templateUrl: './app.component.html'
// })
// export class AppComponent {
//   query = '';
//   response = '';

//   constructor(private http: HttpClient) {}

//   ask() {
//     this.http.post<any>('http://localhost:8000/query', { query: this.query })
//       .subscribe(res => {
//         this.response = JSON.stringify(res);
//       });
//   }
// }


// // src/app/app.component.ts
// import { Component, signal, computed } from '@angular/core';
// import { HttpClient, HttpClientModule } from '@angular/common/http';
// import { FormsModule } from '@angular/forms';
// import { CommonModule } from '@angular/common';
// import { ReplaceNewlinesPipe } from './nl2br.pipe';

// interface ChatMessage {
//   role: 'user' | 'assistant';
//   content: string;
//   timestamp?: Date;   // optional, for nicer display
// }

// @Component({
//   selector: 'app-root',
//   standalone: true,
//   imports: [CommonModule, FormsModule, HttpClientModule, ReplaceNewlinesPipe],
//   templateUrl: './app.component.html',
//   // styleUrls: ['./app.component.css']   // add if you want custom styles
// })
// export class AppComponent {
//   // Reactive state with Signals
//   question = signal('');                    // current input
//   messages = signal<ChatMessage[]>([]);     // chat history / log

//   // Optional: computed value for easier template access (read-only view)
//   chatLog = computed(() => this.messages());

//   loading = signal(false);                  // show spinner while waiting

//   constructor(private http: HttpClient) {}

//   async ask() {
//     const currentQuestion = this.question().trim();
//     if (!currentQuestion) return;

//     // Add user message to log immediately (optimistic UI)
//     this.messages.update(msgs => [
//       ...msgs,
//       { role: 'user', content: currentQuestion, timestamp: new Date() }
//     ]);

//     // Clear input
//     this.question.set('');

//     // Show loading
//     this.loading.set(true);

//     try {
//       const res = await this.http.post<any>('http://localhost:8000/query', {
//         query: currentQuestion
//       }).toPromise();   // or use .subscribe() if you prefer observables

//       // Add assistant response
//       this.messages.update(msgs => [
//         ...msgs,
//         { role: 'assistant', content: res.answer ?? JSON.stringify(res), timestamp: new Date() }
//       ]);
//     } catch (err) {
//       console.error('Query failed', err);
//       this.messages.update(msgs => [
//         ...msgs,
//         { role: 'assistant', content: 'Error: Could not get response', timestamp: new Date() }
//       ]);
//     } finally {
//       this.loading.set(false);
//     }
//   }

//   // Optional: clear chat history
//   clearChat() {
//     this.messages.set([]);
//   }
// }


// // src/app/app.component.ts
// import { Component, signal, computed } from '@angular/core';
// import { HttpClient, HttpClientModule } from '@angular/common/http';
// import { FormsModule } from '@angular/forms';
// import { CommonModule } from '@angular/common';
// import { ReplaceNewlinesPipe } from './nl2br.pipe';   // keep if you have it

// interface ChatMessage {
//   role: 'user' | 'assistant';
//   content: string;
//   timestamp?: Date;
// }

// type View = 'chat' | 'logs' | 'settings' | 'results';

// @Component({
//   selector: 'app-root',
//   standalone: true,
//   imports: [CommonModule, FormsModule, HttpClientModule, ReplaceNewlinesPipe],
//   templateUrl: './app.component.html',
//   styleUrls: ['./app.component.css']
// })
// export class AppComponent {
//   // Navigation
//   currentView = signal<View>('chat');
//   sidebarOpen = signal(true);           // starts open on desktop

//   // Chat
//   question = signal('');
//   messages = signal<ChatMessage[]>([]);
//   chatLog = computed(() => this.messages());
//   loading = signal(false);

//   // Placeholder content for other views
//   logs = signal<string[]>([
//     '[2026-02-16 13:36:22] → Query received: "Who is Asil?"',
//     '[2026-02-16 13:36:45] → Retrieved 4 relevant chunks (score > 0.78)',
//     '[2026-02-16 13:36:58] → LLM response generated in 1.4s',
//     '[2026-02-16 14:19:03] → Vector store query latency: 187ms'
//   ]);

//   resultsHistory = signal<any[]>([
//     { query: "Who is Asil?", answer: "Asil is Samer's child...", timestamp: new Date() },
//     { query: "his Father ?", answer: "Asil's father is Samer.", timestamp: new Date() }
//   ]);

//   settings = signal({
//     theme: 'light',
//     temperature: 0.7,
//     maxTokens: 2048,
//     model: 'llama-3.1-70b'
//   });

//   constructor(private http: HttpClient) {}

//   async ask() {
//     const q = this.question().trim();
//     if (!q) return;

//     this.messages.update(m => [...m, { role: 'user', content: q, timestamp: new Date() }]);
//     this.question.set('');
//     this.loading.set(true);

//     try {
//       const res = await this.http.post<any>('http://localhost:8000/query', { query: q }).toPromise();
//       const answer = res.answer ?? JSON.stringify(res);
//       this.messages.update(m => [...m, { role: 'assistant', content: answer, timestamp: new Date() }]);
//     } catch (err) {
//       this.messages.update(m => [...m, { role: 'assistant', content: 'Error: ' + (err as any).message, timestamp: new Date() }]);
//     } finally {
//       this.loading.set(false);
//     }
//   }

//   clearChat() {
//     this.messages.set([]);
//   }

//   toggleSidebar() {
//     this.sidebarOpen.update(v => !v);
//   }
// }

// src/app/app.component.ts
import { Component, signal, computed } from '@angular/core';
import { HttpClient, HttpClientModule } from '@angular/common/http';
import { FormsModule } from '@angular/forms';
import { CommonModule } from '@angular/common';
import { ReplaceNewlinesPipe } from './nl2br.pipe';   // keep if you have it

interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp?: Date;
}

type View = 'chat' | 'logs' | 'settings' | 'results';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule, HttpClientModule, ReplaceNewlinesPipe],
  templateUrl: './app.component.html',
  styleUrls: ['./app.component.css']
})
export class AppComponent {
  // Navigation
  currentView = signal<View>('chat');
  sidebarOpen = signal(true);           // starts open on desktop

  // Chat
  question = signal('');
  messages = signal<ChatMessage[]>([]);
  chatLog = computed(() => this.messages());
  loading = signal(false);

  // Placeholder content for other views
  logs = signal<string[]>([
    '[2026-02-16 13:36:22] → Query received: "Who is Asil?"',
    '[2026-02-16 13:36:45] → Retrieved 4 relevant chunks (score > 0.78)',
    '[2026-02-16 13:36:58] → LLM response generated in 1.4s',
    '[2026-02-16 14:19:03] → Vector store query latency: 187ms'
  ]);

  resultsHistory = signal<any[]>([
    { query: "Who is Asil?", answer: "Asil is Samer's child...", timestamp: new Date() },
    { query: "his Father ?", answer: "Asil's father is Samer.", timestamp: new Date() }
  ]);

  settings = signal({
    theme: 'light',
    temperature: 0.7,
    maxTokens: 2048,
    model: 'llama-3.1-70b'
  });

  constructor(private http: HttpClient) {}

  async ask() {
    const q = this.question().trim();
    if (!q) return;

    this.messages.update(m => [...m, { role: 'user', content: q, timestamp: new Date() }]);
    this.question.set('');
    this.loading.set(true);

    // Add an empty assistant message that we'll stream into
    const assistantMsg: ChatMessage = { role: 'assistant', content: '', timestamp: new Date() };
    this.messages.update(m => [...m, assistantMsg]);

    try {
      const response = await fetch('http://localhost:8000/query_stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        let eventType = '';
        for (const line of lines) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7).trim();
          } else if (line.startsWith('data: ')) {
            const jsonStr = line.slice(6);
            try {
              const parsed = JSON.parse(jsonStr);
              if (eventType === 'token' && parsed.t) {
                assistantMsg.content += parsed.t;
                // Trigger change detection by replacing the array
                this.messages.update(m => [...m]);
              }
            } catch { /* skip malformed JSON */ }
          }
        }
      }
    } catch (err) {
      const msgs = this.messages();
      const last = msgs[msgs.length - 1];
      if (last && last.role === 'assistant' && !last.content) {
        last.content = 'Error: ' + (err as any).message;
        this.messages.update(m => [...m]);
      }
    } finally {
      this.loading.set(false);
    }
  }

  clearChat() {
    this.messages.set([]);
  }

  toggleSidebar() {
    this.sidebarOpen.update(v => !v);
  }
}