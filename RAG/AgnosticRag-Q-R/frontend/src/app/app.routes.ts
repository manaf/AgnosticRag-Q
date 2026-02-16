import { Routes } from '@angular/router';
import { ChatComponent } from './pages/chat/chat.component';
import { ResultsComponent } from './pages/results/results.component';
import { LogsComponent } from './pages/logs/logs.component';
import { HistoryComponent } from './pages/history/history.component';
import { SettingsComponent } from './pages/settings/settings.component';

export const routes: Routes = [
  { path: '', redirectTo: 'chat', pathMatch: 'full' },
  { path: 'chat', component: ChatComponent },
  { path: 'results', component: ResultsComponent },
  { path: 'logs', component: LogsComponent },
  { path: 'history', component: HistoryComponent },
  { path: 'settings', component: SettingsComponent },
];
