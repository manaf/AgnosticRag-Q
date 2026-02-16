// import { platformBrowserDynamic } from '@angular/platform-browser-dynamic';
// import { AppModule } from './app/app.module';
// import { AppComponent } from './app/app.component';
// import { platformBrowser } from '@angular/platform-browser';

// platformBrowser().bootstrapModule(AppComponent)
//   .catch(err => console.error(err));


// src/main.ts
import 'zone.js';
import { bootstrapApplication } from '@angular/platform-browser';   // ← correct import
import { AppComponent } from './app/app.component';
// import { AppComponent } from './app/app.component';
// import { AppComponent } from './app/app.component';                 // your standalone root component
// import { provideZonelessChangeDetection } from '@angular/core';
// import { AppComponent } from './app/app.component';

bootstrapApplication(AppComponent)
  .catch(err => console.error(err));

// bootstrapApplication(AppComponent, {
//   providers: [
//     provideZonelessChangeDetection()   // ← enables zoneless mode
//   ]
// })
// .catch(err => console.error(err));