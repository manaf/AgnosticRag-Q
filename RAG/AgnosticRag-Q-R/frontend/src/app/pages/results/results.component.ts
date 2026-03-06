import { Component } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RagApiService } from '../../services/rag-api.service';
import { QueryResponse } from '../../models/api.models';

@Component({
  selector: 'app-results',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './results.component.html',
  styleUrl: './results.component.css',
})
export class ResultsComponent {
  result: QueryResponse | null = null;

  private static readonly IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif']);

  constructor(private api: RagApiService) {
    this.api.lastQueryResult$.subscribe((r) => (this.result = r));
  }

  formatJson(obj: any): string {
    try {
      return JSON.stringify(obj, null, 2);
    } catch {
      return String(obj);
    }
  }

  isImageFile(filename: string): boolean {
    const ext = (filename ?? '').toLowerCase().slice(filename?.lastIndexOf('.') ?? -1);
    return ResultsComponent.IMAGE_EXTS.has(ext);
  }

  getFileName(path: string): string {
    return path?.split(/[\\/]/).pop() ?? path;
  }

  get imageHits(): any[] {
    const all: any[] = this.result?.result?.hits ?? this.result?.result?.selected ?? [];
    return all.filter((h: any) => this.isImageFile(h.source_file ?? ''));
  }
}
