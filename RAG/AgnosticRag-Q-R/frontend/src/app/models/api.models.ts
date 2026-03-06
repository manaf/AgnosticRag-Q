export interface Settings {
  qdrant_url: string;
  collection_prefix: string;
  topk_retrieve: number;
  topk_use: number;
  enable_rerank: boolean;
  text_group_lines: number;
  txt_chunk_chars: number;
  txt_overlap: number;
  batch_size: number;
  is_paragraph_enable: boolean;
  paragraph_end_str: string;
  include_marker: boolean;
  marker_contains: boolean;
  enable_structured_csv_lookup: boolean;
  enable_exact_filter_first: boolean;
  enable_qdrant_hybrid_search_csv: boolean;
  docs_dir: string;
  rerank_prompt_template: string;
  answer_prompt_template: string;
  answer_prompt_template_text: string;
  answer_prompt_template_image: string;
  translate_prompt_template: string;
  enable_auto_translate: boolean;
  rewrite_prompt_template: string;
  enable_rewrite: boolean;
  embedding_model: string;
  main_model: string;
  translate_model: string;
  rewrite_model: string;
  main_provider: string;
  embedding_provider: string;
  translate_provider: string;
  rewrite_provider: string;
  env_path: string;
  redis_url: string;
  redis_store: string;
  redis_prefix: string;
  app_id: string;
  session_id: string;
  user_id: string;
  history_turns: number;
  history_rewrite_turns: number;
  history_max_turns: number;
  history_ttl_seconds: number;
  enable_muvera_for_multi_vector_image: boolean;
}

export interface QueryParams {
  query: string;
  app_id?: string;
  session_id?: string;
  user_id?: string;
  history_turns?: number;
  history_rewrite_turns?: number;
  history_max_turns?: number;
  history_ttl_seconds?: number;
  topk_retrieve?: number;
  topk_use?: number;
  enable_rerank?: boolean;
  is_paragraph_enable?: boolean;
  paragraph_end_str?: string;
  include_marker?: boolean;
  marker_contains?: boolean;
  enable_structured_csv_lookup?: boolean;
  enable_exact_filter_first?: boolean;
  enable_qdrant_hybrid_search_csv?: boolean;
  collection_prefix?: string;
  answer_prompt_template?: string;
  enable_rewrite?: boolean;
  enable_muvera_for_multi_vector_image?: boolean;
}

export interface QueryResponse {
  ts: string;
  query: string;
  answer: string;
  settings: { topk_retrieve: number; topk_use: number; enable_rerank: boolean };
  provider: { main: string; embedding: string; translate: string; rewrite: string };
  models: { main: string; embedding: string; translate: string; rewrite: string };
  Ids: { app_id: string; user_id: string; session_id: string };
  result: any;
  enable_auto_translate: boolean;
  enable_rewrite: boolean;
  rewrite_query: string;
  history_used: number;
  history_rewrite_used: number;
  history_block: string;
  history_rewrite_block: string;
  needs_history: boolean;
  text_paragraph: {
    is_enable: boolean;
    paragraph_end_str: string;
    include_marker: boolean;
    marker_contains: boolean;
  };
  enable_structured_csv_lookup: boolean;
  enable_exact_filter_first: boolean;
  enable_qdrant_hybrid_search_csv: boolean;
  enable_muvera_for_multi_vector_image?: boolean;
}

export interface BuildIndexParams {
  docs_dir?: string;
  batch_size?: number;
  txt_chunk_chars?: number;
  txt_overlap?: number;
  group_lines?: number;
  is_paragraph_enable?: boolean;
  paragraph_end_str?: string;
  include_marker?: boolean;
  marker_contains?: boolean;
  enable_structured_csv_lookup?: boolean;
  enable_exact_filter_first?: boolean;
  enable_qdrant_hybrid_search_csv?: boolean;
  collection_prefix?: string;
  enable_muvera_for_multi_vector_image?: boolean;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  imageResults?: any[];
  imageAttachment?: string; // data URL of image attached by the user
}

export interface HistoryTurn {
  ts: string;
  question: string;
  answer: string;
}

export interface ModelsResponse {
  provider: string;
  models: string[];
}

export interface CollectionInfo {
  name: string;
  prefix: string;
  model_slug: string;
  type: 'image' | 'text' | 'unknown';
  provider: string;         // 'colpali' | 'colqwen' | '' for text
  muvera?: boolean;
  dim?: number;
  mode?: string;            // 'dense' | 'hybrid' for text collections
  embedding_model?: string; // exact model name read from a sample point payload
  points_count?: number;
}
