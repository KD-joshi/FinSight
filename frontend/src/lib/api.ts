export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '');

const OPTIONAL_API_KEY = process.env.NEXT_PUBLIC_API_KEY || '';

function buildHeaders(extra?: HeadersInit): HeadersInit {
  const headers: Record<string, string> = {};
  if (OPTIONAL_API_KEY) {
    headers['X-API-Key'] = OPTIONAL_API_KEY;
  }
  if (extra) {
    Object.assign(headers, extra);
  }
  return headers;
}

export function isSafeHttpUrl(url?: string | null): boolean {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

export interface SourceDocument {
  content: string;
  metadata: {
    source?: string;
    source_file?: string;
    title?: string;
    ticker?: string;
    filing_type?: string;
    fiscal_year?: string;
    section_item?: string;
    chunk_index?: number;
    rrf_score?: number;
    trust_tier?: string;
    [key: string]: unknown;
  };
}

export interface Citation {
  citation_id: string;
  chunk_id?: string | null;
  doc_id?: string | null;
  title?: string | null;
  ticker?: string | null;
  filing_type?: string | null;
  fiscal_year?: string | null;
  section?: string | null;
  page_number?: number | null;
  url?: string | null;
  source?: string | null;
  quote_span?: string | null;
  trust_tier?: string | null;
}

export interface ChatApiResponse {
  answer: string;
  sources: SourceDocument[];
  citations: Citation[];
  route?: string | null;
  execution_time_ms?: number | null;
  requires_consent: boolean;
  thread_id?: string | null;
  cached_at?: string | null;
}

export interface SessionInfo {
  thread_id: string;
  last_updated: string;
  message_count: number;
  session_name?: string | null;
}

export interface JobStatus {
  job_id: string;
  thread_id: string;
  filename?: string | null;
  status: 'queued' | 'running' | 'completed' | 'failed' | string;
  chunks_ingested: number;
  error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface PersistedMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: SourceDocument[];
  citations?: Citation[];
  route?: string | null;
  execution_time_ms?: number | null;
  cached_at?: string | null;
  created_at?: string | null;
}

async function parseErrorMessage(res: Response): Promise<string> {
  const data = await res.json().catch(() => null);
  if (data && typeof data === 'object' && 'detail' in data) {
    const detail = (data as { detail: unknown }).detail;
    if (typeof detail === 'string') return detail;
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message?: string; request_id?: string }).message;
      const reqId = (detail as { request_id?: string }).request_id;
      return reqId ? `${msg || 'Request failed'} (ref: ${reqId})` : msg || 'Request failed';
    }
  }
  return `API Error: ${res.status} ${res.statusText}`;
}

export interface StreamHandlers {
  onMeta?: (threadId: string) => void;
  onStage?: (node: string, label: string) => void;
  onToken?: (token: string) => void;
  onDone?: (payload: ChatApiResponse) => void;
  onError?: (message: string) => void;
}

export async function streamChat(
  query: string,
  threadId: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/v1/chat/stream`, {
    method: 'POST',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ query, thread_id: threadId, max_retries: 2 }),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  if (!res.body) {
    throw new Error('Streaming response body unavailable.');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const dispatchBlock = (block: string) => {
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    const parsed = JSON.parse(rawData) as Record<string, unknown>;

    if (eventName === 'meta' && typeof parsed.thread_id === 'string') {
      handlers.onMeta?.(parsed.thread_id);
    } else if (eventName === 'stage') {
      handlers.onStage?.(String(parsed.node ?? ''), String(parsed.label ?? 'Working…'));
    } else if (eventName === 'token' && typeof parsed.text === 'string') {
      handlers.onToken?.(parsed.text);
    } else if (eventName === 'done') {
      handlers.onDone?.(parsed as unknown as ChatApiResponse);
    } else if (eventName === 'error') {
      handlers.onError?.(String(parsed.message ?? 'Internal server error'));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';
    for (const part of parts) {
      if (part.trim()) dispatchBlock(part);
    }
  }
  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}

export async function resumeConsent(
  threadId: string,
  proceed: boolean,
  editedQuery?: string,
  signal?: AbortSignal,
): Promise<ChatApiResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/chat/resume`, {
    method: 'POST',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      thread_id: threadId,
      proceed,
      ...(editedQuery?.trim() ? { edited_query: editedQuery.trim() } : {}),
    }),
    signal,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as ChatApiResponse;
}

export async function uploadDocumentApi(
  file: File,
  threadId: string,
  signal?: AbortSignal,
): Promise<{ job_id: string; thread_id: string; filename: string; status: string }> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('thread_id', threadId);

  const res = await fetch(`${API_BASE_URL}/api/v1/upload`, {
    method: 'POST',
    headers: buildHeaders(),
    body: formData,
    signal,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as { job_id: string; thread_id: string; filename: string; status: string };
}

export async function fetchJobs(threadId?: string): Promise<JobStatus[]> {
  const qs = threadId ? `?thread_id=${encodeURIComponent(threadId)}` : '';
  const res = await fetch(`${API_BASE_URL}/api/v1/jobs${qs}`, {
    headers: buildHeaders(),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as JobStatus[];
}

export async function fetchJobById(jobId: string): Promise<JobStatus> {
  const res = await fetch(`${API_BASE_URL}/api/v1/jobs/${encodeURIComponent(jobId)}`, {
    headers: buildHeaders(),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as JobStatus;
}

export async function fetchSessionsApi(): Promise<SessionInfo[]> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions`, {
    headers: buildHeaders(),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as SessionInfo[];
}

export async function fetchSessionHistoryApi(
  threadId: string,
  signal?: AbortSignal,
): Promise<{ thread_id: string; messages: PersistedMessage[] }> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions/${encodeURIComponent(threadId)}`, {
    headers: buildHeaders(),
    signal,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return (await res.json()) as { thread_id: string; messages: PersistedMessage[] };
}

export async function renameSessionApi(threadId: string, sessionName: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions/${encodeURIComponent(threadId)}`, {
    method: 'PATCH',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ session_name: sessionName }),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
}

export async function deleteSessionApi(threadId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/v1/sessions/${encodeURIComponent(threadId)}`, {
    method: 'DELETE',
    headers: buildHeaders(),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
}
