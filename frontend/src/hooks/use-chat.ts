import { useState, useCallback, useRef } from 'react';
import {
  Citation,
  JobStatus,
  SessionInfo,
  SourceDocument,
  deleteSessionApi,
  fetchJobById,
  fetchJobs,
  fetchSessionHistoryApi,
  fetchSessionsApi,
  renameSessionApi,
  resumeConsent,
  streamChat,
  uploadDocumentApi,
} from '@/lib/api';

export type Source = SourceDocument;
export type { Citation, JobStatus, SessionInfo };

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: SourceDocument[];
  citations?: Citation[];
  route?: string | null;
  executionTimeMs?: number | null;
  cachedAt?: string | null;
  requiresConsent?: boolean;
  consentResolved?: 'proceeded' | 'cancelled';
  isStreaming?: boolean;
}

function makeUuid(): string {
  return typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
        const r = (Math.random() * 16) | 0;
        const v = c === 'x' ? r : (r & 0x3) | 0x8;
        return v.toString(16);
      });
}

export function useChat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [sessions, setSessions] = useState<SessionInfo[]>([]);
  const [jobs, setJobs] = useState<JobStatus[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [activeStage, setActiveStage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [threadId, setThreadId] = useState<string>(() => makeUuid());

  const threadIdRef = useRef<string>(threadId);
  const abortControllerRef = useRef<AbortController | null>(null);

  const setActiveThread = useCallback((id: string) => {
    threadIdRef.current = id;
    setThreadId(id);
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await fetchSessionsApi();
      setSessions(list);
    } catch (err) {
      console.error('Failed to fetch sessions:', err);
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const list = await fetchJobs();
      setJobs(list);
    } catch (err) {
      console.error('Failed to fetch jobs:', err);
    }
  }, []);

  const stop = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsLoading(false);
    setIsUploading(false);
    setActiveStage(null);
    setMessages((prev) => prev.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m)));
  }, []);

  const sendMessage = useCallback(
    async (query: string) => {
      if (!query.trim()) return;

      const userMessage: Message = {
        id: makeUuid(),
        role: 'user',
        content: query,
      };
      const assistantPlaceholderId = makeUuid();
      const assistantPlaceholder: Message = {
        id: assistantPlaceholderId,
        role: 'assistant',
        content: '',
        isStreaming: true,
      };

      setMessages((prev) => [...prev, userMessage, assistantPlaceholder]);
      setIsLoading(true);
      setActiveStage('Connecting…');
      setError(null);

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      try {
        await streamChat(
          query,
          threadIdRef.current,
          {
            onMeta: (resolvedThreadId) => {
              if (resolvedThreadId !== threadIdRef.current) {
                setActiveThread(resolvedThreadId);
              }
            },
            onStage: (_node, label) => {
              setActiveStage(label);
            },
            onToken: (token) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantPlaceholderId ? { ...m, content: m.content + token } : m,
                ),
              );
            },
            onDone: (data) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantPlaceholderId
                    ? {
                        ...m,
                        content: data.answer,
                        sources: data.sources,
                        citations: data.citations,
                        route: data.route,
                        executionTimeMs: data.execution_time_ms,
                        cachedAt: data.cached_at,
                        requiresConsent: data.requires_consent,
                        isStreaming: false,
                      }
                    : m,
                ),
              );
              void refreshSessions();
            },
            onError: (msg) => {
              setError(msg);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantPlaceholderId
                    ? { ...m, content: `Error: ${msg}`, isStreaming: false }
                    : m,
                ),
              );
            },
          },
          controller.signal,
        );
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        const msg = (err as Error).message || 'Unable to reach FinSight API.';
        setError(msg);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantPlaceholderId
              ? {
                  ...m,
                  content: 'I encountered an error communicating with the FinSight server.',
                  isStreaming: false,
                }
              : m,
          ),
        );
      } finally {
        setIsLoading(false);
        setActiveStage(null);
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
      }
    },
    [refreshSessions, setActiveThread],
  );

  const handleConsent = useCallback(
    async (proceed: boolean, editedQuery?: string) => {
      setIsLoading(true);
      setActiveStage(proceed ? 'Searching web & verifying…' : 'Cancelling search…');
      setError(null);

      // Keep original confirmation text intact as an audit trail; mark status badge only.
      setMessages((prev) =>
        prev.map((msg, idx) =>
          idx === prev.length - 1 && msg.requiresConsent
            ? {
                ...msg,
                requiresConsent: false,
                consentResolved: proceed ? 'proceeded' : 'cancelled',
              }
            : msg,
        ),
      );

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      try {
        const data = await resumeConsent(threadIdRef.current, proceed, editedQuery, controller.signal);
        setMessages((prev) => [
          ...prev,
          {
            id: makeUuid(),
            role: 'assistant',
            content: data.answer,
            sources: data.sources,
            citations: data.citations,
            route: data.route,
            executionTimeMs: data.execution_time_ms,
            cachedAt: data.cached_at,
            requiresConsent: data.requires_consent,
          },
        ]);
        void refreshSessions();
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        setError((err as Error).message || 'Failed to resume session.');
      } finally {
        setIsLoading(false);
        setActiveStage(null);
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
      }
    },
    [refreshSessions],
  );

  const pollJobUntilDone = useCallback(
    async (jobId: string, filename: string) => {
      const maxPolls = 45;
      for (let i = 0; i < maxPolls; i++) {
        await new Promise((r) => setTimeout(r, 2000));
        try {
          const status = await fetchJobById(jobId);
          setJobs((prev) => {
            const exists = prev.some((j) => j.job_id === status.job_id);
            return exists
              ? prev.map((j) => (j.job_id === status.job_id ? status : j))
              : [status, ...prev];
          });
          if (status.status === 'completed') {
            setMessages((prev) => [
              ...prev,
              {
                id: makeUuid(),
                role: 'assistant',
                content: `Ingested **${filename}** (${status.chunks_ingested} chunks ready). You can now ask questions about it.`,
                route: 'upload_completed',
              },
            ]);
            return;
          }
          if (status.status === 'failed') {
            setError(status.error || `Failed to ingest ${filename}.`);
            return;
          }
        } catch {
          return;
        }
      }
    },
    [],
  );

  const uploadDocument = useCallback(
    async (file: File) => {
      const fileName = file.name.toLowerCase();
      if (!fileName.endsWith('.pdf') && !fileName.endsWith('.xlsx') && !fileName.endsWith('.csv')) {
        setError('Only PDF, XLSX, and CSV files are supported.');
        return;
      }

      setIsUploading(true);
      setError(null);
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      try {
        const queued = await uploadDocumentApi(file, threadIdRef.current, controller.signal);
        setMessages((prev) => [
          ...prev,
          {
            id: makeUuid(),
            role: 'assistant',
            content: `Queued **${queued.filename}** for background parsing and indexing (job \`${queued.job_id.slice(0, 8)}\`).`,
            route: 'upload_queued',
          },
        ]);
        void refreshJobs();
        void refreshSessions();
        void pollJobUntilDone(queued.job_id, queued.filename);
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        setError((err as Error).message || 'Failed to upload document.');
      } finally {
        setIsUploading(false);
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
      }
    },
    [pollJobUntilDone, refreshJobs, refreshSessions],
  );

  const clearChat = useCallback(() => {
    stop();
    setMessages([]);
    setError(null);
    setActiveThread(makeUuid());
  }, [setActiveThread, stop]);

  const loadSession = useCallback(
    async (targetThreadId: string) => {
      setIsLoading(true);
      setError(null);
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      try {
        const data = await fetchSessionHistoryApi(targetThreadId, controller.signal);
        setActiveThread(data.thread_id);
        setMessages(
          data.messages.map((msg) => ({
            id: makeUuid(),
            role: msg.role,
            content: msg.content,
            sources: msg.sources,
            citations: msg.citations,
            route: msg.route,
            executionTimeMs: msg.execution_time_ms,
            cachedAt: msg.cached_at,
          })),
        );
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        setError((err as Error).message || 'Failed to load session.');
      } finally {
        setIsLoading(false);
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
      }
    },
    [setActiveThread],
  );

  const renameSession = useCallback(
    async (targetThreadId: string, name: string) => {
      await renameSessionApi(targetThreadId, name);
      await refreshSessions();
    },
    [refreshSessions],
  );

  const deleteSession = useCallback(
    async (targetThreadId: string) => {
      await deleteSessionApi(targetThreadId);
      if (threadIdRef.current === targetThreadId) {
        clearChat();
      }
      await refreshSessions();
    },
    [clearChat, refreshSessions],
  );

  return {
    messages,
    sessions,
    jobs,
    isLoading,
    isUploading,
    activeStage,
    error,
    threadId,
    sendMessage,
    handleConsent,
    uploadDocument,
    clearChat,
    loadSession,
    refreshSessions,
    refreshJobs,
    renameSession,
    deleteSession,
    stop,
  };
}
