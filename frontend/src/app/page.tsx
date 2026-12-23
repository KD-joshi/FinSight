'use client';

import React, { useState, useRef, useEffect } from 'react';
import { useChat } from '@/hooks/use-chat';
import { ChatMessage } from '@/components/chat-message';
import {
  Sparkles,
  Paperclip,
  Send,
  PanelLeft,
  Plus,
  Square,
  Pencil,
  Trash2,
  Check,
  X,
  FolderOpen,
  RefreshCw,
} from 'lucide-react';
import { motion } from 'framer-motion';

function formatRelativeTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

export default function FinSightChat() {
  const {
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
  } = useChat();

  const [input, setInput] = useState('');
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const [isDocsOpen, setIsDocsOpen] = useState(false);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [editedConsentQuery, setEditedConsentQuery] = useState('');

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void refreshSessions();
    void refreshJobs();
  }, [refreshSessions, refreshJobs]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, isLoading]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;
    void sendMessage(input);
    setInput('');
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void uploadDocument(file);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="flex h-screen bg-background overflow-hidden relative">
      {/* Left Sidebar: Chat History */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-72 bg-muted/30 border-r border-border/50 backdrop-blur transform transition-transform duration-300 ease-in-out flex flex-col ${
          isSidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="p-4 flex items-center justify-between border-b border-border/50">
          <h2 className="font-semibold text-foreground/90 text-sm">Chat History</h2>
          <button
            type="button"
            onClick={() => setIsSidebarOpen(false)}
            className="p-1 rounded-md hover:bg-muted text-muted-foreground"
            aria-label="Close sidebar"
          >
            <PanelLeft className="w-5 h-5" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {sessions.length === 0 ? (
            <p className="text-xs text-muted-foreground p-3">No saved sessions yet.</p>
          ) : (
            sessions.map((session) => {
              const isActive = session.thread_id === threadId;
              const isEditing = editingSessionId === session.thread_id;
              return (
                <div
                  key={session.thread_id}
                  className={`group rounded-lg p-2 transition-all border ${
                    isActive
                      ? 'bg-primary/10 text-primary border-primary/20'
                      : 'text-muted-foreground hover:bg-muted hover:text-foreground border-transparent'
                  }`}
                >
                  {isEditing ? (
                    <div className="flex items-center gap-1">
                      <input
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        className="flex-1 bg-background border border-border rounded px-2 py-1 text-xs text-foreground focus:outline-none focus:border-primary"
                        autoFocus
                      />
                      <button
                        type="button"
                        onClick={() => {
                          if (editingTitle.trim()) {
                            void renameSession(session.thread_id, editingTitle.trim());
                          }
                          setEditingSessionId(null);
                        }}
                        className="p-1 hover:text-emerald-400"
                        aria-label="Save name"
                      >
                        <Check className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingSessionId(null)}
                        className="p-1 hover:text-destructive"
                        aria-label="Cancel rename"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => {
                          void loadSession(session.thread_id);
                          setIsSidebarOpen(false);
                        }}
                        className="flex-1 text-left min-w-0"
                      >
                        <div className="text-sm font-medium truncate">
                          {session.session_name || session.thread_id.slice(0, 8)}
                        </div>
                        <div className="text-[10px] text-muted-foreground/80">
                          {formatRelativeTime(session.last_updated)}
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingSessionId(session.thread_id);
                          setEditingTitle(session.session_name || '');
                        }}
                        className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-background/60"
                        aria-label="Rename session"
                      >
                        <Pencil className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => void deleteSession(session.thread_id)}
                        className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-background/60 hover:text-destructive"
                        aria-label="Delete session"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Right Drawer: Document Library */}
      <aside
        className={`fixed inset-y-0 right-0 z-50 w-80 bg-muted/30 border-l border-border/50 backdrop-blur transform transition-transform duration-300 ease-in-out flex flex-col ${
          isDocsOpen ? 'translate-x-0' : 'translate-x-full'
        }`}
      >
        <div className="p-4 flex items-center justify-between border-b border-border/50">
          <h2 className="font-semibold text-foreground/90 text-sm">Document Library</h2>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => void refreshJobs()}
              className="p-1 rounded hover:bg-muted text-muted-foreground"
              aria-label="Refresh documents"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => setIsDocsOpen(false)}
              className="p-1 rounded hover:bg-muted text-muted-foreground"
              aria-label="Close document library"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
        <div className="flex-1 overflow-y-auto p-3 space-y-2">
          {jobs.length === 0 ? (
            <p className="text-xs text-muted-foreground">Upload a PDF, XLSX, or CSV to see ingestion status here.</p>
          ) : (
            jobs.map((job) => (
              <div key={job.job_id} className="p-3 rounded-xl border border-border/60 bg-background/60 text-xs space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium truncate">{job.filename || 'Uploaded file'}</span>
                  <span
                    className={`px-1.5 py-0.5 rounded-full text-[10px] font-mono ${
                      job.status === 'completed'
                        ? 'bg-emerald-500/15 text-emerald-400'
                        : job.status === 'failed'
                        ? 'bg-red-500/15 text-red-400'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {job.status}
                  </span>
                </div>
                <div className="text-[11px] text-muted-foreground flex justify-between">
                  <span>{job.chunks_ingested} chunks</span>
                  <span>{formatRelativeTime(job.updated_at)}</span>
                </div>
                {job.error && <p className="text-[11px] text-red-400">{job.error}</p>}
              </div>
            ))
          )}
        </div>
      </aside>

      {/* Main Content */}
      <div className={`flex-1 flex flex-col min-w-0 transition-all duration-300 ${isSidebarOpen ? 'ml-72' : 'ml-0'}`}>
        <header className="flex-none p-4 md:p-6 flex items-center justify-between z-10 bg-gradient-to-b from-background via-background to-transparent">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setIsSidebarOpen((prev) => !prev)}
              className="p-2 rounded-xl bg-muted/50 text-muted-foreground hover:text-foreground transition-colors"
              aria-label="Toggle chat history"
            >
              <PanelLeft className="w-5 h-5" />
            </button>
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <Sparkles className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold bg-gradient-to-r from-indigo-400 to-purple-500 bg-clip-text text-transparent">
                FinSight
              </h1>
              <p className="text-xs text-muted-foreground font-medium">
                Financial Research &amp; SEC Filing Agent
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setIsDocsOpen((prev) => !prev);
                void refreshJobs();
              }}
              className="flex items-center gap-2 px-3 py-2 text-sm font-medium rounded-full bg-muted/50 text-muted-foreground hover:text-foreground hover:bg-muted transition-all border border-transparent hover:border-border"
            >
              <FolderOpen className="w-4 h-4" />
              Docs
            </button>
            <button
              type="button"
              onClick={() => {
                clearChat();
                void refreshSessions();
              }}
              className="flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-full bg-muted/50 text-muted-foreground hover:text-foreground hover:bg-muted transition-all border border-transparent hover:border-border"
            >
              <Plus className="w-4 h-4" />
              New Chat
            </button>
          </div>
        </header>

        <main className="flex-1 overflow-y-auto px-4 py-8 custom-scrollbar">
          <div className="max-w-5xl mx-auto flex flex-col w-full">
            <div
              className={`flex flex-col items-center justify-center text-center space-y-6 transition-all duration-500 ${
                messages.length === 0 ? 'mt-16 mb-8' : 'mt-4 mb-10'
              }`}
            >
              <motion.div
                initial={{ scale: 0.9, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                transition={{ duration: 0.5 }}
                className="w-16 h-16 rounded-2xl bg-gradient-to-br from-primary/20 to-purple-500/20 flex items-center justify-center ring-1 ring-white/10"
              >
                <Sparkles className="w-8 h-8 text-primary" />
              </motion.div>
              <div className="space-y-3">
                <h2 className="text-3xl font-bold text-foreground">AI Financial Analyst</h2>
                <p className="text-muted-foreground text-base max-w-xl mx-auto leading-relaxed">
                  Ask general finance, macro, valuation, or live market questions — or dive deep into SEC 10-K/10-Q filings and uploaded documents with verified citations.
                </p>
              </div>
            </div>

            {messages.length === 0 ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full max-w-2xl mx-auto mt-6">
                {[
                  "What was Apple's revenue and gross margin in FY2024?",
                  "Compare Tesla and Google's revenue growth.",
                  "What is Apple's current stock price and market cap?",
                  "How do interest rate cuts typically impact equity valuations?",
                ].map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    onClick={() => void sendMessage(suggestion)}
                    className="p-4 rounded-xl border border-border/50 bg-muted/20 hover:bg-muted/40 hover:border-border text-sm text-left transition-all duration-200 text-foreground/80"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            ) : (
              <div className="space-y-6 pb-20 w-full">
                {messages.map((message) => (
                  <div key={message.id}>
                    <ChatMessage message={message} />

                    {message.requiresConsent && (
                      <div className="w-full max-w-4xl mx-auto pl-14 pr-4 mt-2 mb-6">
                        <div className="p-4 rounded-xl bg-primary/10 border border-primary/25 space-y-3">
                          <p className="text-xs text-muted-foreground uppercase tracking-wider font-semibold">
                            Confirm or edit web search query before proceeding
                          </p>
                          <input
                            type="text"
                            value={editedConsentQuery}
                            onChange={(e) => setEditedConsentQuery(e.target.value)}
                            placeholder="Optional: refine the search query…"
                            className="w-full rounded-lg bg-background/80 border border-border px-3 py-2 text-sm text-foreground focus:outline-none focus:border-primary"
                          />
                          <div className="flex gap-2 justify-end">
                            <button
                              type="button"
                              onClick={() => {
                                void handleConsent(false);
                                setEditedConsentQuery('');
                              }}
                              disabled={isLoading}
                              className="px-4 py-2 rounded-lg bg-muted text-foreground text-sm hover:bg-muted/80 disabled:opacity-50"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                void handleConsent(true, editedConsentQuery);
                                setEditedConsentQuery('');
                              }}
                              disabled={isLoading}
                              className="px-4 py-2 rounded-lg bg-primary text-primary-foreground text-sm font-semibold hover:bg-primary/90 disabled:opacity-50 shadow-lg shadow-primary/20"
                            >
                              Proceed
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                ))}

                {isLoading && activeStage && (
                  <div className="flex w-full max-w-4xl mx-auto pl-16">
                    <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium bg-primary/10 border border-primary/25 text-primary">
                      <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
                      {activeStage}
                    </span>
                  </div>
                )}

                {error && (
                  <div className="w-full max-w-4xl mx-auto p-4 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-sm text-center">
                    {error}
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>
            )}
          </div>
        </main>

        {/* Input */}
        <div className="flex-none p-4 bg-gradient-to-t from-background via-background to-transparent pt-8">
          <div className="max-w-4xl mx-auto relative">
            <form
              onSubmit={handleSubmit}
              className="relative flex items-end overflow-hidden rounded-2xl bg-muted/30 border border-border/50 focus-within:border-primary/50 focus-within:ring-1 focus-within:ring-primary/50 transition-all shadow-lg"
            >
              <input
                type="file"
                accept=".pdf,.xlsx,.csv"
                ref={fileInputRef}
                className="hidden"
                onChange={handleFileChange}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isLoading || isUploading}
                title="Upload PDF, XLSX, or CSV"
                className="absolute left-3 bottom-3 p-2 rounded-xl text-muted-foreground hover:text-primary hover:bg-primary/10 transition-colors disabled:opacity-50"
              >
                {isUploading ? (
                  <div className="w-5 h-5 border-2 border-primary border-t-transparent rounded-full animate-spin" />
                ) : (
                  <Paperclip className="w-5 h-5" />
                )}
              </button>
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={isLoading || isUploading}
                placeholder={isUploading ? 'Queueing document…' : 'Ask about markets, valuation, SEC filings, or uploaded docs…'}
                className="w-full max-h-[200px] min-h-[60px] py-4 pl-14 pr-14 bg-transparent border-none resize-none focus:outline-none focus:ring-0 text-foreground placeholder:text-muted-foreground disabled:opacity-50 custom-scrollbar"
                rows={1}
              />
              <div className="absolute right-3 bottom-3">
                {isLoading || isUploading ? (
                  <button
                    type="button"
                    onClick={stop}
                    className="p-2 rounded-xl bg-destructive text-destructive-foreground hover:bg-destructive/90 transition-colors"
                    title="Stop Generating"
                  >
                    <Square className="w-5 h-5 fill-current" />
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!input.trim()}
                    className="p-2 rounded-xl bg-primary text-primary-foreground hover:bg-primary/90 disabled:opacity-50 disabled:hover:bg-primary transition-colors"
                    title="Send Message"
                  >
                    <Send className="w-5 h-5" />
                  </button>
                )}
              </div>
            </form>
            <div className="text-center mt-3">
              <p className="text-[11px] text-muted-foreground/60">
                FinSight AI is for research only and can make mistakes. Verify important financial figures with primary filings.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
