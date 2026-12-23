'use client';

import React, { useState } from 'react';
import { Message } from '@/hooks/use-chat';
import { SourceCard } from '@/components/source-card';
import { isSafeHttpUrl } from '@/lib/api';
import { Bot, User, Clock, Route, Database, CheckCircle2, XCircle } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { cn } from '@/lib/utils';
import { motion } from 'framer-motion';

function sanitizeMarkdownUrl(url: string): string {
  if (url.startsWith('#citation-')) return url;
  if (url.startsWith('mailto:') || isSafeHttpUrl(url)) return url;
  return '';
}

function linkifyCitationTags(content: string): string {
  return content.replace(/\[C(\d+)\]/g, '[[C$1]](#citation-C$1)');
}

export function ChatMessage({ message }: { message: Message }) {
  const isUser = message.role === 'user';
  const [highlightedCitation, setHighlightedCitation] = useState<string | null>(null);
  const [showSources, setShowSources] = useState(false);

  const citations = message.citations || [];
  const sources = message.sources || [];
  const hasEvidence = citations.length > 0 || sources.length > 0;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className={cn(
        'flex w-full max-w-4xl mx-auto gap-4 p-6 rounded-2xl mb-4',
        isUser ? 'bg-muted/20' : 'bg-transparent',
      )}
    >
      <div
        className={cn(
          'w-10 h-10 rounded-full flex items-center justify-center shrink-0 shadow-sm mt-1',
          isUser ? 'bg-primary/20 text-primary' : 'bg-gradient-to-br from-indigo-500 to-purple-600 text-white',
        )}
      >
        {isUser ? <User className="w-5 h-5" /> : <Bot className="w-5 h-5" />}
      </div>

      <div className="flex-1 space-y-4 min-w-0">
        <div className="prose prose-invert prose-p:leading-relaxed prose-pre:bg-muted prose-pre:border prose-pre:border-border max-w-none text-foreground/90">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            urlTransform={sanitizeMarkdownUrl}
            components={{
              a: ({ href, children, ...props }) => {
                if (href?.startsWith('#citation-')) {
                  const cid = href.replace('#citation-', '');
                  return (
                    <button
                      type="button"
                      onClick={() => {
                        setShowSources(true);
                        setHighlightedCitation(cid);
                      }}
                      className="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-primary/15 text-primary hover:bg-primary/25 font-mono text-[11px] font-semibold no-underline align-baseline"
                    >
                      {children}
                    </button>
                  );
                }
                return (
                  <a href={href} target="_blank" rel="noopener noreferrer" {...props}>
                    {children}
                  </a>
                );
              },
            }}
          >
            {isUser ? message.content : linkifyCitationTags(message.content || (message.isStreaming ? '…' : ''))}
          </ReactMarkdown>
        </div>

        {message.consentResolved && (
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border border-border/60 bg-muted/40">
            {message.consentResolved === 'proceeded' ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                <span className="text-emerald-300">Web search approved</span>
              </>
            ) : (
              <>
                <XCircle className="w-3.5 h-3.5 text-muted-foreground" />
                <span className="text-muted-foreground">Web search cancelled</span>
              </>
            )}
          </div>
        )}

        {hasEvidence && (
          <div className="pt-3 border-t border-border/50 space-y-2">
            <button
              type="button"
              onClick={() => setShowSources((prev) => !prev)}
              className="text-xs font-semibold text-muted-foreground hover:text-foreground uppercase tracking-wider transition-colors"
            >
              {showSources ? 'Hide' : 'Show'} Sources &amp; Evidence ({Math.max(citations.length, sources.length)})
            </button>
            {showSources && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                {citations.length > 0
                  ? citations.map((citation, idx) => (
                      <SourceCard
                        key={citation.citation_id}
                        citation={citation}
                        source={sources[idx]}
                        highlighted={highlightedCitation === citation.citation_id}
                      />
                    ))
                  : sources.map((source, idx) => <SourceCard key={idx} source={source} />)}
              </div>
            )}
          </div>
        )}

        {(message.executionTimeMs || message.route || message.cachedAt) && (
          <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-muted-foreground font-mono">
            {typeof message.executionTimeMs === 'number' && (
              <span className="flex items-center gap-1">
                <Clock className="w-3 h-3" />
                {(message.executionTimeMs / 1000).toFixed(2)}s
              </span>
            )}
            {message.route && (
              <span className="flex items-center gap-1">
                <Route className="w-3 h-3" />
                {message.route}
              </span>
            )}
            {message.cachedAt && (
              <span className="flex items-center gap-1 text-amber-400/90" title={`Cached at ${message.cachedAt}`}>
                <Database className="w-3 h-3" />
                cached
              </span>
            )}
          </div>
        )}
      </div>
    </motion.div>
  );
}
