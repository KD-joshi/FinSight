'use client';

import React, { useState } from 'react';
import { Citation, SourceDocument, isSafeHttpUrl } from '@/lib/api';
import { Building2, ChevronDown, ChevronUp, ExternalLink, FileText, ShieldCheck, Tag } from 'lucide-react';
import { cn } from '@/lib/utils';

interface SourceCardProps {
  citation?: Citation;
  source?: SourceDocument;
  highlighted?: boolean;
  defaultExpanded?: boolean;
}

export function SourceCard({ citation, source, highlighted, defaultExpanded = false }: SourceCardProps) {
  const [expanded, setExpanded] = useState(defaultExpanded);

  const meta = source?.metadata || {};
  const label = citation?.citation_id;
  const ticker = citation?.ticker || (typeof meta.ticker === 'string' ? meta.ticker : undefined);
  const filingType = citation?.filing_type || (typeof meta.filing_type === 'string' ? meta.filing_type : undefined);
  const fiscalYear = citation?.fiscal_year || (typeof meta.fiscal_year === 'string' ? meta.fiscal_year : undefined);
  const section = citation?.section || (typeof meta.section_item === 'string' ? meta.section_item : undefined);
  const trustTier = citation?.trust_tier || (typeof meta.trust_tier === 'string' ? meta.trust_tier : undefined);
  const url = citation?.url || (typeof meta.source === 'string' ? meta.source : undefined);
  const safeUrl = isSafeHttpUrl(url) ? url : undefined;
  const title =
    citation?.title ||
    (typeof meta.title === 'string' ? meta.title : undefined) ||
    (typeof meta.source_file === 'string' ? meta.source_file.split('/').pop() : undefined) ||
    citation?.source ||
    'Source';
  const excerpt = expanded
    ? source?.content || citation?.quote_span || ''
    : citation?.quote_span || source?.content || '';

  return (
    <div
      id={label ? `source-${label}` : undefined}
      className={cn(
        'flex flex-col gap-2 p-3 rounded-xl border text-xs transition-all duration-200',
        highlighted
          ? 'bg-primary/10 border-primary/50 ring-1 ring-primary/30'
          : 'bg-muted/30 border-border/70 hover:border-border',
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-medium text-muted-foreground">
          {label && (
            <span className="px-1.5 py-0.5 rounded bg-primary/15 text-primary font-mono font-semibold">
              {label}
            </span>
          )}
          {ticker && (
            <span className="inline-flex items-center gap-1 text-foreground/90">
              <Building2 className="w-3 h-3" />
              {ticker}
            </span>
          )}
          {filingType && (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-muted">
              <Tag className="w-3 h-3" />
              {filingType}
              {fiscalYear ? ` FY${fiscalYear}` : ''}
            </span>
          )}
          {trustTier === 'primary_filing' && (
            <span className="inline-flex items-center gap-1 text-emerald-400">
              <ShieldCheck className="w-3 h-3" />
              SEC
            </span>
          )}
        </div>

        {safeUrl ? (
          <a
            href={safeUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-primary hover:underline max-w-[200px] truncate"
          >
            <ExternalLink className="w-3 h-3 shrink-0" />
            <span className="truncate">{title}</span>
          </a>
        ) : (
          <span className="inline-flex items-center gap-1 text-muted-foreground max-w-[200px] truncate" title={title}>
            <FileText className="w-3 h-3 shrink-0" />
            <span className="truncate">{title}</span>
          </span>
        )}
      </div>

      {section && <p className="text-[11px] text-muted-foreground/80 truncate">{section}</p>}

      {excerpt && (
        <p className={cn('text-foreground/80 leading-relaxed whitespace-pre-wrap', !expanded && 'line-clamp-3')}>
          {excerpt}
        </p>
      )}

      {(source?.content || '').length > 240 && (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className="self-start inline-flex items-center gap-1 text-[11px] text-primary hover:underline"
        >
          {expanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          {expanded ? 'Show less' : 'Expand excerpt'}
        </button>
      )}
    </div>
  );
}
