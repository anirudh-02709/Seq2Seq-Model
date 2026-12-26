import React, { useEffect, useState } from 'react';
import {
  ClarificationCandidate,
  ClarificationPayload,
  ClarificationResolutionInput,
} from '../types/api';

interface ClarificationCardProps {
  clarification: ClarificationPayload;
  isSubmitting: boolean;
  repeatHint?: string | null;
  onResolve: (resolutions: ClarificationResolutionInput[]) => void;
  onCancel: () => void;
}

type SelectionState = { operator: string } | { skip: true };

function buildSinglePrompt(candidate: ClarificationCandidate): string {
  const valuePart = candidate.display_value ? ` ${candidate.display_value}` : '';
  return `I'm not sure what you mean by '${candidate.phrase}'${valuePart}. Which did you mean?`;
}

export const ClarificationCard: React.FC<ClarificationCardProps> = ({
  clarification,
  isSubmitting,
  repeatHint = null,
  onResolve,
  onCancel,
}) => {
  const candidates = clarification.candidates || [];
  const isSingle = candidates.length === 1;

  // Multi-candidate selection state keyed by normalized phrase
  const [selections, setSelections] = useState<Record<string, SelectionState>>({});

  // Reset local selections whenever a new candidate set arrives
  const candidateKey = candidates.map((c) => `${c.phrase}:${c.display_value}`).join('|');
  useEffect(() => {
    setSelections({});
  }, [candidateKey]);

  if (candidates.length === 0) {
    return null;
  }

  const handleOptionClick = (phrase: string, operator: string) => {
    if (isSubmitting) return;
    if (isSingle) {
      onResolve([{ phrase, operator }]);
      return;
    }
    setSelections((prev) => ({
      ...prev,
      [phrase]: { operator },
    }));
  };

  const handleSkipClick = (phrase: string) => {
    if (isSubmitting) return;
    if (isSingle) {
      onResolve([{ phrase, skip: true }]);
      return;
    }
    setSelections((prev) => ({
      ...prev,
      [phrase]: { skip: true },
    }));
  };

  const allSelected = candidates.every((c) => Boolean(selections[c.phrase]));

  const handleApplyAll = () => {
    if (isSubmitting || !allSelected) return;
    const resolutions: ClarificationResolutionInput[] = candidates.map((c) => {
      const choice = selections[c.phrase];
      if ('skip' in choice) {
        return { phrase: c.phrase, skip: true };
      }
      return { phrase: c.phrase, operator: choice.operator };
    });
    onResolve(resolutions);
  };

  const heading = isSingle
    ? buildSinglePrompt(candidates[0])
    : 'I need a quick clarification on a few phrases before running your query.';

  return (
    <section
      className="output-card clarification-card"
      role="region"
      aria-label="Clarify comparison phrasing"
      aria-live="polite"
      data-testid="clarification-card"
    >
      <div className="clarification-header">
        <span className="clarification-status-badge">Needs clarification</span>
        <h2 className="clarification-heading">{heading}</h2>
        {!isSingle && (
          <p className="clarification-subtext">
            Pick what each highlighted phrase means, then click Apply &amp; Run Query.
          </p>
        )}
        {repeatHint && (
          <p className="clarification-repeat-hint" data-testid="clarification-repeat-hint">
            {repeatHint}
          </p>
        )}
      </div>

      <div className="clarification-candidates-list">
        {candidates.map((candidate) => {
          const selected = selections[candidate.phrase];
          const isSkipSelected = Boolean(selected && 'skip' in selected && selected.skip);

          return (
            <div
              key={`${candidate.phrase}-${candidate.slot_token}`}
              className="clarification-candidate-block"
              data-testid={`clarification-candidate-${candidate.phrase}`}
            >
              {!isSingle && (
                <div className="clarification-candidate-label">
                  What does{' '}
                  <strong className="clarification-phrase-chip">
                    &lsquo;{candidate.phrase}&rsquo;
                    {candidate.display_value ? ` ${candidate.display_value}` : ''}
                  </strong>{' '}
                  mean?
                </div>
              )}

              <div className="clarification-options-grid">
                {candidate.options.map((opt) => {
                  const isOptionSelected = Boolean(
                    selected && 'operator' in selected && selected.operator === opt.operator
                  );
                  return (
                    <button
                      key={opt.operator}
                      type="button"
                      className={`clarification-option-btn ${
                        isOptionSelected ? 'selected' : ''
                      }`}
                      aria-pressed={isSingle ? undefined : isOptionSelected}
                      disabled={isSubmitting}
                      onClick={() => handleOptionClick(candidate.phrase, opt.operator)}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>

              <div className="clarification-escape-row">
                <button
                  type="button"
                  className={`clarification-skip-btn ${isSkipSelected ? 'selected' : ''}`}
                  aria-pressed={isSingle ? undefined : isSkipSelected}
                  disabled={isSubmitting}
                  onClick={() => handleSkipClick(candidate.phrase)}
                >
                  Not a comparison — run anyway
                </button>
              </div>
            </div>
          );
        })}
      </div>

      <div className="clarification-footer">
        <div className="clarification-footer-left">
          {isSubmitting && (
            <span className="clarification-loading-note" data-testid="clarification-loading">
              <span className="spinner" />
              <span>Running query...</span>
            </span>
          )}
        </div>
        <div className="clarification-footer-right">
          <button
            type="button"
            className="clarification-cancel-btn"
            disabled={isSubmitting}
            onClick={onCancel}
          >
            Cancel / Edit question
          </button>
          {!isSingle && (
            <button
              type="button"
              className="primary-button clarification-apply-btn"
              disabled={isSubmitting || !allSelected}
              onClick={handleApplyAll}
              data-testid="clarification-apply-btn"
            >
              Apply &amp; Run Query
            </button>
          )}
        </div>
      </div>
    </section>
  );
};

export default ClarificationCard;
