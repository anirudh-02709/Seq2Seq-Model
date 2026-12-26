import React, { useState, useRef } from 'react';
import {
  MessageSquareIcon,
  PlayIcon,
  AlertTriangleIcon,
} from '../Icons/Icons';

interface QueryInputProps {
  onSubmit?: (question: string) => void;
  onGenerate?: (question: string) => void;
  isLoading: boolean;
  disabled?: boolean;
  inputRef?: React.RefObject<HTMLTextAreaElement>;
}

const SAMPLE_QUESTIONS = [
  'Show all students in Computer Science',
  'What is the average marks across all enrollments?',
  'List the courses student 101 is enrolled in',
  'Show instructors teaching student 101',
];

export const QueryInput: React.FC<QueryInputProps> = ({
  onSubmit,
  onGenerate,
  isLoading,
  disabled = false,
  inputRef,
}) => {
  const [question, setQuestion] = useState('');
  const [validationError, setValidationError] = useState<string | null>(null);
  const internalRef = useRef<HTMLTextAreaElement>(null);
  const textareaRef = inputRef || internalRef;

  const handleExecute = (rawText: string) => {
    const trimmed = rawText.trim();
    if (!trimmed) {
      setValidationError('Please enter a natural language question.');
      return;
    }
    setValidationError(null);
    if (!isLoading && !disabled) {
      const submitFn = onSubmit || onGenerate;
      if (submitFn) {
        submitFn(trimmed);
      }
    }
  };

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    handleExecute(question);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter submits; Shift+Enter inserts a newline
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleSelectSample = (sample: string) => {
    setQuestion(sample);
    setValidationError(null);
    handleExecute(sample);
  };

  const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setQuestion(e.target.value);
    if (validationError) {
      setValidationError(null);
    }
  };

  const handleClear = () => {
    setQuestion('');
    setValidationError(null);
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
  };

  return (
    <section className="query-card" data-testid="query-input-section">
      <div className="query-card-header">
        <div className="query-header-text">
          <div className="section-title">
            <MessageSquareIcon size={18} />
            <span>Ask your database</span>
          </div>
          <div className="section-subtext">
            Type a question in plain English. No SQL needed.
          </div>
        </div>
      </div>

      <form onSubmit={handleSubmit}>
        <div className="input-container">
          <div className="composer-textarea-wrapper">
            <textarea
              ref={textareaRef}
              rows={3}
              className="query-input scrollbar-thin"
              placeholder="e.g. Which students have a GPA above 8.5?"
              value={question}
              onChange={handleChange}
              onKeyDown={handleKeyDown}
              disabled={isLoading || disabled}
              aria-label="Natural language question"
              data-testid="question-input"
            />
            {question && !isLoading && (
              <button
                type="button"
                className="composer-clear-btn"
                onClick={handleClear}
                title="Clear question"
                aria-label="Clear question"
              >
                ✕
              </button>
            )}
          </div>

          <div className="composer-action-bar">
            <button
              type="submit"
              className="primary-button"
              disabled={isLoading || disabled || !question.trim()}
              data-testid="generate-button"
            >
              {isLoading ? (
                <>
                  <span className="spinner" />
                  <span>Finding your answer...</span>
                </>
              ) : (
                <>
                  <PlayIcon size={13} />
                  <span>Ask Database</span>
                </>
              )}
            </button>
          </div>
        </div>
      </form>

      {validationError && (
        <div className="banner banner-error" data-testid="input-validation-error">
          <AlertTriangleIcon size={15} />
          <span>{validationError}</span>
        </div>
      )}

      {/* Exactly 4 Sample Question Chips */}
      <div className="sample-queries-section">
        <div className="sample-queries-label">Example questions:</div>
        <div className="sample-chips-row">
          {SAMPLE_QUESTIONS.map((sample) => (
            <button
              key={sample}
              type="button"
              className="sample-chip"
              onClick={() => handleSelectSample(sample)}
              disabled={isLoading || disabled}
            >
              {sample}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
};
