import React, { createContext, useCallback, useContext, useState } from 'react';
import { CheckCircle2, Info, AlertTriangle, X } from 'lucide-react';

export interface ToastMessage {
  id: number;
  title: string;
  detail?: string;
  tone?: 'info' | 'success' | 'warning';
}

interface ToastContextValue {
  pushToast: (title: string, detail?: string, tone?: ToastMessage['tone']) => void;
}

const ToastContext = createContext<ToastContextValue>({ pushToast: () => {} });

export const useToast = () => useContext(ToastContext);

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const dismiss = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback(
    (title: string, detail?: string, tone: ToastMessage['tone'] = 'info') => {
      const id = Date.now() + Math.floor(Math.random() * 1000);
      setToasts((prev) => [...prev.slice(-3), { id, title, detail, tone }]);
      window.setTimeout(() => dismiss(id), 3600);
    },
    [dismiss]
  );

  return (
    <ToastContext.Provider value={{ pushToast }}>
      {children}
      <div className="toast-stack" role="status" aria-live="polite" aria-atomic="false">
        {toasts.map((t) => {
          const icon =
            t.tone === 'success' ? (
              <CheckCircle2 size={16} color="#2ce59b" aria-hidden="true" />
            ) : t.tone === 'warning' ? (
              <AlertTriangle size={16} color="#ffb347" aria-hidden="true" />
            ) : (
              <Info size={16} color="#4ce8ff" aria-hidden="true" />
            );
          return (
            <div key={t.id} className="toast-item">
              <div style={{ marginTop: 1, flexShrink: 0 }}>{icon}</div>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontWeight: 600, color: '#f2f5fa' }}>{t.title}</div>
                {t.detail && (
                  <div style={{ fontSize: 11.5, color: '#9aa6ba', marginTop: 2 }}>{t.detail}</div>
                )}
              </div>
              <button
                type="button"
                aria-label="Dismiss notification"
                onClick={() => dismiss(t.id)}
                style={{
                  background: 'none',
                  border: 0,
                  color: '#9aa6ba',
                  cursor: 'pointer',
                  padding: 2,
                  display: 'grid',
                  placeItems: 'center',
                }}
              >
                <X size={14} aria-hidden="true" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
};
