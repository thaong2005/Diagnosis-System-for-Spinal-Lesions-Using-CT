import { useState } from 'react';
import type { HealthStatus } from '../types/diagnosis';

interface HeaderBarProps {
  health: HealthStatus;
  apiKey: string;
  needsApiKey: boolean;
  onSaveApiKey: (key: string) => void;
  onRefreshHealth: () => void;
}

function StatusChip({ label, active }: { label: string; active: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium border ${
        active
          ? 'bg-emerald-950/60 text-emerald-300 border-emerald-700/60'
          : 'bg-slate-800 text-slate-400 border-slate-700'
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${active ? 'bg-emerald-400' : 'bg-slate-500'}`}
      />
      {label}
    </span>
  );
}

export function HeaderBar({
  health,
  apiKey,
  needsApiKey,
  onSaveApiKey,
  onRefreshHealth,
}: HeaderBarProps) {
  const [showKeyForm, setShowKeyForm] = useState(false);
  const [draftKey, setDraftKey] = useState(apiKey);
  const isOnline = health.status === 'ok';

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSaveApiKey(draftKey);
    setShowKeyForm(false);
  };

  return (
    <header className="bg-slate-950 text-slate-100 border-b border-slate-800 shadow-sm">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 py-3 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-cyan-500/15 border border-cyan-400/30 text-cyan-300 font-bold text-sm">
            CT
          </div>
          <div>
            <h1 className="text-base sm:text-lg font-semibold tracking-tight text-white">
              Spinal CT · Chẩn đoán Tổn thương Cột sống AO Spine
            </h1>
            <p className="text-xs text-slate-400">
              Mô hình Hybrid Demo — 3 Trụ cột AI (Morphometry · Prototype Bank · 2.5D Dual-Stream CNN)
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onRefreshHealth}
            title="Kiểm tra lại kết nối máy chủ AI"
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold border transition cursor-pointer ${
              isOnline
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40 hover:bg-emerald-500/25'
                : 'bg-rose-500/15 text-rose-300 border-rose-500/40 hover:bg-rose-500/25'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${isOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'}`}
            />
            {isOnline ? 'Máy chủ Online' : 'Máy chủ Offline'}
          </button>

          <StatusChip label="CNN 2.5D" active={health.model_loaded} />
          <StatusChip label="Prototype Bank" active={health.prototype_bank_loaded} />
          <StatusChip label="TotalSegmentator" active={health.totalseg_available} />

          {health.api_key_required && (
            <button
              type="button"
              onClick={() => {
                setDraftKey(apiKey);
                setShowKeyForm((prev) => !prev);
              }}
              className={`rounded-full px-3 py-1 text-xs font-medium border transition cursor-pointer ${
                needsApiKey
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/60'
                  : 'bg-slate-800 text-slate-300 border-slate-700 hover:bg-slate-700'
              }`}
            >
              {apiKey ? 'Đổi Demo Key' : 'Nhập Demo Key'}
            </button>
          )}
        </div>
      </div>

      {(needsApiKey || showKeyForm) && (
        <div className="border-t border-slate-800 bg-slate-900/95">
          <form
            onSubmit={handleSubmit}
            className="mx-auto max-w-7xl px-4 sm:px-6 py-2.5 flex flex-col sm:flex-row sm:items-center gap-2.5"
          >
            <span className="text-xs font-medium text-amber-300 shrink-0">
              {needsApiKey
                ? 'Máy chủ yêu cầu Demo Access Key (X-API-Key):'
                : 'Cập nhật Demo Access Key (lưu tại sessionStorage):'}
            </span>
            <input
              type="password"
              value={draftKey}
              onChange={(e) => setDraftKey(e.target.value)}
              placeholder="Nhập mã X-API-Key..."
              className="flex-1 max-w-md rounded-md bg-slate-950 border border-slate-700 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-400"
            />
            <div className="flex items-center gap-2">
              <button
                type="submit"
                className="rounded-md bg-cyan-600 hover:bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-white transition cursor-pointer"
              >
                Lưu & Kết nối
              </button>
              {showKeyForm && !needsApiKey && (
                <button
                  type="button"
                  onClick={() => setShowKeyForm(false)}
                  className="rounded-md bg-slate-800 hover:bg-slate-700 px-2.5 py-1.5 text-xs text-slate-300 transition cursor-pointer"
                >
                  Đóng
                </button>
              )}
            </div>
          </form>
        </div>
      )}
    </header>
  );
}
