import { useState } from 'react';
import type { HealthStatus } from '../types/diagnosis';

interface HeaderBarProps {
  health: HealthStatus;
  apiKey: string;
  needsApiKey: boolean;
  anonymizePatient: boolean;
  onToggleAnonymize: (next: boolean) => void;
  onSaveApiKey: (key: string) => void;
  onRefreshHealth: () => void;
}

function StatusRow({ label, active }: { label: string; active: boolean }) {
  return (
    <div className="flex items-center justify-between text-xs py-1">
      <span className="text-slate-300 flex items-center gap-2">
        <span
          className={`h-2 w-2 rounded-full ${active ? 'bg-emerald-400' : 'bg-slate-500'}`}
        />
        {label}
      </span>
      <span className={active ? 'text-emerald-300 font-medium' : 'text-slate-400'}>
        {active ? 'Sẵn sàng' : 'Chưa nạp'}
      </span>
    </div>
  );
}

export function HeaderBar({
  health,
  apiKey,
  needsApiKey,
  anonymizePatient,
  onToggleAnonymize,
  onSaveApiKey,
  onRefreshHealth,
}: HeaderBarProps) {
  const [showKeyForm, setShowKeyForm] = useState(false);
  const [hoverOpen, setHoverOpen] = useState(false);
  const [draftKey, setDraftKey] = useState(apiKey);
  const isOnline = health.status === 'ok';
  const activeCount = [
    health.model_loaded,
    health.prototype_bank_loaded,
    health.totalseg_available,
  ].filter(Boolean).length;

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
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onToggleAnonymize(!anonymizePatient)}
            title={
              anonymizePatient
                ? 'Đang ẩn tên thư mục / tệp gốc của bệnh nhân — bấm để hiển thị'
                : 'Đang hiển thị tên bệnh nhân từ đầu vào — bấm để ẩn danh'
            }
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium border transition cursor-pointer ${
              anonymizePatient
                ? 'bg-slate-800/90 text-slate-200 border-slate-700 hover:bg-slate-700'
                : 'bg-amber-500/20 text-amber-200 border-amber-400/50 hover:bg-amber-500/30'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                anonymizePatient ? 'bg-emerald-400' : 'bg-amber-400'
              }`}
            />
            {anonymizePatient ? 'Ẩn danh BN: Bật' : 'Hiện tên BN'}
          </button>

          <div
            className="relative"
            onMouseEnter={() => setHoverOpen(true)}
            onMouseLeave={() => setHoverOpen(false)}
            onFocus={() => setHoverOpen(true)}
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                setHoverOpen(false);
              }
            }}
          >
            <button
              type="button"
              onClick={onRefreshHealth}
              title="Di chuột để xem chi tiết · Bấm để kiểm tra lại"
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold border transition cursor-pointer ${
                isOnline
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40 hover:bg-emerald-500/25'
                  : 'bg-rose-500/15 text-rose-300 border-rose-500/40 hover:bg-rose-500/25'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  isOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'
                }`}
              />
              {isOnline ? `Online · ${activeCount}/3` : 'Offline'}
            </button>

            {hoverOpen && (
              <div className="absolute right-0 top-full pt-2 z-50 w-64">
                <div className="rounded-xl border border-slate-700 bg-slate-900 p-3 shadow-xl text-left">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400 mb-1.5">
                    Trạng thái hệ thống
                  </div>
                  <div className="divide-y divide-slate-800">
                    <StatusRow label="CNN 2.5D" active={health.model_loaded} />
                    <StatusRow label="Prototype Bank" active={health.prototype_bank_loaded} />
                    <StatusRow label="TotalSegmentator" active={health.totalseg_available} />
                  </div>
                  <button
                    type="button"
                    onClick={onRefreshHealth}
                    className="mt-2.5 w-full rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition cursor-pointer"
                  >
                    Kiểm tra lại kết nối
                  </button>
                </div>
              </div>
            )}
          </div>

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
