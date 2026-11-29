import { useEffect, useMemo, useRef, useState } from "react";
import { Headphones, Pencil, Volume2, VolumeX } from "lucide-react";
import { usePlayerStore, visibleTracks } from "@/entities/project/store";
import type { Track } from "@/entities/project/types";
import { rerunNotation } from "@/features/library/loadProject";
import { FAMILY_NAMES, familyColor } from "@/shared/theme/instrumentColors";
import { cn } from "@/shared/utils/cn";

export function InstrumentPanel() {
  const project = usePlayerStore((s) => s.project);
  const theme = usePlayerStore((s) => s.theme);
  const activeJob = usePlayerStore((s) => s.activeJob);
  if (!project) return null;
  const visible = new Set(visibleTracks(project).map((t) => t.id));

  return (
    <aside className="flex w-52 shrink-0 flex-col border-r border-stroke bg-surface-1/40 backdrop-blur-xl">
      <div className="px-4 pb-1 pt-3.5 text-[11px] font-medium tracking-wider text-content-3">
        乐器 · {project.tracks.length}
      </div>
      <div className="flex-1 overflow-y-auto px-2 pb-3">
        {project.tracks.map((t) => (
          <TrackRow key={t.id} track={t} visible={visible.has(t.id)} theme={theme} />
        ))}
      </div>
      <div className="space-y-2 border-t border-stroke px-4 py-2.5">
        <BpmRow bpm={project.bpm} activeJob={activeJob} />
        <FilterRow />
      </div>
    </aside>
  );
}

/** BPM 展示 + 手动覆盖（一键管线产物才可改；只重跑记谱段） */
function BpmRow({ bpm, activeJob }: { bpm?: number; activeJob: string | null }) {
  const [editing, setEditing] = useState(false);
  const [val, setVal] = useState("");
  const [busy, setBusy] = useState(false);
  const submitting = useRef(false); // Enter 后再触发 blur 会重复提交
  const canEdit = Boolean(activeJob && bpm);

  useEffect(() => {
    if (!editing) setVal(bpm ? String(Math.round(bpm)) : "");
  }, [bpm, editing]);

  const submit = async () => {
    if (submitting.current) return;
    const n = Number(val);
    if (!Number.isFinite(n) || n < 20 || n > 300) {
      window.alert("BPM 需在 20–300 之间");
      return;
    }
    submitting.current = true;
    setBusy(true);
    try {
      await rerunNotation(n);
      setEditing(false);
    } catch (e) {
      window.alert(e instanceof Error ? e.message : String(e));
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  };

  if (!bpm) return null;
  return (
    <div className="flex items-center gap-1 text-[11px] text-content-3">
      <span className="shrink-0">BPM</span>
      {editing ? (
        <input
          autoFocus
          value={val}
          disabled={busy}
          onChange={(e) => setVal(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void submit();
            if (e.key === "Escape") setEditing(false);
          }}
          onBlur={() => void submit()}
          className="tnum w-14 rounded border border-stroke bg-surface-1 px-1.5 py-0.5 text-[11px] text-content-1 outline-none focus:border-accent"
        />
      ) : (
        <button
          type="button"
          disabled={!canEdit}
          title={canEdit ? "点击修改 BPM（只重跑记谱段，不改转写产物）" : "仅本地一键管线产物可改 BPM"}
          onClick={() => canEdit && setEditing(true)}
          className="tnum flex items-center gap-1 rounded px-1 py-0.5 text-content-2 transition-colors enabled:hover:bg-surface-2 enabled:hover:text-content-1 disabled:cursor-default"
        >
          {Math.round(bpm)}
          {canEdit && <Pencil className="h-2.5 w-2.5 opacity-60" />}
        </button>
      )}
      {busy && <span className="text-content-3">重记谱中…</span>}
    </div>
  );
}

/** 音符过滤（强度/最短时长）：纯前端，调阈值不重跑模型 */
function FilterRow() {
  const project = usePlayerStore((s) => s.project);
  const minVelocity = usePlayerStore((s) => s.minVelocity);
  const minDuration = usePlayerStore((s) => s.minDuration);
  const setMinVelocity = usePlayerStore((s) => s.setMinVelocity);
  const setMinDuration = usePlayerStore((s) => s.setMinDuration);

  const [shown, total] = useMemo(() => {
    const all = (project?.tracks ?? []).flatMap((t) => t.notes);
    let keep = 0;
    for (const n of all) {
      if (n.velocity >= minVelocity && n.offset - n.onset >= minDuration) keep++;
    }
    return [keep, all.length];
  }, [project?.tracks, minVelocity, minDuration]);

  return (
    <div className="space-y-1">
      <label className="flex items-center gap-2 text-[10px] text-content-3">
        <span className="w-[74px] shrink-0">
          强度 ≥ {Math.round(minVelocity * 100)}%
        </span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={minVelocity}
          onChange={(e) => setMinVelocity(Number(e.target.value))}
          className="h-1 min-w-0 flex-1 accent-[var(--color-accent)]"
        />
      </label>
      <label className="flex items-center gap-2 text-[10px] text-content-3">
        <span className="w-[74px] shrink-0">
          时长 ≥ {minDuration.toFixed(2)}s
        </span>
        <input
          type="range"
          min={0}
          max={2}
          step={0.02}
          value={minDuration}
          onChange={(e) => setMinDuration(Number(e.target.value))}
          className="h-1 min-w-0 flex-1 accent-[var(--color-accent)]"
        />
      </label>
      <div className="tnum text-right text-[10px] text-content-3">
        显示 {shown} / {total} 音
      </div>
    </div>
  );
}

function TrackRow({
  track,
  visible,
  theme,
}: {
  track: Track;
  visible: boolean;
  theme: "dark" | "light";
}) {
  const toggleMute = usePlayerStore((s) => s.toggleMute);
  const toggleSolo = usePlayerStore((s) => s.toggleSolo);
  const setScoreTrack = usePlayerStore((s) => s.setScoreTrack);
  const scoreTrack = usePlayerStore((s) => s.scoreTrack);
  // 轨 id 形如 "{instrument_class}.mid:0"，与记谱轨道对齐
  const cls = track.id.split(".mid:")[0];
  const selected = scoreTrack === cls;

  return (
    <div
      className={cn(
        "group flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 ring-1 ring-inset transition-all duration-150 hover:bg-surface-2",
        selected ? "ring-accent/50" : "ring-transparent",
        !visible && "opacity-35",
      )}
      onClick={() => setScoreTrack(cls)}
      title="点击在乐谱页查看该轨单乐器谱"
    >
      <span
        className="h-2.5 w-2.5 shrink-0 rounded-[3px]"
        style={{ backgroundColor: familyColor(theme, track.family) }}
      />
      <div className="min-w-0 flex-1 leading-tight">
        <div className="truncate text-[13px] text-content-1">{track.name}</div>
        <div className="text-[10px] text-content-3">
          {FAMILY_NAMES[track.family]} · {track.notes.length} 音符
        </div>
      </div>
      <button
        type="button"
        title={track.muted ? "取消静音" : "静音（显示层）"}
        aria-label={track.muted ? "取消静音" : "静音"}
        onClick={() => toggleMute(track.id)}
        className={cn(
          "flex h-6 w-6 items-center justify-center rounded text-content-3 transition-colors hover:bg-surface-2 hover:text-content-1",
          track.muted && "text-accent",
        )}
      >
        {track.muted ? (
          <VolumeX className="h-3.5 w-3.5" />
        ) : (
          <Volume2 className="h-3.5 w-3.5 opacity-0 transition-opacity group-hover:opacity-100" />
        )}
      </button>
      <button
        type="button"
        title={track.solo ? "取消独奏" : "独奏（显示层）"}
        aria-label={track.solo ? "取消独奏" : "独奏"}
        onClick={() => toggleSolo(track.id)}
        className={cn(
          "flex h-6 w-6 items-center justify-center rounded text-content-3 transition-colors hover:bg-surface-2 hover:text-content-1",
          track.solo && "text-accent",
        )}
      >
        <Headphones
          className={cn(
            "h-3.5 w-3.5 transition-opacity",
            !track.solo && "opacity-0 group-hover:opacity-100",
          )}
        />
      </button>
    </div>
  );
}
