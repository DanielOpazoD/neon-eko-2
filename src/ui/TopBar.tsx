import { useState } from 'react';
import { isClassModeOn, nextClassModeUi, useHudStore, useSimStore } from '@/app/store';
import { useShallow } from 'zustand/shallow';
import { exportCaseTag, modePolicy, type ProductMode } from '@/app/modePolicy';
import { exportDisplayPng, recordDisplayClip } from '@/app/exportImage';
import { ANATOMY_LABELS } from './anatomyLabels';
import { CaseQuickMenu } from './CaseQuickMenu';
import { aiReportBlockCount } from '@/simulator/ai/aiReportTypes';
import { modeSwitchPrompt } from './caseCatalogHelpers';
import { Segmented } from './controls';
import { IconMenu, IconMoon, IconPencil, IconPresent, IconReport, IconSun } from './icons';
import { ActionItem, CheckItem, MenuCap, usePopover } from './menu';
import { ANATOMY_CHOICES, ANATOMY_LOAD_FAILED, type AnatomyChoice } from '@/simulator/core/protocol';

/**
 * Minimal top bar:
 * - Left: brand (clickable to return to simulator) + «← Simulador» on secondary screens.
 * - Center: 1-click clinical case picker (anonymous & locked in exam mode).
 * - Right: quiet active-mode badge (only outside default Libre), 1-click Informe (with live count),
 *   1-click Sala oscura toggle, and ONE compact «☰» menu for Estudio/Motilidad, Modo, Calidad, Mostrar, Exportar & Desarrollo.
 */
export function TopBar({ onOpenConsole }: { onOpenConsole?: () => void } = {}) {
  const s = useSimStore(
    useShallow((st) => ({
      anatomy: st.anatomy,
      mode: st.mode,
      measurementsCount: st.measurements.length,
      capturesCount: st.captures.length,
      motionCount: st.wallMotionReadings.length,
      aiBlocksCount: st.mode === 'exam' ? 0 : aiReportBlockCount(st.aiReport),
      setAnatomy: st.setAnatomy,
      setUi: st.setUi,
      screen: st.ui.screen,
      roomMode: st.ui.roomMode,
      minimal: st.ui.minimal,
      devMode: st.ui.devMode,
      reviewMode: st.ui.reviewMode,
    })),
  );
  const isSim = s.screen === 'simulator';
  const classMode = isClassModeOn({ minimal: s.minimal, roomMode: s.roomMode });
  const policy = modePolicy(s.mode);
  const studyItems = s.measurementsCount + s.capturesCount + s.motionCount + s.aiBlocksCount;
  const anatomyStat = useHudStore((h) => String(h.hud?.stats?.['anatomy'] ?? ''));
  const anatomyLoading = anatomyStat.includes('cargando');
  const anatomyError = anatomyStat.startsWith(ANATOMY_LOAD_FAILED);
  // First-class minimalist anatomy selector outside devMode (Analítica | TC 4D); locked in Exam mode.
  // Legacy Rodero stays available when Dev Mode is active.
  const visibleAnatomies: readonly AnatomyChoice[] =
    policy.devToolsAllowed && s.devMode ? ANATOMY_CHOICES : (['analytic', 'ct4d'] as const);

  return (
    <div className="topbar" role="banner">
      <button
        type="button"
        className="brand brand-btn"
        aria-label={isSim ? 'EchoTwin TTE' : 'Volver al simulador'}
        onClick={() => {
          if (!isSim) s.setUi({ screen: 'simulator' });
        }}
        data-tip={isSim ? undefined : 'Volver al simulador'}
      >
        <i className="brand-mark" aria-hidden="true" />
        <span className="brand-name">EchoTwin</span><span className="brand-sub">TTE</span>
      </button>
      {!isSim && (
        <button
          type="button"
          className="ghost topbar-back"
          onClick={() => s.setUi({ screen: 'simulator' })}
        >
          ← Simulador
        </button>
      )}
      <div className="topbar-center">
        <CaseQuickMenu surface="light" />
      </div>
      {isSim && s.mode !== 'exam' && (
        <div className="tool-seg" role="group" aria-label="Anatomía">
          {visibleAnatomies.map((a) => {
            const active = s.anatomy === a;
            const suffix = active && a !== 'analytic' && anatomyLoading ? '…' : active && anatomyError ? ' !' : '';
            const tip =
              active && anatomyError
                ? anatomyStat
                : active && a === 'ct4d' && anatomyStat && !anatomyLoading
                  ? `${anatomyStat} — ${ANATOMY_LABELS[a].tip}`
                  : ANATOMY_LABELS[a].tip;
            return (
              <button
                key={a}
                type="button"
                className={active ? 'active' : ''}
                aria-pressed={active}
                onClick={() => s.setAnatomy(a)}
                data-tip={tip}
              >
                {ANATOMY_LABELS[a].short}
                {suffix}
              </button>
            );
          })}
        </div>
      )}
      {isSim && policy.devToolsAllowed && s.devMode && (
        <button
          className={`notes-btn${s.reviewMode ? ' active' : ''}`}
          aria-pressed={s.reviewMode}
          onClick={() =>
            s.setUi({
              reviewMode: !s.reviewMode,
              consoleTab: s.reviewMode ? 'adquirir' : 'revisar',
            })
          }
          data-tip="Modo revisión: marca y anota sobre la imagen"
          data-tip-key="R"
        >
          <IconPencil size={15} />
          Notas
        </button>
      )}
      {s.mode !== 'sandbox' && (
        <span className="topbar-mode-pill" aria-label={`Modo ${s.mode === 'exam' ? 'Examen' : 'Guiado'}`}>
          {s.mode === 'exam' ? 'Examen' : 'Guiado'}
        </span>
      )}
      <button
        type="button"
        className={`topbar-report-btn${s.screen === 'report' ? ' active' : ''}${studyItems > 0 ? ' has-items' : ''}`}
        aria-pressed={s.screen === 'report'}
        data-tip={s.screen === 'report' ? 'Volver al simulador' : 'Abrir informe ecocardiográfico'}
        onClick={() => s.setUi({ screen: s.screen === 'report' ? 'simulator' : 'report' })}
      >
        <IconReport size={14} />
        <span>Informe</span>
        {studyItems > 0 && <span className="topbar-report-badge">{studyItems}</span>}
      </button>
      {isSim && (
        <button
          type="button"
          className={`icon-btn topbar-present-btn${classMode ? ' active' : ''}`}
          aria-label={classMode ? 'Salir de modo presentación' : 'Activar modo presentación (clase)'}
          aria-pressed={classMode}
          data-tip={classMode ? 'Salir de modo presentación' : 'Modo presentación / clase'}
          data-tip-key="F"
          onClick={() => s.setUi(nextClassModeUi({ minimal: s.minimal, roomMode: s.roomMode }))}
        >
          <IconPresent size={15} />
        </button>
      )}
      <button
        type="button"
        className={`icon-btn topbar-room-btn${s.roomMode ? ' active' : ''}`}
        aria-label={s.roomMode ? 'Cambiar a tema claro' : 'Activar modo sala oscura'}
        aria-pressed={s.roomMode}
        data-tip={s.roomMode ? 'Cambiar a tema claro' : 'Modo sala oscura'}
        onClick={() =>
          s.setUi(
            s.roomMode && s.minimal
              ? { roomMode: false, minimal: false }
              : { roomMode: !s.roomMode },
          )
        }
      >
        {s.roomMode ? <IconSun size={15} /> : <IconMoon size={15} />}
      </button>
      <TopMenu onOpenConsole={onOpenConsole} />
    </div>
  );
}

/** Compact secondary menu: Estudio/Motilidad, Modo, Calidad, Mostrar, Exportar y Desarrollo. */
function TopMenu({ onOpenConsole }: { onOpenConsole?: () => void }) {
  const { open, setOpen, wrap } = usePopover();
  const [recording, setRecording] = useState(false);
  const screen = useSimStore((st) => st.ui.screen);
  const activeOutside = screen !== 'simulator';

  return (
    <div className="menu-wrap" ref={wrap}>
      <button
        type="button"
        className={`menu-btn${open || activeOutside ? ' active' : ''}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Menú"
        data-tip="Modo, calidad, estudio y exportar"
        onClick={() => setOpen(!open)}
      >
        <IconMenu size={16} />
      </button>
      {open && (
        <TopMenuContent
          recording={recording}
          setRecording={setRecording}
          close={() => setOpen(false)}
          onOpenConsole={onOpenConsole}
        />
      )}
    </div>
  );
}

export function TopMenuContent({
  recording,
  setRecording,
  close,
  onOpenConsole,
}: {
  recording: boolean;
  setRecording: (v: boolean) => void;
  close: () => void;
  onOpenConsole?: () => void;
}) {
  const s = useSimStore(
    useShallow((st) => ({
      caseId: st.caseId,
      captures: st.captures.length,
      examFinished: st.examFinished,
      measurements: st.measurements.length,
      mode: st.mode,
      quality: st.quality,
      setMode: st.setMode,
      setQuality: st.setQuality,
      setUi: st.setUi,
      ui: st.ui,
      wallMotion: st.wallMotionReadings.length,
      aiBlocks: st.mode === 'exam' ? 0 : aiReportBlockCount(st.aiReport),
    })),
  );
  const [pendingMode, setPendingMode] = useState<ProductMode | null>(null);
  const policy = modePolicy(s.mode);
  const devOn = policy.devToolsAllowed && s.ui.devMode;
  const activeOutside = s.ui.screen !== 'simulator';
  const classMode = isClassModeOn({ minimal: s.ui.minimal, roomMode: s.ui.roomMode });
  const modePrompt = pendingMode ? modeSwitchPrompt(s, pendingMode) : null;
  const go = (target: 'simulator' | 'report' | 'references') => {
    s.setUi({ screen: target });
    close();
  };
  const pickMode = (target: ProductMode) => {
    if (target === s.mode) {
      setPendingMode(null);
      return;
    }
    if (modeSwitchPrompt(s, target)) setPendingMode(target);
    else {
      setPendingMode(null);
      s.setMode(target);
      close();
    }
  };

  return (
    <div className="menu down top-unified-menu" role="menu" aria-label="Menú principal">
      <MenuCap>Estudio</MenuCap>
      {activeOutside && <ActionItem label="← Volver al simulador" onClick={() => go('simulator')} />}
      <ActionItem
        label={s.measurements + s.captures > 0 ? `Estudio y capturas (${s.measurements + s.captures})` : 'Estudio y capturas'}
        onClick={() => {
          s.setUi({ screen: 'simulator', consoleTab: 'medir', measureSection: 'capturas' });
          onOpenConsole?.();
          close();
        }}
      />
      <ActionItem
        label={s.wallMotion > 0 ? `Motilidad VI (${s.wallMotion})` : 'Motilidad VI'}
        onClick={() => {
          s.setUi({ screen: 'simulator', consoleTab: 'medir', measureSection: 'motilidad' });
          onOpenConsole?.();
          close();
        }}
      />
      {policy.learningScreensEnabled && (
        <ActionItem label="Referencias clínicas" onClick={() => go('references')} />
      )}

      <div className="menu-sep" />
      <MenuCap>Modo</MenuCap>
      <div className="menu-quality">
        <Segmented
          ariaLabel="Modo del producto"
          value={s.mode}
          onChange={(v) => pickMode(v)}
          options={[
            { id: 'sandbox', label: 'Libre' },
            { id: 'guided', label: 'Guiado' },
            { id: 'exam', label: 'Examen' },
          ]}
        />
      </div>
      {modePrompt && pendingMode && (
        <div className="menu-mode-confirm" role="alertdialog" aria-labelledby="menu-mode-switch-title">
          <p id="menu-mode-switch-title" className="case-picker-confirm-title">
            {modePrompt.title}
          </p>
          <p className="case-picker-confirm-body">{modePrompt.body}</p>
          <div className="case-picker-confirm-actions">
            <button
              type="button"
              className="btn-primary-soft"
              onClick={() => {
                const next = pendingMode;
                setPendingMode(null);
                s.setMode(next);
                close();
              }}
            >
              Sí, cambiar
            </button>
            <button type="button" className="ghost" autoFocus onClick={() => setPendingMode(null)}>
              Cancelar
            </button>
          </div>
        </div>
      )}

      <div className="menu-sep" />
      <MenuCap>Calidad de imagen</MenuCap>
      <div className="menu-quality">
        <Segmented
          ariaLabel="Calidad"
          value={s.quality}
          onChange={(v) => s.setQuality(v)}
          options={[
            { id: 'auto', label: 'Auto' },
            { id: 'low', label: 'Baja' },
            { id: 'medium', label: 'Media' },
            { id: 'high', label: 'Alta' },
          ]}
        />
      </div>

      <div className="menu-sep" />
      <MenuCap>Mostrar</MenuCap>
      <CheckItem
        label="Ayudas de vista"
        checked={s.ui.showHints}
        onToggle={() => s.setUi({ showHints: !s.ui.showHints })}
        disabled={!policy.hintsEnabled}
      />
      <CheckItem
        label="Datos sobre imagen"
        checked={s.ui.showHud}
        onToggle={() => s.setUi({ showHud: !s.ui.showHud })}
      />
      <CheckItem
        label="Modo clase (proyector)"
        checked={classMode}
        onToggle={() => s.setUi(nextClassModeUi({ minimal: s.ui.minimal, roomMode: s.ui.roomMode }))}
      />
      <ActionItem
        label={typeof document !== 'undefined' && document.fullscreenElement ? 'Salir de pantalla completa' : 'Pantalla completa'}
        onClick={() => {
          close();
          if (typeof document === 'undefined') return;
          try {
            if (document.fullscreenElement) void document.exitFullscreen?.()?.catch(() => {});
            else void document.documentElement.requestFullscreen?.()?.catch(() => {});
          } catch {
            /* fullscreen unavailable */
          }
        }}
      />
      <CheckItem
        label="ECG"
        checked={s.ui.showEcg}
        onToggle={() => s.setUi({ showEcg: !s.ui.showEcg })}
      />

      <div className="menu-sep" />
      <MenuCap>Exportar y ayuda</MenuCap>
      <ActionItem
        label="Guardar imagen PNG"
        onClick={() => {
          exportDisplayPng(exportCaseTag(s.mode, s.examFinished, s.caseId));
          close();
        }}
      />
      <ActionItem
        label={recording ? 'Grabando clip WebM…' : 'Exportar clip WebM (3 s)'}
        onClick={() => {
          if (recording) return;
          setRecording(true);
          close();
          void recordDisplayClip(exportCaseTag(s.mode, s.examFinished, s.caseId), 3000).finally(
            () => setRecording(false),
          );
        }}
      />
      <ActionItem
        label="Atajos de teclado"
        onClick={() => {
          s.setUi({ shortcutsOpen: true });
          close();
        }}
      />
      <ActionItem
        label="Tutorial de controles"
        onClick={() => {
          s.setUi({ tutorialDone: false });
          close();
        }}
      />

      {policy.devToolsAllowed && (
        <>
          <div className="menu-sep" />
          <MenuCap>Desarrollo</MenuCap>
          <CheckItem
            label="Modo desarrollador"
            checked={s.ui.devMode}
            onToggle={() => s.setUi({ devMode: !s.ui.devMode })}
          />
          {devOn && (
            <>
              <CheckItem
                label="Modo revisión"
                checked={s.ui.reviewMode}
                onToggle={() =>
                  s.setUi({
                    reviewMode: !s.ui.reviewMode,
                    consoleTab: s.ui.reviewMode ? 'adquirir' : 'revisar',
                  })
                }
              />
              <CheckItem
                label="Superposición física"
                checked={s.ui.showPhysics}
                onToggle={() => s.setUi({ showPhysics: !s.ui.showPhysics })}
              />
              <CheckItem
                label="Panel Dev"
                checked={s.ui.devPanel}
                onToggle={() => s.setUi({ devPanel: !s.ui.devPanel })}
              />
            </>
          )}
        </>
      )}
    </div>
  );
}
