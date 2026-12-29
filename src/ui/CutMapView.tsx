import { probeKey } from '@/simulator/core/acquisitionKeys';
import { useEffect, useRef } from 'react';
import { frameBus } from '@/app/frameBus';
import { STRUCTURE_LABELS } from '@/app/review';
import {
  segmentLayerOn,
  useHudStore,
  useSegmentHover,
  useSimStore,
  useStructureHover,
} from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { computeSectorMapping, type SectorMapping } from '@/simulator/renderer/scanConvert';
import {
  beamMarks,
  type BeamMarks,
  boneShadow,
  computeStructureStats,
  AIR_SHADOW_LABEL,
  CUT_AIR_SHADOW,
  cutMapHoverText,
  cutMapLabelFloor,
  cutMapLabelRank,
  type CutMapLeaderLabel,
  CutMapPainter,
  depthRuler,
  despeckledSectionFor,
  frozenCutMapLabel,
  frozenLabelIds,
  isCutMapHoverable,
  labelObstacles,
  labelsClearOf,
  labelsOnCurrentSection,
  type MapPoint,
  nearestSampleLut,
  placeLabels,
  resolveCutMapLeaderCallouts,
  zoomWindowOutline,
} from './cutMap';
import { cutMapStoreChanged } from './cutMapInvalidation';
import { SegmentAnchors } from './segmentAnchors';
import { paintSegmentMap, segmentIds, segmentNames } from './segmentMap';
import { canvasFont } from './canvasFonts';

/**
 * Whether the interface's fonts have arrived (decision 201): the labels are placed with `measureText`, and a placement
 * measured with the fallback face before Inter loaded would stay cached until the probe moved.
 */
let fontsReady = false;
if (typeof document !== 'undefined' && 'fonts' in document)
  void document.fonts.ready.then(() => {
    fontsReady = true;
  });

/**
 * Second view of the navigator (decision 141): the imaging plane as a colour-coded map of the structures it
 * passes through, scan-converted from the structure map of the frame on screen. It is the same plane as the
 * image by construction (same beam, phase, sector, depth and left–right convention), drawn in the model's
 * colours with the names of the regions the plane cuts and a depth ruler, and the image's beam marks (M/Doppler cursor,
 * sample volume, colour box, index dot) so the learner sees what they fall on; with the names on, the PW/TDI gate names
 * the structure it samples. It always draws the whole sector with the
 * probe at its apex, like a scanner's reference thumbnail: with the image zoomed, a dashed outline marks the part the
 * image shows. What lies behind a rib, the sternum or the spine is dimmed, as the image darkens it. Hovering names the
 * structure under the cursor, here or on the image, and the bone that shadows it there. With the segment layer on
 * (decision 152) the LV myocardium is coloured and numbered by the segment of the tissue the plane crosses, from the
 * frame's segment channel; a click selects a segment, the same selection as the polar map of the segment panel. The
 * probe is driven from the torso view.
 */
/**
 * The box a label takes on the cut map: its measured width and the line height of the current font, plus the 3 px dark
 * halo every label is stroked with. Measured as 12-13 px tall with 2 px of margin, two labels whose halos and descenders
 * touched still counted as apart, and «pared VD», «VD» and «septo» drew over each other.
 */
function labelBox(ctx: CanvasRenderingContext2D): (text: string) => { w: number; h: number } {
  const px = Number(/(\d+(?:\.\d+)?)px/.exec(ctx.font)?.[1] ?? 12);
  const halo = 3;
  return (text) => ({ w: ctx.measureText(text).width + halo + 2, h: Math.ceil(px * 1.25) + halo });
}

export function CutMapView() {
  const ref = useRef<HTMLDivElement>(null);
  const hoverRef = useRef<HTMLDivElement>(null);
  const segmentsOn = useSimStore(segmentLayerOn);
  const navGray = useSimStore((s) => s.ui.navGray);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const canvas = document.createElement('canvas');
    el.appendChild(canvas);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    // the map is painted at CSS resolution (one lookup per pixel) and scaled onto the device-pixel canvas;
    // ruler and labels are drawn at device resolution so the text stays crisp
    const back = document.createElement('canvas');
    const backCtx = back.getContext('2d');
    if (!backCtx) return;
    // the frame the HUD holds until the next one comes: frozen, a frame comes only when the image changes, and a map
    // opened on a frozen image stayed empty
    let latest: SimOutput | null = useHudStore.getState().hud;
    let lut: Int32Array | null = null;
    let lutKey = '';
    let cutPainter: CutMapPainter | null = null;
    let mapping: SectorMapping | null = null;
    let backImg: ImageData | null = null;
    let raf = 0;
    let airHover = false;
    let cssW = 0,
      cssH = 0;
    // labels hold still while the probe rests: the medoid of their places over one beat (decision 181); they used to
    // be re-placed a few times a second and followed the wall through the beat
    const segAnchors = new SegmentAnchors();
    const structAnchors = new SegmentAnchors();
    const restKey = (): string => {
      const pr =
        latest?.frozen && latest.acquisition
          ? latest.acquisition.probe
          : useSimStore.getState().probe;
      return probeKey(pr);
    };
    // per-sample segment ids of the latest frame in the model shown (recomputed per frame and model)
    let ids: Uint8Array | null = null;
    let idsOf: SimOutput | null = null;
    let idsModel = '';
    const segmentIdsNow = (out: SimOutput): Uint8Array | null => {
      const model = useSimStore.getState().ui.segmentModel;
      if (out.segment.length !== out.structure.length) return null;
      if (idsOf !== out || idsModel !== model || !ids) {
        ids = segmentIds(out.segment, model, ids ?? undefined);
        idsOf = out;
        idsModel = model;
      }
      return ids;
    };

    const structuresNow = (out: SimOutput): Uint8Array =>
      despeckledSectionFor(out.structure, out.polar.lines, out.polar.samples);
    // a still frozen frame: in cine playback each frame is placed on its own, and the small landmarks would blink
    const stillFrame = (out: SimOutput): boolean => out.frozen && !useSimStore.getState().cinePlaying;
    // the ids the names are placed on: on a still frozen frame the valve parts under one landmark (`frozenLabelIds`)
    let labelIdsBuf: Uint8Array | undefined;
    let labelIdsOf: SimOutput | null = null;
    const labelIdsNow = (out: SimOutput): Uint8Array => {
      if (!stillFrame(out)) return structuresNow(out);
      if (out !== labelIdsOf || !labelIdsBuf) {
        labelIdsBuf = frozenLabelIds(structuresNow(out), labelIdsBuf);
        labelIdsOf = out;
      }
      return labelIdsBuf;
    };
    // the samples behind a rib, the sternum or the spine, dimmed on the map as the image darkens them
    let shadow: Uint8Array | undefined;
    let shadowOf: SimOutput | null = null;
    const shadowNow = (out: SimOutput): Uint8Array => {
      if (out !== shadowOf || !shadow) {
        if (shadow?.length !== out.structure.length) shadow = new Uint8Array(out.structure.length);
        boneShadow(structuresNow(out), out.polar.samples, shadow);
        shadowOf = out;
      }
      return shadow;
    };

    const draw = () => {
      raf = 0;
      const out = latest;
      const p = out?.polar;
      if (!out || !p || out.structure.length !== p.lines * p.samples || cssW < 8 || cssH < 8)
        return;
      const st = useSimStore.getState();
      const invertLR = st.settings.invertLR;
      // always the whole sector (zoom 1): the image's zoom is the dashed window drawn over it
      const key = `${p.lines}x${p.samples}|${p.sectorRad.toFixed(4)}|${p.depthCm}|${cssW}x${cssH}|${invertLR ? 1 : 0}`;
      if (key !== lutKey || !lut || !mapping) {
        mapping = computeSectorMapping({ ...p, elevationSamples: 1, focusCm: 0 }, cssW, cssH, invertLR);
        lut = nearestSampleLut(p, mapping);
        cutPainter = null;
        lutKey = key;
        if (back.width !== cssW || back.height !== cssH || !backImg) {
          back.width = cssW;
          back.height = cssH;
          backImg = backCtx.createImageData(cssW, cssH);
        } else {
          // Clear previously active sector pixels so outside-sector alpha=0 pixels stay RGB=0 (no edge bleed).
          backImg.data.fill(0);
        }
      }
      const img = backImg!;
      const structures = structuresNow(out);
      const shade = shadowNow(out);
      const segIds = segmentLayerOn(st) ? segmentIdsNow(out) : null;
      const anatomyKey = out.acquisition ? `${out.acquisition.anatomy}|${out.acquisition.modelVersion}|${out.acquisition.sessionEpoch}` : '';
      const stats = segIds
        ? paintSegmentMap(
            img.data, lut, structures, segIds, cssW, st.ui.selectedSegment,
            useSegmentHover.getState().id, shade,
          )
        : null;
      if (!segIds) {
        cutPainter ??= new CutMapPainter(p, mapping);
        const storeHoverId = useStructureHover.getState().id;
        cutPainter.paint(
          img.data,
          structures,
          airHover
            ? CUT_AIR_SHADOW
            : storeHoverId !== null && isCutMapHoverable(storeHoverId)
              ? storeHoverId
              : null,
          shade,
          st.ui.navGray,
        );
      }
      backCtx.putImageData(img, 0, 0);
      const dpr = canvas.width / cssW;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(back, 0, 0, canvas.width, canvas.height);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawCutSectorBevel(ctx, mapping);
      // with the segments numbered, the depth numbers carry their unit so they are not read as segments; the labels
      // keep clear of them and of the index dot (`labelObstacles`)
      drawRuler(ctx, mapping, p.depthCm, segIds !== null);
      // Resolve beam marks before drawing labels so the dashed cursor line and Color ROI box sit cleanly
      // beneath structure/segment names (never slicing across "VI"/"TIA"), while the PW/TDI gate, gate tag,
      // and probe index dot draw on top so the sample volume is never obscured.
      const displayed = out.acquisition && out.gate?.trackedDepthCm !== undefined
        ? { ...out.acquisition, gateDepthCm: out.gate.trackedDepthCm } : out.acquisition;
      let marks: BeamMarks;
      if (segIds) {
        marks = beamMarks(mapping, displayed);
        drawZoomWindow(ctx, zoomWindowOutline(out.sector, mapping));
        drawBeamGuides(ctx, marks);
        // segment numbers: every segment in the plane gets its number, still while the probe rests (decision 181)
        ctx.font = canvasFont(12, 'ui', 700);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const segBox = labelBox(ctx);
        const segObstacles = labelObstacles(mapping, p.depthCm, true);
        const segKey = `${key}|seg|${st.ui.segmentModel}|${st.caseId}|${anatomyKey}|${restKey()}|${fontsReady}`;
        if (segAnchors.wants(segKey, out))
          segAnchors.add(
            segKey,
            out,
            placeLabels(
              stats!,
              lut,
              segIds,
              cssW,
              Math.max(12, 0.0008 * cssW * cssH),
              segBox,
              out.frozen ? undefined : new Set(segAnchors.view().labels.map((l) => l.id)),
              (id) => String(id),
              undefined,
              segObstacles,
            ),
            null,
          );
        const labelsShown = labelsOnCurrentSection(
          segAnchors.view().labels,
          lut,
          segIds,
          cssW,
          mapping.pxPerCm,
          segBox,
          segObstacles,
        );
        ctx.lineJoin = 'round';
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        ctx.fillStyle = '#ffffff';
        for (const l of labelsShown) {
          ctx.strokeText(l.text, l.x, l.y);
          ctx.fillText(l.text, l.x, l.y);
        }
      } else if (st.ui.navLabels) {
        ctx.font = canvasFont(11, 'ui', 600);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const box = labelBox(ctx);
        const obstacles = labelObstacles(mapping, p.depthCm);
        const still = stillFrame(out);
        const structKey = `${key}|${st.caseId}|${anatomyKey}|${restKey()}|${fontsReady}|${still}`;
        const labelIds = labelIdsNow(out);
        let regionStats: ReturnType<typeof computeStructureStats> | null = null;
        if (structAnchors.wants(structKey, out)) {
          regionStats = computeStructureStats(lut, labelIds, cssW);
          structAnchors.add(
            structKey,
            out,
            placeLabels(
              regionStats,
              lut,
              labelIds,
              cssW,
              cutMapLabelFloor(cssW, cssH, still),
              box,
              still ? undefined : new Set(structAnchors.view().labels.map((l) => l.id)),
              still ? frozenCutMapLabel : undefined,
              cutMapLabelRank,
              obstacles,
            ),
            null,
          );
        }
        marks = beamMarks(mapping, out.acquisition, out.gate, box, out);
        drawZoomWindow(ctx, zoomWindowOutline(out.sector, mapping));
        drawBeamGuides(ctx, marks);
        // the gate's name goes first: a structure name it would cover is dropped; rank-0 chambers place ahead of lower-rank labels
        const orderedLabels = [...structAnchors.view().labels].sort(
          (a, b) => cutMapLabelRank(a.id) - cutMapLabelRank(b.id),
        );
        const inlineCleared = labelsClearOf(
          labelsOnCurrentSection(orderedLabels, lut, labelIds, cssW, mapping.pxPerCm, box, obstacles),
          marks.tag,
          box,
          marks.gate,
        );
        const { inline: labelsShown, leaders } = still
          ? resolveCutMapLeaderCallouts(
              inlineCleared,
              regionStats ?? computeStructureStats(lut, labelIds, cssW),
              lut,
              labelIds,
              cssW,
              cssH,
              mapping,
              box,
              obstacles,
              true,
              invertLR,
              marks.tag?.text ?? null,
            )
          : { inline: inlineCleared, leaders: [] };
        ctx.lineJoin = 'round';
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
        ctx.fillStyle = '#f4f6fa';
        for (const l of labelsShown) {
          ctx.strokeText(l.text, l.x, l.y);
          ctx.fillText(l.text, l.x, l.y);
        }
        if (leaders.length) drawLeaderLabels(ctx, leaders);
      } else {
        marks = beamMarks(mapping, displayed);
        drawZoomWindow(ctx, zoomWindowOutline(out.sector, mapping));
        drawBeamGuides(ctx, marks);
      }
      // Draw the PW/TDI gate bars, gate structure tag, and probe index dot over names so they are never obscured.
      drawBeamForeground(ctx, marks);
    };
    const schedule = () => {
      if (!raf) raf = requestAnimationFrame(draw);
    };
    const setAirHover = (next: boolean) => {
      if (airHover !== next) {
        airHover = next;
        schedule();
      }
    };
    const unsubFrames = frameBus.subscribe((out) => {
      // frames without a structure map (M-mode and spectral strips share the bus) keep the last one drawn
      if (out.structure.length === out.polar.lines * out.polar.samples) {
        latest = out;
        schedule();
      }
    });
    const unsubStore = useSimStore.subscribe((next, prev) => {
      if (segmentLayerOn(next)) airHover = false;
      if (cutMapStoreChanged(prev, next)) schedule();
    });
    const unsubHover = useSegmentHover.subscribe(schedule);
    const unsubStructHover = useStructureHover.subscribe((next, prev) => {
      const fromPeer = next.source === 'image' || next.source === 'heart';
      const wasPeer = prev.source === 'image' || prev.source === 'heart';
      if (fromPeer) airHover = false;
      // pointed at on the image or 3D heart: the structure lights up here and the hover line names it
      const line = hoverRef.current;
      if (line && fromPeer) {
        const hoverable = next.id !== null && isCutMapHoverable(next.id);
        line.textContent = hoverable
          ? cutMapHoverText(
              next.id === CUT_AIR_SHADOW ? AIR_SHADOW_LABEL : (STRUCTURE_LABELS[next.id!] ?? ''),
              next.bone,
            )
          : '';
      } else if (line && wasPeer) line.textContent = '';
      schedule();
    });
    const resize = () => {
      const nextCssW = el.clientWidth || 0;
      const nextCssH = el.clientHeight || 0;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const nextW = Math.max(1, Math.round(nextCssW * dpr));
      const nextH = Math.max(1, Math.round(nextCssH * dpr));
      if (
        nextCssW === cssW &&
        nextCssH === cssH &&
        canvas.width === nextW &&
        canvas.height === nextH
      ) {
        return;
      }
      cssW = nextCssW;
      cssH = nextCssH;
      // Only mutate canvas backing-store dimensions when they actually changed, and repaint immediately
      // so ResizeObserver callbacks never flash Corte ecográfico black between animation frames.
      if (canvas.width !== nextW || canvas.height !== nextH) {
        canvas.width = nextW;
        canvas.height = nextH;
      }
      if (raf) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
      draw();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();
    /** Polar sample under a mouse event (−1 outside the sector). */
    const sampleAt = (e: MouseEvent): number => {
      if (!lut) return -1;
      const r = canvas.getBoundingClientRect();
      const x = Math.floor(((e.clientX - r.left) / r.width) * cssW);
      const y = Math.floor(((e.clientY - r.top) / r.height) * cssH);
      return x >= 0 && y >= 0 && x < cssW && y < cssH ? lut[y * cssW + x]! : -1;
    };
    /** Segment id under a mouse event in the model shown, 0 when none (or the layer is off). */
    const segmentAt = (k: number): number => {
      const out = latest;
      if (!out || k < 0 || !segmentLayerOn(useSimStore.getState())) return 0;
      return segmentIdsNow(out)?.[k] ?? 0;
    };
    const onMove = (e: MouseEvent) => {
      const hover = hoverRef.current;
      if (!hover) return;
      const out = latest;
      if (!out || !lut) {
        setAirHover(false);
        hover.textContent = '';
        return;
      }
      const st = useSimStore.getState();
      const segOn = segmentLayerOn(st);
      const k = sampleAt(e);
      const seg = segmentAt(k);
      useSegmentHover.getState().setHover(seg > 0 ? seg : null, 'cut');
      if (seg > 0) {
        setAirHover(false);
        useStructureHover.getState().setHover(null, 'cut');
        const n = segmentNames(seg, st.ui.segmentModel);
        hover.textContent = `${seg} · ${n.es}`;
        return;
      }
      const rawId = k >= 0 ? (structuresNow(out)[k] ?? 0) : -1;
      if (rawId === CUT_AIR_SHADOW) {
        // highlight air shadow locally on the map without publishing CUT_AIR_SHADOW to `useStructureHover`,
        // so the B-mode overlay and 3D navigator do not redraw for an artifact they never outline
        useStructureHover.getState().setHover(null, 'cut');
        setAirHover(!segOn);
        hover.textContent = AIR_SHADOW_LABEL;
        return;
      }
      setAirHover(false);
      const id = isCutMapHoverable(rawId) ? rawId : 0;
      // the structure under the pointer lights up here and is outlined on the image (decision 202); with the segment
      // layer on, the map paints segments and the structure is not lit, so the image does not outline it either
      useStructureHover.getState().setHover(id > 0 && !segOn ? id : null, 'cut');
      hover.textContent = id > 0 ? cutMapHoverText(STRUCTURE_LABELS[id] ?? '', shadowNow(out)[k] ?? 0) : '';
    };
    const onClick = (e: MouseEvent) => {
      const st = useSimStore.getState();
      if (!segmentLayerOn(st)) return;
      const seg = segmentAt(sampleAt(e));
      st.setUi({ selectedSegment: seg > 0 && seg !== st.ui.selectedSegment ? seg : null });
    };
    const onLeave = () => {
      setAirHover(false);
      useSegmentHover.getState().setHover(null, 'cut');
      useStructureHover.getState().setHover(null, 'cut');
      if (hoverRef.current) hoverRef.current.textContent = '';
    };
    canvas.addEventListener('mousemove', onMove);
    canvas.addEventListener('mouseleave', onLeave);
    canvas.addEventListener('click', onClick);
    return () => {
      if (raf) cancelAnimationFrame(raf);
      airHover = false;
      unsubFrames();
      unsubStore();
      unsubHover();
      unsubStructHover();
      // the map can unmount with the pointer over it (split off, rail hidden): nothing fires mouseleave then
      useSegmentHover.getState().setHover(null, 'cut');
      useStructureHover.getState().setHover(null, 'cut');
      ro.disconnect();
      canvas.removeEventListener('mousemove', onMove);
      canvas.removeEventListener('mouseleave', onLeave);
      canvas.removeEventListener('click', onClick);
      el.removeChild(canvas);
    };
  }, []);

  return (
    <div
      className="cut-map"
      aria-label={
        segmentsOn
          ? 'Corte ecográfico: segmentos del ventrículo izquierdo que atraviesa el plano de la imagen'
          : 'Corte ecográfico: estructuras en el plano de la imagen'
      }
    >
      <div className="cut-map-head">
        <span className="torso-caption bottom">
          {segmentsOn ? 'Corte ecográfico · segmentos' : 'Corte ecográfico'}
        </span>
        <div className="cut-map-hover" ref={hoverRef} aria-live="off" />
        {!segmentsOn && (
          <button
            type="button"
            className={`cut-gray-btn${navGray ? ' active' : ''}`}
            aria-pressed={navGray}
            aria-label={navGray ? 'Cambiar mapa del corte a color anatómico' : 'Cambiar mapa del corte a escala de grises'}
            data-tip={navGray ? 'Paleta en grises activa (clic para color anatómico)' : 'Ver mapa del corte en escala de grises ecográfica'}
            onClick={() => useSimStore.getState().setUi({ navGray: !navGray })}
          >
            Gris
          </button>
        )}
      </div>
      <div className="cut-map-body" ref={ref} />
    </div>
  );
}

/** Depth ruler down the left edge of the sector (`depthRuler`): a tick per centimetre, a number every five. */
function drawRuler(
  ctx: CanvasRenderingContext2D,
  m: SectorMapping,
  depthCm: number,
  withUnit = false,
): void {
  ctx.strokeStyle = '#f59e0b';
  ctx.fillStyle = '#fbbf24';
  ctx.lineWidth = 1.2;
  ctx.font = canvasFont(10, 'mono');
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.beginPath();
  for (const t of depthRuler(m, depthCm, withUnit)) {
    ctx.moveTo(t.x0, t.y0);
    ctx.lineTo(t.x1, t.y1);
    if (t.number) ctx.fillText(t.number.text, t.number.x, t.number.y);
  }
  ctx.stroke();
}

/**
 * The image overlay's beam marks on the map, in its colours (amber spectral cursor and gate, cyan M-mode cursor, green
 * colour box, blue index dot), each over a thin dark edge so it holds on the coloured map, and the name of the PW/TDI
 * sample volume's structure in the gate's amber, with the labels' dark halo.
 */
function strokeCutMark(
  ctx: CanvasRenderingContext2D,
  path: () => void,
  colour: string,
  width: number,
  dash: number[] = [],
): void {
  ctx.setLineDash(dash);
  ctx.beginPath();
  path();
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
  ctx.lineWidth = width + 1.6;
  ctx.stroke();
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.stroke();
}

/** Background beam guides (Color ROI box and dashed M-mode/Doppler cursor) drawn beneath labels. */
export function drawBeamGuides(ctx: CanvasRenderingContext2D, k: BeamMarks): void {
  if (!k.box && !k.line) return;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const box = k.box;
  if (box) {
    strokeCutMark(
      ctx,
      () => box.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y))),
      'rgba(102, 224, 160, 0.85)',
      1.2,
    );
  }
  const line = k.line;
  if (line) {
    strokeCutMark(
      ctx,
      () => {
        ctx.moveTo(line.x0, line.y0);
        ctx.lineTo(line.x1, line.y1);
      },
      line.kind === 'm-mode' ? '#5cc8ff' : '#ffc857',
      1.2,
      [4, 3],
    );
  }
  ctx.restore();
}

/** Foreground beam marks (PW/TDI sample volume gate, gate structure tag, and probe index dot) drawn over labels. */
export function drawBeamForeground(ctx: CanvasRenderingContext2D, k: BeamMarks): void {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const focus = k.focus;
  if (focus) {
    strokeCutMark(ctx, () => {
      focus.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
      ctx.closePath();
    }, '#ffc857', 1.5);
  }
  const drawBars = (bars: BeamMarks['gate'], ghost: boolean) => {
    strokeCutMark(
      ctx,
      () => {
        for (const g of bars) {
          ctx.moveTo(g.x0, g.y0);
          ctx.lineTo(g.x1, g.y1);
        }
      },
      ghost ? 'rgba(255, 200, 87, 0.65)' : '#ffc857',
      ghost ? 1.5 : 2,
      ghost ? [2, 2] : [],
    );
  };
  if (k.ghostGates?.length) drawBars(k.ghostGates, true);
  if (k.gate.length) drawBars(k.gate, false);
  ctx.setLineDash([]);
  if (k.tag) {
    ctx.font = canvasFont(11, 'ui', 600);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
    ctx.strokeText(k.tag.text, k.tag.x, k.tag.y);
    ctx.fillStyle = '#ffc857';
    ctx.fillText(k.tag.text, k.tag.x, k.tag.y);
  }
  ctx.fillStyle = 'rgba(92, 200, 255, 0.22)';
  ctx.beginPath();
  ctx.arc(k.dot.x, k.dot.y, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#6ad1ff';
  ctx.beginPath();
  ctx.arc(k.dot.x, k.dot.y, 3, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(218, 244, 255, 0.72)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
}

/** The zoomed image's window on the map: a thin dashed outline over a dark edge, like the beam marks. */
function drawZoomWindow(ctx: CanvasRenderingContext2D, outline: MapPoint[] | null): void {
  if (!outline) return;
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.lineJoin = 'round';
  ctx.beginPath();
  outline.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
  ctx.lineWidth = 2.6;
  ctx.stroke();
  ctx.strokeStyle = 'rgba(232, 238, 246, 0.85)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
}

function drawCutSectorBevel(ctx: CanvasRenderingContext2D, m: SectorMapping): void {
  const half = m.sectorRad / 2;
  const rMax = m.depthCm * m.pxPerCm;
  if (rMax < 16) return;
  const startAngle = Math.PI / 2 - half;
  const endAngle = Math.PI / 2 + half;
  const rCap = Math.min(rMax * 0.06, Math.max(3, 0.34 * m.pxPerCm));
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(m.apexX, m.apexY);
  ctx.arc(m.apexX, m.apexY, rMax, startAngle, endAngle);
  ctx.closePath();
  ctx.strokeStyle = 'rgba(156, 186, 222, 0.2)';
  ctx.lineWidth = 0.85;
  ctx.stroke();
  if (m.apexY >= -rCap) {
    ctx.beginPath();
    ctx.moveTo(m.apexX, m.apexY);
    ctx.arc(m.apexX, m.apexY, rCap, startAngle - 0.04, endAngle + 0.04);
    ctx.closePath();
    ctx.fillStyle = '#000000';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(m.apexX, m.apexY, rCap, startAngle, endAngle);
    ctx.strokeStyle = 'rgba(160, 194, 232, 0.34)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  ctx.restore();
}

/** Crisp elbow leader lines and side-aligned marginal text for fine frozen-frame structures (valves, Pap. AL/PM). */
function drawLeaderLabels(ctx: CanvasRenderingContext2D, leaders: readonly CutMapLeaderLabel[]): void {
  ctx.save();
  ctx.font = canvasFont(10.5, 'ui', 600);
  ctx.textBaseline = 'middle';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const l of leaders) {
    const w = ctx.measureText(l.text).width;
    const textEndX = l.side === 'left' ? l.lx + w + 3 : l.lx - w - 3;
    // Dark outline under hairline so leader stays legible over both color and grayscale fills
    ctx.beginPath();
    ctx.moveTo(l.ax, l.ay);
    ctx.lineTo(l.elbowX, l.ly);
    ctx.lineTo(textEndX, l.ly);
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.strokeStyle = 'rgba(206, 232, 248, 0.85)';
    ctx.lineWidth = 1.05;
    ctx.stroke();
    // Anchor dot strictly inside the structure's tissue
    ctx.beginPath();
    ctx.arc(l.ax, l.ay, 2.1, 0, Math.PI * 2);
    ctx.fillStyle = '#6ad1ff';
    ctx.fill();
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.8)';
    ctx.lineWidth = 0.9;
    ctx.stroke();
    // Marginal label text
    ctx.textAlign = l.side === 'left' ? 'left' : 'right';
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.82)';
    ctx.strokeText(l.text, l.lx, l.ly);
    ctx.fillStyle = '#e6f4ff';
    ctx.fillText(l.text, l.lx, l.ly);
  }
  ctx.restore();
}
