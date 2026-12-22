import { create } from 'zustand';
import { createAcquisitionSlice } from './store/acquisitionSlice';
import { createEducationSlice } from './store/educationSlice';
import { createReviewSlice } from './store/reviewSlice';
import {
  createUiSlice,
  outlinedStructure,
  useHudStore,
  useSegmentHover,
  useSegmentOrientation,
  useStructureHover,
} from './store/uiSlice';
import type { SimStore } from './store/types';

export type {
  AcquisitionSlice,
  ArtifactLabOverrides,
  ConsoleTab,
  EducationSlice,
  NavCutMode,
  NavigatorLayers,
  PresetAnimationState,
  ProductMode,
  ReviewSlice,
  SimStore,
  StudyCapture,
  TeachingArrow,
  UiPrefs,
  UiSlice,
} from './store/types';

export {
  START_PROBE,
  START_VIEW_ID,
  flowAngleBadgeOn,
  imageAiSegOn,
  imageAnatomyLabelsOn,
  imageSegmentsOn,
  imageStrainOn,
  imageStructureHoverOn,
  intercostalTagOn,
  isClassModeOn,
  navigatorLayers,
  nextClassModeUi,
  reviewableCineFirst,
  segmentLayerOn,
} from './store/helpers';

export { outlinedStructure, useHudStore, useSegmentHover, useSegmentOrientation, useStructureHover };

export const useSimStore = create<SimStore>((...a) => ({
  ...createAcquisitionSlice(...a),
  ...createEducationSlice(...a),
  ...createReviewSlice(...a),
  ...createUiSlice(...a),
}));
