import { useSimStore } from '@/app/store';
import { exportDisplayPng } from '@/app/exportImage';

export function TopBar() {
  const modality = useSimStore((state) => state.modality);
  return (
    <div className="topbar" style={{ justifyContent: 'space-between' }}>
      <strong>EKO-OPENAI</strong>
      <button type="button" onClick={() => exportDisplayPng(location.hash.slice(1) + '-' + modality)}>
        Descargar captura PNG
      </button>
    </div>
  );
}
