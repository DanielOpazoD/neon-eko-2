import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import { defineConfig, loadEnv, type Plugin } from 'vite';
import { buildSw, swBuildFlags } from './scripts/buildSw.mjs';
import { stripGlslTemplateComments } from './src/simulator/renderer/gpu/glslStrip.ts';

function glslStrip(): Plugin {
  return {
    name: 'echotwin-glsl-strip',
    apply: 'build',
    enforce: 'pre',
    transform(code, id) {
      if (
        !/[\\/]src[\\/]simulator[\\/]renderer[\\/]gpu[\\/]glsl(?!Strip)[A-Z][A-Za-z]+\.ts$/.test(
          id,
        )
      ) {
        return null;
      }
      return { code: stripGlslTemplateComments(code), map: null };
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, import.meta.dirname, ['VITE_', 'ECHOTWIN_']);
  const { pilot, disableSw } = swBuildFlags(mode, env);
  let distDir: string;
  return {
    define: disableSw ? { 'import.meta.env.VITE_DISABLE_SW': '"1"' } : {},
    plugins: [
      react(),
      glslStrip(),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." still resolve in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build' as const,
        configResolved(config) {
          distDir = path.resolve(config.root, config.build.outDir);
        },
        closeBundle(error?: Error): void {
          // Blind editions use their own document and deliberately omit the atlas.
          if (error || pilot) return;
          const srcAssets = path.resolve(import.meta.dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, { recursive: true, force: true });
            if (!disableSw) buildSw(distDir);
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(import.meta.dirname, 'src'),
      },
    },
    build: {
      target: 'es2022',
      sourcemap: false,
      chunkSizeWarningLimit: 1200,
    },
    worker: {
      format: 'es' as const,
      plugins: () => [glslStrip()],
    },
    server: {
      // Allow AI Studio preview proxy hostnames (Vite 8 blocks external Host headers by default).
      allowedHosts: true as const,
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
