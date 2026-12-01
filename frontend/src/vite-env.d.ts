/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of the ModelEval API, e.g. http://localhost:8000 */
  readonly VITE_API_BASE_URL?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

/** Injected by Vite `define` from package.json. */
declare const __APP_VERSION__: string
