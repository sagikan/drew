import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// Where `npm run dev` forwards /api calls: the API started with uvicorn
const DEV_API = "http://localhost:8000";

/* Builds the Content Security Policy for the built page
   GitHub Pages can't send headers, so the CSP is a <meta> tag. Build-only: dev needs inline scripts */
function contentSecurityPolicy(apiUrl) {
  if (apiUrl && !URL.canParse(apiUrl)) {
    throw new Error(`VITE_API_URL is not a valid URL: ${apiUrl}`);
  }

  const apiOrigin = apiUrl ? new URL(apiUrl).origin : "";
  const policy = [
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "style-src 'self'",
    "img-src 'self' data:",
    `connect-src 'self'${apiOrigin ? ` ${apiOrigin}` : ""}`,
    "frame-src 'none'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'"
  ].join("; ");

  return {
    name: "content-security-policy",
    apply: "build",
    transformIndexHtml: () => [
      { tag: "meta", attrs: { "http-equiv": "Content-Security-Policy", content: policy }, injectTo: "head-prepend" },
      { tag: "meta", attrs: { name: "referrer", content: "strict-origin-when-cross-origin" }, injectTo: "head-prepend" }
    ]
  };
}

export default defineConfig(({ command, mode, isPreview }) => {
  const env = loadEnv(mode, import.meta.dirname, "VITE_");

  if (command === "build" && !env.VITE_API_URL) {
    console.warn("VITE_API_URL is not set: the built page will call /api on its own origin.");
  }

  return {
    plugins: [react(), contentSecurityPolicy(env.VITE_API_URL)],
    base: command === "build" || isPreview ? "/drew/" : "/",
    server: { proxy: { "/api": DEV_API } },
    worker: { format: "es" },
    test: {
      environment: "jsdom",
      include: ["src/**/__tests__/**/*.test.{js,jsx}"],
      setupFiles: ["./tests/setup.js"],
      restoreMocks: true,
      unstubGlobals: true,
      unstubEnvs: true
    }
  };
});
