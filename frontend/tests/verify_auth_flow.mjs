/**
 * Frontend Firebase authentication + Axios interceptor regression tests.
 * Uses Vite's SSR loader so the exact src/services/api.js and authService.js
 * modules run without external network calls or real credentials.
 */

import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");

async function runTests() {
  const server = await createServer({
    root: frontendRoot,
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });

  try {
    const { default: api } = await server.ssrLoadModule("/src/services/api.js");
    const { auth } = await server.ssrLoadModule("/src/firebase.js");
    const { detectNews } = await server.ssrLoadModule("/src/services/detectionService.js");
    const { getIdToken } = await server.ssrLoadModule("/src/services/authService.js");

    // 1. Verify request waits for authStateReady() before reading auth.currentUser
    let readyResolved = false;
    const mockUser = {
      uid: "uid_frontend_test",
      getIdToken: async (forceRefresh = false) =>
        forceRefresh ? "fresh-token-2" : "cached-token-1",
    };

    Object.defineProperty(auth, "authStateReady", {
      configurable: true,
      value: async () => {
        await new Promise((r) => setTimeout(r, 15));
        readyResolved = true;
      },
    });
    Object.defineProperty(auth, "currentUser", {
      configurable: true,
      get: () => (readyResolved ? mockUser : null),
    });

    const resolvedToken = await getIdToken();
    assert.equal(resolvedToken, "cached-token-1");

    // 2. Verify Authorization Bearer header + automatic 401 force-refresh retry
    const seenAuthHeaders = [];
    let attempt = 0;
    api.defaults.adapter = async (cfg) => {
      const authHeader =
        typeof cfg.headers?.get === "function"
          ? cfg.headers.get("Authorization")
          : cfg.headers?.Authorization;
      seenAuthHeaders.push(authHeader);
      attempt += 1;

      if (attempt === 1) {
        return Promise.reject({
          config: cfg,
          response: {
            status: 401,
            data: { success: false, error: "Invalid or expired Firebase ID token" },
          },
        });
      }

      return {
        status: 200,
        data: {
          success: true,
          detection_type: "news",
          prediction: "REAL",
          confidence: 0.91,
        },
        headers: {},
        config: cfg,
      };
    };

    const prediction = await detectNews({
      title: "Federal Reserve policy update",
      content: "The central bank held interest rates steady following Thursday meeting.",
    });

    assert.equal(prediction.prediction, "REAL");
    assert.deepEqual(seenAuthHeaders, [
      "Bearer cached-token-1",
      "Bearer fresh-token-2",
    ]);

    // 3. Verify persistent 401 surfaces clean Error with status=401 without looping
    api.defaults.adapter = async (cfg) =>
      Promise.reject({
        config: cfg,
        response: {
          status: 401,
          data: { success: false, error: "Invalid or expired Firebase ID token" },
        },
      });

    await assert.rejects(
      () => detectNews({ title: "Test", content: "Another test article body here." }),
      (err) => err.status === 401 && /Invalid or expired Firebase ID token/i.test(err.message)
    );

    console.log("Frontend auth interceptor & token refresh regression checks: PASSED");
  } finally {
    await server.close();
  }
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
