import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer as createHttpServer } from "node:http";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer as createViteServer } from "vite";

async function listen(server) {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return `http://127.0.0.1:${server.address().port}`;
}

test("local model requests keep the Vite host for FastAPI's origin check", async (t) => {
  let forwardedRequest;
  const backend = createHttpServer(async (request, response) => {
    request.setEncoding("utf8");
    let body = "";
    for await (const chunk of request) body += chunk;
    forwardedRequest = { method: request.method, path: request.url, body: JSON.parse(body) };
    response.writeHead(request.headers.origin === `http://${request.headers.host}` ? 204 : 403);
    response.end();
  });
  t.after(() => backend.close());
  const target = await listen(backend);
  const previousTarget = process.env.TDBERT_DEV_API_URL;
  process.env.TDBERT_DEV_API_URL = target;
  t.after(() => {
    if (previousTarget === undefined) delete process.env.TDBERT_DEV_API_URL;
    else process.env.TDBERT_DEV_API_URL = previousTarget;
  });

  const vite = await createViteServer({
    root: fileURLToPath(new URL("../", import.meta.url)),
    server: { middlewareMode: true, hmr: false },
  });
  t.after(() => vite.close());
  const frontend = createHttpServer(vite.middlewares);
  t.after(() => frontend.close());
  const origin = await listen(frontend);
  const path = "/api/local-model";
  const body = { path: "outputs/models/all_domains/best_model.pt" };

  const result = await fetch(origin + path, {
    method: "POST",
    headers: { Origin: origin, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  assert.equal(result.status, 204);
  assert.deepEqual(forwardedRequest, { method: "POST", path, body });
});
