import { describe, expect, it, vi } from "vitest";
import { CACHE_NAME, MODEL_FILES, MODEL_LABEL, MODEL_URL, loadFiles } from "../files";
import release from "../release.json";

const BYTES = { "encoder.onnx": [1, 2], "decoder_cached.onnx": [3, 4, 5], "vocab.txt": "the\ncat\n" };

// Answers fetch with each model file's bytes, by its name
function serveFiles() {
  return vi.fn(async (url) => {
    const body = BYTES[url.split("/").at(-1)];

    return new Response(typeof body === "string" ? body : new Uint8Array(body));
  });
}

// A Cache Storage that keeps responses in memory, with the caches of other versions already in it
function memoryCaches(names = []) {
  const stores = new Map(names.map((name) => [name, new Map()]));

  return {
    stores,
    keys: vi.fn(async () => [...stores.keys()]),
    delete: vi.fn(async (name) => stores.delete(name)),
    open: vi.fn(async (name) => {
      if (!stores.has(name)) {
        stores.set(name, new Map());
      }

      const store = stores.get(name);

      return {
        match: async (url) => store.get(url)?.clone(),
        put: async (url, response) => {
          store.set(url, response);
        }
      };
    })
  };
}

describe("MODEL_LABEL", () => {
  it("names the model and the version of its files", () => {
    expect(MODEL_LABEL).toMatch(/^drew@[\w.-]+$/);
  });

  it("takes its version from the release the files are pinned to", () => {
    expect(MODEL_LABEL).toBe(`drew@${release.release}`);
  });
});

describe("MODEL_FILES", () => {
  it("are exactly the files the release pins", () => {
    expect(Object.keys(release.files).sort()).toEqual(Object.values(MODEL_FILES).sort());
  });

  it("are each pinned to a SHA-256", () => {
    expect(Object.values(release.files)).toEqual(Object.values(release.files).map(() => expect.stringMatching(/^[0-9a-f]{64}$/)));
  });

  it("download from the pinned release over https", () => {
    expect(release.url).toMatch(new RegExp(`^https://github\\.com/[\\w.-]+/[\\w.-]+/releases/download/${release.release}/$`));
  });
});

describe("loadFiles", () => {
  it("downloads the model's files from model/, as bytes and the vocabulary's text", async () => {
    const fetch = serveFiles();
    vi.stubGlobal("fetch", fetch);
    const files = await loadFiles({ caches: memoryCaches() });

    expect(files).toEqual({ encoder: Uint8Array.of(1, 2), decoder: Uint8Array.of(3, 4, 5), vocab: "the\ncat\n" });
    expect(fetch.mock.calls.map(([url]) => url)).toEqual(Object.values(MODEL_FILES).map((name) => `${MODEL_URL}${name}`));
  });

  it("reads the files from the cache on a later visit, without downloading them", async () => {
    const caches = memoryCaches();
    const fetch = serveFiles();
    vi.stubGlobal("fetch", fetch);
    await loadFiles({ caches });
    fetch.mockClear();
    const files = await loadFiles({ caches });

    expect(fetch).not.toHaveBeenCalled();
    expect(files.vocab).toBe("the\ncat\n");
  });

  it("drops the files of earlier versions", async () => {
    const caches = memoryCaches(["drew-model-old", "something-else"]);
    vi.stubGlobal("fetch", serveFiles());
    await loadFiles({ caches });

    expect([...caches.stores.keys()]).toEqual(["something-else", CACHE_NAME]);
  });

  it.each([
    ["has no Cache Storage", undefined],
    ["refuses to open the cache", { keys: async () => { throw new Error("SecurityError"); } }]
  ])("downloads the files where the browser %s", async (_case, caches) => {
    vi.stubGlobal("fetch", serveFiles());

    await expect(loadFiles({ caches })).resolves.toMatchObject({ vocab: "the\ncat\n" });
  });

  it.each([
    ["the network fails", vi.fn().mockRejectedValue(new TypeError("Failed to fetch"))],
    ["a file is missing", vi.fn(async () => new Response("Not found", { status: 404 }))]
  ])("throws a message worded for the page when %s", async (_case, fetch) => {
    vi.stubGlobal("fetch", fetch);

    await expect(loadFiles({ caches: memoryCaches() })).rejects.toThrow("Can't reach Drew right now.");
  });

  it("keeps no file that failed to download", async () => {
    const caches = memoryCaches();
    vi.stubGlobal("fetch", vi.fn(async () => new Response("Not found", { status: 404 })));
    await loadFiles({ caches }).catch(() => {});

    expect(caches.stores.get(CACHE_NAME).size).toBe(0);
  });
});
