import release from "./release.json";

// The model the page draws with, versioned by the release its files come from; every drawing it stores says so
const MODEL = { name: "drew", version: release.release };
export const MODEL_LABEL = `${MODEL.name}@${MODEL.version}`;
// The files the page downloads, served next to it in model/; the deploy fetches them from the release by these names
export const MODEL_FILES = { encoder: "encoder.onnx", decoder: "decoder_cached.onnx", vocab: "vocab.txt" };
export const MODEL_URL = `${import.meta.env.BASE_URL}model/`;
// The browser keeps the files between visits, in a cache named after their version
const CACHE_PREFIX = "drew-model-";
export const CACHE_NAME = `${CACHE_PREFIX}${MODEL.version}`;

// Opens the files' cache and drops those of earlier versions, or resolves to null where the browser has none
async function openCache(caches) {
  try {
    const names = await caches.keys();

    await Promise.all(names.filter((name) => name.startsWith(CACHE_PREFIX) && name !== CACHE_NAME).map((name) => caches.delete(name)));

    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

// Fetches one file, from the cache when an earlier visit kept it; throws an error worded for the page
async function fetchFile(url, cache) {
  const cached = await cache?.match(url).catch(() => undefined);
  if (cached) {
    return cached;
  }

  let response;
  try {
    response = await fetch(url);
  } catch (err) {
    throw new Error("Can't reach Drew right now.", { cause: err });
  }

  if (!response.ok) {
    throw new Error("Can't reach Drew right now.", { cause: new Error(`${url} answered ${response.status}`) });
  }

  await cache?.put(url, response.clone()).catch(() => {});

  return response;
}

// Downloads the model's files, or reads them from the cache: the two models' bytes and the vocabulary's text
export async function loadFiles({ caches = globalThis.caches, baseUrl = MODEL_URL } = {}) {
  const cache = caches ? await openCache(caches) : null;
  const [encoder, decoder, vocab] = await Promise.all(Object.values(MODEL_FILES).map((name) => fetchFile(`${baseUrl}${name}`, cache)));

  return { encoder: new Uint8Array(await encoder.arrayBuffer()), decoder: new Uint8Array(await decoder.arrayBuffer()), vocab: await vocab.text() };
}
