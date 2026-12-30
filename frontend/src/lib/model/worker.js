import * as ort from "onnxruntime-web/wasm";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { createDrawer, serveDrawer } from "./drawer";
import { loadFiles } from "./files";
import { openModel } from "./runtime";

// The page's own copy of ONNX Runtime's WebAssembly, on one thread: GitHub Pages can't send the headers threads need
ort.env.wasm.wasmPaths = { wasm };
ort.env.wasm.numThreads = 1;

// Downloads the model's files and opens them, with errors worded for the page
async function load() {
  const files = await loadFiles();

  try {
    return await openModel(files, ort);
  } catch (err) {
    throw new Error("Drew can't draw in this browser.", { cause: err });
  }
}

serveDrawer(self, createDrawer(load));
