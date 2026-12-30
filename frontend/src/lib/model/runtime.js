import { MAX_WORDS, padIds, parseVocab } from "./tokenizer";

// The decoder's cached keys and values go in as past_*, and come out with the new token's as present_*
const PAST = "past_";
const PRESENT = "present_";

// Returns the input's shape the file declares
function shapeOf(session, name) {
  return session.inputMetadata.find((input) => input.name === name).shape;
}

/* Opens the model from its files' bytes with ONNX Runtime (`ort`), and returns the vocabulary with two functions:
   `encode(ids)` reads a prompt's word ids, and `createStep(encoded)` runs the decoder on what it gave, a token at a
   time */
export async function openModel({ encoder, decoder, vocab }, ort) {
  const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const [encoderSession, decoderSession] = await Promise.all([ort.InferenceSession.create(encoder, options), ort.InferenceSession.create(decoder, options)]);
  const pastNames = decoderSession.inputNames.filter((name) => name.startsWith(PAST));
  const [, heads, , headWidth] = shapeOf(decoderSession, pastNames[0]);
  const width = shapeOf(decoderSession, "prefix").at(-1);

  // Runs the encoder on the prompt's ids and on the empty prompt's, which guidance steers away from
  async function encode(ids) {
    const both = new BigInt64Array(2 * MAX_WORDS);

    both.set(padIds(ids));

    const { prefix, real } = await encoderSession.run({ ids: new ort.Tensor("int64", both, [2, MAX_WORDS]) });

    return { prefix, real };
  }

  /* Returns `step(token)`, which runs the decoder on one more token and resolves to the logits after it, for the
     prompt and the empty prompt. The first step reads the prompt; later ones only the new token, with the cache */
  function createStep({ prefix, real }) {
    const noPrefix = new ort.Tensor("float32", new Float32Array(0), [2, 0, width]);
    let past = Object.fromEntries(pastNames.map((name) => [name, new ort.Tensor("float32", new Float32Array(0), [2, heads, 0, headWidth])]));
    let first = true;

    return async (token) => {
      const tokens = new ort.Tensor("int64", BigInt64Array.of(BigInt(token), BigInt(token)), [2, 1]);
      const outputs = await decoderSession.run({ prefix: first ? prefix : noPrefix, real, tokens, ...past });
      const { data, dims } = outputs.logits;
      const [, length, vocabSize] = dims;

      first = false;
      past = Object.fromEntries(pastNames.map((name) => [name, outputs[name.replace(PAST, PRESENT)]]));

      return {
        conditional: data.subarray((length - 1) * vocabSize, length * vocabSize),
        unconditional: data.subarray((2 * length - 1) * vocabSize, 2 * length * vocabSize)
      };
    };
  }

  return { vocab: parseVocab(vocab), encode, createStep };
}
