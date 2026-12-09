import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-node";

let sessionPromise: Promise<ort.InferenceSession> | null = null;

function resolveModelPath(): string {
  const fromWeb = path.resolve(process.cwd(), "models", "best.onnx");
  if (fs.existsSync(fromWeb)) {
    return fromWeb;
  }
  const fromRoot = path.resolve(process.cwd(), "web", "models", "best.onnx");
  if (fs.existsSync(fromRoot)) {
    return fromRoot;
  }
  throw new Error("Model ONNX models/best.onnx tidak ditemukan.");
}

export async function getInferenceSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    const modelPath = resolveModelPath();
    sessionPromise = ort.InferenceSession.create(modelPath, {
      executionProviders: ["cpu"],
    });
  }
  return sessionPromise;
}

export async function runInference(
  tensorData: Float32Array,
  imgsz = 640,
): Promise<Float32Array> {
  const session = await getInferenceSession();
  const inputName = session.inputNames[0] ?? "images";
  const outputName = session.outputNames[0] ?? "output0";

  const inputTensor = new ort.Tensor("float32", tensorData, [
    1,
    3,
    imgsz,
    imgsz,
  ]);
  const outputs = await session.run({ [inputName]: inputTensor });
  const outputTensor = outputs[outputName];
  if (!outputTensor) {
    throw new Error(`Output tensor '${outputName}' tidak ditemukan.`);
  }
  return outputTensor.data as Float32Array;
}
