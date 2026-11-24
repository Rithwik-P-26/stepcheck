// Photo intake: drag-drop, file picker, camera capture, clipboard paste, and a client-side
// downscale (<= 1600 px JPEG, EXIF orientation applied) so uploads are small and fast.

const MAX_SIDE = 1600;
const JPEG_QUALITY = 0.88;

/** Friendly error for photos the browser cannot read. */
export class PhotoError extends Error {
  constructor(message, userAction) {
    super(message);
    this.name = "PhotoError";
    this.userAction = userAction;
  }
}

async function decode(file) {
  try {
    return await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    // Older Safari: no options bag. Orientation is then applied by the browser for <img> only,
    // so fall back to an <img> element, which respects EXIF in every current browser.
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.decoding = "async";
      img.src = url;
      await img.decode();
      return img;
    } finally {
      URL.revokeObjectURL(url);
    }
  }
}

function meanBrightness(source, w, h) {
  const s = 48;
  const c = document.createElement("canvas");
  c.width = s;
  c.height = Math.max(1, Math.round((s * h) / w));
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(source, 0, 0, c.width, c.height);
  const { data } = g.getImageData(0, 0, c.width, c.height);
  let sum = 0;
  for (let i = 0; i < data.length; i += 4) sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
  return sum / (data.length / 4);
}

/**
 * Decode, orient and downscale a photo.
 * @param {File|Blob} file
 * @returns {Promise<{file: File, url: string, width: number, height: number, bytes: number,
 *                    originalBytes: number, warnings: string[]}>}
 */
export async function preparePhoto(file) {
  if (file.type && !file.type.startsWith("image/")) {
    throw new PhotoError("That file isn’t a photo.", "Choose a JPG or PNG photo of your working.");
  }
  let bitmap;
  try {
    bitmap = await decode(file);
  } catch {
    throw new PhotoError("This browser can’t open that photo format.",
      "Try a JPG or PNG, or take a screenshot of the photo and use that.");
  }
  const w0 = bitmap.width || bitmap.naturalWidth;
  const h0 = bitmap.height || bitmap.naturalHeight;
  const scale = Math.min(1, MAX_SIDE / Math.max(w0, h0));
  const width = Math.round(w0 * scale);
  const height = Math.round(h0 * scale);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff"; // transparent PNGs become white paper, not black
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(bitmap, 0, 0, width, height);
  const warnings = [];
  if (Math.min(w0, h0) < 480) warnings.push("This photo is small, so the writing may be hard to read. A closer photo works better.");
  const light = meanBrightness(canvas, width, height);
  if (light < 70) warnings.push("This photo looks dark. More light usually helps the reading.");
  bitmap.close?.();
  const blob = await new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new PhotoError("Couldn’t prepare that photo.", "Try another photo."))),
      "image/jpeg", JPEG_QUALITY));
  const named = new File([blob], "photo.jpg", { type: "image/jpeg" });
  return { file: named, url: URL.createObjectURL(named), width, height, bytes: named.size, originalBytes: file.size, warnings };
}

/**
 * Wire every way a photo can come in. Calls onFile(File) for the first image found.
 * @param {{dropzone: HTMLElement, inputs: HTMLInputElement[], onFile: (f: File) => void,
 *          acceptPaste: () => boolean}} opts
 */
export function setupCapture({ dropzone, inputs, onFile, acceptPaste }) {
  for (const input of inputs) {
    input.addEventListener("change", () => {
      const f = input.files?.[0];
      if (f) onFile(f);
      input.value = ""; // picking the same file again still fires change
    });
  }
  let depth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  dropzone.addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth += 1;
    dropzone.classList.add("is-drag");
  });
  dropzone.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  });
  dropzone.addEventListener("dragleave", () => {
    depth = Math.max(0, depth - 1);
    if (!depth) dropzone.classList.remove("is-drag");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    dropzone.classList.remove("is-drag");
    const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith("image/")) || e.dataTransfer?.files?.[0];
    if (f) onFile(f);
  });
  // A photo dropped outside the zone should not navigate away from the page.
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => { if (hasFiles(e)) e.preventDefault(); });
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.kind === "file" && i.type.startsWith("image/"));
    if (!item || !acceptPaste()) return;
    const f = item.getAsFile();
    if (f) {
      e.preventDefault();
      onFile(f);
    }
  });
}

/** Fetch a bundled image (the sample photo) as a File. */
export async function fetchPhoto(url, name = "sample.jpg") {
  const res = await fetch(url);
  if (!res.ok) throw new PhotoError("The sample photo is missing.", "Use your own photo instead.");
  const blob = await res.blob();
  return new File([blob], name, { type: blob.type || "image/jpeg" });
}

export function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}
