// Evaluate the saved Keras model with its original float32 weights.
export function dogScore(pixels, model) {
  let values = Float32Array.from(pixels, value => value / 255);
  let size = 64;
  let channels = 3;
  for (const layer of model.slice(0, 3)) {
    const [filter, bias, stride] = layer;
    const outputs = bias.length;
    const width = Math.ceil(size / stride);
    const pad = Math.floor(Math.max(0, (width - 1) * stride + 3 - size) / 2);
    const convolved = new Float32Array(width * width * outputs);
    for (let y = 0; y < width; y++) {
      for (let x = 0; x < width; x++) {
        const start = (y * width + x) * outputs;
        convolved.set(bias, start);
        for (let ky = 0; ky < 3; ky++) {
          const iy = y * stride + ky - pad;
          if (iy < 0 || iy >= size) continue;
          for (let kx = 0; kx < 3; kx++) {
            const ix = x * stride + kx - pad;
            if (ix < 0 || ix >= size) continue;
            const pixel = (iy * size + ix) * channels;
            const kernel = (ky * 3 + kx) * channels * outputs;
            for (let c = 0; c < channels; c++) {
              for (let output = 0; output < outputs; output++) {
                convolved[start + output] += values[pixel + c] * filter[kernel + c * outputs + output];
              }
            }
          }
        }
      }
    }
    size = width / 2;
    const pooled = new Float32Array(size * size * outputs);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const base = (y * 2 * width + x * 2) * outputs;
        for (let c = 0; c < outputs; c++) {
          const top = base + c;
          const bottom = top + width * outputs;
          pooled[(y * size + x) * outputs + c] = Math.max(
            0, convolved[top], convolved[top + outputs], convolved[bottom], convolved[bottom + outputs],
          );
        }
      }
    }
    values = pooled;
    channels = outputs;
  }
  for (const [kernel, bias, activation] of model.slice(3)) {
    const next = Float32Array.from(bias);
    for (let input = 0; input < values.length; input++) {
      for (let output = 0; output < next.length; output++) {
        next[output] += values[input] * kernel[input * next.length + output];
      }
    }
    values = activation === "relu" ? next.map(value => Math.max(value, 0)) : next;
  }
  return 1 / (1 + Math.exp(-values[0]));
}
