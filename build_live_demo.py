import base64
import json
from pathlib import Path
import tensorflow as tf
import numpy as np

here = Path(__file__).parent
project = here
model = tf.keras.models.load_model(project / 'cats-vs-dogs.keras', compile=False)
weights = []
for layer in model.layers:
    parameters = layer.get_weights()
    if not parameters:
        continue
    encoded = [base64.b64encode(np.asarray(a, dtype='<f4').tobytes()).decode() for a in parameters]
    extra = layer.strides[0] if isinstance(layer, tf.keras.layers.Conv2D) else layer.activation.__name__
    weights.append([*encoded, extra])

html = (project / 'index.html').read_text().replace(
    "const response = await fetch(form.action, {method: 'POST', body: new FormData(form)});",
    """
        const file = document.querySelector('#image').files[0];
        if (!file || file.size > 5 * 1024 * 1024 || !['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
          throw new Error('Choose a JPEG, PNG, or WebP image up to 5 MB.');
        }
        const bitmap = await createImageBitmap(file).catch(() => { throw new Error('The image could not be decoded.'); });
        try {
          if (Math.min(bitmap.width, bitmap.height) < 16 || Math.max(bitmap.width, bitmap.height) > 4096) {
            throw new Error('Use an image between 16 and 4,096 pixels per side.');
          }
          const canvas = document.createElement('canvas');
          canvas.width = canvas.height = 64;
          const context = canvas.getContext('2d');
          context.drawImage(bitmap, 0, 0, 64, 64);
          const rgba = context.getImageData(0, 0, 64, 64).data;
          const rgb = new Uint8Array(64 * 64 * 3);
          for (let i = 0; i < 64 * 64; i++) rgb.set(rgba.subarray(i * 4, i * 4 + 3), i * 3);
          var response = await fetch(form.action, {
            method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: rgb,
          });
        } finally { bitmap.close(); }
    """
)
worker = """
const decode = encoded => new Float32Array(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
const model = parameters.map(([kernel, bias, mode]) => [decode(kernel), decode(bias), mode]);
export default {
  async fetch(request) {
    const path = new URL(request.url).pathname;
    if (path === '/' && request.method === 'GET') {
      return new Response(page, {headers: {'content-type': 'text/html; charset=utf-8'}});
    }
    if (path === '/health' && request.method === 'GET') return Response.json({status: 'ok'});
    if (path !== '/predict' || request.method !== 'POST') return new Response('Not found', {status: 404});
    if (request.headers.get('content-type') !== 'application/octet-stream' ||
        Number(request.headers.get('content-length')) !== 64 * 64 * 3) {
      return Response.json({error: 'Send exactly 12,288 RGB bytes.'}, {status: 400});
    }
    const pixels = new Uint8Array(await request.arrayBuffer());
    if (pixels.byteLength !== 64 * 64 * 3) return Response.json({error: 'Invalid RGB data.'}, {status: 400});
    const score = dogScore(pixels, model);
    return Response.json({label: score >= 0.5 ? 'dog' : 'cat', confidence: Math.round(Math.max(score, 1-score)*10000)/10000});
  }
};
"""
entry = here / 'dist/server/index.js'
entry.parent.mkdir(parents=True, exist_ok=True)
entry.write_text(
    f'const parameters = {json.dumps(weights)};\nconst page = {json.dumps(html)};\n'
    + (here / 'cloud_inference.mjs').read_text() + worker
)
