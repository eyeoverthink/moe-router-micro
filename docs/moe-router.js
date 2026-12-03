// Zero-dependency Sparse Mixture-of-Experts (Top-K MoE) with full end-to-end backprop
// across router gate W_g, active 2-layer ReLU experts (W1, b1, W2, b2), and wired Switch-style AuxLoss.
// Runs identically in Node.js and modern browsers.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianLike(rng, scale) {
  // Sum of 2 centered uniforms -> symmetric variance = 2 * (1/12) = 1/6; scale by sqrt(6) for unit variance.
  return ((rng() + rng()) - 1.0) * scale * 2.449489742783178;
}

export function softmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) exps[i] /= sum;
  return exps;
}

export function buildDefaultDataset() {
  const labels = ['CODE', 'MATH', 'PLAN', 'AUDIT', 'SYS', 'DOC', 'SEC', 'DATA'];
  return labels.map((label, idx) => {
    const x = new Float64Array(8);
    for (let d = 0; d < 8; d++) {
      x[d] = d === idx ? 1.4 : ((d === (idx + 1) % 8) ? 0.35 : -0.15);
    }
    return { label, x, target: idx };
  });
}

export class SparseMoERouter {
  constructor({
    inputDim = 8,
    hiddenDim = 16,
    numExperts = 8,
    topK = 2,
    auxWeight = 0.05,
    seed = 20261203,
  } = {}) {
    this.inputDim = inputDim;
    this.hiddenDim = hiddenDim;
    this.numExperts = numExperts;
    this.topK = topK;
    this.auxWeight = auxWeight;
    this.seed = seed;
    this.rng = mulberry32(seed);

    // Xavier init for linear router gate W_g [numExperts][inputDim]
    const gateScale = Math.sqrt(2.0 / (inputDim + numExperts));
    this.Wg = Array.from({ length: numExperts }, () =>
      Float64Array.from({ length: inputDim }, () => gaussianLike(this.rng, gateScale)),
    );
    this.bg = new Float64Array(numExperts);

    // He init for ReLU expert W1 [numExperts][hiddenDim][inputDim] and Xavier for W2 [numExperts][inputDim][hiddenDim]
    const heScale = Math.sqrt(2.0 / inputDim);
    const outScale = Math.sqrt(2.0 / (hiddenDim + inputDim));
    this.experts = Array.from({ length: numExperts }, () => ({
      W1: Array.from({ length: hiddenDim }, () =>
        Float64Array.from({ length: inputDim }, () => gaussianLike(this.rng, heScale)),
      ),
      b1: new Float64Array(hiddenDim),
      W2: Array.from({ length: inputDim }, () =>
        Float64Array.from({ length: hiddenDim }, () => gaussianLike(this.rng, outScale)),
      ),
      b2: new Float64Array(inputDim),
    }));
  }

  forward(x) {
    const E = this.numExperts;
    const z = new Float64Array(E);
    for (let e = 0; e < E; e++) {
      let s = this.bg[e];
      const w = this.Wg[e];
      for (let d = 0; d < this.inputDim; d++) s += w[d] * x[d];
      z[e] = s;
    }
    const routerProbs = softmax(z);

    // Select Top-K indices sorted descending by router probability
    const order = Array.from({ length: E }, (_, i) => i).sort((a, b) => routerProbs[b] - routerProbs[a]);
    const topIndices = order.slice(0, this.topK);
    let sumSelected = 0;
    for (const idx of topIndices) sumSelected += routerProbs[idx];
    const normWeights = topIndices.map((idx) => routerProbs[idx] / sumSelected);

    const y = new Float64Array(this.inputDim);
    const expertCache = [];
    for (let slot = 0; slot < this.topK; slot++) {
      const eIdx = topIndices[slot];
      const ex = this.experts[eIdx];
      const preRelu = new Float64Array(this.hiddenDim);
      const hidden = new Float64Array(this.hiddenDim);
      for (let h = 0; h < this.hiddenDim; h++) {
        let s = ex.b1[h];
        const w1h = ex.W1[h];
        for (let d = 0; d < this.inputDim; d++) s += w1h[d] * x[d];
        preRelu[h] = s;
        hidden[h] = s > 0 ? s : 0;
      }
      const exOut = new Float64Array(this.inputDim);
      for (let o = 0; o < this.inputDim; o++) {
        let s = ex.b2[o];
        const w2o = ex.W2[o];
        for (let h = 0; h < this.hiddenDim; h++) s += w2o[h] * hidden[h];
        exOut[o] = s;
        y[o] += normWeights[slot] * s;
      }
      expertCache.push({ eIdx, weight: normWeights[slot], preRelu, hidden, exOut });
    }

    return { y, z, routerProbs, sumSelected, topIndices, normWeights, expertCache };
  }

  evaluateLoss(dataset) {
    const B = dataset.length;
    const E = this.numExperts;
    const f = new Float64Array(E);
    const P = new Float64Array(E);
    let ceLossSum = 0;
    let correct = 0;
    const activeSet = new Set();

    for (const sample of dataset) {
      const fwd = this.forward(sample.x);
      const outProbs = softmax(fwd.y);
      ceLossSum += -Math.log(Math.max(1e-15, outProbs[sample.target]));
      let pred = 0;
      for (let o = 1; o < outProbs.length; o++) if (outProbs[o] > outProbs[pred]) pred = o;
      if (pred === sample.target) correct++;
      activeSet.add(fwd.topIndices[0]);
      for (const idx of fwd.topIndices) f[idx] += 1 / (B * this.topK);
      for (let j = 0; j < E; j++) P[j] += fwd.routerProbs[j] / B;
    }

    let auxDot = 0;
    for (let j = 0; j < E; j++) auxDot += f[j] * P[j];
    const auxLoss = this.auxWeight * E * auxDot;
    const ceLoss = ceLossSum / B;
    return {
      totalLoss: ceLoss + auxLoss,
      ceLoss,
      auxLoss,
      accuracy: correct / B,
      distinctTop1Experts: activeSet.size,
      usageFraction: Array.from(f),
    };
  }

  computeBatchGradients(dataset) {
    const B = dataset.length;
    const E = this.numExperts;
    const dWg = Array.from({ length: E }, () => new Float64Array(this.inputDim));
    const dbg = new Float64Array(E);
    const dExperts = Array.from({ length: E }, () => ({
      dW1: Array.from({ length: this.hiddenDim }, () => new Float64Array(this.inputDim)),
      db1: new Float64Array(this.hiddenDim),
      dW2: Array.from({ length: this.inputDim }, () => new Float64Array(this.hiddenDim)),
      db2: new Float64Array(this.inputDim),
    }));

    const fwds = dataset.map((sample) => this.forward(sample.x));
    const f = new Float64Array(E);
    for (const fwd of fwds) {
      for (const idx of fwd.topIndices) f[idx] += 1 / (B * this.topK);
    }

    let ceLossSum = 0;
    let correct = 0;
    const P = new Float64Array(E);

    for (let b = 0; b < B; b++) {
      const sample = dataset[b];
      const fwd = fwds[b];
      const outProbs = softmax(fwd.y);
      ceLossSum += -Math.log(Math.max(1e-15, outProbs[sample.target]));
      let pred = 0;
      for (let o = 1; o < outProbs.length; o++) if (outProbs[o] > outProbs[pred]) pred = o;
      if (pred === sample.target) correct++;
      for (let j = 0; j < E; j++) P[j] += fwd.routerProbs[j] / B;

      // dL_CE / dy (averaged over B)
      const dy = new Float64Array(this.inputDim);
      for (let o = 0; o < this.inputDim; o++) {
        dy[o] = (outProbs[o] - (o === sample.target ? 1 : 0)) / B;
      }

      // 1. Backprop to each selected expert AND compute dL_CE / d(normWeight_slot)
      const dNormW = new Float64Array(this.topK);
      for (let slot = 0; slot < this.topK; slot++) {
        const cache = fwd.expertCache[slot];
        const eIdx = cache.eIdx;
        const dex = dExperts[eIdx];
        const dh = new Float64Array(this.hiddenDim);

        for (let o = 0; o < this.inputDim; o++) {
          dNormW[slot] += dy[o] * cache.exOut[o];
          const deOutO = dy[o] * cache.weight;
          dex.db2[o] += deOutO;
          const w2o = this.experts[eIdx].W2[o];
          const dw2o = dex.dW2[o];
          for (let h = 0; h < this.hiddenDim; h++) {
            dw2o[h] += deOutO * cache.hidden[h];
            dh[h] += deOutO * w2o[h];
          }
        }

        for (let h = 0; h < this.hiddenDim; h++) {
          if (cache.preRelu[h] <= 0) continue;
          const dPre = dh[h];
          dex.db1[h] += dPre;
          const dw1h = dex.dW1[h];
          for (let d = 0; d < this.inputDim; d++) {
            dw1h[d] += dPre * sample.x[d];
          }
        }
      }

      // 2. Quotient-rule backprop through Top-K renormalization + AuxLoss derivative w.r.t. routerProbs
      let weightedSumDNorm = 0;
      for (let slot = 0; slot < this.topK; slot++) weightedSumDNorm += fwd.normWeights[slot] * dNormW[slot];

      const dProbs = new Float64Array(E);
      for (let j = 0; j < E; j++) {
        // Wired Switch-Transformer AuxLoss gradient: (auxWeight * E / B) * f[j]
        dProbs[j] = (this.auxWeight * E * f[j]) / B;
      }
      for (let slot = 0; slot < this.topK; slot++) {
        const eIdx = fwd.topIndices[slot];
        dProbs[eIdx] += (dNormW[slot] - weightedSumDNorm) / fwd.sumSelected;
      }

      // 3. Softmax Jacobian into router logits z
      let dotPDp = 0;
      for (let j = 0; j < E; j++) dotPDp += fwd.routerProbs[j] * dProbs[j];
      for (let j = 0; j < E; j++) {
        const dzj = fwd.routerProbs[j] * (dProbs[j] - dotPDp);
        dbg[j] += dzj;
        for (let d = 0; d < this.inputDim; d++) {
          dWg[j][d] += dzj * sample.x[d];
        }
      }
    }

    let auxDot = 0;
    for (let j = 0; j < E; j++) auxDot += f[j] * P[j];
    const auxLoss = this.auxWeight * E * auxDot;
    const ceLoss = ceLossSum / B;

    return {
      totalLoss: ceLoss + auxLoss,
      ceLoss,
      auxLoss,
      accuracy: correct / B,
      dWg,
      dbg,
      dExperts,
    };
  }

  stepSGD(dataset, lr = 0.08) {
    const grads = this.computeBatchGradients(dataset);
    for (let e = 0; e < this.numExperts; e++) {
      this.bg[e] -= lr * grads.dbg[e];
      for (let d = 0; d < this.inputDim; d++) this.Wg[e][d] -= lr * grads.dWg[e][d];

      const ex = this.experts[e];
      const dex = grads.dExperts[e];
      for (let o = 0; o < this.inputDim; o++) {
        ex.b2[o] -= lr * dex.db2[o];
        for (let h = 0; h < this.hiddenDim; h++) ex.W2[o][h] -= lr * dex.dW2[o][h];
      }
      for (let h = 0; h < this.hiddenDim; h++) {
        ex.b1[h] -= lr * dex.db1[h];
        for (let d = 0; d < this.inputDim; d++) ex.W1[h][d] -= lr * dex.dW1[h][d];
      }
    }
    return grads;
  }

  train(dataset, { steps = 500, initialLr = 0.12, decay = 0.999 } = {}) {
    let lr = initialLr;
    const history = [];
    for (let s = 1; s <= steps; s++) {
      const g = this.stepSGD(dataset, lr);
      lr *= decay;
      if (s === 1 || s % 100 === 0 || s === steps) {
        history.push({ step: s, totalLoss: g.totalLoss, ceLoss: g.ceLoss, auxLoss: g.auxLoss, accuracy: g.accuracy });
      }
    }
    const finalMetrics = this.evaluateLoss(dataset);
    return { stepsCompleted: steps, history, finalMetrics };
  }

  /**
   * Central finite-difference check proving exact analytical gradient match on BOTH router Wg and active expert W1/W2.
   */
  verifyGradients(sample, eps = 1e-6) {
    const batch = [sample];
    const grads = this.computeBatchGradients(batch);
    const activeExpert = this.forward(sample.x).topIndices[0];
    const checks = [];

    const checkParam = (label, getter, setter, analytical) => {
      const orig = getter();
      setter(orig + eps);
      const lossPlus = this.evaluateLoss(batch).totalLoss;
      setter(orig - eps);
      const lossMinus = this.evaluateLoss(batch).totalLoss;
      setter(orig);
      const numeric = (lossPlus - lossMinus) / (2 * eps);
      const absErr = Math.abs(analytical - numeric);
      checks.push({ label, analytical, numeric, absErr });
    };

    checkParam(`Wg[${activeExpert}][0]`, () => this.Wg[activeExpert][0], (v) => { this.Wg[activeExpert][0] = v; }, grads.dWg[activeExpert][0]);
    checkParam(`bg[${activeExpert}]`, () => this.bg[activeExpert], (v) => { this.bg[activeExpert] = v; }, grads.dbg[activeExpert]);
    checkParam(`Expert[${activeExpert}].W2[0][0]`, () => this.experts[activeExpert].W2[0][0], (v) => { this.experts[activeExpert].W2[0][0] = v; }, grads.dExperts[activeExpert].dW2[0][0]);
    checkParam(`Expert[${activeExpert}].W1[0][0]`, () => this.experts[activeExpert].W1[0][0], (v) => { this.experts[activeExpert].W1[0][0] = v; }, grads.dExperts[activeExpert].dW1[0][0]);

    const maxAbsError = Math.max(...checks.map((c) => c.absErr));
    return { ok: maxAbsError < 1e-6, maxAbsError, checks };
  }
}
